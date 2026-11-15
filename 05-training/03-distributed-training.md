# Distributed Training

A 70B model needs ~1.1 TB for weights, gradients and optimizer state, and ~10²⁴ FLOPs to train. One GPU has ~80–192 GB and ~1 PFLOP/s. So we must split **memory** and **compute** across thousands of GPUs while keeping them busy. Every parallelism strategy is a trade-off between memory saved and communication added.

## 1. Communication primitives

| Collective | What it does | Used by |
|-----------|--------------|---------|
| **All-reduce** | Everyone ends with the sum of everyone's tensors | Data-parallel gradient sync, tensor parallel |
| **Reduce-scatter** | Sum, but each rank keeps only its shard | ZeRO/FSDP gradients |
| **All-gather** | Everyone ends with everyone's shards concatenated | ZeRO/FSDP parameter gather |
| **All-to-all** | Each rank sends a distinct chunk to every other rank | MoE expert parallelism, sequence parallel variants |
| **Point-to-point send/recv** | Pass activations between neighbors | Pipeline parallelism, ring attention |

All-reduce = reduce-scatter + all-gather. Bandwidth hierarchy matters enormously: **NVLink within a node** (~900 GB/s per GPU on H100) is an order of magnitude faster than **InfiniBand/RoCE between nodes** (~50 GB/s per GPU). Put the chattiest parallelism inside the node.

## 2. Data parallelism (DP)

Every GPU holds a full model copy and processes a different slice of the batch; gradients are all-reduced each step.

```mermaid
flowchart LR
    B["Global batch"] --> b1["shard 1"] & b2["shard 2"] & b3["shard 3"]
    b1 --> G1["GPU 1: full model"]
    b2 --> G2["GPU 2: full model"]
    b3 --> G3["GPU 3: full model"]
    G1 & G2 & G3 --> AR["All-reduce gradients"]
    AR --> U["Identical update on every GPU"]
```

Simple and efficient, but **every GPU must fit the full model + optimizer state**. That fails beyond a few billion parameters.

## 3. ZeRO and FSDP: sharded data parallelism

ZeRO ([Rajbhandari et al., 2019](https://arxiv.org/abs/1910.02054)) removes the redundancy of DP by sharding training state across the $N_d$ data-parallel ranks:

| Stage | Shards | Memory per GPU (Adam, mixed precision, Ψ params) |
|-------|--------|-------------------------------------------------|
| DP baseline | nothing | $16\Psi$ |
| ZeRO-1 | optimizer states | $4\Psi + 12\Psi/N_d$ |
| ZeRO-2 | + gradients | $2\Psi + 14\Psi/N_d$ |
| ZeRO-3 / **FSDP** | + parameters | $16\Psi/N_d$ |

ZeRO-3/FSDP ([Zhao et al., 2023](https://arxiv.org/abs/2304.11277)) all-gathers each layer's parameters just before it is needed and frees them after; gradients are reduce-scattered. Communication is ~1.5× plain DP, and overlaps well with compute. **FSDP (often combined with tensor parallelism) is the default for most training jobs today.**

## 4. Tensor parallelism (TP)

Split individual weight matrices across GPUs (Megatron-LM, [Shoeybi et al., 2019](https://arxiv.org/abs/1909.08053)). For an MLP $Y = \text{GeLU}(XA)\,B$:

```mermaid
flowchart LR
    X["X (replicated)"] --> A1["GPU 1: X·A₁<br/>(A split by columns)"]
    X --> A2["GPU 2: X·A₂"]
    A1 --> g1["GeLU"] --> B1["· B₁<br/>(B split by rows)"]
    A2 --> g2["GeLU"] --> B2["· B₂"]
    B1 --> AR(("all-reduce Σ"))
    B2 --> AR
    AR --> Y["Y"]
```

Column-parallel first matmul, row-parallel second, so there is just one all-reduce per MLP (and one per attention block, where heads are split across GPUs). TP needs very high bandwidth, so it is almost always kept **within a node** (TP ≤ 8). **Sequence parallelism** additionally shards the LayerNorm/dropout activations along the sequence dimension ([Korthikanti et al., 2022](https://arxiv.org/abs/2205.05198)).

## 5. Pipeline parallelism (PP)

Split the model **by layers** into stages on different GPUs; pass activations forward and gradients backward. Split each batch into **micro-batches** to keep stages busy.

```
GPU1 | F1 F2 F3 F4 .  .  .  B4 B3 B2 B1          (GPipe: fill, then drain)
GPU2 |    F1 F2 F3 F4 .  B4 B3 B2 B1
GPU3 |       F1 F2 F3 F4 B4 B3 B2 B1
          ↑ idle "bubble" at start and end
```

Bubble fraction ≈ $(p-1)/(m + p - 1)$ for $p$ stages and $m$ micro-batches. Schedules like **1F1B** and **interleaved 1F1B** ([Narayanan et al., 2021](https://arxiv.org/abs/2104.04473)), and DeepSeek's **DualPipe** (overlapping forward/backward compute with communication), shrink the bubble. PP communicates little (only activations at stage boundaries), so it works **across nodes**.

## 6. Context (sequence) parallelism

For very long sequences, shard the **sequence** across GPUs. **Ring attention** ([Liu et al., 2023](https://arxiv.org/abs/2310.01889)) passes K/V blocks around a ring so each GPU computes attention for its queries against all keys without materializing the full sequence. Essential for 128K–1M-token training.

## 7. Expert parallelism (EP)

For MoE, place different experts on different GPUs. Each MoE layer needs an **all-to-all** to dispatch tokens to their experts and another to bring results back. Load imbalance means waiting on the busiest GPU. DeepSeek-V3 limited each token to experts on at most 4 nodes to bound cross-node traffic and wrote custom all-to-all kernels.

## 8. Putting it together: N-D parallelism

```mermaid
flowchart TB
    subgraph CLUSTER["Cluster: e.g., 16,384 GPUs"]
        direction TB
        subgraph DPG["Data parallel / FSDP replicas (across pods)"]
            direction LR
            subgraph PPG["Pipeline stages (across nodes)"]
                direction LR
                subgraph NODE["One node: 8 GPUs on NVLink"]
                    TPG["Tensor parallel (TP=8)<br/>+ sequence parallel"]
                end
            end
        end
    end
```

Llama 3 405B used **TP=8 (in-node) × CP (context) × PP=16 × FSDP/DP** across 16K H100s at ~38–43% MFU. The typical heuristic:

1. Use **FSDP** alone if the model fits with sharding and the batch is large enough.
2. Add **TP within a node** when per-layer memory or matmul sizes demand it.
3. Add **PP across nodes** for very large models.
4. Add **CP** for long sequences and **EP** for MoE.

## 9. Memory-saving tricks

- **Activation checkpointing (recomputation)**: store only some activations; recompute the rest during backward. ~20–33% more compute for large memory savings ([Chen et al., 2016](https://arxiv.org/abs/1604.06174)). Selective recomputation targets the cheap-to-recompute, memory-heavy ops.
- **Mixed precision / FP8**: halve or quarter activation and weight memory. DeepSeek-V3 trained with fine-grained FP8 (tile/block-wise scaling) at 671B scale.
- **CPU/NVMe offload** (ZeRO-Offload/Infinity): train bigger models on fewer GPUs at lower speed.
- **Gradient accumulation**: simulate large batches with small micro-batches.

## 10. For fine-tuning on a budget

You rarely need any of the above to fine-tune:
- 7–8B model, LoRA/QLoRA: **one 24–80 GB GPU**
- 70B QLoRA: one 80 GB GPU (slow) or 2–4 GPUs
- Full fine-tuning 7B: FSDP across 4–8 GPUs
Tools like Unsloth, Axolotl, TRL and torchtune handle this for you.

## Key resources

- ⭐ Hugging Face, [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (2025)
- ⭐ Google DeepMind, [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) (2025)
- ⭐ Rajbhandari et al., [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) (2019)
- Shoeybi et al., [Megatron-LM](https://arxiv.org/abs/1909.08053) (2019); Narayanan et al., [Efficient Large-Scale LM Training on GPU Clusters](https://arxiv.org/abs/2104.04473) (2021)
- Huang et al., [GPipe](https://arxiv.org/abs/1811.06965) (2018)
- Zhao et al., [PyTorch FSDP](https://arxiv.org/abs/2304.11277) (2023); how DDP, FSDP2 and DTensor look in code: [15-frameworks/02](../15-frameworks/02-pytorch-deep-dive.md)
- Liu et al., [Ring Attention](https://arxiv.org/abs/2310.01889) (2023)
- DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) §3 (2024): DualPipe, FP8, EP all-to-all

## Check yourself

1. Explain the difference between all-reduce, reduce-scatter and all-gather, and where each is used.
2. Compute per-GPU memory for a 70B model under ZeRO-1, -2, -3 with 64 data-parallel ranks.
3. Why is tensor parallelism kept within a node while pipeline parallelism spans nodes?
4. What is the pipeline bubble, and how do micro-batches and 1F1B reduce it?
5. What communication pattern does MoE introduce, and why is it a bottleneck?
