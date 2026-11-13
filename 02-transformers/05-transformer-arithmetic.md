# Transformer Arithmetic: Parameters, FLOPs, Memory

> If you can do these estimates on a napkin, you can reason about training budgets, GPU requirements, serving cost and latency without running anything. This is one of the most practically valuable skills in AI engineering.

Notation: $L$ layers, width $d$, vocabulary $V$, sequence length $T$, batch $B$, FFN hidden size $d_{ff}$, $H$ query heads, $n_{kv}$ KV heads, $d_h = d/H$.

## 1. Parameter count

**Per layer (dense, MHA, 4d non-gated MLP):**

| Component | Parameters |
|-----------|-----------|
| $W_Q, W_K, W_V, W_O$ | $4d^2$ |
| MLP up + down ($d \to 4d \to d$) | $8d^2$ |
| Norms | $\sim 2d$ (negligible) |
| **Total per layer** | $\approx 12d^2$ |

```math
N \approx 12\,L\,d^2 \;+\; \underbrace{V d}_{\text{embeddings}} \;(+\, Vd \text{ if untied LM head})
```

**Modern variants:**
- SwiGLU MLP with three matrices: $3\,d\,d_{ff}$; with $d_{ff} = \tfrac{8}{3}d$ that is again $8d^2$.
- GQA: $W_K, W_V$ shrink to $d \cdot n_{kv} d_h$ each, so attention becomes $2d^2 + 2d\,n_{kv}d_h$.

**Worked example: GPT-2 small** ($L$=12, $d$=768, $V$=50,257, 1,024 learned positions, tied):
$12 \cdot 12 \cdot 768^2 = 84.9\text{M}$ + embeddings $38.6\text{M}$ + positions $0.8\text{M}$ ≈ **124M** ✓

**Worked example: Llama-2-7B** ($L$=32, $d$=4096, $d_{ff}$=11,008, $V$=32,000, untied, MHA):
- Attention: $4 \cdot 4096^2 = 67.1\text{M}$
- MLP: $3 \cdot 4096 \cdot 11008 = 135.3\text{M}$
- Per layer 202.4M × 32 = 6.48B, plus embeddings + head $2 \cdot 32000 \cdot 4096 = 0.26\text{B}$
- Total ≈ **6.74B** ✓

### MoE: total vs active parameters

An MoE layer with $E$ experts, of which $k$ are active per token, has $E\times$ the MLP parameters but only $k\times$ the MLP *compute*. DeepSeek-V3: **671B total, 37B active** per token. Memory scales with total; FLOPs scale with active.

## 2. FLOPs

A matmul of $(m\times k)\cdot(k\times n)$ costs $2mkn$ FLOPs. Each parameter participates in one multiply-add per token, so:

```math
\text{Forward FLOPs per token} \approx 2N + \underbrace{4\,L\,T\,d}_{\text{attention scores + weighted sum}}
```

The ratio of the attention term to the parameter term is about $T/(6d)$. For $d$ = 4096: at $T$ = 8K it's ~33%, at $T$ = 128K it's ~5×. **Long context makes attention dominate.**

### The 6ND rule for training

Backward ≈ 2× forward, so training costs ≈ 3× forward:

```math
\boxed{C_{\text{train}} \approx 6\,N\,D} \qquad (D = \text{training tokens})
```

| Model | N | D | 6ND |
|-------|---|---|-----|
| GPT-3 | 175B | 300B | 3.1 × 10²³ |
| Llama 3 8B | 8B | 15T | 7.2 × 10²³ |
| Llama 3.1 405B | 405B | 15.6T | 3.8 × 10²⁵ |

### From FLOPs to GPU-hours

```math
\text{time} = \frac{C}{\text{\#GPUs} \times \text{peak FLOP/s} \times \text{MFU}}
```

**MFU (Model FLOPs Utilization)** = achieved useful FLOP/s ÷ hardware peak. Good large-scale training runs achieve ~35–55%.

Example: Llama 3 8B, H100 at ~989 TFLOP/s dense BF16 peak, 40% MFU → $7.2\times10^{23} / (0.4 \times 9.89\times10^{14}) \approx 1.8\times10^9$ GPU-seconds ≈ **500K H100-hours** (≈ 21 days on 1,000 GPUs). Real runs report more because of failures, restarts, evals and lower effective MFU.

## 3. Memory

### Inference (weights)

```math
\text{weight memory} = N \times \text{bytes per param}
```

| Precision | Bytes/param | 8B model | 70B model | 671B MoE |
|-----------|------------|----------|-----------|----------|
| FP32 | 4 | 32 GB | 280 GB | 2.7 TB |
| BF16 | 2 | 16 GB | 140 GB | 1.34 TB |
| FP8 / INT8 | 1 | 8 GB | 70 GB | 671 GB |
| INT4 / FP4 | 0.5 | 4 GB | 35 GB | 336 GB |

### Training (weights + gradients + optimizer)

Mixed-precision Adam: BF16 weights (2) + BF16 grads (2) + FP32 master weights (4) + Adam $m$ (4) + Adam $v$ (4) = **~16 bytes/param**. A 7B model needs ~112 GB *before activations*. That doesn't fit one 80 GB GPU, which is why ZeRO/FSDP shard these across GPUs.

**Activations** (stored for backward) scale with $B \cdot T \cdot d \cdot L$ times a constant (~10–34 bytes per element-layer depending on implementation; [Korthikanti et al., 2022](https://arxiv.org/abs/2205.05198)). FlashAttention removes the $T^2$ term; activation checkpointing trades ~33% extra compute for most of the memory.

### KV cache

```math
\text{KV bytes per token} = 2 \times L \times n_{kv} \times d_h \times \text{bytes}
```

| Model config | Per token | 8K context | 128K context |
|--------------|-----------|------------|--------------|
| Llama 3 8B ($L$=32, $n_{kv}$=8, $d_h$=128, BF16) | 128 KiB | 1 GiB | 16 GiB |
| Llama 3 70B ($L$=80, $n_{kv}$=8, $d_h$=128, BF16) | 320 KiB | 2.5 GiB | 40 GiB |
| Same 70B with full MHA (64 KV heads) | 2.5 MiB | 20 GiB | 320 GiB |

This is **per sequence**. Serving 50 concurrent 32K-token conversations on a 70B model needs ~500 GiB of KV cache, far more than the weights. **KV cache is the main cost driver for long-context serving.** That is why GQA, MLA, KV quantization, sliding windows and linear-attention hybrids exist.

## 4. Arithmetic intensity: why decode is slow

**Arithmetic intensity** = FLOPs ÷ bytes moved from memory. A GPU is **compute-bound** when intensity exceeds its *ridge point* (peak FLOP/s ÷ memory bandwidth), and **memory-bound** below it.

- H100 SXM: ~989 TFLOP/s BF16 ÷ ~3.35 TB/s HBM ≈ **~295 FLOPs/byte** ridge point

**Decode at batch size 1**: every weight (2 bytes) is read once to do 2 FLOPs for the single new token. Intensity ≈ 1 FLOP/byte, so the GPU is ~99% idle on compute. The speed limit is memory bandwidth:

```math
\text{time per token} \gtrsim \frac{\text{model bytes}}{\text{memory bandwidth}} = \frac{16\text{ GB}}{3.35\text{ TB/s}} \approx 4.8\text{ ms} \quad (\text{8B BF16} \Rightarrow \le \sim 200\text{ tok/s})
```

**Batching** reuses each weight read across $B$ sequences, so intensity ≈ $B$. You need batch ≈ ridge point (hundreds) to become compute-bound. **Prefill** processes $T$ prompt tokens at once, so it is compute-bound even at batch 1.

```mermaid
flowchart LR
    P["Prefill<br/>many tokens at once<br/>compute-bound<br/>→ sets time-to-first-token"] --> D["Decode<br/>one token per step<br/>memory-bandwidth-bound<br/>→ sets time-per-output-token"]
```

This single asymmetry explains most inference optimizations: batching, quantization (fewer bytes), speculative decoding (more tokens per weight read), and disaggregated prefill/decode ([07-inference](../07-inference/)).

## 5. Cheat sheet

| Quantity | Formula |
|----------|---------|
| Dense params | $\approx 12Ld^2 + Vd$ |
| Forward FLOPs/token | $\approx 2N + 4LTd$ |
| Training FLOPs | $\approx 6ND$ |
| Chinchilla-optimal tokens | $D \approx 20N$ |
| Inference weight memory | $N \times$ bytes/param |
| Training state memory | $\approx 16N$ bytes (mixed-precision Adam) |
| KV cache per token | $2 L\, n_{kv}\, d_h \times$ bytes |
| Decode latency floor | model bytes ÷ memory bandwidth |

## Key resources

- ⭐ kipply, [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) (2022)
- ⭐ Google DeepMind, [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) (2025): chapters on rooflines, transformers, inference
- ⭐ Kaplan et al., [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (2020), §2.1: the parameter and FLOP accounting
- Pope et al., [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102) (2022)
- Korthikanti et al., [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) (2022)
- EleutherAI, [Transformer Math 101](https://blog.eleuther.ai/transformer-math/)

## Check yourself

1. Estimate the parameter count of a model with $L$=48, $d$=6144, $V$=128K, untied.
2. How many FLOPs to train a 70B model on 15T tokens? How many H100-days at 40% MFU on 4,096 GPUs?
3. Can you fine-tune a 7B model with full Adam on a single 80 GB GPU? Why not, and what would you change?
4. Compute the KV cache for 100 concurrent users at 16K context on Llama 3 70B.
5. Why is single-stream decoding memory-bound, and what is the theoretical max tokens/s for a 70B BF16 model on one H100?
