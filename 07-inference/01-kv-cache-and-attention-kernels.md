# KV Cache & Attention Kernels

## 1. Why the KV cache dominates serving

Recap ([02-transformers/03](../02-transformers/03-attention.md)): during decode, each new token attends to the keys and values of all previous tokens, which are cached. Size per token is $2 \cdot L \cdot n_{kv} \cdot d_h \cdot \text{bytes}$, about 128 KiB for an 8B GQA model and 320 KiB for a 70B GQA model in BF16.

Consequences:
- **Concurrency is limited by KV memory**, not by compute: (GPU memory − weights) ÷ (KV per sequence) = max concurrent sequences.
- **Decode reads the whole KV cache every step**, so at long contexts KV reads, not weight reads, dominate memory bandwidth.

## 2. FlashAttention: exact attention, IO-aware

Naive attention materializes the $T\times T$ score matrix in slow GPU HBM, then reads it back for softmax, then again for the weighted sum. **FlashAttention** ([Dao et al., 2022](https://arxiv.org/abs/2205.14135)) computes attention **in tiles that live in fast on-chip SRAM**, never writing the full matrix to HBM.

```mermaid
flowchart LR
    subgraph HBM["HBM (large, slow, ~3 TB/s)"]
        Q["Q"]
        K["K"]
        V["V"]
        O["O (output)"]
    end
    subgraph SRAM["On-chip SRAM (tiny, fast, ~20+ TB/s)"]
        T["Load Q-tile, loop over K/V tiles:<br/>scores = Q·Kᵀ → online softmax update<br/>→ accumulate into O-tile"]
    end
    Q --> T
    K --> T
    V --> T
    T --> O
```

The trick that makes tiling possible is the **online softmax** ([Milakov & Gimelshein, 2018](https://arxiv.org/abs/1805.02867)): keep a running max $m$ and running normalizer $\ell$, and rescale partial results when a new tile raises the max:

```math
m_{new} = \max(m, \max_j s_j), \quad \ell_{new} = e^{m - m_{new}}\ell + \sum_j e^{s_j - m_{new}}, \quad O_{new} = e^{m - m_{new}} O + \sum_j e^{s_j - m_{new}}\,v_j
```

Results: memory $O(T)$ instead of $O(T^2)$, 2–4× faster, **mathematically exact**. FlashAttention-2 ([2023](https://arxiv.org/abs/2307.08691)) improved parallelism; FlashAttention-3 ([2024](https://arxiv.org/abs/2407.08608)) uses Hopper features (async TMA, warp specialization, FP8). FlashInfer, FlashDecoding and FlexAttention cover decoding-specific and customizable variants. **Every serious stack uses these kernels.**

## 3. PagedAttention: virtual memory for the KV cache

Before vLLM, servers pre-allocated a contiguous KV buffer for each request's *maximum* length, wasting 60–80% of memory to fragmentation and over-reservation. **PagedAttention** ([Kwon et al., 2023](https://arxiv.org/abs/2309.06180)) borrows OS virtual memory:

```mermaid
flowchart LR
    subgraph LOGICAL["Logical KV blocks (per sequence)"]
        S1["Seq A: block 0 → 1 → 2"]
        S2["Seq B: block 0 → 1"]
    end
    subgraph TABLE["Block table"]
        BT["A0→P7, A1→P2, A2→P9<br/>B0→P7 (shared prefix!), B1→P4"]
    end
    subgraph PHYS["Physical GPU memory (fixed-size pages, e.g., 16 tokens)"]
        P["P2 · P4 · P7 · P9 · free · free …"]
    end
    LOGICAL --> TABLE --> PHYS
```

- KV is stored in fixed-size **blocks** allocated on demand: near-zero fragmentation.
- Blocks can be **shared** between sequences (common prefixes, parallel sampling, beam search) with copy-on-write.
- Result: 2–4× higher throughput from fitting more sequences in the same memory.

## 4. Prefix caching

Many requests share long prefixes: system prompts, tool definitions, few-shot examples, documents, conversation history. Recomputing their KV each time wastes prefill compute.

- **Automatic prefix caching** (vLLM): hash KV blocks by content and reuse matching blocks.
- **RadixAttention** (SGLang, [Zheng et al., 2023](https://arxiv.org/abs/2312.07104)): keep cached prefixes in a radix tree, with LRU eviction; route requests to workers that already hold their prefix.
- **Provider prompt caching**: API providers offer discounted, faster processing for cached prompt prefixes.

**Engineering implication:** structure prompts so the **stable parts come first** (system prompt → tools → static documents → conversation → latest user message). One changed character early in the prompt invalidates everything after it. This is one of the highest-leverage cost optimizations for agents, which resend long, mostly unchanged contexts every turn ([08-context-engineering](../08-context-engineering/)).

## 5. Shrinking the KV cache

| Technique | Where | Savings | Cost |
|-----------|-------|---------|------|
| GQA / MQA | Architecture | 4–16× | Small quality loss (GQA ≈ none) |
| MLA | Architecture | ~GQA-level or better at MHA quality | Complexity |
| Sliding window / local layers | Architecture | Caps cache for those layers | Long-range recall relies on global layers |
| Linear-attention hybrids | Architecture | Only the full-attention layers keep a growing cache | Possible recall loss |
| KV quantization (FP8, INT4, e.g., [KIVI](https://arxiv.org/abs/2402.02750)) | Serving | 2–4× | Small quality loss |
| Eviction (H2O, [Zhang et al., 2023](https://arxiv.org/abs/2306.14048); SnapKV) | Serving | Large | Lossy: can drop needed information |
| Attention sinks + window (StreamingLLM, [Xiao et al., 2023](https://arxiv.org/abs/2309.17453)) | Serving | Bounded | Forgets the middle |
| Offloading to CPU / SSD / remote KV stores | Serving | Capacity, not bandwidth | Transfer latency; useful for cache reuse across sessions |

## 6. Other kernel-level optimizations

- **Kernel fusion**: combine elementwise ops (RMSNorm, RoPE, activation, residual add) into one kernel to avoid HBM round-trips.
- **CUDA graphs**: capture the decode step once and replay it to remove CPU launch overhead (critical at small batch sizes).
- **Fused MoE kernels**: grouped GEMMs over experts.
- **`torch.compile`**, Triton, CUTLASS: tools for writing and generating fast kernels.

## Key resources

- ⭐ Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135) (2022); [FA-2](https://arxiv.org/abs/2307.08691); [FA-3](https://arxiv.org/abs/2407.08608)
- ⭐ Kwon et al., [PagedAttention / vLLM](https://arxiv.org/abs/2309.06180) (2023)
- Zheng et al., [SGLang](https://arxiv.org/abs/2312.07104) (2023)
- Aleksa Gordić, [ELI5: FlashAttention](https://gordicaleksa.medium.com/eli5-flash-attention-5c44017022ad)
- Horace He, [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): compute vs memory vs overhead

## Check yourself

1. Why is FlashAttention exact rather than an approximation? What does the online softmax do?
2. What problem did PagedAttention solve, and how does block sharing help parallel sampling?
3. How should you order the parts of an agent's prompt to maximize prefix-cache hits?
4. Compare GQA, KV quantization and eviction as ways to fit more sequences on a GPU.
5. What are CUDA graphs and why do they matter most at small batch sizes?
