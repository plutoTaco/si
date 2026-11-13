# 07 · Inference & Serving

> Training happens once; inference happens billions of times. For most AI companies, inference is the dominant cost, and latency is the dominant UX constraint. This module explains where the time and money go and the techniques that cut both.

## The two phases of every request

```mermaid
flowchart LR
    REQ["Request<br/>(prompt: P tokens)"] --> PRE["PREFILL<br/>process all P prompt tokens in parallel<br/>build KV cache<br/>compute-bound"]
    PRE --> T1["first token"]
    T1 --> DEC["DECODE<br/>one token per forward pass<br/>read all weights + KV cache each step<br/>memory-bandwidth-bound"]
    DEC --> DEC
    DEC --> DONE["stop token / max tokens"]
```

| | Prefill | Decode |
|---|---------|--------|
| Tokens per forward pass | All prompt tokens | 1 per sequence |
| Bottleneck | Compute (FLOPs) | Memory bandwidth (bytes) |
| Sets | **Time to first token (TTFT)** | **Time per output token (TPOT / ITL)** |
| Improved by | More FLOPs, FlashAttention, prefix caching, chunking | Batching, quantization, speculative decoding, GQA/MLA, faster HBM |

See [02-transformers/05](../02-transformers/05-transformer-arithmetic.md) for the arithmetic-intensity derivation.

## Metrics that matter

| Metric | Definition | Typical target (interactive chat) |
|--------|-----------|-----------------------------------|
| TTFT | Request arrival → first token | < 0.5–1 s |
| TPOT / ITL | Average time between output tokens | < 20–50 ms (≈ 20–50+ tok/s, faster than reading speed) |
| End-to-end latency | TTFT + TPOT × output tokens | Task-dependent |
| Throughput | Total tokens/s across all users | Maximize subject to latency SLOs |
| **Goodput** | Requests/s that **meet** their SLOs | The metric to optimize ([DistServe](https://arxiv.org/abs/2401.09670)) |
| Cost | $/million tokens, $/task | Minimize |

There is a fundamental **latency–throughput trade-off**: bigger batches give more throughput (cheaper tokens) but each user waits longer per token.

## The serving stack

```mermaid
flowchart TB
    C["Clients"] --> GW["API gateway<br/>auth, rate limits, routing"]
    GW --> RT["Router / load balancer<br/>(KV-cache-aware, prefix-aware)"]
    RT --> P1["Prefill workers"]
    RT --> D1["Decode workers"]
    P1 -- "KV cache transfer" --> D1
    subgraph ENGINE["Inference engine (vLLM / SGLang / TensorRT-LLM)"]
        SCH["Scheduler: continuous batching,<br/>chunked prefill, preemption"]
        KVM["KV cache manager: paged blocks,<br/>prefix cache"]
        KER["Kernels: FlashAttention, fused MoE,<br/>quantized GEMMs, CUDA graphs"]
        SPEC["Speculative decoding"]
    end
    D1 --> ENGINE
    P1 --> ENGINE
    ENGINE --> GPU["GPUs: tensor / expert / pipeline parallel"]
```

## Reading order

1. [KV Cache & Attention Kernels](01-kv-cache-and-attention-kernels.md): FlashAttention, PagedAttention, prefix caching, KV compression
2. [Quantization](02-quantization.md): INT8/INT4/FP8/FP4, GPTQ, AWQ, SmoothQuant, KV quantization
3. [Speculative Decoding](03-speculative-decoding.md): draft–verify, why it's lossless, Medusa, EAGLE, MTP
4. [Serving Systems](04-serving-systems.md): continuous batching, chunked prefill, disaggregated prefill/decode, parallelism, engines, cost

## Must-read papers

- ⭐ Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135) (2022) and [FlashAttention-2](https://arxiv.org/abs/2307.08691) (2023)
- ⭐ Kwon et al., [Efficient Memory Management for LLM Serving with PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180) (2023)
- ⭐ Leviathan et al., [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (2022)
- ⭐ Pope et al., [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102) (2022)
- Yu et al., [Orca: continuous batching](https://www.usenix.org/conference/osdi22/presentation/yu) (OSDI 2022)
- Zheng et al., [SGLang: RadixAttention](https://arxiv.org/abs/2312.07104) (2023)
- Zhong et al., [DistServe: disaggregated prefill and decode](https://arxiv.org/abs/2401.09670) (2024)
- Frantar et al., [GPTQ](https://arxiv.org/abs/2210.17323) (2022); Lin et al., [AWQ](https://arxiv.org/abs/2306.00978) (2023)

## Best practical resources

- ⭐ kipply, [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/)
- ⭐ Google DeepMind, [How to Scale Your Model: inference chapter](https://jax-ml.github.io/scaling-book/inference/)
- [vLLM docs](https://docs.vllm.ai/), [SGLang docs](https://docs.sglang.ai/), [NVIDIA Dynamo docs](https://docs.nvidia.com/dynamo/latest/)
- Baseten / Anyscale / Databricks engineering blogs on LLM inference performance
