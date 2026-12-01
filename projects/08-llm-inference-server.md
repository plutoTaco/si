# 08 · An Optimized LLM Inference Server

> Serve an open model for a realistic workload and make it fast and cheap: build a load-testing harness, then measure what continuous batching, prefix caching, quantization and speculative decoding each buy you in throughput, latency and quality. Optionally implement a paged KV cache yourself.

**Difficulty:** ★★★☆ · **Time:** 3–4 weeks · **Roles:** inference / ML systems engineer, platform teams · **Modules:** [07](../07-inference/), [14](../14-production/02-cost-and-latency.md) · **Starter code:** [`code/15_model_sizing.py`](../code/15_model_sizing.py) (memory and cost math)

## Why it impresses

Inference cost is most of the bill for AI products, and engineers who can move tokens per second per dollar are in high demand. A rigorous benchmark with **latency percentiles under load and quality checks for every optimization** reads like real systems work.

## Architecture

```mermaid
flowchart TB
    LG["Load generator:<br/>realistic prompt/output lengths,<br/>arrival rates, shared prefixes"] --> GW["Gateway: auth, routing,<br/>rate limits, streaming"]
    subgraph ENG["Serving engine (vLLM or SGLang)"]
        direction TB
        SCH["Scheduler: continuous batching,<br/>chunked prefill"] --> KV["Paged KV cache +<br/>prefix caching"] --> K["Kernels: FlashAttention,<br/>quantized weights"]
    end
    GW --> ENG
    ENG --> MET["Metrics: TTFT, TPOT,<br/>throughput, GPU memory, cost"]
    ENG --> Q["Quality check:<br/>eval set per config"]
```

## Milestones

1. **Workload**: define one (for example chat with a long shared system prompt, or RAG with 4K-token contexts). Record input/output length distributions.
2. **Load tester**: open-loop arrivals at increasing request rates; measure time to first token (TTFT), time per output token (TPOT), end-to-end p50/p95/p99, and throughput.
3. **Baseline**: a naive server (Hugging Face `generate`, one request at a time) versus [vLLM](https://docs.vllm.ai) or [SGLang](https://github.com/sgl-project/sglang) defaults.
4. **Optimizations, one at a time**: prefix caching, chunked prefill, max batch size / KV memory fraction, FP8 or INT4 weights (AWQ/GPTQ via [llm-compressor](https://github.com/vllm-project/llm-compressor)), speculative decoding ([07/03](../07-inference/03-speculative-decoding.md)).
5. **Quality guardrail**: run a fixed eval for every configuration so speedups don't hide accuracy loss ([07/02](../07-inference/02-quantization.md)).
6. **Cost model**: $/1M output tokens at your SLO, compared with an API price ([14/02](../14-production/02-cost-and-latency.md)).

## Measure

| Config | Throughput (tok/s) | TTFT p95 | TPOT p95 | Max rate at SLO | Eval score | $/1M tokens |
|--------|--------------------|----------|----------|-----------------|------------|-------------|
| Naive | | | | | | |
| Engine defaults | | | | | | |
| + prefix caching | | | | | | |
| + FP8 / INT4 | | | | | | |
| + speculative decoding | | | | | | |

## Stretch goals

- **Implement a paged KV cache** and a continuous-batching scheduler for a small model in PyTorch, following the [PagedAttention paper](https://arxiv.org/abs/2309.06180); compare memory waste with a contiguous cache.
- Disaggregated prefill and decode, or multi-GPU tensor parallelism.
- CPU / edge deployment with [llama.cpp](https://github.com/ggml-org/llama.cpp) and GGUF quantization levels.
- A router that sends short requests to a small model and long ones to a large model.

## Pitfalls

- Closed-loop load tests (one request after another) that hide queueing.
- Reporting averages instead of percentiles.
- Quantization "free speedups" without a quality check.
- Benchmarks with identical prompts, which overstate prefix-cache gains.

## Résumé bullets

- Served [model] with vLLM and raised throughput at a [t] ms p95 TPOT SLO from [a] to [b] tokens/s ([k]×) using prefix caching, FP8 weights and speculative decoding, with eval scores within [x] points of BF16.
- Built an open-loop load-testing harness reporting TTFT/TPOT percentiles and $/1M tokens; implemented a paged KV cache that cut KV memory waste from [c]% to [d]%.

## Interview questions

1. Why is decode memory-bandwidth bound, and what does batching do about it?
2. What does the KV cache cost for your model at 32K context and batch 16?
3. When does speculative decoding *hurt*?
4. How do you choose between FP8 and INT4?
5. Explain TTFT versus TPOT, and which one users notice.

## Read first

[07-inference](../07-inference/) (all four chapters) · [02/05 Transformer arithmetic](../02-transformers/05-transformer-arithmetic.md) · [14/02 Cost and latency](../14-production/02-cost-and-latency.md)
