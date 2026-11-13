# Serving Systems

## 1. Batching: from static to continuous

**Static batching** waits for a batch to fill, runs it to completion, and the batch is only as fast as its longest sequence. Short requests sit idle; new requests wait.

**Continuous (in-flight) batching** ([Orca, Yu et al., 2022](https://www.usenix.org/conference/osdi22/presentation/yu)) schedules at the **iteration** level: after every decode step, finished sequences leave and waiting ones join.

```
Static:      [A A A A A A A A]  [D D D ...]          ← B, C finished early but slots stay idle
             [B B B . . . . .]
             [C C C C . . . .]

Continuous:  [A A A A A A A A]
             [B B B D D D D D]                      ← D starts as soon as B finishes
             [C C C C E E E E]
```

Combined with PagedAttention, this gave the 10–20× throughput gains that made vLLM the default open serving engine.

## 2. Chunked prefill

A long prompt's prefill can take hundreds of milliseconds and stall every decoding user in the same batch (a latency spike). **Chunked prefill** ([Sarathi-Serve, Agrawal et al., 2024](https://arxiv.org/abs/2403.02310)) splits prefills into chunks and mixes them with decode steps, smoothing TPOT while keeping the GPU busy.

## 3. Disaggregated prefill and decode

Prefill (compute-bound) and decode (memory-bound) want different hardware configurations and interfere when co-located. **Disaggregation** runs them on separate GPU pools and transfers the KV cache between them ([DistServe, Zhong et al., 2024](https://arxiv.org/abs/2401.09670); [Splitwise, Patel et al., 2023](https://arxiv.org/abs/2311.18677); [Mooncake, Qin et al., 2024](https://arxiv.org/abs/2407.00079)).

```mermaid
flowchart LR
    R["Requests"] --> RT["KV-aware router"]
    RT --> PP["Prefill pool<br/>(compute-optimized,<br/>tuned for TTFT)"]
    PP -- "KV cache over NVLink / RDMA<br/>(e.g., NIXL)" --> DP["Decode pool<br/>(memory-optimized, big batches,<br/>tuned for TPOT)"]
    DP --> OUT["Streamed tokens"]
    KVS[("Distributed KV cache store<br/>prefix reuse across requests")] <--> PP
    KVS <--> DP
```

Benefits: each phase is scaled and tuned independently, so goodput under strict TTFT and TPOT SLOs rises substantially. By 2026 essentially all large-scale production stacks use some form of prefill/decode disaggregation (NVIDIA Dynamo, llm-d, vLLM, SGLang). For smaller deployments, **chunked prefill on co-located GPUs is often simpler and good enough**, since disaggregation adds KV-transfer cost and ratio tuning.

## 4. Parallelism for inference

| Strategy | Inference use |
|----------|--------------|
| Tensor parallelism | Split each layer across GPUs in a node: lower latency, fits bigger models |
| Pipeline parallelism | Split layers across nodes: fits huge models; adds latency |
| **Expert parallelism** | Spread MoE experts across many GPUs ("wide EP", e.g., 32–100+ GPUs for DeepSeek-class models) so each GPU holds few experts and batches are large per expert |
| Data parallelism | Replicas for throughput |
| Context parallelism | Very long prompts |

## 5. Engines and orchestration (2026)

| Layer | Options |
|-------|---------|
| Inference engines | **vLLM**, **SGLang**, **TensorRT-LLM**; llama.cpp / Ollama / MLX for local and edge |
| Distributed serving / orchestration | NVIDIA **Dynamo**, **llm-d** (Kubernetes-native), KServe, Ray Serve |
| Managed APIs | Frontier lab APIs; inference providers (Together, Fireworks, Groq, Cerebras, Baseten, cloud ML platforms) |
| Gateways | LiteLLM, Portkey, Envoy AI Gateway, cloud API gateways: routing, keys, quotas, fallbacks |

Features to look for: continuous batching, paged KV cache, prefix caching, chunked prefill, speculative decoding, quantized kernels (FP8/FP4/INT4), structured output, multi-LoRA, prefill/decode disaggregation, OpenAI-compatible API, metrics endpoints.

## 6. Cost model

```math
\$/\text{M tokens} = \frac{\text{GPU cost per hour} \times \text{\#GPUs}}{\text{throughput (tokens/s)} \times 3600} \times 10^6
```

Example: one GPU at \$2.50/h sustaining 2,500 output tokens/s across all concurrent users → 9M tokens/h → **≈ \$0.28 per million output tokens**. The same GPU at 10% utilization costs 10× more per token. **Utilization is everything** for self-hosting: bursty, low-volume traffic is usually cheaper on an API.

## 7. Performance tuning checklist

1. Measure TTFT, TPOT, throughput and goodput under **realistic** traffic: real prompt/output length distributions, real concurrency, realistic prefix sharing.
2. Pick precision (FP8 if supported) and verify quality.
3. Tune max batch size / max concurrent sequences and KV memory fraction against latency SLOs.
4. Enable prefix caching and order prompts for cache hits.
5. Enable chunked prefill; consider disaggregation at scale.
6. Try speculative decoding at your batch sizes.
7. Right-size parallelism: TP for latency, more replicas for throughput, wide EP for big MoE models.
8. Autoscale on queue depth and KV-cache utilization, not CPU.

## 8. On-device and edge inference

Small models (1–8B, quantized to 4-bit) run on laptops and phones via llama.cpp, MLX, ONNX Runtime, ExecuTorch and vendor NPUs. Benefits: privacy, zero marginal cost, offline use. Constraints: memory bandwidth (tens to a few hundred GB/s, so a few tens of tokens/s), battery, thermal limits.

## Key resources

- ⭐ Kwon et al., [vLLM / PagedAttention](https://arxiv.org/abs/2309.06180) (2023)
- ⭐ Zhong et al., [DistServe](https://arxiv.org/abs/2401.09670) (2024) and the authors' [retrospective](https://hao-ai-lab.github.io/blogs/distserve-retro/)
- Yu et al., [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) (OSDI 2022)
- Agrawal et al., [Sarathi-Serve: chunked prefill](https://arxiv.org/abs/2403.02310) (2024)
- Qin et al., [Mooncake: KV-cache-centric disaggregated serving](https://arxiv.org/abs/2407.00079) (2024)
- [NVIDIA Dynamo: disaggregated serving design](https://docs.nvidia.com/dynamo/latest/design-docs/disaggregated-serving)
- Anyscale, [How continuous batching enables 23× throughput](https://www.anyscale.com/blog/continuous-batching-llm-inference)

## Check yourself

1. Explain continuous batching and why it beats static batching.
2. What problem does chunked prefill solve?
3. Why does disaggregating prefill and decode improve goodput? What does it cost?
4. Compute $/M tokens for 8 GPUs at $3/h each producing 12,000 tokens/s total.
5. Your TTFT is fine but TPOT spikes periodically. What are the likely causes?
