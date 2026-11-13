# Speculative Decoding

## 1. The idea

Decode is memory-bound: verifying 5 tokens in one forward pass costs about the same time as generating 1, because the expensive part is reading the weights. So: **guess several tokens cheaply, then verify them all at once with the big model.**

```mermaid
sequenceDiagram
    participant D as Draft (small/cheap)
    participant T as Target (large)
    D->>D: propose γ tokens autoregressively: "the cat sat on"
    D->>T: send draft tokens
    T->>T: ONE forward pass scores all γ positions in parallel
    T-->>T: accept "the cat sat", reject "on" → resample "by"
    Note over T: emitted 4 tokens for ~1 target forward pass
```

Introduced concurrently by [Leviathan et al. (2022)](https://arxiv.org/abs/2211.17192) and [Chen et al. (2023)](https://arxiv.org/abs/2302.01318).

## 2. Why it is lossless

Let $q(x)$ be the draft distribution and $p(x)$ the target distribution at a position. For a drafted token $x \sim q$:

1. **Accept** with probability $\min\!\left(1, \frac{p(x)}{q(x)}\right)$.
2. If rejected, **resample** from the residual distribution $p'(x) = \frac{\max(0,\, p(x) - q(x))}{\sum_{x'}\max(0,\, p(x') - q(x'))}$, and discard the remaining drafts.

This **modified rejection sampling** produces tokens distributed *exactly* according to $p$. Output quality is identical to the target model alone; only speed changes. (With greedy decoding it reduces to: accept while the draft's token equals the target's argmax.)

## 3. How much faster?

With per-token acceptance rate $\alpha$ and $\gamma$ drafted tokens, the expected number of tokens produced per target forward pass is:

```math
\mathbb{E}[\text{tokens per step}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}
```

For $\alpha = 0.8$, $\gamma = 4$: ≈ 3.4 tokens per step. Real speedups are typically **2–3×** after accounting for draft cost. Acceptance is high for predictable text (code, structured output, boilerplate, quoting the context) and low for creative text.

**Caveat:** speculative decoding helps most when the server is **memory-bound** (small batches, latency-sensitive). At large batch sizes the GPU is already compute-bound, verification of extra tokens is no longer free, and gains shrink or vanish.

## 4. Ways to draft

| Method | Draft source | Notes |
|--------|-------------|-------|
| Draft model | Small model from the same family (same tokenizer) | Classic; extra model to serve |
| Prompt lookup / n-gram | Copy spans from the prompt or earlier output | Free; great for editing, RAG answers, code refactors |
| Medusa ([Cai et al., 2024](https://arxiv.org/abs/2401.10774)) | Extra decoding heads on the target predict $t+2, t+3, \dots$; tree verification | No separate model |
| **EAGLE** ([Li et al., 2024](https://arxiv.org/abs/2401.15077); EAGLE-2, [EAGLE-3](https://arxiv.org/abs/2503.01840)) | Light autoregressive head over the target's *hidden features* | Among the highest acceptance rates; widely supported in vLLM/SGLang |
| **MTP heads** (DeepSeek-V3) | Multi-token-prediction modules trained with the model | Built-in drafter; high acceptance of the second token reported |
| Lookahead decoding ([Fu et al., 2024](https://arxiv.org/abs/2402.02057)) | Jacobi iterations generate n-grams in parallel | No draft model |

**Tree-based verification**: instead of one draft sequence, verify a tree of candidate continuations in one pass using a tree-shaped attention mask, which raises the expected accepted length.

## 5. In practice

- Enable it in the engine (vLLM, SGLang, TensorRT-LLM support several methods) and **measure at your real batch sizes and traffic**.
- Use a drafter trained on data like your traffic; acceptance rate is everything.
- For agentic code-editing workloads, prompt-lookup decoding is often a free win, because outputs copy large spans of input.

## Key resources

- ⭐ Leviathan, Kalman & Matias, [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (2022)
- ⭐ Chen et al., [Accelerating LLM Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318) (2023)
- Li et al., [EAGLE](https://arxiv.org/abs/2401.15077) (2024) and [EAGLE-3](https://arxiv.org/abs/2503.01840) (2025)
- Cai et al., [Medusa](https://arxiv.org/abs/2401.10774) (2024)
- Xia et al., [Unlocking Efficiency in LLM Inference: A Comprehensive Survey of Speculative Decoding](https://arxiv.org/abs/2401.07851) (2024)

## Check yourself

1. Why does verifying γ tokens cost about the same as generating one?
2. Prove (or explain) why modified rejection sampling yields exactly the target distribution.
3. Compute expected tokens per step for α = 0.6, γ = 5.
4. Why do speculative decoding gains shrink at large batch sizes?
5. When is prompt-lookup decoding especially effective?
