# 01 · GPT from Scratch, Then Make It Modern

> Build a decoder-only transformer in PyTorch with no model libraries, train it, then upgrade it to a 2026-style architecture (RoPE, RMSNorm, SwiGLU, GQA, KV cache) and prove each upgrade with measurements.

**Difficulty:** ★★☆☆ · **Time:** 3–4 weeks · **Roles:** research engineer, ML engineer · **Modules:** [00](../00-math/), [01](../01-ml-foundations/), [02](../02-transformers/), [03](../03-llms/), [15](../15-frameworks/) · **Starter code:** [`code/03_attention_numpy.py`](../code/03_attention_numpy.py), [`code/04_mini_gpt.py`](../code/04_mini_gpt.py), [`code/02_bpe_tokenizer.py`](../code/02_bpe_tokenizer.py)

## Why it impresses

It proves you understand the model, not only the API: every tensor shape, why each modern component exists, and how to measure the effect of an architecture change. It's the most common "show me you know transformers" project, so the bar is **depth and measurement**, not just getting it to train.

## Architecture

```mermaid
flowchart TB
    T["BPE tokenizer<br/>(your own)"] --> E["Token embedding"]
    subgraph B["N × transformer block"]
        direction TB
        A["x + Attention(RMSNorm(x))<br/>RoPE, GQA, causal mask, KV cache"] --> F["x + SwiGLU(RMSNorm(x))"]
    end
    E --> B
    B --> H["Final RMSNorm → LM head<br/>(tied weights)"] --> S["Sampling: temperature,<br/>top-p, min-p"]
```

## Milestones

1. **Baseline GPT.** Re-implement `code/04_mini_gpt.py` in PyTorch without looking: learned positions, LayerNorm, GELU MLP, multi-head attention. Train on a small corpus (TinyStories, Shakespeare, or a code dataset). *Check:* loss starts near ln(vocab) and falls; samples become coherent.
2. **Your tokenizer.** Swap characters for your BPE tokenizer from `code/02`. *Check:* encode→decode round-trips losslessly; report compression (characters per token).
3. **Modernize, one change at a time:** RoPE, RMSNorm, SwiGLU, weight tying, GQA. *Check:* a table of validation loss at equal compute for each change.
4. **KV cache.** Add cached generation. *Check:* identical tokens with and without the cache (greedy decoding), and a tokens/s speedup curve versus sequence length.
5. **Training hygiene.** AdamW with warmup + cosine decay, gradient clipping, mixed precision (bf16), `torch.compile`, checkpoint/resume. *Check:* resuming from a checkpoint reproduces the loss curve.
6. **Mini scaling study.** Four model sizes at a fixed token budget (and optionally two budgets). *Check:* a log–log plot of loss versus parameters, and a fitted power law ([03/03](../03-llms/03-scaling-laws.md)).

## Measure

| Metric | How | Target |
|--------|-----|--------|
| Validation loss / perplexity | Held-out split, fixed tokens | Each upgrade improves or is explained |
| Tokens/s (train and generate) | Timed over 100+ steps | KV cache: speedup grows with length |
| KV-cache memory | `n_layers × 2 × n_kv_heads × head_dim × seq × bytes` vs measured | GQA cuts it by `n_heads / n_kv_heads` |
| MFU (model FLOPs utilization) | `6 × params × tokens/s ÷ peak FLOPs` | Report it; 30–50% is good on one GPU |

## Stretch goals

- Mixture-of-experts MLP with a load-balancing loss ([02/06](../02-transformers/06-architecture-variants.md)); compare at equal active parameters.
- Reproduce a speed-run trick from [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) and measure its effect.
- Instruction-tune it on a small chat dataset, end to end like [nanochat](https://github.com/karpathy/nanochat).
- Write a custom fused kernel (Triton) for RMSNorm or attention and benchmark it.

## Pitfalls

- Off-by-one in the causal mask or targets (loss drops suspiciously fast: you're leaking the next token).
- RoPE applied to values, or with the wrong pairing of dimensions.
- Comparing upgrades at different step counts or learning rates. Fix compute, sweep LR for each variant.
- Claiming a speedup without checking outputs are identical.

## Résumé bullets

- Implemented a GPT-style transformer from scratch in PyTorch (BPE tokenizer, RoPE, GQA, SwiGLU, KV cache); ablations showed [X]% lower validation loss at equal compute versus the GPT-2 baseline.
- Added KV-cached decoding with identical outputs and a [k]× generation speedup at 2K context; ran a 4-size scaling study fitting a power law with exponent [α].

## Interview questions

1. Walk through the shapes in one attention layer with GQA. Where does the KV cache live, and how big is it?
2. Why RMSNorm instead of LayerNorm, and why pre-norm?
3. What does RoPE do to the dot product between a query and a key at different positions?
4. Your loss plateaus early. What do you check first?
5. How would you estimate the compute-optimal model size for a fixed budget?

## Read first

[02/03 Attention](../02-transformers/03-attention.md) · [02/04 The transformer block](../02-transformers/04-the-transformer-block.md) · [02/05 Transformer arithmetic](../02-transformers/05-transformer-arithmetic.md) · [15/03 PyTorch walkthrough](../15-frameworks/03-pytorch-walkthrough.md) · [nanoGPT](https://github.com/karpathy/nanoGPT)
