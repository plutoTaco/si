# Pretraining

## 1. The training loop

```python
model = Transformer(config)                       # random init (std≈0.02, scaled residual projections)
opt = AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1)

for step, batch in enumerate(loader):             # batch: (B, T+1) token IDs, packed documents
    with autocast(dtype=bfloat16):
        logits = model(batch[:, :-1])
        loss = cross_entropy(logits, batch[:, 1:])
    loss.backward()                               # gradients (sharded/all-reduced across GPUs)
    clip_grad_norm_(model.parameters(), 1.0)
    set_lr(opt, schedule(step))                   # warmup → stable/cosine → decay
    opt.step(); opt.zero_grad()
    if step % eval_every == 0: evaluate_and_checkpoint()
```

Conceptually trivial. At scale it is one of the hardest engineering problems in computing: thousands of GPUs for months, with hardware failures every few hours.

## 2. Typical hyperparameters

| Hyperparameter | Typical value (7B–70B dense) | Notes |
|----------------|------------------------------|-------|
| Sequence length | 4K–8K in main phase | Extended to 32K–1M later |
| Global batch | 4M–16M tokens | Often ramped up early in training |
| Peak LR | ~1e-4 to 3e-4 (larger models → lower) | With µP, tuned on small proxies |
| Warmup | ~1–2K steps | |
| Schedule | Cosine to 10% or WSD | WSD enables checkpoint branching |
| AdamW β₁, β₂ | 0.9, 0.95 | β₂ < 0.999 for stability |
| Weight decay | 0.1 | |
| Grad clip | 1.0 | |
| Precision | BF16 (FP8 matmuls at the frontier) | FP32 master weights & optimizer state |
| Dropout | 0 | Single-epoch regime |

## 3. Sequence packing and document masking

Documents vary in length. To avoid padding waste, **pack** multiple documents into each training sequence, separated by end-of-document tokens. Optionally apply **document masking** so tokens cannot attend across document boundaries (Llama 3 did this for long-context training).

```
| doc A ............ <eos> | doc B ...... <eos> | doc C ......... |
  ←── attention allowed ──→  ←── allowed ──→       (no cross-doc attention with masking)
```

## 4. Stability at scale

Large runs fail in characteristic ways:

| Failure | Symptom | Mitigations |
|---------|---------|-------------|
| Loss spikes | Sudden jump, may or may not recover | Lower LR, QK-norm, z-loss, remove bad data, roll back + skip batches |
| Divergence | Loss → NaN | BF16 not FP16, clip grads, check for inf in attention logits |
| Slow drift / attention entropy collapse | Gradual degradation | QK-norm, logit soft-capping |
| Hardware faults | GPU/NIC failure, silent data corruption | Frequent async checkpointing, automated restart, health checks |

Llama 3 405B training saw **419 unexpected interruptions in 54 days**, ~78% from hardware issues; effective training time was still >90% thanks to automation (Llama 3 report, §3.3.4). The OPT-175B [logbook](https://github.com/facebookresearch/metaseq/tree/main/projects/OPT/chronicles) is a candid record of what goes wrong.

## 5. Monitoring

- **Loss curves** (train, held-out per domain), **gradient norm**, **LR**, **tokens/s**, **MFU**
- **Downstream evals** on intermediate checkpoints: use continuous metrics (log-likelihood of correct answers) early, since accuracy is noisy for weak models
- **Activation/weight statistics** per layer to catch growing norms before they spike

## 6. Mid-training and long-context extension

After the main phase, most recipes run one or more shorter phases:

```mermaid
flowchart LR
    A["Main pretraining<br/>8K context, broad mix,<br/>~90% of tokens"] --> B["Mid-training / anneal<br/>LR decays to ~0 on high-quality<br/>code, math, reasoning, instruction-like data"]
    B --> C["Long-context extension<br/>RoPE base ↑ or YaRN,<br/>long docs, 32K → 128K+,<br/>context parallelism"]
    C --> D["Base model release<br/>→ post-training"]
```

Long-context extension typically uses a few hundred billion tokens, increases context in stages, and mixes in short data to avoid regressions on short tasks. Validate with retrieval tests (needle-in-a-haystack, RULER ([Hsieh et al., 2024](https://arxiv.org/abs/2404.06654))) *and* real long-document tasks.

## 7. What a base model is good for

- Starting point for post-training (instruction tuning, RL)
- Few-shot completion tasks
- Research (interpretability, scaling studies)
- Generating diverse synthetic data (base models are less "mode-collapsed" than chat models)

## 8. Should you pretrain?

Almost certainly not from scratch, unless:
- You are building a foundation model as a product
- You have a large, unique data domain (genomics, proprietary code, a low-resource language) where continued pretraining on an open base clearly beats prompting and fine-tuning
- You need full control for research

**Continued pretraining** of an open base model on domain data (billions of tokens) is the practical middle ground. Mix in general data (~10–30%) to limit forgetting.

## Key resources

- ⭐ [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783), §3 (pretraining) (2024)
- ⭐ Hugging Face, [The Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) (2025): end-to-end practical guide to training an LLM
- Groeneveld et al., [OLMo](https://arxiv.org/abs/2402.00838) (2024) and [OLMo 2](https://arxiv.org/abs/2501.00656): fully open training recipes, logs and checkpoints
- Wortsman et al., [Small-scale proxies for large-scale Transformer training instabilities](https://arxiv.org/abs/2309.14322) (2023)
- Karpathy, [nanoGPT speedrun lineage / modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt): many modern training tricks, measured
- Hu et al., [MiniCPM: WSD schedule](https://arxiv.org/abs/2404.06395) (2024)

## Check yourself

1. Write a pretraining step in pseudocode, including clipping and LR scheduling.
2. Why are LLMs trained with β₂ = 0.95 instead of 0.999?
3. What is sequence packing, and why might you add document masking?
4. Name three causes of loss spikes and their mitigations.
5. When is continued pretraining a better choice than fine-tuning or RAG?
