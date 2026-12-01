# 12 · Interpretability: Sparse Autoencoders and Steering

> Train a sparse autoencoder (SAE) on a small open model's activations, find and label interpretable features, show that intervening on them changes behavior in predictable ways, and evaluate how much of the model's computation the SAE explains.

**Difficulty:** ★★★★ · **Time:** 4 weeks · **Roles:** research engineer, AI safety and interpretability · **Modules:** [02](../02-transformers/), [12/04](../12-guardrails-and-safety/04-alignment-and-interpretability.md), [12/05](../12-guardrails-and-safety/05-abliteration.md) · **Starter code:** [`code/16_refusal_direction_toy.py`](../code/16_refusal_direction_toy.py)

## Why it impresses

Interpretability is a fast-growing research area where an independent, careful project can contribute something new. A project with **quantitative SAE metrics, causal interventions and honest negative results** is exactly what safety-focused labs look for in research-engineer candidates.

## Architecture

```mermaid
flowchart TB
    M["Small open model<br/>(e.g. a 100M–2B LM)"] --> H["Hook: residual stream<br/>at layer L"]
    H --> A["Activation dataset<br/>(millions of tokens)"]
    A --> SAE["Sparse autoencoder:<br/>wide dictionary, L1 or TopK sparsity"]
    SAE --> F["Features: top-activating<br/>examples, auto-labels"]
    F --> I["Interventions: clamp or ablate<br/>a feature, steer generation"]
    SAE --> EV["Evals: reconstruction, L0,<br/>downstream loss when spliced in"]
```

## Milestones

1. **Reproduce a known direction first**: find a refusal or sentiment direction by difference of means and show ablation and steering ([12/05](../12-guardrails-and-safety/05-abliteration.md)). This validates your hooks.
2. **Collect activations** from one layer with [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) or plain PyTorch hooks.
3. **Train an SAE** (your own implementation, then compare with [SAELens](https://github.com/jbloomAus/SAELens)): dictionary 8–32× the model width, L1 or TopK sparsity. Handle dead features.
4. **Evaluate**: reconstruction error, average active features (L0), and the increase in the model's loss when you splice the SAE output back in.
5. **Interpret**: top-activating contexts for 50 random features; label them (by hand and with an LLM), and measure how many are interpretable versus a random-direction baseline.
6. **Intervene**: pick 3–5 features and show causal effects: clamping a feature changes outputs in the predicted way; ablating it removes a behavior.

## Measure

| Metric | Report |
|--------|--------|
| Fraction of variance explained, L0 | A trade-off curve across sparsity settings |
| Δ loss when the SAE is spliced in | Lower is better; compare with zero-ablation |
| Interpretable features | % of 50 sampled features, versus random directions |
| Dead / dense features | Counts, and what you did about them |
| Intervention effects | Before/after examples plus a quantitative behavior metric |

## Stretch goals

- Compare SAEs across layers, or train a transcoder.
- Find features related to a safety behavior (refusal, sycophancy) and test steering on a held-out set.
- Reproduce a small result from Anthropic's [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/) at your scale.

## Pitfalls

- Cherry-picked features. Sample randomly and report the distribution.
- Reconstruction metrics without checking downstream loss.
- Claiming causality from correlations; do the intervention.
- Responsible use: don't publish a recipe for removing safety behaviors from capable models.

## Résumé bullets

- Trained sparse autoencoders on layer-[L] activations of [model] explaining [x]% of variance at L0 ≈ [k]; [y]% of randomly sampled features were interpretable versus [z]% for random directions.
- Demonstrated causal steering with [N] features (e.g. clamping a [topic] feature changed [metric] by [d]) and wrote up negative results on dead-feature mitigation.

## Interview questions

1. Why an *overcomplete* sparse dictionary rather than PCA?
2. What does splicing the SAE back into the model tell you that reconstruction error doesn't?
3. How do you know a feature label is right?
4. What are SAEs' known failure modes?

## Read first

[12/04 Alignment and interpretability](../12-guardrails-and-safety/04-alignment-and-interpretability.md) · [12/05 Abliteration](../12-guardrails-and-safety/05-abliteration.md) · [00/06 Eigenvectors and the SVD](../00-math/06-eigenvectors-and-the-svd.md) · [02/03 Attention](../02-transformers/03-attention.md)
