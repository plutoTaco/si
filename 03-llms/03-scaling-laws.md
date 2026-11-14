# Scaling Laws

## 1. The empirical discovery

Test loss of language models falls as a smooth **power law** in model size $N$, data $D$ and compute $C$, over many orders of magnitude ([Kaplan et al., 2020](https://arxiv.org/abs/2001.08361)):

```math
L(N) \approx \left(\frac{N_c}{N}\right)^{\alpha_N}, \qquad L(D) \approx \left(\frac{D_c}{D}\right)^{\alpha_D}, \qquad L(C) \approx \left(\frac{C_c}{C}\right)^{\alpha_C}
```

On a log–log plot these are straight lines. This made AI progress *forecastable*: you can train small models, fit the curve, and predict the loss of a model 1000× larger before spending the money. It is the economic foundation of the frontier-model race.

```mermaid
xychart-beta
    title "Loss vs. compute (schematic, log–log)"
    x-axis "log10(training FLOPs)" [18, 19, 20, 21, 22, 23, 24, 25]
    y-axis "loss (nats/token)" 1.5 --> 4.5
    line [4.2, 3.7, 3.25, 2.85, 2.5, 2.2, 1.95, 1.75]
```

## 2. Chinchilla: compute-optimal training

[Hoffmann et al. (2022)](https://arxiv.org/abs/2203.15556) fit a joint law:

```math
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}} \qquad (E \approx 1.69,\;\alpha \approx 0.34,\;\beta \approx 0.28)
```

- $E$: irreducible loss (entropy of text)
- $A/N^\alpha$: penalty for a finite model
- $B/D^\beta$: penalty for finite data

Minimizing $L$ subject to $C \approx 6ND$ gives $N_{opt} \propto C^{0.5}$ and $D_{opt} \propto C^{0.5}$: **scale parameters and data equally.** The famous rule of thumb:

```math
D_{\text{opt}} \approx 20 \times N
```

Chinchilla (70B params, 1.4T tokens) beat Gopher (280B, 300B tokens) at the same compute. Kaplan's earlier result had recommended much bigger models on less data; the difference came largely from learning-rate schedules tuned per run length and from how embedding parameters were counted ([Porian et al., 2024](https://arxiv.org/abs/2406.19146)).

## 3. Over-training: optimizing for inference, not training

Chinchilla minimizes *training* compute. But a deployed model serves billions of tokens, and inference cost scales with $N$. So it's worth training a smaller model on far more data than "optimal":

| Model | Params | Tokens | Tokens/param |
|-------|--------|--------|--------------|
| Chinchilla | 70B | 1.4T | 20 |
| Llama 2 7B | 7B | 2T | 286 |
| Llama 3 8B | 8B | 15T | ~1,900 |
| Qwen3 small dense models | 0.6–8B | ~36T | 4,500+ |

Loss keeps improving (slowly) far past 20 tokens/param ([Sardana et al., 2023, "Beyond Chinchilla-Optimal"](https://arxiv.org/abs/2401.00448)). Small, heavily over-trained models (often further improved by [distillation](../05-training/08-knowledge-distillation.md) from larger ones) are the workhorses of production.

## 4. Data constraints

High-quality human text is finite: estimates put the stock of public, quality-filtered text in the low hundreds of trillions of tokens ([Villalobos et al., 2022/2024](https://arxiv.org/abs/2211.04325)). Findings:
- **Repeating data** up to ~4 epochs costs little; beyond ~16 epochs returns vanish ([Muennighoff et al., 2023](https://arxiv.org/abs/2305.16264)).
- **Data quality shifts the curve**: better filtering is equivalent to multiplying compute ([FineWeb-Edu](https://arxiv.org/abs/2406.17557), [DCLM](https://arxiv.org/abs/2406.11794)).
- **Synthetic data** and **RL environments** are the main responses to the "data wall" ([05-training/07](../05-training/07-distillation-and-synthetic-data.md)).

## 5. What scales, and what doesn't

- Loss scales smoothly. **Downstream task accuracy** often does not: it can look flat, then jump (see [emergence](04-in-context-learning-and-emergence.md)). Part of that is the metric (exact match is discontinuous). Loss-to-task-performance mappings can still be forecast with care ([Llama 3, §3.2](https://arxiv.org/abs/2407.21783)).
- Scaling laws are specific to an architecture, data mix, tokenizer and training recipe. Fit your own for your setup.
- **MoE scaling laws**: at a fixed active-parameter compute, more experts lower loss, with diminishing returns ([Clark et al., 2022](https://arxiv.org/abs/2202.01169); [Krajewski et al., 2024](https://arxiv.org/abs/2402.07871)).

## 6. The three axes of scaling (2026 view)

```mermaid
flowchart LR
    A["1 · Pretraining compute<br/>params × tokens<br/>(2018–2024 main driver)"] --> B["2 · Post-training compute<br/>RL on verifiable tasks,<br/>RL environments<br/>(2024– )"]
    B --> C["3 · Test-time compute<br/>longer reasoning,<br/>parallel sampling, search, agents<br/>(2024– )"]
```

1. **Pretraining scaling** still works but is increasingly limited by data and cost.
2. **RL scaling**: reasoning-model performance improves log-linearly with RL training compute (OpenAI o1 report; DeepSeek-R1). Building good RL environments and reward signals is the new bottleneck.
3. **Inference-time scaling**: accuracy improves log-linearly with "thinking" tokens and parallel samples ([Snell et al., 2024](https://arxiv.org/abs/2408.03314)). A smaller model thinking longer can match a bigger model answering instantly. See [06-reasoning](../06-reasoning/).

## 7. Using scaling laws as an engineer

- **Budgeting**: given $C$, estimate $N$ and $D$; given a target loss, estimate $C$.
- **Ablations**: run proposed changes at 3–5 small scales and check whether the gain *grows, holds, or shrinks* with scale. Many tricks vanish at scale.
- **Hyperparameter transfer**: use µP or fitted LR/batch-size scaling rules so small-scale tuning transfers ([DeepSeek LLM, 2024](https://arxiv.org/abs/2401.02954) fits scaling laws for LR and batch size).
- **Build-vs-buy**: estimate what it would cost to train a model of a given capability vs. calling an API.

## Key resources

- ⭐ Kaplan et al., [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (2020)
- ⭐ Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (2022)
- Sardana et al., [Beyond Chinchilla-Optimal: Accounting for Inference](https://arxiv.org/abs/2401.00448) (2023)
- Muennighoff et al., [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) (2023)
- Snell et al., [Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314) (2024)
- Epoch AI, [research on compute and data trends](https://epoch.ai/)

## Check yourself

1. State the Chinchilla scaling law and its compute-optimal allocation rule.
2. Why are production models trained on 100–1000× more tokens per parameter than Chinchilla-optimal?
3. If loss scales smoothly, why do some capabilities appear to "emerge" suddenly?
4. What are the three axes of scaling in 2026, and which is the current bottleneck for each?
5. How would you use scaling laws to decide whether an architecture tweak is worth adopting?
