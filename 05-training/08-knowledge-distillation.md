# Knowledge Distillation

> **Distillation** trains a small, cheap **student** model to imitate a large, expensive **teacher**. It is how most small production models are made: the small members of today's open model families, the "distilled" reasoning models, fast embedding models and few-step image generators are all products of distillation. [07-distillation-and-synthetic-data](07-distillation-and-synthetic-data.md) gives the practical overview; this file is the full treatment.

## 1. Intuition

A model trained only on hard labels learns "this image is a dog." A good teacher knows much more: "it's a dog, it looks a bit like a wolf, and it's nothing like a car." That ranking of the *wrong* answers, which Hinton called **dark knowledge**, is information the hard label throws away. Training the student on the teacher's full probability distribution passes it along, so the student learns more from each example than it would from the data alone.

```mermaid
flowchart LR
    X["Input x"] --> T["Teacher<br/>(large, frozen)"]
    X --> S["Student<br/>(small, trainable)"]
    T --> PT["Soft targets p_T<br/>dog 0.85 · wolf 0.12 · cat 0.02 · car 0.0001"]
    S --> PS["Student prediction q_S"]
    Y["Hard label y = dog"] --> L
    PT --> L["Loss = α · CE(y, q_S) + (1 − α) · τ² · KL(p_T ‖ q_S) at temperature τ"]
    PS --> L
    L -->|"gradients"| S
```

**Why it works so well:**
- **Richer signal per example**: a soft target over 100K vocabulary tokens carries far more bits than one correct token ID.
- **Smoother targets**: soft labels act as a learned, input-specific form of label smoothing, which regularizes the student.
- **Unlimited labels**: the teacher can label any input, including unlabeled or synthetic data (the **transfer set**).
- **An easier function to fit**: the teacher has already turned noisy data into a clean decision function; the student only has to approximate that.

**Why it matters:** inference cost scales with model size and runs forever, while distillation is paid once. A student at 5–10% of the teacher's size that keeps 90–97% of its quality on your task is often the best cost/latency trade in AI engineering. DistilBERT, for instance, kept 97% of BERT's language-understanding score with 40% fewer parameters while running 60% faster ([Sanh et al., 2019](https://arxiv.org/abs/1910.01108)).

## 2. The math

### Temperature

Soften both distributions with a temperature $\tau$ before comparing them:

```math
p_i^{(\tau)} = \frac{\exp(z_i^T/\tau)}{\sum_j \exp(z_j^T/\tau)}, \qquad q_i^{(\tau)} = \frac{\exp(z_i^S/\tau)}{\sum_j \exp(z_j^S/\tau)}
```

At $\tau = 1$ a confident teacher puts almost all mass on one class, and the relative sizes of the tiny probabilities (the dark knowledge) barely affect the loss. Raising $\tau$ (typically 2–5 for classifiers) spreads the mass so the student can learn those relative sizes.

### The distillation loss

From [Hinton, Vinyals & Dean (2015)](https://arxiv.org/abs/1503.02531):

```math
\mathcal{L}_{\text{KD}} = \alpha\, \underbrace{\text{CE}\big(y,\, q^{(1)}\big)}_{\text{hard labels}} \;+\; (1-\alpha)\, \tau^2\, \underbrace{D_{\mathrm{KL}}\big(p^{(\tau)} \,\|\, q^{(\tau)}\big)}_{\text{soft labels}}
```

**Why multiply by $\tau^2$?** The gradient of the soft term with respect to the student's logits is

```math
\frac{\partial}{\partial z_i^S} D_{\mathrm{KL}}\big(p^{(\tau)} \,\|\, q^{(\tau)}\big) = \frac{1}{\tau}\big(q_i^{(\tau)} - p_i^{(\tau)}\big)
```

and since $q^{(\tau)} - p^{(\tau)}$ itself shrinks roughly like $1/\tau$ at high temperature, the soft-target gradients scale as $1/\tau^2$. Multiplying by $\tau^2$ keeps the two terms balanced when you change $\tau$. Note the familiar form: like cross-entropy with hard labels ([00-math/02](../00-math/02-calculus-and-autodiff.md)), the gradient is just *prediction minus target*.

**The high-temperature limit:** as $\tau \to \infty$ (with zero-mean logits), minimizing the soft loss becomes equivalent to matching logits directly, $\tfrac{1}{2}(z_i^S - z_i^T)^2$. Logit matching ([Ba & Caruana, 2014](https://arxiv.org/abs/1312.6184)) is a special case of distillation.

### Forward vs. reverse KL: what the student optimizes

Which direction of KL you minimize changes the student's behavior when it can't represent the teacher exactly, which is always the case for a much smaller student ([00-math/04](../00-math/04-information-theory.md)):

| | Forward KL $D_{\mathrm{KL}}(p_T \,\|\, q_S)$ | Reverse KL $D_{\mathrm{KL}}(q_S \,\|\, p_T)$ |
|---|---|---|
| Penalizes | Student missing anything the teacher considers likely | Student putting mass where the teacher wouldn't |
| Behavior | **Mode-covering**: spreads out to cover every mode | **Mode-seeking**: concentrates on the teacher's main modes |
| Risk for a small LM | Puts probability on regions between modes and generates text the teacher never would | Less diverse, but outputs stay high-quality |
| Used by | Classic KD, standard SFT on teacher outputs | MiniLLM ([Gu et al., 2023](https://arxiv.org/abs/2306.08543)), on-policy distillation |
| In between | Generalized Jensen–Shannon (GKD, [Agarwal et al., 2023](https://arxiv.org/abs/2306.13649)), skew KL | |

```mermaid
flowchart LR
    T["Teacher: two modes<br/>(e.g., two valid phrasings)"] --> F["Forward-KL student<br/>wide, centered between modes<br/>→ blends them, can produce nonsense"]
    T --> R["Reverse-KL student<br/>narrow, sits on one mode<br/>→ always a valid phrasing"]
```

> See it: [`code/13_distillation.py`](../code/13_distillation.py) fits a single Gaussian to a two-mode target under each KL and prints where each lands.

## 3. A taxonomy of distillation

### By what is transferred

| Kind | Student learns to match | Examples |
|------|------------------------|----------|
| **Response-based** | The teacher's output distribution (logits or probabilities) | Hinton KD, token-level LLM distillation |
| **Feature-based** | Intermediate representations, via a learned projection if widths differ | FitNets "hints" ([Romero et al., 2014](https://arxiv.org/abs/1412.6550)), attention transfer ([Zagoruyko & Komodakis, 2016](https://arxiv.org/abs/1612.03928)), TinyBERT ([Jiao et al., 2019](https://arxiv.org/abs/1909.10351)) |
| **Relation-based** | Relationships between examples (distances, similarity matrices) | Relational KD; embedding distillation that preserves similarity structure |
| **Data / behavior** | The teacher's *outputs as training data* (no logits needed) | Sequence-level KD, reasoning-trace distillation, synthetic data |

### By how training is organized

- **Offline**: a fixed, pretrained teacher (the common case).
- **Online / mutual**: several models learn together and distill into each other ([Deep Mutual Learning, Zhang et al., 2017](https://arxiv.org/abs/1706.00384)).
- **Self-distillation**: a model distills into a fresh copy of the same size. Surprisingly, "born-again" students often *beat* their teachers ([Furlanello et al., 2018](https://arxiv.org/abs/1805.04770)), evidence that soft targets act as a strong regularizer.
- **Teacher assistants**: when the size gap is too large, distill through an intermediate-size model ([Mirzadeh et al., 2019](https://arxiv.org/abs/1902.03393)). A bigger teacher is not always a better teacher.

## 4. Distilling large language models

```mermaid
flowchart TB
    Q{"Do you have the teacher's logits?<br/>(white-box, same tokenizer)"}
    Q -- yes --> TL["Token-level KD<br/>match the full next-token distribution<br/>at every position"]
    Q -- "no (API / black-box)" --> SL["Sequence-level KD<br/>SFT on teacher-generated outputs"]
    TL --> ON{"Train on whose samples?"}
    SL --> ON
    ON -- "fixed dataset / teacher samples" --> OFF["Off-policy<br/>simple; exposure bias"]
    ON -- "student's own samples, teacher scores each token" --> ONP["On-policy distillation<br/>student learns to recover from its own mistakes"]
```

### Token-level (logit) distillation

At every position, match the teacher's full distribution over the vocabulary:

```math
\mathcal{L} = \sum_t D_{\mathrm{KL}}\Big(p_T(\cdot \mid x, y_{<t}) \,\Big\|\, q_S(\cdot \mid x, y_{<t})\Big)
```

- Requires **white-box access** and a **shared tokenizer** (or a cross-tokenizer method such as Universal Logit Distillation, [Boizard et al., 2024](https://arxiv.org/abs/2402.12030)).
- Storing full 128K-entry distributions for trillions of tokens is impossible, so pipelines keep only the **top-k logits** per position or compute teacher outputs on the fly.
- **Used in pretraining small open models**: Gemma 2's smaller models were trained on the teacher's next-token distributions instead of one-hot targets, which let them reach quality usually seen from larger models ([Gemma Team, 2024](https://arxiv.org/abs/2408.00118)). Meta built the Llama 3.2 1B and 3B models by pruning and then using Llama 3.1 8B and 70B logits as token-level targets. NVIDIA's Minitron combines structured **pruning** with distillation to shrink models at a fraction of the cost of training from scratch ([Muralidharan et al., 2024](https://arxiv.org/abs/2407.14679)).

### Sequence-level distillation

Generate outputs with the teacher and fine-tune the student on them with ordinary SFT ([Kim & Rush, 2016](https://arxiv.org/abs/1606.07947)). This works through an API with no logits, which makes it the most common method in practice:
- **Instruction data from strong models**: Alpaca/Vicuna-era chat models and Orca's "explanation tuning", which trained on the teacher's step-by-step explanations ([Mukherjee et al., 2023](https://arxiv.org/abs/2306.02707)).
- **Rationales as extra supervision**: Distilling step-by-step trains on the teacher's reasoning as well as its answers, and matches the teacher with much less data ([Hsieh et al., 2023](https://arxiv.org/abs/2305.02301)).
- **A warning**: imitation captures **style faster than capability**. Students trained on a stronger model's chat outputs looked convincing to raters while closing little of the real capability gap on targeted evals ([Gudibande et al., 2023](https://arxiv.org/abs/2305.15717)). Always evaluate on your task, not on vibes.

### On-policy distillation

Off-policy methods train the student on text it didn't write, so at inference it drifts into states it never practiced recovering from (**exposure bias**, [03-llms/01](../03-llms/01-language-modeling-objective.md)). **On-policy distillation** lets the student generate, then asks the teacher how it would have scored each of the student's tokens:

```math
\mathcal{L}_{\text{on-policy}} = \mathbb{E}_{y \sim q_S(\cdot\mid x)}\Big[\sum_t D_{\mathrm{KL}}\big(q_S(\cdot \mid x, y_{<t}) \,\|\, p_T(\cdot \mid x, y_{<t})\big)\Big]
```

It combines the dense per-token signal of distillation with the on-policy data of RL ([GKD, Agarwal et al., 2023](https://arxiv.org/abs/2306.13649)). Thinking Machines reported reaching RL-level reasoning quality at a small fraction of RL's compute this way ([2025](https://thinkingmachines.ai/blog/on-policy-distillation/)), and Qwen3's small models used off-policy then on-policy "strong-to-weak" distillation from the flagship models ([Qwen Team, 2025](https://arxiv.org/abs/2505.09388)).

### Reasoning distillation: System 2 into a small model

- **Distilled reasoning models**: DeepSeek fine-tuned 1.5B–70B dense models on ~800K reasoning traces from R1, and found this **beat running RL directly on the small models** ([DeepSeek-R1, 2025](https://arxiv.org/abs/2501.12948); [05-training/06](06-rl-for-reasoning.md)).
- **Few, excellent traces go far**: s1 used 1,000 curated traces ([Muennighoff et al., 2025](https://arxiv.org/abs/2501.19393)); LIMO found similar results ([Ye et al., 2025](https://arxiv.org/abs/2502.03387)). Quality and difficulty of traces matter more than quantity.
- **Capacity gap again**: very small students can learn *worse* from the longest, most elaborate traces of the strongest reasoners than from shorter ones or from mid-sized teachers ([Li et al., 2025](https://arxiv.org/abs/2502.12143)).
- **Distilling System 2 into System 1**: train a model to output directly the answers it previously reached only with long reasoning or multi-step prompting, getting much of the accuracy at System 1 cost ([Yu et al., 2024](https://arxiv.org/abs/2407.06023); [06-reasoning](../06-reasoning/)).

### Context distillation

Distill the effect of a long prompt into the weights: generate with the prompt (a long system prompt, many examples, a constitution), then train the model to produce the same outputs *without* it ([Askell et al., 2021](https://arxiv.org/abs/2112.00861); [Snell et al., 2022](https://arxiv.org/abs/2209.15189)). The production version: when a giant prompt is costing you latency and tokens on every call, distill it.

## 5. Distillation beyond LLMs

| Area | What gets distilled | Examples |
|------|--------------------|----------|
| **Retrieval** | Cross-encoder reranker scores → fast bi-encoder embeddings | Margin-MSE ([Hofstätter et al., 2020](https://arxiv.org/abs/2010.02666)); most modern embedding models use teacher scores |
| **Speculative decoding** | Target model → draft model aligned to it, so more drafts are accepted | DistillSpec ([Zhou et al., 2023](https://arxiv.org/abs/2310.08461)); [07-inference/03](../07-inference/03-speculative-decoding.md) |
| **Diffusion** | Many-step sampler → few-step student | Progressive distillation ([Salimans & Ho, 2022](https://arxiv.org/abs/2202.00512)), consistency models ([Song et al., 2023](https://arxiv.org/abs/2303.01469)), adversarial diffusion distillation ([Sauer et al., 2023](https://arxiv.org/abs/2311.17042)) |
| **Vision & speech** | Large classifier/ASR → mobile model | Compact speech-recognition models distilled from large ones (e.g., Distil-Whisper, [Gandhi et al., 2023](https://arxiv.org/abs/2311.00430)) |
| **Ensembles** | An ensemble's averaged predictions → one model | The original motivation in Hinton et al. (2015) |

## 6. Distillation among compression methods

| Method | Shrinks | How | Typical result |
|--------|---------|-----|---------------|
| **Distillation** | Parameters *and* architecture | Train a new, smaller model to imitate | Any size you choose; needs training compute |
| **Quantization** | Bytes per parameter | Fewer bits per weight/activation ([07-inference/02](../07-inference/02-quantization.md)) | 2–4× smaller, near-lossless at 8-bit; no architecture change |
| **Pruning** | Parameters | Remove weights, heads, channels or layers | Often needs distillation afterward to recover quality |
| **Low-rank factorization** | Parameters | Replace matrices with products of thin ones | Moderate savings |

They stack: a common pipeline is **prune → distill (to recover quality) → quantize (to deploy)**.

## 7. A practical recipe

```mermaid
flowchart TD
    A["1. Define the task and build an eval set<br/>(13-evaluation)"] --> B["2. Get the teacher to excel at it<br/>(best model + best prompt, maybe reasoning)"]
    B --> C["3. Build a transfer set: real, diverse inputs<br/>from your traffic (plus synthetic coverage)"]
    C --> D["4. Collect teacher outputs<br/>(logits if white-box; responses + rationales if API)"]
    D --> E["5. Filter: verify answers, drop failures,<br/>dedupe, decontaminate"]
    E --> F["6. Train the student<br/>(SFT/KD, LoRA or full; then optionally on-policy KD)"]
    F --> G["7. Evaluate student vs teacher on held-out data:<br/>quality, cost, latency"]
    G -- "gaps found" --> C
    G -- "good enough" --> H["8. Deploy; route hard cases back to the teacher"]
```

Defaults and tips:
- **Data beats hyperparameters**: in-distribution inputs matter more than the loss variant. A student only learns the teacher's behavior on the inputs it was shown.
- **Temperature**: 2–5 for classifiers; around 1 is common for LLM token-level KD with large vocabularies.
- **α (hard vs soft weight)**: start around 0.1–0.5 when gold labels exist; pure soft targets work when they don't.
- **Size gap**: if a 1B student learns poorly from a 400B teacher, try a mid-sized teacher or teacher-assistant chain.
- **Measure the gap honestly**: report student and teacher on the same held-out eval, and check safety and refusal behavior too; distillation can drop safety training it didn't see examples of.
- **Keep the teacher in the loop**: route low-confidence or high-stakes requests to the teacher (a cascade, [04-foundation-models/01](../04-foundation-models/01-model-landscape.md)).

## 8. Risks and rules

- **Terms of service**: most commercial model providers prohibit using their outputs to train competing models. Read the terms of any model you distill from; open-weight licenses vary too.
- **Inherited flaws**: students copy the teacher's errors, biases and hallucinations, often with *more* confidence.
- **Model extraction**: distillation through an API is also how attackers clone models ([Tramèr et al., 2016](https://arxiv.org/abs/1609.02943)); providers watch for and rate-limit extraction patterns.
- **Evaluation contamination**: if the teacher saw your test set, the student effectively did too.

## Key resources

- ⭐ Hinton, Vinyals & Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) (2015)
- ⭐ Agarwal et al., [On-Policy Distillation of Language Models (GKD)](https://arxiv.org/abs/2306.13649) (2023) and Thinking Machines, [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) (2025)
- ⭐ Kim & Rush, [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947) (2016)
- Gou et al., [Knowledge Distillation: A Survey](https://arxiv.org/abs/2006.05525) (2020)
- Xu et al., [A Survey on Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2402.13116) (2024)
- Gu et al., [MiniLLM: Knowledge Distillation of LLMs](https://arxiv.org/abs/2306.08543) (2023)
- Gudibande et al., [The False Promise of Imitating Proprietary LLMs](https://arxiv.org/abs/2305.15717) (2023)
- Muralidharan et al., [Compact Language Models via Pruning and Knowledge Distillation (Minitron)](https://arxiv.org/abs/2407.14679) (2024)

## Check yourself

1. What is "dark knowledge," and why does a hard label throw it away?
2. Write the KD loss with temperature. Why is the soft term multiplied by $\tau^2$?
3. A 1B student trained with forward KL generates odd blends of two valid answers. What would you change, and why?
4. You only have API access to the teacher. Which distillation methods can you use, and what can't you do?
5. What is exposure bias, and how does on-policy distillation fix it?
6. Why did DeepSeek find distillation better than RL for small models?
7. Design a pipeline to replace a frontier model with a small one for support-ticket triage, including how you'd decide it's good enough.
