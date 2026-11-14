# Distillation & Synthetic Data

## 1. Knowledge distillation

> This section is the short version. The math, the LLM variants, reasoning and context distillation, and a full recipe are in [08-knowledge-distillation](08-knowledge-distillation.md).

Train a small **student** to imitate a large **teacher** ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)). The student learns from the teacher's full output distribution, which carries far more information per example than a single correct label.

```mermaid
flowchart LR
    X["input x"] --> T["Teacher (large, frozen)"] --> PT["p_teacher (soft targets)"]
    X --> S["Student (small, trainable)"] --> PS["q_student"]
    PT --> L["Loss: KL(p_teacher ‖ q_student)<br/>(+ optional hard-label CE)"]
    PS --> L
```

| Variant | Signal | Notes |
|---------|--------|-------|
| **Logit (soft-label) distillation** | Teacher's per-token probabilities | Needs teacher logits (same tokenizer, white-box access). Used to pretrain small open models from larger siblings (e.g., Gemma, Llama 3.2 small models) |
| **Sequence-level distillation** ([Kim & Rush, 2016](https://arxiv.org/abs/1606.07947)) | SFT on teacher-generated outputs | Works with black-box APIs; the dominant method for "distilled reasoning models" (DeepSeek-R1-Distill) |
| **On-policy distillation** ([Agarwal et al., 2023, GKD](https://arxiv.org/abs/2306.13649)) | *Student* samples; teacher scores each token (reverse KL) | Fixes exposure bias: the student learns on its own distribution. Dense per-token signal like SFT, on-policy like RL; reported to be far cheaper than RL for reaching similar quality ([Thinking Machines, 2025](https://thinkingmachines.ai/blog/on-policy-distillation/)) |

**Why it matters for engineers:** the cheapest way to get a fast, small, specialized model is often to (1) get a frontier model to do the task well with a great prompt, (2) collect its outputs on real inputs, (3) filter for quality, and (4) fine-tune a small model on them. Check the provider's terms of service: many prohibit using outputs to train competing models.

## 2. Synthetic data

Synthetic data is now a large part of both pre- and post-training data, a response to the limited supply of high-quality human text and the cost of human annotation.

```mermaid
flowchart TD
    SEED["Seeds: topics, personas, documents,<br/>existing prompts, skills taxonomy"] --> GEN["Generate with strong model(s)<br/>(varied prompts, temperatures, personas)"]
    GEN --> FILT["Filter & verify<br/>execution (code), answer checking (math),<br/>LLM-judge scores, dedup, decontamination"]
    FILT --> MIX["Mix with real data<br/>(never replace it entirely)"]
    MIX --> TRAIN["Train"]
    TRAIN --> EVAL["Evaluate on REAL held-out data"]
    EVAL -. "find gaps → targeted generation" .-> SEED
```

### Techniques

| Technique | Idea | Reference |
|-----------|------|-----------|
| Self-Instruct | Bootstrap instructions from a few seeds | [Wang et al., 2022](https://arxiv.org/abs/2212.10560) |
| Evol-Instruct | Iteratively make instructions harder/more complex | [Xu et al., 2023 (WizardLM)](https://arxiv.org/abs/2304.12244) |
| Textbook-quality synthesis | Generate textbook-style explanations and exercises | [Gunasekar et al., 2023 (phi-1)](https://arxiv.org/abs/2306.11644) |
| Persona-driven generation | 1B personas to diversify prompts | [Ge et al., 2024 (Persona Hub)](https://arxiv.org/abs/2406.20094) |
| Web rephrasing | Rewrite web pages in cleaner styles (Q&A, Wikipedia-like) | [Maini et al., 2024](https://arxiv.org/abs/2401.16380) |
| Rejection sampling / STaR | Sample many solutions, keep verified-correct ones, train on them | [Zelikman et al., 2022](https://arxiv.org/abs/2203.14465) |
| Constitutional / critique-revise | Model improves its own outputs against principles | [Bai et al., 2022](https://arxiv.org/abs/2212.08073) |
| Environment-generated agent traces | Run agents in sandboxes, keep successful trajectories | Agentic SFT/RL pipelines |

### Diversity is the hard part

LLMs generate from a narrow, high-probability region of their distribution. Without deliberate diversification (personas, topic taxonomies, varied seeds, high temperature, multiple generator models), synthetic datasets are repetitive and the student inherits that narrowness.

## 3. Model collapse

Training generations of models on the previous generation's outputs, *replacing* real data, makes distributions lose their tails and eventually degrade ([Shumailov et al., 2024, Nature](https://www.nature.com/articles/s41586-024-07566-y)). **Accumulating** synthetic data alongside real data, rather than replacing it, largely avoids collapse ([Gerstgrasser et al., 2024](https://arxiv.org/abs/2404.01413)). Practical rules:
- Keep real data in the mix; anchor evals on real data.
- Verify synthetic data whenever a verifier exists (code execution, math checking).
- Track provenance: know which data is synthetic and from which generator.

## 4. Self-improvement loops

Combining generation, verification and training gives loops in which models improve on their own outputs:

```
model → generate many attempts → verify/judge → keep the best → train → better model → ...
```

This is the logic shared by STaR, rejection-sampling fine-tuning, expert iteration, the R1 pipeline and RL itself. The quality of the **verifier** bounds how far the loop can go.

## Key resources

- ⭐ Hinton, Vinyals & Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) (2015)
- ⭐ Agarwal et al., [On-Policy Distillation of Language Models (GKD)](https://arxiv.org/abs/2306.13649) (2023)
- Thinking Machines, [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) (2025)
- Gunasekar et al., [Textbooks Are All You Need](https://arxiv.org/abs/2306.11644) (2023)
- Shumailov et al., [AI models collapse when trained on recursively generated data](https://www.nature.com/articles/s41586-024-07566-y) (Nature, 2024)
- Long et al., [On LLMs-Driven Synthetic Data Generation, Curation, and Evaluation: A Survey](https://arxiv.org/abs/2406.15126) (2024)

## Check yourself

1. Why does distilling from soft labels transfer more information than training on hard labels?
2. Compare sequence-level and on-policy distillation. Which fixes exposure bias, and how?
3. Design a synthetic-data pipeline to fine-tune a small model for SQL generation. Where does verification happen?
4. What is model collapse, and what practice prevents it?
5. Why does the verifier bound a self-improvement loop?
