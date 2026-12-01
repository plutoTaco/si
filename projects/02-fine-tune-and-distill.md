# 02 · Fine-Tune and Distill a Small Model for a Real Task

> Take a narrow, valuable task, show that a prompted frontier model does it well but expensively, then distill that skill into a small open model that matches it on your eval at a fraction of the cost.

**Difficulty:** ★★☆☆ · **Time:** 3 weeks · **Roles:** applied AI / LLM engineer · **Modules:** [04](../04-foundation-models/), [05](../05-training/), [13](../13-evaluation/) · **Starter code:** [`code/13_distillation.py`](../code/13_distillation.py)

## Why it impresses

This is the most common real-world model decision: "do we keep paying for the big model, or can a small one do this?" Answering it with an eval, a cost model and error bars is exactly what applied AI teams do.

## Architecture

```mermaid
flowchart TB
    R["Real inputs<br/>(support emails, contracts, logs…)"] --> EV["Eval set: 200+ cases<br/>gold outputs, code checks"]
    R --> GEN["Frontier model labels<br/>a larger unlabeled pool"]
    GEN --> FIL["Filter: schema valid,<br/>passes checks, deduplicated"]
    FIL --> SFT["LoRA / QLoRA SFT<br/>on a 1–8B open model"]
    SFT --> DPO["Optional: DPO on<br/>failure cases"]
    DPO --> CMP["Compare on the eval:<br/>quality, cost, latency"]
    EV --> CMP
```

## Milestones

1. **Pick the task** with a structured output you can check (for example, email → JSON ticket with category, priority, entities). Write down the metric.
2. **Build the eval first**: 200+ real examples with gold outputs, split by category, plus code-based checks (schema validity, field-level exact match). Never train on it.
3. **Baselines**: a prompted frontier model; the small open model zero-shot and few-shot.
4. **Generate training data** with the frontier model on a separate pool; filter with your checks; deduplicate against the eval set ([05/07](../05-training/07-distillation-and-synthetic-data.md)).
5. **Fine-tune** with LoRA or QLoRA ([PEFT](https://github.com/huggingface/peft), TRL or [Unsloth](https://github.com/unslothai/unsloth)). Sweep rank, learning rate and data size.
6. **Optional preference step**: collect the model's failures, create chosen/rejected pairs, run DPO ([05/05](../05-training/05-alignment-rlhf-dpo.md)).
7. **Serve and cost it**: run the small model on vLLM or llama.cpp and compute cost per 1K requests and p95 latency versus the API.

## Measure

| Metric | How | Target |
|--------|-----|--------|
| Field-level F1 / exact match | Your eval, with bootstrap 95% CI | Within the frontier model's CI |
| Schema validity | Parse rate | > 99% |
| Cost per 1K requests | Tokens × price, or GPU-hour ÷ throughput | 10× or more cheaper |
| Latency p50/p95 | Load test | Lower than the API |
| Data scaling | Quality at 500 / 2K / 8K examples | A curve, not one point |

## Stretch goals

- Compare full fine-tuning, LoRA and QLoRA on quality, memory and time.
- Knowledge distillation on logits (soft labels) versus SFT on outputs ([05/08](../05-training/08-knowledge-distillation.md)).
- Quantize the fine-tuned model (AWQ, GPTQ or GGUF) and measure the quality cost.
- A router that sends hard inputs to the frontier model ([RouteLLM](https://arxiv.org/abs/2406.18665)-style) and report the cost/quality frontier.

## Pitfalls

- Eval contamination: near-duplicates of eval items in synthetic training data.
- Reporting one run. Use several seeds or bootstrap confidence intervals.
- Ignoring the frontier model's own error rate: it's not ground truth; your gold labels are.
- Forgetting the licence of the base model and of the generated data.

## Résumé bullets

- Distilled a frontier model's [task] skill into a LoRA-tuned [3B] open model using [N] filtered synthetic examples; matched its field-level F1 ([a] vs [b], 95% CI) at [k]× lower cost per request.
- Built a 200-case labeled eval with code-based graders and a data-scaling study showing quality saturating at [N] examples.

## Interview questions

1. How did you make sure your training data didn't leak into the eval?
2. Why LoRA, and how did you choose rank and learning rate?
3. When would you *not* fine-tune and instead improve the prompt or retrieval?
4. How do you compute cost per request for a self-hosted model honestly?
5. Your fine-tuned model is great on the eval but users complain. What happened?

## Read first

[05/04 Fine-tuning and PEFT](../05-training/04-fine-tuning-and-peft.md) · [05/07 Distillation and synthetic data](../05-training/07-distillation-and-synthetic-data.md) · [13/03 Eval-driven development](../13-evaluation/03-eval-driven-development.md) · [04/04 Open vs closed models](../04-foundation-models/04-open-vs-closed-models.md)
