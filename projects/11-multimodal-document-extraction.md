# 11 · Multimodal Document Extraction with a VLM

> Turn messy real-world documents (scanned invoices, receipts, insurance claims, lab reports, contracts with tables) into validated structured data using a vision-language model, with a field-level eval, confidence-based human review, and a cost comparison against OCR pipelines.

**Difficulty:** ★★☆☆ · **Time:** 2–3 weeks · **Roles:** applied AI engineer in fintech, insurance, legal, health and operations · **Modules:** [04/02](../04-foundation-models/02-multimodal-models.md), [08/03](../08-context-engineering/03-structured-outputs-and-tool-calling.md), [13](../13-evaluation/)

## Why it impresses

Document processing is one of the highest-ROI uses of AI in industry and a very common job requirement. Showing **field-level accuracy against a labeled set, calibrated confidence for routing to humans, and cost per page** demonstrates business-ready engineering.

## Architecture

```mermaid
flowchart TB
    IN["PDFs, scans, photos"] --> PRE["Preprocess: split pages,<br/>deskew, detect type"]
    PRE --> X["VLM extraction<br/>to a JSON schema"]
    PRE -.-> OCR["Baseline: OCR + text LLM"]
    X --> V["Validate: schema, arithmetic<br/>(line items = total), formats"]
    V --> CF{"Confidence and<br/>checks pass?"}
    CF -->|"yes"| DB["Store / downstream system"]
    CF -->|"no"| HR["Human review queue"]
    HR --> DS["Corrections → eval set"]
```

## Milestones

1. **Dataset**: 100–200 real or public documents of 2–3 types; label the fields you care about. Remove or synthesize personal data.
2. **Schema**: a typed schema (Pydantic) with required fields, formats and cross-field rules.
3. **Baselines**: OCR + a text LLM; a VLM with native structured output ([08/03](../08-context-engineering/03-structured-outputs-and-tool-calling.md)); optionally an open VLM such as [Qwen2.5-VL](https://huggingface.co/docs/transformers/main/en/model_doc/qwen2_5_vl).
4. **Validation layer**: deterministic checks (totals add up, dates parse, IDs match patterns) and retries with the error message on failure.
5. **Confidence and routing**: combine check results and model signals into a score; route low-confidence documents to a review queue. Measure accuracy of auto-accepted documents versus review rate.
6. **Eval and cost**: field-level precision/recall per document type, cost and latency per page for each approach.

## Measure

| Approach | Field F1 | Docs fully correct | Auto-accept rate at 99% precision | Cost / page | Latency / page |
|----------|----------|--------------------|-----------------------------------|-------------|----------------|
| OCR + text LLM | | | | | |
| VLM | | | | | |
| VLM + validation + retry | | | | | |

## Stretch goals

- Fine-tune a small open VLM on your corrections and compare it with the API model.
- Tables spanning pages and handwritten fields.
- An active-learning loop: the review queue feeds the next fine-tune.

## Pitfalls

- Measuring "looks right" instead of field-level matches against labels.
- Ignoring the cost of human review in the business case.
- Real personal or financial data in a public repo.

## Résumé bullets

- Built a VLM document-extraction pipeline with schema validation and confidence routing that auto-processes [x]% of [invoices] at 99% field precision, versus [y]% for an OCR + LLM baseline, at $[z] per page.
- Designed cross-field validation and retry that cut field errors by [k]%, and a review queue whose corrections feed the eval set.

## Interview questions

1. Why a VLM instead of OCR + an LLM, and when is OCR still better?
2. How did you calibrate confidence so auto-accepted documents meet 99% precision?
3. How would you handle a new document type with no labels?

## Read first

[04/02 Multimodal models](../04-foundation-models/02-multimodal-models.md) · [08/03 Structured outputs](../08-context-engineering/03-structured-outputs-and-tool-calling.md) · [13/03 Eval-driven development](../13-evaluation/03-eval-driven-development.md)
