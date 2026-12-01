# 03 · A Production-Grade RAG System

> A question-answering system over a real corpus that retrieves well, cites its sources, refuses when it doesn't know, respects permissions, and comes with the evaluation and monitoring to prove all of that.

**Difficulty:** ★★☆☆ · **Time:** 3–4 weeks · **Roles:** LLM engineer, AI product engineer · **Modules:** [08](../08-context-engineering/), [09](../09-rag/), [12](../12-guardrails-and-safety/), [13](../13-evaluation/), [14](../14-production/) · **Starter code:** [`code/06_rag_from_scratch.py`](../code/06_rag_from_scratch.py)

## Why it impresses

Almost every company is building one, and most are bad. A RAG project with **retrieval metrics, a validated faithfulness judge, permissions and a cost/latency dashboard** shows you can do the unglamorous parts that decide whether it works in production.

## Architecture

```mermaid
flowchart TB
    subgraph ING["Ingestion (offline)"]
        direction LR
        D["Docs: PDF, HTML,<br/>wiki, code"] --> P["Parse + structure-<br/>aware chunking"] --> C["Contextual chunk<br/>headers"] --> IDX["BM25 index +<br/>vector index + ACLs"]
    end
    subgraph Q["Query time"]
        direction LR
        U["Question + user"] --> RW["Rewrite / expand"] --> HY["Hybrid retrieve<br/>(permission-filtered)"] --> RR["Rerank"] --> G["Generate with<br/>citations or abstain"]
    end
    ING --> Q
    G --> OBS["Traces, cost, latency,<br/>online faithfulness checks"]
```

## Milestones

1. **Corpus and golden set.** Pick a real corpus (your company's docs, a textbook, a large project's documentation). Write 100+ questions with the passages that answer them, including some that are *unanswerable*.
2. **Baseline:** fixed-size chunks + dense retrieval + generation. Measure recall@k and answer correctness.
3. **Better chunking**: structure-aware splits and contextual chunk headers ([09/02](../09-rag/02-building-the-pipeline.md)).
4. **Hybrid retrieval**: BM25 + embeddings fused with RRF, then a cross-encoder or LLM reranker ([09/03](../09-rag/03-advanced-rag.md)).
5. **Grounded generation**: cite passage IDs, abstain when evidence is missing, structured output for the citations.
6. **Permissions**: document-level ACLs enforced *at retrieval*, with a test that a user can't retrieve another team's docs.
7. **Evaluation**: retrieval (recall@k, MRR), faithfulness and correctness judges validated against 50+ human labels, a failure taxonomy ([09/04](../09-rag/04-evaluating-rag.md)).
8. **Operations**: tracing, cost per question, p95 latency, a dashboard, and a prompt-injection test set for poisoned documents.

## Measure

| Metric | Target |
|--------|--------|
| Retrieval recall@10 on the golden set | > 90% |
| Faithfulness (judge agreement with humans) | Judge agrees with humans on ≥ 85% |
| Correct abstention on unanswerable questions | > 80% |
| Cost per question, p95 latency | Reported, with the main cost driver identified |
| Ablation table | Each component's contribution |

## Stretch goals

- Fine-tune the embedding model on your domain with hard negatives and measure the recall gain ([04/03](../04-foundation-models/03-embedding-models.md)); compare with late interaction ([ColBERT](https://github.com/stanford-futuredata/ColBERT)).
- Agentic retrieval: the model decides when and how often to search ([18/06](../18-langchain-and-langgraph/06-patterns-and-architectures.md#5-agentic-rag)).
- A knowledge-graph path for multi-hop questions ([09/05](../09-rag/05-knowledge-graphs.md)).
- Incremental re-indexing when documents change, with freshness metrics.

## Pitfalls

- Evaluating only the final answer: you can't tell retrieval failures from generation failures.
- Trusting an LLM judge you haven't compared against human labels.
- Filtering permissions *after* generation (the model already saw the secret).
- A golden set written by looking at what the system already answers well.

## Résumé bullets

- Built a RAG assistant over [N]K documents with hybrid BM25 + dense retrieval and reranking, raising recall@10 from [a]% to [b]% and cutting unsupported answers from [c]% to [d]%, measured by a faithfulness judge validated against human labels ([κ / agreement]).
- Enforced document-level permissions at retrieval time and added tracing and cost dashboards, bringing p95 latency to [t] s at $[x] per 1K questions.

## Interview questions

1. Recall@10 is 95% but users say answers are wrong. Where do you look?
2. Why hybrid retrieval? When does BM25 beat embeddings?
3. How did you validate your faithfulness judge?
4. How do you stop a poisoned document from hijacking the answer?
5. When would you skip RAG and use long context instead?

## Read first

[09-rag](../09-rag/) (all five chapters) · [08/03 Structured outputs](../08-context-engineering/03-structured-outputs-and-tool-calling.md) · [13/02 LLM-as-judge](../13-evaluation/02-llm-as-judge.md) · [14/01 Observability](../14-production/01-observability-and-reliability.md) · [BEIR](https://github.com/beir-cellar/beir) and [MTEB](https://github.com/embeddings-benchmark/mteb) for retrieval baselines
