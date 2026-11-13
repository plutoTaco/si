# Evaluating RAG

A RAG system has two halves that fail independently. **Evaluate them separately**, then end to end.

```mermaid
flowchart LR
    Q["Question"] --> R["Retriever"] --> C["Retrieved context"] --> G["Generator"] --> A["Answer"]
    R -. "Retrieval metrics:<br/>recall@k, MRR, nDCG,<br/>context precision/recall" .-> E1["Did we find<br/>the right evidence?"]
    G -. "Generation metrics:<br/>faithfulness/groundedness,<br/>citation accuracy" .-> E2["Did we use it<br/>correctly?"]
    A -. "End-to-end:<br/>answer correctness,<br/>helpfulness, abstention" .-> E3["Did the user<br/>get what they needed?"]
```

## 1. Where RAG fails

[Barnett et al. (2024)](https://arxiv.org/abs/2401.05856) identified seven failure points:

| # | Failure | Fix area |
|---|---------|----------|
| 1 | **Missing content**: the answer isn't in the corpus | Content coverage; abstention |
| 2 | **Missed top-ranked documents**: relevant doc exists but ranks low | Retrieval, hybrid search, reranking |
| 3 | **Not in context**: retrieved but cut during consolidation | Context assembly, budget |
| 4 | **Not extracted**: in context but the model misses it | Ordering, less noise, better model |
| 5 | **Wrong format** | Output instructions / structured output |
| 6 | **Incorrect specificity**: too vague or too detailed | Prompt, query understanding |
| 7 | **Incomplete**: partial answer | Multi-hop retrieval, decomposition |

Tag every failure in your error analysis with one of these. The distribution tells you where to invest.

## 2. Building a golden dataset

1. **Collect real questions**: logs, support tickets, search queries, interviews with users. Synthetic questions (LLM-generated from documents) are a useful supplement but are usually easier and more "extractive" than real ones.
2. For each question, label **relevant chunks/documents** (for retrieval metrics) and a **reference answer** or key facts (for answer metrics).
3. Include **unanswerable** questions (the right behavior is to abstain), **multi-hop** questions, **ambiguous** ones and **permission-sensitive** ones.
4. Start with 50–200 examples; grow it from production failures over time.

## 3. Retrieval metrics

Use recall@k, MRR and nDCG ([01-retrieval-fundamentals](01-retrieval-fundamentals.md)). Watch **recall@k at the k you actually pass to the LLM**, and recall at the reranker's input k (if the first stage misses it, the reranker can't save it).

Without labeled chunks, use an LLM judge for **context relevance**: "Does this chunk contain information needed to answer the question?"

## 4. Generation metrics

| Metric | Question | How to measure |
|--------|----------|----------------|
| **Faithfulness / groundedness** | Is every claim supported by the retrieved context? | Split the answer into claims; an LLM judge checks each against the context ([RAGAS](https://arxiv.org/abs/2309.15217)) |
| **Answer relevance** | Does it address the question? | LLM judge |
| **Answer correctness** | Does it match the reference answer / key facts? | LLM judge with the reference; or exact/F1 for short answers |
| **Citation accuracy** | Do cited sources actually support the cited claims? | Judge per citation |
| **Abstention quality** | Does it say "I don't know" when it should, and only then? | Unanswerable subset |

**Faithfulness ≠ correctness.** An answer can be perfectly faithful to a wrong or outdated document, or correct but unsupported (from parametric memory). Track both.

## 5. LLM-as-judge for RAG

Judges work well when you:
- Give a **specific rubric** per metric (binary pass/fail beats 1–10 scales)
- Provide the context and reference answer
- **Validate the judge against human labels** on 50–100 examples and report agreement
- Use a strong model; ask for reasoning before the verdict

See [13-evaluation/02](../13-evaluation/02-llm-as-judge.md).

## 6. Tools

- [RAGAS](https://docs.ragas.io/): faithfulness, answer relevance, context precision/recall
- [ARES](https://arxiv.org/abs/2311.09476): trained judges with statistical confidence
- [TruLens](https://www.trulens.org/) "RAG triad": context relevance, groundedness, answer relevance
- General eval and observability platforms (Braintrust, LangSmith, Langfuse, Arize Phoenix, Weights & Biases Weave) support RAG metrics and dataset management

## 7. The improvement loop

```mermaid
flowchart LR
    A["Run eval set"] --> B["Read failures<br/>(actually read them)"]
    B --> C["Tag with failure point 1–7"]
    C --> D["Fix the biggest bucket<br/>(often parsing, chunking,<br/>hybrid search or reranking)"]
    D --> E["Re-run eval; check<br/>no regressions"]
    E --> A
    PROD["Production feedback:<br/>thumbs-down, escalations"] --> B
```

## Key resources

- ⭐ Barnett et al., [Seven Failure Points When Engineering a RAG System](https://arxiv.org/abs/2401.05856) (2024)
- ⭐ Es et al., [RAGAS](https://arxiv.org/abs/2309.15217) (2023)
- Saad-Falcon et al., [ARES](https://arxiv.org/abs/2311.09476) (2023)
- Hamel Husain, [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/) and [LLM Evals FAQ](https://hamel.dev/blog/posts/evals-faq/)
- Jason Liu, [RAG is more than just embedding search](https://jxnl.co/writing/category/rag/)

## Check yourself

1. Name the seven RAG failure points and the component responsible for each.
2. Why should you measure retrieval recall separately from answer correctness?
3. Explain the difference between faithfulness and correctness with an example.
4. How would you validate an LLM judge for groundedness?
5. Why include unanswerable questions in your golden set?
