# Advanced RAG

## 1. Query transformations

| Technique | Idea | When |
|-----------|------|------|
| Multi-query | Generate several paraphrases, retrieve for each, fuse | Ambiguous or short queries |
| **HyDE** ([Gao et al., 2022](https://arxiv.org/abs/2212.10496)) | Have the LLM write a *hypothetical answer*, embed that, and retrieve | Query and documents are phrased very differently |
| Step-back prompting ([Zheng et al., 2023](https://arxiv.org/abs/2310.06117)) | Ask a more general question first, retrieve background | Questions needing principles |
| Decomposition | Split a complex question into sub-questions, retrieve per sub-question | Comparisons, multi-part questions |
| Routing | Classify the query → choose an index, tool or SQL database | Heterogeneous sources |
| Text-to-SQL / structured query | Translate to SQL or an API call | Questions over tables ("total sales by region") |

## 2. Iterative and multi-hop retrieval

Questions like *"Who was CEO of the company that acquired X when its main product launched?"* need several retrieval steps, each depending on the last.

```mermaid
flowchart LR
    Q["Question"] --> R1["Retrieve"] --> T1["Reason: found acquirer = Y"]
    T1 --> R2["Retrieve about Y's product launch"] --> T2["Reason: launched 2019"]
    T2 --> R3["Retrieve Y's CEO in 2019"] --> A["Answer"]
```

Approaches: interleave retrieval with chain-of-thought ([IRCoT, Trivedi et al., 2022](https://arxiv.org/abs/2212.10509)); let the model decide when to retrieve ([FLARE, Jiang et al., 2023](https://arxiv.org/abs/2305.06983)). In practice this is now usually implemented as an **agent with a search tool** (see §6).

## 3. Self-correcting RAG

- **Self-RAG** ([Asai et al., 2023](https://arxiv.org/abs/2310.11511)): train the model to emit reflection tokens deciding *whether* to retrieve, whether each passage is relevant, and whether its output is supported.
- **Corrective RAG (CRAG)** ([Yan et al., 2024](https://arxiv.org/abs/2401.15884)): a retrieval evaluator grades results; if they're poor, rewrite the query or fall back to web search.
- **Engineering version** (no special training): add an LLM "grader" step that checks relevance of retrieved chunks and groundedness of the answer, and loops or abstains when checks fail.

## 4. Hierarchical and summary indexes

- **RAPTOR** ([Sarthi et al., 2024](https://arxiv.org/abs/2401.18059)): recursively cluster chunks and summarize clusters, building a tree from raw chunks up to document-level summaries. Retrieve across levels for questions at different granularities.
- **Document summaries as an index**: retrieve by summary, then drill into chunks.

## 5. GraphRAG

Vector RAG answers *local* questions well ("What does policy X say about Y?") but fails at *global* questions ("What are the main themes across these 10,000 support tickets?") because no single chunk contains the answer.

**GraphRAG** ([Edge et al., 2024](https://arxiv.org/abs/2404.16130), Microsoft):

```mermaid
flowchart LR
    D["Documents"] --> EX["LLM extracts entities<br/>& relationships"]
    EX --> KG["Knowledge graph"]
    KG --> CM["Community detection<br/>(Leiden)"]
    CM --> SUM["LLM summarizes each<br/>community (hierarchically)"]
    SUM --> QA["Global query: map over community<br/>summaries → reduce into answer"]
    KG --> LQ["Local query: start at matched<br/>entities, expand neighborhood"]
```

Trade-offs: excellent for sensemaking over a corpus and for relationship-heavy domains; **expensive indexing** (many LLM calls) and harder to keep fresh. Lighter variants (LightRAG and others) reduce cost. Use it when your questions are genuinely about relationships or corpus-wide themes. Knowledge graphs in general (data models, query languages, construction, embeddings) are covered in [05-knowledge-graphs](05-knowledge-graphs.md).

## 6. Agentic RAG and agentic search

Instead of one retrieve-then-generate pass, an **agent** uses retrieval as tools: it plans searches, reads results, refines queries, follows references, and stops when it has enough.

```mermaid
flowchart TD
    U["Question"] --> AG["Agent (reasoning model)"]
    AG -->|"search_docs(q)"| VS["Hybrid index"]
    AG -->|"grep / read_file"| FS["File system / code"]
    AG -->|"sql(query)"| DB["Database"]
    AG -->|"web_search(q)"| WEB["Web"]
    VS & FS & DB & WEB -->|"results"| AG
    AG -->|"enough evidence?"| ANS["Answer with citations"]
```

- **Coding agents** commonly skip vector indexes entirely and navigate repositories with `grep`, `glob` and file reads: exact, always fresh, and good at following references. Semantic search remains useful for vague, conceptual queries over large corpora; many systems combine both.
- **Deep research agents**: an orchestrator spawns parallel sub-agents that search different angles and return condensed findings ([Anthropic, 2025](https://www.anthropic.com/engineering/multi-agent-research-system)).
- Costs: more latency and tokens per question; needs a good harness, budgets and stopping criteria ([11-harness-engineering](../11-harness-engineering/)).

## 7. Long context vs. RAG

With 1M-token windows, why retrieve?
- **Cost & latency**: stuffing 500K tokens per query is expensive even with caching.
- **Quality**: context rot and distractors ([08-context-engineering/02](../08-context-engineering/02-context-engineering.md)); retrieval + reranking acts as a precision filter.
- **Scale**: corpora are often far larger than any window.
- **Permissions & freshness**: retrieval can filter per user and per update.

Hybrid pattern: retrieve generously (e.g., 20–50K tokens of well-ranked material), then let a long-context model reason over it. If the corpus is small and stable, try plain long context with prompt caching first; it may be the simplest thing that works.

## 8. Multimodal RAG

- Embed **page images** directly with vision-language retrievers (ColPali, [Faysse et al., 2024](https://arxiv.org/abs/2407.01449)), which skips brittle OCR for slides, scanned forms and charts.
- Store image captions and table descriptions alongside text chunks.
- Answer with a VLM that sees the retrieved page images.

## Key resources

- ⭐ Gao et al., [RAG for LLMs: A Survey](https://arxiv.org/abs/2312.10997) (2023)
- ⭐ Edge et al., [GraphRAG: From Local to Global](https://arxiv.org/abs/2404.16130) (2024)
- ⭐ Anthropic, [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) (2025)
- Asai et al., [Self-RAG](https://arxiv.org/abs/2310.11511) (2023); Yan et al., [Corrective RAG](https://arxiv.org/abs/2401.15884) (2024)
- Sarthi et al., [RAPTOR](https://arxiv.org/abs/2401.18059) (2024)
- Gao et al., [HyDE: Precise Zero-Shot Dense Retrieval without Relevance Labels](https://arxiv.org/abs/2212.10496) (2022)
- Singh et al., [Agentic Retrieval-Augmented Generation: A Survey](https://arxiv.org/abs/2501.09136) (2025)

## Check yourself

1. When does HyDE help, and what is its failure mode?
2. Design a multi-hop retrieval flow for a comparison question across two documents.
3. Why does vector RAG fail on "what are the main themes across the corpus?" and how does GraphRAG address it?
4. Why do coding agents often prefer grep and file reads over vector search?
5. Your corpus is 150K tokens and rarely changes. RAG or long context? Justify.
