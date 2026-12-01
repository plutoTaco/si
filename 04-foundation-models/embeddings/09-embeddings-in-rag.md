# Embeddings in RAG: From Vectors to Grounded Answers

> Embeddings are the first and most consequential stage of most retrieval-augmented generation systems: if the right chunk is not in the candidate set, no reranker or LLM can recover it. This chapter connects the series to [09-rag](../../09-rag/): where embeddings sit in the pipeline, how chunking, prefixes, hybrid search and reranking interact with the embedder, why similarity thresholds fail, the failure modes that are really embedding failures, and a checklist for getting retrieval right.

## 1. Where embeddings sit

```mermaid
flowchart TB
    subgraph IDX["Indexing"]
        direction LR
        DOC["documents"] --> CH["chunk + contextualize<br/>(09-rag/02, ch. 04)"]
        CH --> EMB["embed with the DOCUMENT<br/>prefix, normalize,<br/>truncate/quantize (ch. 03)"]
        CH --> LEX["BM25 / SPLADE terms<br/>(ch. 05)"]
        EMB --> VI[("vector index<br/>HNSW / IVF-PQ")]
        LEX --> II[("inverted index")]
    end
    subgraph QRY["Query time"]
        direction LR
        Q["user query"] --> QT["rewrite / expand / HyDE"]
        QT --> QE["embed with the QUERY prefix"]
        QE --> VS["ANN search + metadata<br/>and permission filters"]
        QT --> KS["keyword search"]
        VS & KS --> FUSE["fuse (RRF)"]
        FUSE --> RR["cross-encoder rerank<br/>top 50-200 -> top 5-20"]
        RR --> LLM["LLM answers with citations"]
    end
    VI --> VS
    II --> KS
```

The embedder determines two numbers that bound everything downstream: **recall@k of the first stage** (is the answer in the candidate set at all?) and **latency and cost per query**. Measure first-stage recall at the exact $k$ you pass to the reranker, separately from answer quality ([09-rag/04](../../09-rag/04-evaluating-rag.md)).

## 2. Chunking is an embedding decision

| Decision | How it interacts with the embedder |
|----------|-------------------------------------|
| **Chunk size** | Most embedders were trained on passages of roughly 100–500 tokens. Much longer chunks dilute the vector even when they fit the context window (`code/26` part 8: 30% recall@1 for one vector over four merged documents). Start around 200–500 tokens and tune on your eval |
| **Max input length** | Anything past the model's limit is **silently truncated**. Log token counts at indexing time |
| **Overlap** | 10–20% overlap reduces answers split across a boundary, at the cost of near-duplicate vectors |
| **Context** | A chunk without its document's context embeds poorly ("It increased 4%..."). Prepend titles and section headings, use contextual retrieval, or late chunking ([04](04-instruction-llm-and-long-context.md#4-chunks-that-remember-their-document)) |
| **Structure** | Split on headings, paragraphs, code blocks and table rows rather than fixed character counts ([09-rag/02](../../09-rag/02-building-the-pipeline.md)) |
| **Multi-granularity** | Index summaries or section-level vectors alongside chunks for broad questions (RAPTOR-style, [09-rag/03](../../09-rag/03-advanced-rag.md)) |

## 3. The query side

- **Use the query prefix or instruction** from the model card, and the document prefix at indexing. Getting this wrong is the single most common silent bug ([04](04-instruction-llm-and-long-context.md#1-why-one-embedding-is-not-enough-asymmetric-tasks)).
- **Rewrite conversational queries.** "What about the second one?" embeds to nothing useful; resolve it against the chat history into a standalone question first.
- **HyDE** ([Gao et al., 2022](https://arxiv.org/abs/2212.10496)): have an LLM write a hypothetical answer and embed *that*. It turns a query–document match into a document–document match, which embedders handle well, at the cost of one LLM call. Be careful in domains where a hallucinated answer could pull the search in the wrong direction.
- **Multi-query**: embed several rewrites and fuse the results; helps with vague or multi-part questions.
- **Decompose** multi-hop questions into sub-questions (or let an agent do it, section 7). A single vector cannot represent "documents that mention both A and B" well ([01](01-geometry-and-similarity.md#6-what-one-vector-cannot-do)).

## 4. Hybrid search and reranking

Dense and lexical retrieval fail on different queries, so combine them:

| Query | Dense embedding | BM25 / SPLADE |
|-------|-----------------|---------------|
| "my laptop won't turn on" vs a doc about "device fails to power up" | ✅ paraphrase | ❌ no shared words (BM25); ✅ with SPLADE expansion |
| `ERR_CONN_RESET 0x8004` | ❌ rare tokens, little meaning | ✅ exact match |
| "contracts **without** an arbitration clause" | ❌ negation barely moves the vector | ❌ also weak; needs a reranker or filter |
| Cross-lingual: Spanish query, English docs | ✅ multilingual embedders | ❌ |
| A person's or product's rare name | ⚠️ depends on the model | ✅ |

`code/26` shows both sides in the toy world: BM25 gets 18.8% recall@1 when queries use synonyms, a trained dense encoder 89.6%, and a sparse model with learned expansion 96.3%. Fuse with Reciprocal Rank Fusion ([09-rag/01](../../09-rag/01-retrieval-fundamentals.md#3-hybrid-search)), which needs no score calibration, then rerank the fused top 50–200 with a cross-encoder. **Hybrid + rerank is the production default**; the embedder's job is recall, the reranker's job is precision.

## 5. Similarity thresholds do not mean what you hope

"Only answer if the best match has cosine > 0.8" fails because:
- scores are model-specific and not calibrated ([01](01-geometry-and-similarity.md#3-high-dimensional-space-is-roomy-and-strange)); models trained at low temperature report high cosines for weak matches;
- the score distribution differs by query type (short keyword queries score lower than full questions);
- across modalities the gap shifts scores ([06](06-multimodal-embeddings.md#3-the-modality-gap)).

Better options: use the **reranker's score** (cross-encoders are closer to calibrated relevance), learn a threshold from labeled "answerable vs not" examples for *your* model and query mix, or let the LLM decide from the retrieved text whether it can answer ([09-rag/02](../../09-rag/02-building-the-pipeline.md)).

## 6. Embedding-shaped failure modes

| Symptom | Likely embedding cause | Fix |
|---------|------------------------|-----|
| Good offline eval, poor production results | Prefix, normalization or model mismatch between indexing and query code | One shared embedding function; version the config with the index ([08](08-choosing-fine-tuning-and-serving.md#5-operating-an-index)) |
| The same boilerplate chunk appears for unrelated queries | Hubness; near-duplicate boilerplate chunks | Deduplicate, strip headers/footers, MMR diversification |
| Misses on IDs, codes, names | Dense-only retrieval | Hybrid with BM25 or SPLADE |
| Misses on long documents' details | Dilution from big chunks or truncation | Smaller or contextual chunks; late interaction rerank |
| Top-k full of near-duplicates | Overlapping chunks, mirrored docs | Dedupe at indexing; MMR at query time |
| Recall dropped after "just" switching models | Mixed vectors from two models in one index, or partial re-index | Full re-embed into a new index; cut over atomically |
| Recall drops slowly over months | Index not updated for edits and deletions; drift in query mix | Change-data-capture re-embedding; refresh the eval set from new logs |
| Wrong-language results | Monolingual model on multilingual data | Multilingual embedder, or language filter |
| Results the user may not see | Permission filter applied after retrieval, or not at all | Filter inside the vector search ([09-rag/02](../../09-rag/02-building-the-pipeline.md)) |

## 7. Embeddings inside agents

Agentic RAG treats retrieval as a **tool** the model calls repeatedly ([09-rag/03](../../09-rag/03-advanced-rag.md), [10-agents](../../10-agents/)). That changes what you want from the embedder:
- **Precision per call matters less, recall over several calls more.** An agent can refine its query, so a fast, cheap embedder plus a reranker often beats one slow, giant embedder.
- **Offer several retrieval tools.** Coding agents rely heavily on `grep`-style exact search and file navigation, with semantic search as one tool among several; the same mix (keyword, vector, structured filters) helps for documents.
- **Agent memory** is usually an embedding index over past notes and conversations ([17-agentic-engineering/05](../../17-agentic-engineering/05-context-memory-and-state.md)), with the same rules: version the embedder, deduplicate, and filter by scope and permissions.

## 8. A retrieval checklist

1. Build a 200–500-query eval set from real queries before choosing anything ([07](07-benchmarking-and-mteb.md#4-build-your-own-evaluation)).
2. Shortlist 3–5 embedders; run them with their exact prefixes on your chunks; measure recall@k at your reranker's k.
3. Start with structure-aware chunks of 200–500 tokens with titles prepended; check for truncation.
4. Add BM25 (or SPLADE) and fuse with RRF; add a cross-encoder reranker.
5. Normalize vectors; choose int8 or binary + rescoring if the index is large ([03](03-matryoshka-and-quantization.md)); re-measure.
6. Put permissions and metadata filters inside the search.
7. Record the full embedding config with the index; build model upgrades as new indexes with a shadow period.
8. Only then consider fine-tuning ([08](08-choosing-fine-tuning-and-serving.md#2-should-you-fine-tune)) or late interaction ([05](05-late-interaction-and-sparse.md)).
9. Monitor score distributions, empty-result rates and canary recall in production.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Retrieval Augmented Generation (RAG) Explained: Embedding, Sentence BERT, Vector Database (HNSW)](https://www.youtube.com/watch?v=rhZgXNdhWDY) | Umar Jamil | 49:24 | The full path from a sentence embedding model to HNSW search inside a RAG pipeline |
| [Vector databases are so hot right now. WTF are they?](https://www.youtube.com/watch?v=klTvEwg3oJ4) | Fireship | 3:21 | The fastest overview of what a vector database does |
| [Beyond Dense Embeddings: Exploring Colbert, SPLADE, & Advanced Retrieval Techniques \| Office Hours](https://www.youtube.com/watch?v=0fackgiKTiA) | Jason Liu | 25:31 | Where dense-only RAG retrieval breaks, and what to add |

More RAG videos are in [VIDEOS.md](../../VIDEOS.md#09--rag).

## Key resources

- ⭐ Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (2020)
- ⭐ Anthropic, [Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (2024)
- Gao et al., [Precise Zero-Shot Dense Retrieval without Relevance Labels](https://arxiv.org/abs/2212.10496) (HyDE, 2022)
- Günther et al., [Late Chunking](https://arxiv.org/abs/2409.04701) (2024)
- [09-rag](../../09-rag/): retrieval fundamentals, the pipeline, advanced RAG, evaluation, knowledge graphs
- [`code/06_rag_from_scratch.py`](../../code/06_rag_from_scratch.py): BM25, vectors and RRF in plain Python and NumPy

## Check yourself

1. Why does first-stage recall bound the quality of a RAG system, and at what $k$ should you measure it?
2. Your chunks are 2,000 tokens and the embedder's limit is 512. What happens, and what would you change?
3. Give a query where dense retrieval beats BM25 and one where BM25 beats dense retrieval. How do you get both?
4. Why is "answer only if cosine > 0.8" fragile? Propose two better ways to decide that nothing relevant was found.
5. After a model upgrade, recall fell for documents added last month. What probably happened?
6. How does an agent that calls retrieval as a tool change your choice of embedder?
