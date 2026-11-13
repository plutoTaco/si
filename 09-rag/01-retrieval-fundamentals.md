# Retrieval Fundamentals

## 1. Lexical (sparse) retrieval: BM25

Score documents by overlapping terms, weighting rare terms more. **BM25** ([Robertson & Zaragoza, 2009](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)) is still a strong baseline:

```math
\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t)\cdot\frac{f(t,d)\,(k_1+1)}{f(t,d) + k_1\left(1 - b + b\,\frac{|d|}{\text{avgdl}}\right)}, \qquad \text{IDF}(t) = \ln\!\left(\frac{N - n_t + 0.5}{n_t + 0.5} + 1\right)
```

- $f(t,d)$: term frequency in the document, which saturates (controlled by $k_1 \approx 1.2$–2.0)
- $b \approx 0.75$: length normalization (long documents don't win just by being long)
- $n_t$: number of documents containing $t$, so rare terms get high IDF

Implemented with an **inverted index** (term → list of documents), which makes it very fast at scale.

**Strengths:** exact matches such as names, IDs, error codes, SKUs, acronyms and rare jargon. Interpretable. No training.
**Weaknesses:** vocabulary mismatch ("car" vs "automobile"), no semantics.

## 2. Dense retrieval

Embed queries and documents with a bi-encoder; retrieve by cosine similarity ([04-foundation-models/03](../04-foundation-models/03-embedding-models.md)).

**Strengths:** paraphrases, synonyms, cross-lingual matches, conceptual queries.
**Weaknesses:** exact identifiers, rare terms, out-of-domain text, negation; opaque failures.

## 3. Hybrid search

Lexical and dense retrieval fail on *different* queries, so combine them. The simplest robust fusion is **Reciprocal Rank Fusion** ([Cormack et al., 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)):

```math
\text{RRF}(d) = \sum_{r \in \text{retrievers}} \frac{1}{k + \text{rank}_r(d)}, \qquad k \approx 60
```

RRF uses only ranks, so it doesn't need score calibration between retrievers. Alternatives: weighted score fusion after normalization, or a learned reranker over the union of candidates.

```mermaid
flowchart LR
    Q["query"] --> BM["BM25 → ranked list A"]
    Q --> DE["Dense → ranked list B"]
    BM --> F["RRF fusion"]
    DE --> F
    F --> RR["Cross-encoder rerank"]
    RR --> TOP["top-k to LLM"]
```

**Hybrid + reranking is the default production baseline.** It is the single highest-leverage upgrade over naive dense-only RAG.

## 4. Approximate nearest neighbor (ANN) search

Exact (brute-force) search over $N$ vectors of dimension $d$ costs $O(Nd)$ per query: fine for ~1M vectors on a GPU, too slow beyond that. ANN indexes trade a little recall for orders-of-magnitude speed.

### HNSW (Hierarchical Navigable Small World)

[Malkov & Yashunin, 2016](https://arxiv.org/abs/1603.09320). A multi-layer proximity graph: sparse long-range links on top layers, dense local links at the bottom. Search greedily descends from the top.

```mermaid
flowchart TB
    subgraph L2["Layer 2 (few nodes, long jumps)"]
        a2((A)) --- e2((E))
    end
    subgraph L1["Layer 1"]
        a1((A)) --- c1((C)) --- e1((E)) --- g1((G))
    end
    subgraph L0["Layer 0 (all nodes, local links)"]
        a0((A)) --- b0((B)) --- c0((C)) --- d0((D)) --- e0((E)) --- f0((F)) --- g0((G)) --- h0((H))
    end
    e2 -.-> e1
    e1 -.-> e0
```

- Excellent recall/latency trade-off; the default in most vector databases
- Parameters: `M` (links per node), `efConstruction` (build quality), `efSearch` (query-time recall vs speed)
- Memory-hungry (graph + full vectors in RAM); deletes and updates are tricky

### IVF (Inverted File Index)
Cluster vectors with k-means into $n_{list}$ cells; at query time search only the `nprobe` nearest cells. Cheaper memory than HNSW; recall depends on `nprobe`.

### Product Quantization (PQ)
Split each vector into $m$ sub-vectors and quantize each to one of 256 centroids, so a 768-dim float32 vector (3 KB) becomes, e.g., 64 bytes. Distances are computed from lookup tables. Often combined as **IVF-PQ** for billion-scale search ([Jégou et al., 2011](https://ieeexplore.ieee.org/document/5432202)). DiskANN extends graph search to SSD-resident indexes.

### Choosing a vector store

| Option | Good for |
|--------|----------|
| FAISS (library) | Research, custom pipelines, GPU search |
| pgvector (Postgres) | You already use Postgres; moderate scale; transactional metadata and permissions joins |
| Elasticsearch / OpenSearch | Hybrid search with mature BM25 and filtering |
| Qdrant, Weaviate, Milvus, LanceDB, Chroma | Purpose-built vector DBs with filtering and hybrid support |
| Managed (Pinecone, cloud vector search) | Minimal ops |

At < 10M vectors, almost any option works; choose for **filtering, hybrid search, ops and permissions**, not raw ANN speed.

## 5. Retrieval metrics

Given a labeled set of (query, relevant documents):

| Metric | Formula / meaning | Use |
|--------|------------------|-----|
| **Recall@k** | (# relevant in top-k) / (# relevant) | Did we retrieve what's needed? **The key first-stage metric** |
| Precision@k | (# relevant in top-k) / k | How much noise enters the context |
| **MRR** | mean of $1/\text{rank of first relevant}$ | One right answer matters |
| **nDCG@k** | $\frac{\text{DCG@k}}{\text{IDCG@k}}$, with $\text{DCG@k} = \sum_{i=1}^{k} \frac{2^{rel_i} - 1}{\log_2(i+1)}$ | Graded relevance, position-aware |
| Hit rate@k | Fraction of queries with ≥1 relevant in top-k | Simple sanity metric |

Rule: **if recall@k of the retriever is low, no prompt or model will fix the answers.** Measure retrieval separately from generation ([04-evaluating-rag](04-evaluating-rag.md)).

## Key resources

- ⭐ Manning, Raghavan & Schütze, [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/) (free)
- ⭐ Malkov & Yashunin, [HNSW](https://arxiv.org/abs/1603.09320) (2016)
- Robertson & Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf) (2009)
- Cormack, Clarke & Büttcher, [Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) (SIGIR 2009)
- Johnson, Douze & Jégou, [Billion-scale similarity search with GPUs (FAISS)](https://arxiv.org/abs/1702.08734) (2017)
- Pinecone, [Vector database learning center](https://www.pinecone.io/learn/) (HNSW, PQ, IVF explained visually)
- Thakur et al., [BEIR benchmark](https://arxiv.org/abs/2104.08663) (2021): zero-shot retrieval evaluation; BM25 is hard to beat out of domain

## Check yourself

1. Explain each term in the BM25 formula. What do $k_1$ and $b$ control?
2. Give two queries where BM25 beats dense retrieval and two where dense wins.
3. Why does RRF not require score normalization?
4. How does HNSW search work, and what does `efSearch` trade off?
5. Your answers are wrong. How do you determine whether the problem is retrieval or generation?
