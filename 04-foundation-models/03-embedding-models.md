# Embedding Models

An **embedding model** maps text (or images, code, audio) to a fixed-size vector such that **semantic similarity becomes geometric proximity**. Embeddings are the backbone of semantic search, RAG, clustering, deduplication, recommendation and classification.

## 1. Bi-encoders vs cross-encoders

```mermaid
flowchart TB
    subgraph BI["Bi-encoder (embedding model): fast, scalable"]
        direction LR
        q1["query"] --> e1["encoder"] --> v1["vector q"]
        d1["document"] --> e2["encoder (same)"] --> v2["vector d"]
        v1 --> cos["cosine(q, d)"]
        v2 --> cos
    end
    subgraph CROSS["Cross-encoder (reranker): slow, accurate"]
        direction LR
        qd["[query ; document] together"] --> ce["transformer"] --> sc["relevance score"]
    end
```

| | Bi-encoder | Cross-encoder |
|---|---|---|
| Encodes | Query and doc **separately** | Query and doc **jointly** (full cross-attention) |
| Precompute docs? | Yes: index millions offline | No: must run per (query, doc) pair |
| Speed at query time | One encoding + ANN search (ms) | N forward passes |
| Accuracy | Good | Better |
| Role in RAG | **Retrieval** (first stage, top 50–200) | **Reranking** (second stage, top 5–20) |

The standard pipeline uses both: retrieve broadly with a bi-encoder (plus BM25), then rerank with a cross-encoder ([09-rag](../09-rag/)).

## 2. How embedding models are trained

**Contrastive learning** with InfoNCE: for a query $q$, a positive document $d^+$ and negatives $\{d^-_j\}$:

```math
\mathcal{L} = -\log\frac{\exp(\cos(q, d^+)/\tau)}{\exp(\cos(q, d^+)/\tau) + \sum_j \exp(\cos(q, d^-_j)/\tau)}
```

Ingredients that matter:
- **In-batch negatives**: other examples in the batch serve as negatives for free, so bigger batches mean more negatives and better embeddings.
- **Hard negatives**: documents that look relevant but aren't (mined with BM25 or an earlier model). These teach fine distinctions.
- **Multi-stage training**: weakly supervised pretraining on billions of pairs (title–body, question–answer, query–click), then fine-tuning on curated labeled data.
- **Pooling**: mean of token vectors, the [CLS] token, or last-token (for decoder-based embedders).

Lineage: Sentence-BERT ([Reimers & Gurevych, 2019](https://arxiv.org/abs/1908.10084)) → DPR ([Karpukhin et al., 2020](https://arxiv.org/abs/2004.04906)) → E5 ([Wang et al., 2022](https://arxiv.org/abs/2212.03533)), GTE, BGE ([BGE M3, 2024](https://arxiv.org/abs/2402.03216)) → **LLM-based embedders** that fine-tune decoder LLMs for embeddings (E5-Mistral ([Wang et al., 2023](https://arxiv.org/abs/2401.00368)), NV-Embed, Qwen3-Embedding, Gemini Embedding) → instruction-aware embeddings (prefix the task: "Represent this query for retrieving support articles:").

## 3. Useful properties and tricks

- **Normalize** vectors to unit length; then cosine similarity = dot product, which is faster and what ANN indexes assume.
- **Matryoshka Representation Learning** ([Kusupati et al., 2022](https://arxiv.org/abs/2205.13147)): train so the first 64/128/256 dimensions are themselves good embeddings. You can truncate vectors for cheaper storage and search with graceful quality loss. Many current API and open models support it.
- **Quantization**: int8 or even **binary** embeddings (1 bit per dimension) cut storage 4–32×; rescoring the top candidates with full-precision vectors recovers most quality.
- **Asymmetric search**: queries are short, documents long. Use models (or instruction prefixes) trained for query→document retrieval, not just symmetric similarity.
- **Max input length**: text beyond the model's limit is silently truncated. Chunk accordingly.

## 4. Beyond single vectors

| Method | Idea | Trade-off |
|--------|------|-----------|
| **Sparse learned** (SPLADE, [Formal et al., 2021](https://arxiv.org/abs/2107.05720)) | Predict weighted vocabulary terms: a "learned BM25" | Uses an inverted index; good at exact terms and interpretable |
| **Multi-vector / late interaction** (ColBERT, [Khattab & Zaharia, 2020](https://arxiv.org/abs/2004.12832); [ColBERTv2](https://arxiv.org/abs/2112.01488)) | Keep one vector per token; score = sum of max similarities | Much more accurate on hard queries, much bigger index |
| **Late chunking** ([Günther et al., 2024](https://arxiv.org/abs/2409.04701)) | Embed the whole document with a long-context model, *then* pool per chunk | Chunks keep document context |
| **Multimodal** (CLIP-style, ColPali) | Embed images, page screenshots, text in one space | Visual document retrieval without OCR |

## 5. Evaluating and choosing

- **MTEB** ([Muennighoff et al., 2022](https://arxiv.org/abs/2210.07316)) and its multilingual and domain variants: the standard benchmark across retrieval, classification, clustering, STS and reranking tasks. Look at the **retrieval** columns for RAG, and be aware of overfitting to MTEB.
- **Your own eval beats MTEB**: build 100–500 (query, relevant docs) pairs from your domain and measure recall@k and nDCG@k ([09-rag/04](../09-rag/04-evaluating-rag.md)).
- Consider: domain/language coverage, max sequence length, dimension (storage cost), latency, API vs self-host, and licensing.
- **Changing embedding models means re-indexing everything.** Version your indexes.

## Key resources

- ⭐ Reimers & Gurevych, [Sentence-BERT](https://arxiv.org/abs/1908.10084) (2019)
- ⭐ Karpukhin et al., [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906) (2020)
- Muennighoff et al., [MTEB: Massive Text Embedding Benchmark](https://arxiv.org/abs/2210.07316) (2022) and [leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
- Kusupati et al., [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) (2022)
- Khattab & Zaharia, [ColBERT](https://arxiv.org/abs/2004.12832) (2020)
- [Sentence Transformers documentation](https://www.sbert.net/)

## Check yourself

1. Why can't you use a cross-encoder for first-stage retrieval over 10M documents?
2. Write the InfoNCE loss and explain the role of in-batch and hard negatives.
3. What does Matryoshka training enable, and when would you use it?
4. When would ColBERT or SPLADE beat a single-vector dense embedding?
5. What breaks if you swap your embedding model without re-indexing?
