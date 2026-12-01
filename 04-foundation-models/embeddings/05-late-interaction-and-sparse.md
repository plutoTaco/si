# Beyond One Vector: Late Interaction (ColBERT) and Learned Sparse (SPLADE)

> A single vector per document is fast, but it forces the model to compress everything a document says into one point before it has seen the query. Two families keep more: **late interaction** keeps one vector per token and matches them at query time (ColBERT, ColPali), and **learned sparse** models keep one weight per vocabulary term and search an inverted index like BM25 does (SPLADE). Both beat single vectors where single vectors are weakest: long or multi-topic documents, rare terms, out-of-domain text, and queries that combine conditions.

Run alongside: [`code/26_embeddings_from_scratch.py`](../../code/26_embeddings_from_scratch.py) parts 8 and 9.

## 1. The interaction spectrum

```mermaid
flowchart LR
    BE["Bi-encoder<br/>1 vector per text<br/>score = dot product<br/>fastest, least precise"] --- LI["Late interaction<br/>1 vector per token<br/>score = sum of MaxSim<br/>precise, big index"]
    LI --- CE["Cross-encoder<br/>query + doc together<br/>full attention<br/>most precise, slowest"]
    SP["Learned sparse<br/>1 weight per vocab term<br/>score = sparse dot product<br/>inverted index"] --- BE
```

| | Precompute docs? | Index size | Query-time cost | Typical role |
|---|---|---|---|---|
| **Bi-encoder** | Yes | 1 vector per doc | One ANN search | First-stage retrieval |
| **Learned sparse** | Yes | ~100–300 nonzeros per doc | Inverted-index lookup | First stage, or the lexical half of hybrid |
| **Late interaction** | Yes | 1 small vector per token | ANN over tokens + MaxSim | First stage or reranking |
| **Cross-encoder** | No | none | One forward pass per (query, doc) | Reranking the top 20–200 |

## 2. Late interaction: ColBERT

ColBERT ([Khattab & Zaharia, 2020](https://arxiv.org/abs/2004.12832)) encodes query and document **independently** (so documents are precomputed offline, like a bi-encoder) but keeps a small vector for every token (128 dimensions in the original). Interaction happens late, at scoring time:

```math
S(q, d) = \sum_{i \in q} \max_{j \in d} \; \mathbf{q}_i \cdot \mathbf{d}_j
```

For each query token, find its best-matching document token (MaxSim), then sum over query tokens. Each query term must find support *somewhere* in the document, and a document is not penalized for also talking about other things. Queries are padded with `[MASK]` tokens up to a fixed length, which the model learns to use as soft query expansion.

```mermaid
flowchart TB
    subgraph OFF["Offline"]
        D["document tokens"] --> DE["BERT encoder"] --> DV["one 128-d vector per token<br/>(compressed: centroid + residual)"]
    end
    subgraph ON["Query time"]
        Q["query tokens + [MASK] padding"] --> QE["BERT encoder"] --> QV["one vector per query token"]
        QV --> MS["for each query token:<br/>max similarity over doc tokens"]
        DV --> MS
        MS --> SUM["sum = relevance score"]
    end
```

**Why it works.** A single vector must decide in advance what matters about a document. MaxSim lets each query term pick the part of the document that matters *for this query*. In `code/26` part 8, documents are four short documents glued together (so each covers several topics), and the query asks about one of them:

| Scoring | recall@1 | recall@10 | MRR |
|---------|---------:|----------:|----:|
| Single vector (mean pooled) | 30.0% | 77.6% | 0.454 |
| MaxSim over token vectors | **54.6%** | **100.0%** | **0.690** |

The price is in the same output: 40 vectors per document instead of 1. Real passages have 100–300 tokens, so a naive ColBERT index is one to two orders of magnitude larger than a single-vector index.

### Making it practical

| System | Contribution |
|--------|--------------|
| **ColBERTv2** ([Santhanam et al., 2021](https://arxiv.org/abs/2112.01488)) | **Residual compression**: store each token vector as its nearest centroid ID plus a 1–2-bit quantized residual, cutting the index 6–10×. **Denoised supervision**: distillation from a cross-encoder plus hard negatives ([02](02-contrastive-training.md)) |
| **PLAID** ([Santhanam et al., 2022](https://arxiv.org/abs/2205.09707)) | Treat each passage as a bag of centroids to prune candidates cheaply before full MaxSim: up to 7× faster on GPU and 45× on CPU than vanilla ColBERTv2, at 140M-passage scale |
| **MUVERA** ([Dhulipala et al., 2024](https://arxiv.org/abs/2405.19504)) | Fixed Dimensional Encodings: one vector per document whose inner product approximates the multi-vector score, so any standard single-vector ANN index can do the first pass |
| **Token pooling** | Cluster a document's token vectors and keep the centroids, removing a large share of vectors with little loss |

Tooling: the reference [ColBERT repository](https://github.com/stanford-futuredata/ColBERT) (with PLAID), [PyLate](https://github.com/lightonai/pylate) for training and inference on top of Sentence Transformers, and native multi-vector support in engines such as Vespa, Qdrant and others.

**When to use it:** hard, specific queries over long or heterogeneous passages; out-of-domain data (on BEIR, late interaction and reranking had the best zero-shot averages, [Thakur et al., 2021](https://arxiv.org/abs/2104.08663)); queries that combine conditions (the LIMIT result in [01](01-geometry-and-similarity.md#6-what-one-vector-cannot-do)); and visual documents (ColPali, [06](06-multimodal-embeddings.md)). Use it as a **reranker** over a single-vector shortlist if the full index is too big.

## 3. Learned sparse retrieval: SPLADE

BM25 ([09-rag/01](../../09-rag/01-retrieval-fundamentals.md)) is a sparse model: a vector over the vocabulary, mostly zeros, searched with an inverted index. Its weakness is the **vocabulary mismatch**: "car" never matches "automobile". Learned sparse models keep the inverted index but learn the weights, and add **expansion terms** the text never contained.

SPLADE ([Formal et al., 2021](https://arxiv.org/abs/2107.05720)) reuses a BERT masked-language-model head. For every input token $i$, the MLM head produces a logit $w_{ij}$ for every vocabulary term $j$ ("how plausible is term $j$ here?"). The text's weight for term $j$ is:

```math
w_j = \max_{i \in \text{text}} \; \log\big(1 + \operatorname{ReLU}(w_{ij})\big)
```

(SPLADE v2 [switched from sum to max pooling](https://arxiv.org/abs/2109.10086)). The ReLU keeps weights non-negative and makes most of them exactly zero; the log saturates large ones. Sparsity is enforced by the **FLOPS regularizer**, which penalizes terms that are active across many documents in a batch (exactly the terms that make posting lists long and search slow):

```math
\ell_{\text{FLOPS}} = \sum_{j \in V} \Big(\frac{1}{N} \sum_{n=1}^{N} w_j^{(n)}\Big)^2
```

Scoring is a sparse dot product, $s(q, d) = \sum_j w_j^{(q)} w_j^{(d)}$, which an inverted index computes by walking only the posting lists of the query's nonzero terms.

`code/26` part 9 builds SPLADE-shaped vectors from the toy model's word vectors (it reuses them as the "MLM head" instead of training one, so the shape of the computation is real and the training is not). The query word for a concept activates exactly two vocabulary terms: itself and its synonym, the expansion BM25 lacks.

| Retriever | recall@1 | Terms per document |
|-----------|---------:|-------------------:|
| BM25 | 18.8% | (the words present) |
| Sparse with learned expansion | 96.3% | 17 of 560 |

An inverted index gives identical scores to the dense dot product while touching 208 postings instead of 560,000 cells.

| Strengths | Weaknesses |
|-----------|-----------|
| Exact matching of rare terms, IDs, names and codes, like BM25 | Bound to the tokenizer's vocabulary; multilingual use is harder |
| Expansion fixes vocabulary mismatch | Long posting lists for common expansion terms can slow queries; the FLOPS weight trades quality for speed |
| Runs on existing inverted-index engines (Lucene, Elasticsearch, OpenSearch, Vespa) | Expansion terms can drift (a query about Python the language expanding to snakes) |
| Interpretable: you can read why a document matched | Usually still below the best dense models on general semantic tasks |

[SPLADE-v3](https://arxiv.org/abs/2403.06789) is a strong current baseline, trained with distillation from cross-encoders and better hard negatives.

## 4. One model, three outputs: BGE-M3

BGE-M3 ([Chen et al., 2024](https://arxiv.org/abs/2402.03216)) produces a dense vector, sparse lexical weights and ColBERT-style multi-vectors from **one forward pass**, across 100+ languages and up to 8,192 tokens. The three scores are trained together with self-knowledge distillation (the combined score teaches each head). In production you can index dense + sparse for hybrid first-stage retrieval and use the multi-vector output to rerank the top candidates.

## 5. Cross-encoders, for completeness

A cross-encoder concatenates query and document and runs full attention over both, outputting one relevance score. It sees every interaction between every pair of tokens, so it is the most accurate, and it cannot precompute anything, so it is only usable on a shortlist. Modern rerankers range from small BERT-style models to LLM-based rerankers (Qwen3 ships rerankers alongside its embedders). Training them is covered in Hugging Face's [reranker training guide](https://huggingface.co/blog/train-reranker); using them in a pipeline in [09](09-embeddings-in-rag.md) and [09-rag/02](../../09-rag/02-building-the-pipeline.md).

## 6. Choosing

| Your problem | Reach for |
|--------------|-----------|
| General semantic search, tight budget | Single-vector dense + BM25 hybrid + reranker |
| Many exact identifiers, codes, names | Add learned sparse (or BM25) to the dense retriever |
| Long, multi-topic passages; precise queries | Late interaction, at least as a reranker |
| Out-of-domain or shifting data, no fine-tuning budget | Late interaction or a reranker; both generalize better than single vectors |
| Scanned PDFs, slides, charts | ColPali-style visual late interaction ([06](06-multimodal-embeddings.md)) |
| Index size is the binding constraint | Single vector with Matryoshka and quantization ([03](03-matryoshka-and-quantization.md)), MUVERA for multi-vector |

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Stanford XCS224U: NLU I Information Retrieval, Part 4: Neural IR I Spring 2023](https://www.youtube.com/watch?v=EDVqG86AT0Q) | Stanford Online | 22:55 | Christopher Potts on cross-encoders, the shared contrastive loss, ColBERT's soft alignment, PLAID's centroid ranking and SPLADE |
| [Beyond Dense Embeddings: Exploring Colbert, SPLADE, & Advanced Retrieval Techniques \| Office Hours](https://www.youtube.com/watch?v=0fackgiKTiA) | Jason Liu | 25:31 | Ben Clavié (Answer.AI) on where single vectors fail, why multi-vector helps, and ColPali |
| [Ep. 8 — ColBERT + ColBERTv2: late interaction at a reasonable inference cost](https://www.youtube.com/watch?v=1hDK7gZbJqQ) | Zeta Alpha | 57:23 | A paper discussion of both ColBERT papers: MaxSim, compression and denoised supervision |

## Key resources

- ⭐ Khattab & Zaharia, [ColBERT](https://arxiv.org/abs/2004.12832) (2020); Santhanam et al., [ColBERTv2](https://arxiv.org/abs/2112.01488) (2021)
- ⭐ Formal et al., [SPLADE](https://arxiv.org/abs/2107.05720) (2021) and [SPLADE v2](https://arxiv.org/abs/2109.10086) (2021); Lassance et al., [SPLADE-v3](https://arxiv.org/abs/2403.06789) (2024)
- Santhanam et al., [PLAID](https://arxiv.org/abs/2205.09707) (2022); Dhulipala et al., [MUVERA](https://arxiv.org/abs/2405.19504) (2024)
- Chen et al., [BGE M3-Embedding](https://arxiv.org/abs/2402.03216) (2024)
- Thakur et al., [BEIR](https://arxiv.org/abs/2104.08663) (2021): the benchmark that showed late interaction and reranking generalize best
- Code: [ColBERT](https://github.com/stanford-futuredata/ColBERT), [PyLate](https://github.com/lightonai/pylate), [SPLADE](https://github.com/naver/splade)

## Check yourself

1. Write the ColBERT score. Why can documents still be encoded offline?
2. Why does MaxSim handle multi-topic documents better than one mean-pooled vector?
3. Estimate the index size of a naive ColBERT index for 10M passages of 200 tokens at 128 dimensions in float16. How does ColBERTv2 shrink it?
4. Write SPLADE's term weight and the FLOPS regularizer. What does each part (ReLU, log, max, FLOPS) do?
5. A user searches for an error code `E-4412`. Which retrievers in this chapter are likely to find it, and which are not?
6. When would you use ColBERT as a reranker rather than as a first-stage retriever?
