# Embedding Models

An **embedding model** maps text (or images, code, audio, video) to a fixed-size vector such that **semantic similarity becomes geometric proximity**. Embeddings are the backbone of semantic search, RAG, recommendation, clustering, deduplication, classification and agent memory. This page is the overview and map; the nine-chapter deep dive in [`embeddings/`](embeddings/) covers each topic in full, with the math, diagrams, videos, papers and a runnable script.

## The ten-minute version

**1. Bi-encoders embed; cross-encoders judge.**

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

The standard pipeline uses both: retrieve broadly with a bi-encoder (plus BM25), then rerank with a cross-encoder ([09-rag](../09-rag/)). Between the two sit **late-interaction** models (ColBERT: one vector per token) and **learned sparse** models (SPLADE: one weight per vocabulary term).

**2. Normalize, then the dot product is the cosine.** For unit vectors $\lVert a - b\rVert^2 = 2 - 2\cos(a, b)$, so cosine, dot product and L2 rank identically. Use the similarity the model was trained with. Raw language-model vectors are **anisotropic** (crowded into a cone); contrastive training spreads them out. A single vector also has a hard capacity limit on which top-$k$ sets it can return.

**3. Training is contrastive.** Pick the true document among many negatives with **InfoNCE**, a softmax cross-entropy over candidates ([00-math/04](../00-math/04-information-theory.md)):

```math
\mathcal{L} = -\log\frac{\exp(\cos(q, d^+)/\tau)}{\exp(\cos(q, d^+)/\tau) + \sum_j \exp(\cos(q, d^-_j)/\tau)}
```

Other items in the batch are free negatives (bigger batches are better); **hard negatives** teach fine distinctions but must be filtered, because many are unlabeled positives. Modern models add weakly supervised pretraining on hundreds of millions of pairs, synthetic data from LLMs, distillation from rerankers and model merging.

**4. Make vectors small.** **Matryoshka** training makes every prefix of the vector a usable embedding; **int8** quantization is nearly free; **binary** quantization is 32× smaller and recovers most of its loss when a shortlist is rescored.

**5. The model landscape.** Instruction-tuned embedders take a task description; LLM-based embedders (decoder LLMs retrained as encoders) lead the leaderboards; long-context encoders read 8K–32K tokens, and late chunking lets chunks remember their document. CLIP-style models put images and text in one space; ColPali embeds document page images directly.

**6. Benchmarks shortlist, your eval decides.** MTEB is the standard leaderboard, but contamination, averaging, small test sets and task mismatch make small gaps meaningless. Build a 200–500-query eval from your own data.

**7. Operate it like a database schema.** Changing the model, prefix, dimension or quantization means re-embedding everything. Version the config with the index, and protect embeddings like the text they came from: they can be inverted.

## The deep dive

```mermaid
flowchart LR
    G["01 Geometry<br/>similarity, anisotropy,<br/>pooling, limits"] --> C["02 Contrastive training<br/>InfoNCE, negatives,<br/>pipeline"]
    C --> M["03 Small vectors<br/>Matryoshka,<br/>int8, binary"]
    C --> L["04 Modern embedders<br/>instructions, LLM-based,<br/>long context"]
    C --> B["05 Beyond one vector<br/>ColBERT, SPLADE"]
    C --> MM["06 Multimodal<br/>CLIP, SigLIP, ColPali"]
    M & L & B & MM --> E["07 Benchmarking<br/>MTEB and its pitfalls"]
    E --> S["08 Choose, fine-tune,<br/>serve, cost"]
    S --> R["09 Embeddings in RAG"]
    R --> RAG["09-rag module"]
```

| # | Chapter | What you learn |
|---|---------|----------------|
| 1 | [The Geometry of Embeddings](embeddings/01-geometry-and-similarity.md) | Cosine vs dot product vs L2, normalization, high-dimensional geometry, pooling, anisotropy and whitening, alignment and uniformity, the single-vector capacity limit (LIMIT) |
| 2 | [Contrastive Training](embeddings/02-contrastive-training.md) | InfoNCE and its gradient, temperature, in-batch negatives and batch size, GradCache, hard negatives and false negatives, distillation, the multi-stage training pipeline |
| 3 | [Matryoshka and Quantization](embeddings/03-matryoshka-and-quantization.md) | Where the bytes go, Matryoshka training and adaptive retrieval, int8 and binary quantization, rescoring, PQ and RaBitQ |
| 4 | [Instruction-Tuned, LLM-Based and Long-Context Embedders](embeddings/04-instruction-llm-and-long-context.md) | Asymmetric tasks and prefixes, turning decoder LLMs into encoders, the 2025–2026 model landscape, long-context encoders, late chunking and contextual chunk embeddings |
| 5 | [Late Interaction and Learned Sparse](embeddings/05-late-interaction-and-sparse.md) | ColBERT's MaxSim, ColBERTv2 compression, PLAID, MUVERA, SPLADE and the FLOPS regularizer, BGE-M3, choosing among them |
| 6 | [Multimodal Embeddings](embeddings/06-multimodal-embeddings.md) | CLIP's symmetric loss and zero-shot classification, SigLIP, the modality gap, CLIP's weaknesses, ColPali for documents, natively multimodal embedders |
| 7 | [Benchmarking and MTEB](embeddings/07-benchmarking-and-mteb.md) | MTEB, MMTEB, BEIR and specialized benchmarks, retrieval metrics, contamination, the winner's curse, blind spots, building your own eval |
| 8 | [Choosing, Fine-Tuning and Serving](embeddings/08-choosing-fine-tuning-and-serving.md) | A selection framework, when and how to fine-tune (with and without labels), serving at throughput, the real bill, index versioning and migration, privacy |
| 9 | [Embeddings in RAG](embeddings/09-embeddings-in-rag.md) | How embedders interact with chunking, queries, hybrid search and reranking; why thresholds fail; failure modes; agents; a checklist |

## Hands-on

[`code/26_embeddings_from_scratch.py`](../code/26_embeddings_from_scratch.py) builds everything above in NumPy, with every gradient derived by hand and checked by asserts, in about 40 seconds. In a toy world where queries use synonyms of the words in documents:

| Part | You see |
|------|---------|
| 1–2 | Cosine = dot = L2 ranking on unit vectors; a long generic vector wins 66/100 queries under raw dot product and 0 under cosine; whitening takes anisotropic vectors from 15.7% to 95.8% recall@1 |
| 3–5 | A bi-encoder trained with InfoNCE reaches 89.6% recall@1 where BM25 gets 18.8%; temperature and negatives sweeps; naive hard negatives (27.5% secretly relevant) make it worse, filtered ones better |
| 6–7 | Matryoshka keeps 55% recall@1 at 16 dims where the plain model has 28%; int8 is free; binary + rescoring recovers 89.0% from 51.4% |
| 8–10 | MaxSim beats one vector on multi-topic documents (54.6% vs 30.0%); SPLADE-shaped expansion beats BM25 (96.3% vs 18.8%); a tiny CLIP classifies zero-shot at 99.8% |
| 11–13 | nDCG/MRR checked by hand; the winner's curse inflates a leaderboard winner by 12 points; free embeddings run out of room in low dimensions; the storage bill at 100M chunks |

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| [Text embeddings & semantic search](https://www.youtube.com/watch?v=OATCgQtNX2o) | Hugging Face | 3:30 | What an embedding model produces and how search uses it |
| [Vector databases are so hot right now. WTF are they?](https://www.youtube.com/watch?v=klTvEwg3oJ4) | Fireship | 3:21 | The fast version of vector search |
| ⭐ [Fine-tune High Performance Sentence Transformers (with Multiple Negatives Ranking)](https://www.youtube.com/watch?v=or5ew7dqA-c) | James Briggs | 36:52 | How contrastive training with in-batch negatives produces modern sentence embedders |
| [Stanford XCS224U: NLU I Information Retrieval, Part 4: Neural IR I Spring 2023](https://www.youtube.com/watch?v=EDVqG86AT0Q) | Stanford Online | 22:55 | Cross-encoders, bi-encoders, ColBERT and SPLADE in one lecture |

Each chapter has its own list; all of them are collected in [VIDEOS.md](../VIDEOS.md#04--foundation-models).

## Key resources

- ⭐ Reimers & Gurevych, [Sentence-BERT](https://arxiv.org/abs/1908.10084) (2019)
- ⭐ Karpukhin et al., [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906) (2020)
- ⭐ Wang et al., [E5: Text Embeddings by Weakly-Supervised Contrastive Pre-training](https://arxiv.org/abs/2212.03533) (2022)
- Muennighoff et al., [MTEB: Massive Text Embedding Benchmark](https://arxiv.org/abs/2210.07316) (2022) and [leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
- Kusupati et al., [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) (2022)
- Khattab & Zaharia, [ColBERT](https://arxiv.org/abs/2004.12832) (2020); Formal et al., [SPLADE](https://arxiv.org/abs/2107.05720) (2021)
- Wang et al., [Improving Text Embeddings with Large Language Models](https://arxiv.org/abs/2401.00368) (2023)
- Weller et al., [On the Theoretical Limitations of Embedding-Based Retrieval](https://arxiv.org/abs/2508.21038) (2025)
- [Sentence Transformers documentation](https://www.sbert.net/)

## Check yourself

1. Why can't you use a cross-encoder for first-stage retrieval over 10M documents?
2. Write the InfoNCE loss and explain the role of in-batch and hard negatives.
3. What does Matryoshka training enable, and when would you use it?
4. When would ColBERT or SPLADE beat a single-vector dense embedding?
5. What breaks if you swap your embedding model without re-indexing?
6. Your top MTEB model loses to a smaller one on your own eval. Give three reasons that can happen.
