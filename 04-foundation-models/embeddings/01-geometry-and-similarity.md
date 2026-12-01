# The Geometry of Embeddings

> An embedding model is a function $f: \text{text} \to \mathbb{R}^d$ trained so that **meaning becomes position**: texts that mean similar things land close together, unrelated texts land far apart. Everything else in this series (training, compression, evaluation, serving) is about making that geometry good, cheap and trustworthy. This chapter covers the geometry itself: the similarity measures, what high-dimensional space does to them, how a sequence becomes one vector, why raw transformer vectors crowd into a narrow cone, and the hard limit on what any single vector can represent.

Run alongside: [`code/26_embeddings_from_scratch.py`](../../code/26_embeddings_from_scratch.py) parts 1, 2 and 12.

## 1. From words to vectors

The idea is old: *you shall know a word by the company it keeps*. If two words appear in the same contexts, they probably mean similar things, so a model that predicts contexts will place them near each other.

- **word2vec** ([Mikolov et al., 2013](https://arxiv.org/abs/1301.3781)) learned one static vector per word by predicting neighbors. Directions carried meaning (the famous king − man + woman ≈ queen), but "bank" had one vector for rivers and money.
- **Contextual representations** (ELMo, BERT, GPT) give each token a different vector in each sentence. They are not, out of the box, good sentence embeddings (section 5).
- **Sentence embedding models** (Sentence-BERT onwards, [02](02-contrastive-training.md)) are trained specifically so that one vector per text is useful for similarity and search.

```mermaid
flowchart LR
    T["text: 'how do I reset my router?'"] --> TOK["tokenizer<br/>(subword ids)"]
    TOK --> ENC["transformer encoder<br/>one vector per token"]
    ENC --> POOL["pooling<br/>(mean, CLS, last token,<br/>latent attention)"]
    POOL --> NORM["L2 normalize<br/>(unit length)"]
    NORM --> V["embedding v in R^d<br/>(d = 256 ... 4096)"]
```

## 2. Three similarity measures, one ranking

For vectors $a, b \in \mathbb{R}^d$:

| Measure | Formula | Notes |
|---------|---------|-------|
| Dot product | $a \cdot b = \sum_i a_i b_i$ | Depends on direction **and** length |
| Cosine similarity | $\cos(a, b) = \dfrac{a \cdot b}{\lVert a \rVert \lVert b \rVert}$ | Direction only, in $[-1, 1]$ |
| Euclidean (L2) distance | $\lVert a - b \rVert$ | Smaller is closer |

For **unit vectors** the three agree. Expanding the squared distance:

```math
\lVert a - b \rVert^2 = \lVert a \rVert^2 + \lVert b \rVert^2 - 2\,a\cdot b = 2 - 2\cos(a, b) \qquad (\lVert a \rVert = \lVert b \rVert = 1)
```

so ranking by cosine, by dot product and by L2 distance gives exactly the same order. This is why the standard advice is **normalize once, then use the dot product**: it is the cheapest operation, and it is what maximum-inner-product (MIPS) and ANN indexes are optimized for ([09-rag/01](../../09-rag/01-retrieval-fundamentals.md#4-approximate-nearest-neighbor-ann-search)). `code/26` part 1 checks the identity and that the three rankings are identical.

**When the dot product is not the same as cosine.** If vectors are not normalized, length becomes part of the score. Some models are deliberately trained with an unnormalized dot product so the norm can encode something (confidence, popularity, how much a passage "says"). The risk is the reverse: a long, generic vector becomes a **hub** that is near everything. In `code/26` part 1, one generic document with three times the norm is the top hit for 66 of 100 queries under raw dot product and for 0 of 100 under cosine.

> **Rule:** use the similarity the model was trained with. The model card says which. If it says cosine, normalize at write time and at query time, and never mix normalized and unnormalized vectors in one index.

Cosine is a convention, not a law of nature. [Steck et al. (2024)](https://arxiv.org/abs/2403.05440) show that for some regularized linear models the cosine between learned embeddings can be arbitrary, because the training objective never pinned down the scale of individual dimensions. For trained neural embedders the practical lesson is the same: cosine is meaningful only because the training loss made it meaningful ([02](02-contrastive-training.md)).

## 3. High-dimensional space is roomy and strange

Two facts about $\mathbb{R}^d$ with large $d$ shape everything:

1. **Random directions are nearly orthogonal.** The cosine between two random unit vectors has mean 0 and standard deviation $1/\sqrt{d}$. At $d = 1024$ that is about 0.03 (`code/26` part 1 measures 0.355, 0.126 and 0.031 for $d$ = 8, 64, 1024). So there is room for a huge number of almost-independent directions, which is why a 1,024-number vector can separate millions of documents.
2. **Scores are not calibrated.** Because most of the space is "orthogonal", a cosine of 0.3 can be very similar for one model and noise for another. Absolute thresholds ("return results above 0.8") do not transfer between models, and often not between query types within one model. Rank, or calibrate on labeled data ([09](09-embeddings-in-rag.md)).

A related effect is **hubness**: in high dimensions a few points end up among the nearest neighbors of a disproportionate number of other points. Hubs show up as the same generic chunk ("Table of contents", a boilerplate disclaimer) appearing in the top results of unrelated queries. Normalization, centering and deduplicating boilerplate chunks all help.

## 4. Pooling: from many token vectors to one

A transformer returns one vector per token. Pooling turns them into one:

| Pooling | How | Used by |
|---------|-----|---------|
| **[CLS] token** | Take the first token's vector | BERT-style models (DPR, BGE) |
| **Mean pooling** | Average token vectors, masking padding: $v = \frac{1}{\sum_t m_t}\sum_t m_t h_t$ | Sentence-BERT, E5, GTE, most encoders |
| **Last-token (EOS) pooling** | Take the final token, the only one that has seen the whole input under causal attention | Decoder-based embedders (E5-Mistral, Qwen3-Embedding) |
| **Weighted mean** | Later tokens weighted more (they have seen more context) | SGPT ([Muennighoff, 2022](https://arxiv.org/abs/2202.08904)) |
| **Latent attention** | A small trainable attention layer pools the token vectors | NV-Embed ([Lee et al., 2024](https://arxiv.org/abs/2405.17428)) |
| **None (multi-vector)** | Keep every token vector | ColBERT, ColPali ([05](05-late-interaction-and-sparse.md)) |

Pooling is part of the model. Using mean pooling on a model trained with CLS pooling (or forgetting to mask padding) silently degrades quality, which is a common bug in hand-rolled inference code. Libraries like Sentence Transformers store the pooling config with the model for this reason.

## 5. Anisotropy: when every cosine is high

Take a pretrained BERT or GPT-2, mean-pool its hidden states, and compare random sentences: the cosines come out high for almost every pair. [Ethayarajh (2019)](https://arxiv.org/abs/1909.00512) showed that contextual representations are **anisotropic** in every layer: they occupy a narrow cone instead of spreading over the sphere, and the effect grows in upper layers.

```mermaid
flowchart LR
    subgraph ANISO["Anisotropic (raw LM states)"]
        direction TB
        A1["all vectors share a big<br/>common direction"] --> A2["random pairs: cos ~ 0.6-0.99"]
        A2 --> A3["a few rogue dimensions<br/>dominate the dot product"]
    end
    subgraph ISO["Isotropic (what retrieval wants)"]
        direction TB
        I1["vectors spread over<br/>the sphere"] --> I2["random pairs: cos ~ 0"]
        I2 --> I3["similarity driven by<br/>meaningful directions"]
    end
    ANISO -->|"center, whiten,<br/>or contrastive training"| ISO
```

Why it hurts:
- **A shared offset** compresses all cosines into a small band near 1, so differences in meaning become tiny differences in score, and thresholds become fragile.
- **Rogue dimensions** ([Timkey & van Schijndel, 2021](https://arxiv.org/abs/2109.04404)): a handful of dimensions with huge variance dominate cosine similarity even though they carry little meaning.
- **Frequency bias**: [Li et al. (2020)](https://arxiv.org/abs/2011.05864) found BERT's sentence embedding space is shaped by word frequency, which pollutes similarity.

Fixes, from cheapest to best:

| Fix | What it does | Source |
|-----|--------------|--------|
| **Mean-centering** | Subtract the corpus mean vector | Removes the shared offset |
| **Whitening** | Center, then multiply by $\Sigma^{-1/2}$ so the covariance becomes the identity (optionally keeping only the top-$k$ components, which also shrinks the vectors) | [Su et al., 2021](https://arxiv.org/abs/2103.15316); BERT-flow ([Li et al., 2020](https://arxiv.org/abs/2011.05864)) uses a normalizing flow for the same goal |
| **Contrastive training** | Push unrelated texts apart, which directly optimizes uniformity on the sphere | [Wang & Isola, 2020](https://arxiv.org/abs/2005.10242); SimCSE ([Gao et al., 2021](https://arxiv.org/abs/2104.08821)) shows it regularizes the anisotropic space |

`code/26` part 2 builds anisotropic vectors on purpose: a large shared offset plus two "rogue" dimensions holding 71% of the variance and no meaning.

| Vectors | Mean cosine of random pairs | recall@1 |
|---------|----------------------------:|---------:|
| Raw | 0.654 | 15.7% |
| Mean-centered | −0.002 | 18.7% |
| Centered + whitened | −0.002 | 95.8% |

Centering fixes the spread of scores but not retrieval; whitening tames the rogue dimensions, and that is what restores retrieval. (Whitening uses the eigendecomposition of the covariance matrix, the same machinery as PCA in [00-math/06](../../00-math/06-eigenvectors-and-the-svd.md).)

**Wang & Isola's two properties** are the cleanest way to think about a good embedding space:
- **Alignment**: positive pairs are close, $\mathbb{E}\,\lVert f(x) - f(x^+) \rVert^2$ is small.
- **Uniformity**: embeddings spread evenly over the sphere, $\log \mathbb{E}\, e^{-2\lVert f(x) - f(y) \rVert^2}$ is small.

The contrastive loss in [02](02-contrastive-training.md) optimizes both at once. Modern trained embedders are far more isotropic than raw LM states, but not perfectly: some models deliberately trained with a very low temperature produce scores packed into a band (the E5 model cards, for example, note that their cosine scores typically fall between about 0.7 and 1.0). The ranking is still good; only the absolute numbers look odd.

## 6. What one vector cannot do

A single $d$-dimensional vector per document is a strong compression, and there is a hard limit to it. [Weller et al. (2025)](https://arxiv.org/abs/2508.21038) connect retrieval to the **sign-rank** of the query–document relevance matrix: the number of distinct top-$k$ sets that *any* $d$-dimensional embedding can return is bounded by $d$. They show this bites even when the vectors are optimized directly on the test set (no encoder at all, "free embeddings"), and build the **LIMIT** dataset of very simple queries ("who likes X?") on which strong single-vector models still fail.

`code/26` part 12 reproduces the free-embedding experiment at toy scale: for $n$ documents, create one query for every pair and ask whether some arrangement of vectors puts exactly that pair in each query's top 2.

| Dimensions $d$ | Largest $n$ the optimizer solves | Pair-queries |
|---------------:|--------------------------------:|-------------:|
| 2 | 4 | 6 |
| 3 | 5 | 10 |
| 4 | 9 | 36 |

The capacity grows with $d$, but it is finite. Real models have hundreds or thousands of dimensions, and also millions of documents and an open-ended set of queries, so the limit appears when queries combine documents in many different ways (all pairs of items, arbitrary boolean filters, "documents that mention both A and B"). What escapes it:
- **Multi-vector** representations (ColBERT) and **sparse** representations, whose effective dimension is the vocabulary size ([05](05-late-interaction-and-sparse.md)); the LIMIT paper reports both do far better than single-vector models.
- **Cross-encoder rerankers**, which do not embed at all.
- **Structured filters** for the parts of a query that are really database predicates (dates, authors, prices).

## 7. Summary

| Concept | Remember |
|---------|----------|
| Similarity | Normalize, then dot product = cosine = L2 ranking. Use what the model was trained with |
| High dimensions | Random cosines ≈ 0 ± $1/\sqrt{d}$; scores are not calibrated across models |
| Pooling | Part of the model; mismatch is a silent bug |
| Anisotropy | Raw LM vectors live in a cone; contrastive training (or whitening) spreads them out |
| Limits | One vector cannot represent every top-$k$ combination; use multi-vector, sparse, rerankers or filters when queries combine documents |

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Transformers, the tech behind LLMs \| Deep Learning Chapter 5](https://www.youtube.com/watch?v=wjZofJX0v4M&t=747s) | 3Blue1Brown | 27:14 | Starts at the word-embeddings section (12:27): directions carry meaning, and dot products measure how aligned two vectors are |
| [Machine Learning Crash Course: Embeddings](https://www.youtube.com/watch?v=my5wFNQpFO0) | Google for Developers | 2:36 | Embeddings as learned low-dimensional representations, in two minutes |
| [Text embeddings & semantic search](https://www.youtube.com/watch?v=OATCgQtNX2o) | Hugging Face | 3:30 | What a sentence embedding model outputs and how pooling and cosine similarity turn it into search |
| [Limits of Embedding-Based Retrieval Explained](https://www.youtube.com/watch?v=G26OFafgcWs) | AI Research Roundup | 5:04 | A short walkthrough of the sign-rank argument and the LIMIT dataset |

## Key resources

- ⭐ Wang & Isola, [Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere](https://arxiv.org/abs/2005.10242) (2020)
- ⭐ Weller et al., [On the Theoretical Limitations of Embedding-Based Retrieval](https://arxiv.org/abs/2508.21038) (2025)
- Ethayarajh, [How Contextual are Contextualized Word Representations?](https://arxiv.org/abs/1909.00512) (2019)
- Li et al., [On the Sentence Embeddings from Pre-trained Language Models](https://arxiv.org/abs/2011.05864) (BERT-flow, 2020); Su et al., [Whitening Sentence Representations](https://arxiv.org/abs/2103.15316) (2021)
- Timkey & van Schijndel, [All Bark and No Bite: Rogue Dimensions in Transformer Language Models](https://arxiv.org/abs/2109.04404) (2021)
- Steck et al., [Is Cosine-Similarity of Embeddings Really About Similarity?](https://arxiv.org/abs/2403.05440) (2024)
- Mikolov et al., [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781) (word2vec, 2013)

## Check yourself

1. Prove that for unit vectors, ranking by L2 distance and by cosine similarity give the same order.
2. A model card says "use dot product, do not normalize". What could the vector norm be encoding, and what failure would you watch for?
3. Why does a cosine of 0.5 mean different things for two different embedding models?
4. You mean-pool a decoder-only LLM's hidden states under its causal mask. Why is that a poor sentence embedding, and what do decoder-based embedders do instead?
5. Raw BERT sentence vectors have an average pairwise cosine of 0.9. Name two causes and two fixes.
6. State the LIMIT result in one sentence. Which retrieval designs escape the limit, and why?
