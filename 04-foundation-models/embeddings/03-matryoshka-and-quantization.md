# Making Embeddings Small: Matryoshka and Quantization

> At scale, the cost of embeddings is not computing them; it is **storing and searching them**. A hundred million 1,024-dimensional float32 vectors take 410 GB before any index overhead, and vector search is memory-bandwidth-bound, so every byte per vector costs both RAM and latency. Two techniques cut that by 4–100× with surprisingly little quality loss: **Matryoshka** training (fewer dimensions) and **quantization** (fewer bits per dimension). They combine, and a cheap rescoring step recovers most of what they lose.

Run alongside: [`code/26_embeddings_from_scratch.py`](../../code/26_embeddings_from_scratch.py) parts 6, 7 and 13.

## 1. Where the bytes go

Storage is $N \times d \times \text{bytes per dimension}$, before the ANN index adds its own overhead (HNSW graph links, replicas). From `code/26` part 13, for 100M chunks:

| Representation | Bytes per vector | Index size |
|----------------|-----------------:|-----------:|
| 1024-d float32 | 4,096 | 409.6 GB |
| 1024-d int8 | 1,024 | 102.4 GB |
| 1024-d binary | 128 | 12.8 GB |
| 256-d float32 (Matryoshka) | 1,024 | 102.4 GB |
| 256-d binary | 32 | 3.2 GB |

The difference between the first and last rows is the difference between a cluster of large-memory machines and one laptop.

## 2. Matryoshka Representation Learning

Truncating an ordinary embedding (keeping the first 64 of 768 numbers) destroys it, because training spread the information over all dimensions. **Matryoshka Representation Learning** (MRL, [Kusupati et al., 2022](https://arxiv.org/abs/2205.13147)) trains the model so that every prefix is itself a good embedding, like nested Russian dolls. The loss is the sum of the usual contrastive loss computed on several nested prefixes:

```math
\mathcal{L}_{\text{MRL}} = \sum_{m \in \mathcal{M}} c_m \, \mathcal{L}\big(q_{1:m},\, d_{1:m}\big), \qquad \mathcal{M} = \{64, 128, 256, 512, 768, \dots\}
```

where $q_{1:m}$ is the first $m$ dimensions, re-normalized. The weights $c_m$ are usually equal. The extra cost is a few small matrix multiplies per batch; inference cost is zero.

```mermaid
flowchart LR
    E["full embedding: 1024 dims"] --> P1["first 512<br/>(still a good embedding)"]
    P1 --> P2["first 256"]
    P2 --> P3["first 128"]
    P3 --> P4["first 64"]
    subgraph USE["Re-normalize the prefix, then use it"]
        direction TB
        U1["shortlist with 64-256 dims"]
        U2["rerank the shortlist with all 1024"]
    end
    P4 -.-> U1
    E -.-> U2
```

`code/26` part 6 trains the same toy encoder with and without the Matryoshka loss and evaluates recall@1 using only a prefix:

| Dimensions kept | Plain model | Matryoshka |
|----------------:|------------:|-----------:|
| 8 | 6.4% | 19.8% |
| 16 | 27.8% | 55.0% |
| 32 | 66.0% | 82.4% |
| 64 (full) | 89.6% | 91.0% |

The plain model collapses as you truncate; the Matryoshka model degrades gracefully and loses nothing at full size. The MRL paper reports up to 14× smaller embeddings at the same accuracy on ImageNet classification and up to 14× real-world speedups for retrieval.

**Using it.** Most current embedding APIs and many open models are trained this way and let you request a shorter vector: OpenAI's text-embedding-3 models take a `dimensions` parameter; Gemini Embedding, Qwen3-Embedding, EmbeddingGemma, Nomic Embed and Jina's models support truncation. The pattern that gets the most from it is **adaptive retrieval** (also called funnel search): search the whole corpus with a short prefix, then re-score a few hundred candidates with the full vector. Always re-normalize after truncating, and only truncate models whose card says they were trained with MRL.

## 3. Scalar quantization (int8)

Map each float dimension to one of 256 integer levels. Because embedding values are not uniformly spread, calibrate a range per dimension on a sample of your corpus:

```math
q_i = \operatorname{round}\!\left(\frac{x_i - \text{lo}_i}{\text{hi}_i - \text{lo}_i} \cdot 255\right), \qquad \hat{x}_i = \text{lo}_i + q_i \cdot \frac{\text{hi}_i - \text{lo}_i}{255}
```

with $\text{lo}_i, \text{hi}_i$ taken as the min and max (or robust percentiles) of dimension $i$. That is 4× smaller, and in practice almost free: in `code/26` part 7, recall is unchanged (89.6% → 89.6%). Vector databases and libraries (FAISS, Qdrant, Weaviate, Elasticsearch, pgvector, USearch) implement it natively, often with SIMD integer dot products that are also faster. In Hugging Face's [embedding quantization](https://huggingface.co/blog/embedding-quantization) benchmarks, int8 exact search averaged a 3.66× speedup over float32 on CPU.

## 4. Binary quantization

Keep one bit per dimension, the sign:

```math
b_i = \begin{cases} 1 & x_i > 0 \\ 0 & x_i \le 0 \end{cases}
```

Compare binary vectors with the **Hamming distance**, the number of differing bits, computed with an XOR and a popcount: a couple of CPU instructions per 64 dimensions. That is 32× smaller than float32, and the same benchmark measured about 25× faster exact search on average.

Why throwing away everything but the sign works at all: for a random hyperplane through the origin, the probability that two vectors land on different sides is $\theta / \pi$, where $\theta$ is the angle between them. So the fraction of mismatched bits estimates the angle, $\cos\theta \approx \cos(\pi \cdot \text{mismatch fraction})$ (the SimHash idea; `code/26` part 7 checks it). With 1,024 dimensions you have 1,024 such votes. With few dimensions the estimate is coarse.

### Rescoring recovers most of the loss

Binary search is excellent at finding a **shortlist** that contains the right answer, and worse at ordering it. So retrieve $m \times k$ candidates by Hamming distance (a "rescore multiplier" $m$ of 4–10), then re-score only those with more precise vectors. This idea goes back to the Binary Passage Retriever ([Yamada et al., 2021](https://arxiv.org/abs/2106.00882)).

```mermaid
flowchart LR
    Q["query"] --> QE["embed (float32)"]
    QE --> QB["binarize"]
    QB --> HS["Hamming search over<br/>binary index in RAM<br/>(32x smaller)"]
    HS --> C["top m x k candidates"]
    C --> RS["rescore with float query x<br/>int8 (or float) doc vectors<br/>loaded from disk"]
    QE --> RS
    RS --> TOP["top k"]
```

From `code/26` part 7 (a 64-dimensional toy model, so only 64 bits, which is harsh):

| Representation | Bytes in RAM per vector | recall@1 | recall@10 |
|----------------|------------------------:|---------:|----------:|
| float32 | 256 | 89.6% | 100.0% |
| int8 | 64 | 89.6% | 100.0% |
| binary, Hamming distance | 8 | 51.4% | 89.6% |
| binary top-100, rescored with float query × binary docs | 8 | 73.0% | 98.4% |
| binary top-100, rescored with int8 docs from disk | 8 (+64 on disk) | 89.0% | 99.0% |

Real models have 768–4,096 dimensions, so binary alone keeps much more. Hugging Face's benchmark on a 1,024-dimensional model: binary retained 92.5% of retrieval performance, and rescoring with the float query lifted it to about 96%.

## 5. Beyond one bit: smarter quantizers

| Method | Idea | Where |
|--------|------|-------|
| **Product quantization (PQ)** | Split the vector into sub-vectors and replace each by the nearest of 256 learned centroids: one byte per sub-vector. Distances come from lookup tables | FAISS IVF-PQ, most billion-scale systems ([09-rag/01](../../09-rag/01-retrieval-fundamentals.md#4-approximate-nearest-neighbor-ann-search)) |
| **RaBitQ** ([Gao & Long, 2024](https://arxiv.org/abs/2405.12497)) | Randomly rotate, then 1-bit quantize with stored correction factors; comes with an error bound on the estimated distance | Inspired Elasticsearch's "Better Binary Quantization" (BBQ, see the talk below) |
| **Quantization-aware training** | Train the model so its outputs survive int8 or binary quantization | Embedding APIs that return `int8`/`binary` output types (Cohere, Voyage); EmbeddingGemma reports its lead holds after quantizing weights or truncating outputs |
| **Matryoshka + binary** | Truncate and binarize: two multiplicative savings | 256-d binary = 32 bytes per vector (table above) |

## 6. Choosing a compression recipe

| Situation | Recipe |
|-----------|--------|
| < ~10M vectors, latency matters, RAM is fine | float32 or int8 HNSW; do nothing clever |
| Tens to hundreds of millions | int8 in RAM, or binary in RAM + int8 rescoring from disk |
| Billions, or edge devices | Matryoshka truncation + binary or PQ, with a rescoring stage |
| You need maximum recall at the top | Keep a full-precision copy for rescoring, and add a cross-encoder reranker ([09](09-embeddings-in-rag.md)) |
| Exact-recall evaluation | Measure recall@k of the compressed index against exact float search on *your* queries before shipping |

Compression changes results, so treat it like a model change: version the index with its quantization settings and compare on your eval set ([07](07-benchmarking-and-mteb.md)).

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Better Binary Quantization (BBQ): From Bytes to BBQ, The Secret to Better Vector Search by Ben Trent](https://www.youtube.com/watch?v=04NzMt2Nigc) | Official Elastic Community | 27:57 | Why naive binary quantization fails, and how rotation and correction terms make 1-bit vectors match higher precision |
| [Improving RAG Retrieval by 60% with Fine-Tuned Embeddings](https://www.youtube.com/watch?v=v28Pu7hsJ0s) | Adam Lucek | 30:12 | Fine-tuning ModernBERT on legal data with a Matryoshka loss, then comparing truncated dimensions |

## Key resources

- ⭐ Kusupati et al., [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) (2022)
- ⭐ Shakir, Aarsen and Lee, [Binary and Scalar Embedding Quantization for Significantly Faster & Cheaper Retrieval](https://huggingface.co/blog/embedding-quantization) (Hugging Face, 2024)
- Yamada et al., [Efficient Passage Retrieval with Hashing for Open-domain Question Answering](https://arxiv.org/abs/2106.00882) (binary + rescoring, 2021)
- Gao & Long, [RaBitQ](https://arxiv.org/abs/2405.12497) (2024)
- [Introduction to Matryoshka Embedding Models](https://huggingface.co/blog/matryoshka) (Hugging Face) and the [Sentence Transformers Matryoshka training example](https://sbert.net/examples/sentence_transformer/training/matryoshka/README.html)

## Check yourself

1. Compute the RAM for 50M vectors at 768 dimensions in float32, int8 and binary.
2. Why does truncating an ordinary embedding fail while truncating a Matryoshka embedding works? Write the MRL loss.
3. Why must you re-normalize a truncated embedding before using cosine similarity?
4. Explain why the fraction of matching sign bits estimates the angle between two vectors.
5. Design a binary-plus-rescoring pipeline for 1B documents. What lives in RAM, what on disk, and what are the knobs?
6. You quantized your index and offline recall@10 dropped 0.5 points. What would you measure before deciding whether that matters?
