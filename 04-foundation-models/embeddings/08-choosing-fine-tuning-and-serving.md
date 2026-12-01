# Choosing, Fine-Tuning and Serving an Embedding Model

> The practical chapter: how to pick a model for your data and constraints, when fine-tuning pays off and how to do it (including without labels), how to serve embeddings at high throughput, what the bill really consists of, and how to run an index in production without getting burned by model changes, silent truncation or privacy leaks.

Run alongside: [`code/26_embeddings_from_scratch.py`](../../code/26_embeddings_from_scratch.py) parts 5 (hard-negative mining) and 13 (cost).

## 1. What to decide on

| Factor | Question to answer | Why it matters |
|--------|-------------------|----------------|
| **Quality on your data** | Which model wins on *your* 200–500-query eval ([07](07-benchmarking-and-mteb.md))? | Leaderboards are a shortlist, not an answer |
| Languages and domain | Does it cover your languages, code, jargon? | Coverage gaps are the most common failure |
| Max input tokens | Longer than your chunks? What happens beyond the limit? | Text past the limit is silently dropped |
| Dimensions, Matryoshka, quantization | Can you truncate or quantize it safely? | Storage and RAM dominate cost at scale ([03](03-matryoshka-and-quantization.md)) |
| Latency and throughput | Query latency at p95? Corpus embedding time? | LLM-based embedders are 10–70× the compute of base encoders |
| API vs self-hosted | Data residency, privacy, volume, ops capacity | Same trade-off as LLMs ([04/04](../04-open-vs-closed-models.md)) |
| License | Commercial use? Training-data restrictions? | Some strong open models are non-commercial |
| **Stability** | Will this exact model exist and return identical vectors in two years? | Changing models means re-embedding everything |
| Price | Per million tokens (API) or GPU-hours (self-hosted) | Usually small next to storage; see section 5 |

```mermaid
flowchart TD
    START["new retrieval use case"] --> DATA{"can data leave<br/>your infrastructure?"}
    DATA -->|"no"| OPEN["open-weight models,<br/>self-hosted"]
    DATA -->|"yes"| BOTH["API and open models<br/>both on the table"]
    OPEN & BOTH --> SHORT["shortlist 3-5 models:<br/>leaderboard retrieval scores in your<br/>languages, size, license, max tokens"]
    SHORT --> EVAL["run your own eval<br/>with exact prefixes, dims,<br/>quantization"]
    EVAL --> GOOD{"good enough<br/>with hybrid + reranker?"}
    GOOD -->|"yes"| SHIP["ship the cheapest model<br/>that clears the bar"]
    GOOD -->|"no"| FT["fine-tune (section 3)<br/>or add late interaction"]
    FT --> EVAL
```

### The families, roughly

| Kind | Examples (late 2026) | Typical size and dims | When |
|------|---------------------|----------------------|------|
| **Hosted APIs** | OpenAI text-embedding-3, Gemini Embedding, Cohere Embed, Voyage, Mistral | n/a; 256–3,072 dims, most with Matryoshka | Fast start, no GPUs, strong multilingual quality |
| **Large open LLM-based** | Qwen3-Embedding (4B, 8B), NV-Embed, E5-Mistral, gte-Qwen | 4–8B; 2,560–4,096 dims | Top quality when you can afford the GPUs |
| **Mid-size open** | Qwen3-Embedding-0.6B, BGE-M3, multilingual-E5-large-instruct, Jina, Arctic-Embed 2.0, Nomic | 300M–600M; 768–1,024 dims | The default sweet spot for self-hosting |
| **Small and on-device** | EmbeddingGemma (300M), small BGE/E5/GTE variants, static embedding models | 20M–300M; 256–768 dims | Edge, browsers, CPUs, very high throughput |
| **Multi-vector and sparse** | ColBERTv2, Jina-ColBERT, SPLADE-v3, BGE-M3's extra heads | | Precision, rare terms, out-of-domain ([05](05-late-interaction-and-sparse.md)) |

Model names change fast; the decision process above does not. MMTEB's own finding is a useful prior: at release, the best *publicly available* model overall on its multilingual benchmark was a 560M-parameter model (multilingual-e5-large-instruct), although billion-parameter LLM embedders won on some languages and task types ([Enevoldsen et al., 2025](https://arxiv.org/abs/2502.13595)). Bigger is not automatically better for your task.

## 2. Should you fine-tune?

Fine-tune when evaluation shows a gap that cheaper fixes do not close:

| Try first (cheaper) | Then |
|---------------------|------|
| A different off-the-shelf model, correct prefixes | |
| Hybrid search with BM25 or SPLADE ([09-rag/01](../../09-rag/01-retrieval-fundamentals.md#3-hybrid-search)) | |
| A cross-encoder reranker on the top 50–200 | |
| Better chunking, contextual retrieval ([04](04-instruction-llm-and-long-context.md#4-chunks-that-remember-their-document)) | |
| Query rewriting / HyDE for hard queries ([09](09-embeddings-in-rag.md)) | **Fine-tune** the embedder (or the reranker) on your domain |

Fine-tuning pays off most for private vocabularies (internal product names, part numbers, legal or clinical language), a notion of relevance that differs from the web's (for example "same root cause" for support tickets), and low-resource languages. A few thousand good pairs often give large gains; a few hundred can help when combined with a strong base model and careful evaluation.

### Getting training data

| Source | How |
|--------|-----|
| Logs | Queries and the documents users clicked, accepted, cited or resolved tickets with |
| Structure | Title ↔ body, question ↔ accepted answer, ticket ↔ resolution article, code ↔ docstring |
| **Synthetic queries** | Ask an LLM to write realistic queries for each chunk. Promptagator ([Dai et al., 2022](https://arxiv.org/abs/2209.11755)) showed that 8 examples of the task are enough to generate data that beats retrievers trained on MS MARCO |
| **Pseudo-labeling** | GPL ([Wang et al., 2021](https://arxiv.org/abs/2112.07577)): generate queries, mine negatives, then label (query, positive, negative) margins with a cross-encoder and train with Margin-MSE. Up to 9.3 nDCG@10 points of domain adaptation with no human labels |
| **Hard negatives** | Mine with the base model, **filter false negatives** (positive-aware margin, or a cross-encoder) ([02](02-contrastive-training.md#5-hard-negatives-and-the-false-negative-trap)) |

Hold out a test set **before** generating any training data, deduplicate training data against it, and include general queries in the eval so you notice if the model forgets.

### A fine-tuning recipe (Sentence Transformers 6.x)

A minimal, standard recipe: in-batch negatives loss, wrapped in a Matryoshka loss, one mined hard negative per pair, no duplicate texts in a batch, evaluated on a held-out IR set. This sketch follows the 6.x API (older 3.x–5.x versions import losses and evaluators from `sentence_transformers.losses` and `sentence_transformers.evaluation`, which 6.x still accepts as deprecated aliases). It is not executed in this repo, so check it against the [training overview](https://sbert.net/docs/sentence_transformer/training_overview.html) for your installed version.

```python
from datasets import load_dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, mine_hard_negatives)
from sentence_transformers.base.sampler import BatchSamplers
from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
from sentence_transformers.sentence_transformer.losses import MatryoshkaLoss, MultipleNegativesRankingLoss

model = SentenceTransformer("BAAI/bge-base-en-v1.5")                 # any base embedder
pairs = load_dataset("json", data_files="train_pairs.jsonl", split="train")   # columns: anchor, positive

# One hard negative per pair, skipping candidates scoring within 5% of the positive (likely false negatives)
train = mine_hard_negatives(pairs, model, range_min=10, range_max=50, relative_margin=0.05,
                            num_negatives=1, sampling_strategy="top")

loss = MatryoshkaLoss(model, MultipleNegativesRankingLoss(model), matryoshka_dims=[768, 512, 256, 128])
args = SentenceTransformerTrainingArguments(
    output_dir="bge-base-ourdomain", num_train_epochs=1, per_device_train_batch_size=128,
    learning_rate=2e-5, warmup_ratio=0.1, bf16=True,
    batch_sampler=BatchSamplers.NO_DUPLICATES,      # duplicates in a batch are false negatives
    eval_strategy="steps", eval_steps=200, save_strategy="steps", save_steps=200,
)
dev = InformationRetrievalEvaluator(queries=dev_queries, corpus=dev_corpus, relevant_docs=dev_rels, name="dev")
trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train, loss=loss, evaluator=dev)
trainer.train()
```

Knobs that matter most: batch size (use `CachedMultipleNegativesRankingLoss` to go larger than memory allows), the hard-negative filter, the learning rate (1e-5 to 5e-5) and the number of epochs (1–3; more usually overfits). Evaluate the base model with the same evaluator first so you know what you gained.

### Cheaper adaptations

| Method | What it changes | Re-index needed? |
|--------|-----------------|------------------|
| **Query-only linear adapter** | Learn a $d \times d$ matrix applied to query embeddings only | **No**: documents keep their vectors |
| LoRA on the encoder | Low-rank updates to the encoder's weights ([LoRA](https://arxiv.org/abs/2106.09685)) | Yes, if the document side uses it |
| Full fine-tune | All weights | Yes |
| Fine-tune the reranker instead | Cross-encoder only | No |

The query-only adapter is underrated: it fixes systematic query/document mismatches (abbreviations, phrasing) without touching a billion-vector index.

## 3. Serving embeddings

Embedding is a throughput problem at indexing time and a latency problem at query time.

| Concern | Practice |
|---------|----------|
| **Batching** | Sort texts by length and batch similar lengths together; padding waste is often the biggest inefficiency |
| **Servers** | Dedicated embedding servers do dynamic batching, tokenization and pooling for you: Hugging Face [Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference), vLLM's pooling/embedding mode, Triton, Infinity |
| **Precision** | bf16/fp16 on GPU; ONNX or OpenVINO with int8 weights on CPU |
| **Very cheap models** | Static embedding models (a lookup table plus pooling, no transformer) run 100–400× faster on CPU than common transformer embedders while keeping much of the quality ([Hugging Face](https://huggingface.co/blog/static-embeddings)) |
| **Query cache** | Cache embeddings of repeated queries (popular searches repeat heavily) |
| **Truncation** | Set `max_length` explicitly; log how often inputs exceed it |
| **Determinism** | Pin model revision, tokenizer and inference library versions; GPU kernels can change vectors in the last decimal places across versions, which is harmless, but a changed tokenizer is not |

For APIs: batch requests (most accept many texts per call), retry with backoff, and respect the `input_type`/task parameter (query vs document) when the provider has one.

## 4. The bill

Four line items, from `code/26` part 13 with illustrative prices:

| Item | Example: 100M chunks of ~300 tokens |
|------|-------------------------------------|
| One-time embedding | 30B tokens: $600 at $0.02 per million tokens, $4,500 at $0.15 |
| **Storage and RAM** | 409.6 GB as 1024-d float32, 102.4 GB as int8, 12.8 GB as binary, before index overhead and replicas |
| Query-time embedding | QPS × query tokens; usually tiny |
| **Re-indexing** | The one-time cost again for every model change, plus two indexes during migration |

Storage and memory, multiplied by replicas, usually dominate; embedding calls rarely do. That is why Matryoshka and quantization ([03](03-matryoshka-and-quantization.md)) matter more to the bill than the per-token price.

## 5. Operating an index

**Version everything that changes a vector**, and store it with the index: model name and revision, query and document prefixes, pooling, normalization, dimension (after truncation), quantization, chunker version and max length. Vectors from different configurations are not comparable, and mixing them in one index fails silently: everything still returns results.

```mermaid
flowchart LR
    NEW["new embedding model<br/>or config"] --> EVAL["offline eval on your<br/>frozen test set"]
    EVAL --> DUAL["build the new index<br/>in parallel (backfill);<br/>dual-write new documents"]
    DUAL --> SHADOW["shadow traffic:<br/>run both, compare results,<br/>latency, cost"]
    SHADOW --> CUT["cut over<br/>(per tenant or percentage)"]
    CUT --> KEEP["keep the old index<br/>until rollback is unlikely"]
    KEEP --> DROP["delete old index"]
```

Other operational rules:
- **Hosted models get retired.** Plan for re-embedding the corpus every year or two, and keep the source text (and chunking code) so you can.
- **Monitor** the distribution of top-1 scores, the fraction of queries with no good match, and recall on a canary query set. A sudden shift usually means a config mismatch, not a model problem.
- **Re-embed edited documents**, and delete vectors when documents are deleted (also a compliance requirement).
- **Access control** belongs in the retrieval filter, not in the prompt ([09-rag/02](../../09-rag/02-building-the-pipeline.md)).

### Embeddings are not anonymous

It is tempting to treat vectors as a safe derivative of the text. They are not: Vec2Text ([Morris et al., 2023](https://arxiv.org/abs/2310.06816)) iteratively decodes and re-embeds to recover **92% of 32-token inputs exactly**, and recovered full names from clinical notes. Store and protect embeddings like the text they came from, apply the same retention and deletion rules, and do not send them to third parties you would not send the text to.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Embedding Models Explained: How to Choose the Right One](https://www.youtube.com/watch?v=YXjX3u4LZdQ) | Pooja's Playground | 24:06 | A practical framework: evaluating candidates with recall@k and nDCG on your own data, plus chunking, rerankers and cost |
| [Improving RAG Retrieval by 60% with Fine-Tuned Embeddings](https://www.youtube.com/watch?v=v28Pu7hsJ0s) | Adam Lucek | 30:12 | End-to-end domain fine-tuning (legal) with synthetic pairs and a Matryoshka loss, with code |
| [Does Fine Tuning Embedding Models Improve RAG?](https://www.youtube.com/watch?v=hztWQcoUbt0) | Adam Lucek | 26:04 | A query-only linear adapter that improves retrieval without re-embedding the knowledge base |
| [Training Your Own Embedding Model Is Not As Hard As You Think](https://www.youtube.com/watch?v=S7tFyREI19I) | Prompt Engineering | 12:36 | LoRA fine-tuning of a small open embedder (EmbeddingGemma 2) in a free Colab, and checking what it costs the rest of the model |

## Key resources

- ⭐ [Sentence Transformers training overview](https://sbert.net/docs/sentence_transformer/training_overview.html) and Hugging Face, [Training and Finetuning Embedding Models with Sentence Transformers](https://huggingface.co/blog/train-sentence-transformers)
- ⭐ Morris et al., [Text Embeddings Reveal (Almost) As Much As Text](https://arxiv.org/abs/2310.06816) (Vec2Text, 2023)
- Wang et al., [GPL: Generative Pseudo Labeling](https://arxiv.org/abs/2112.07577) (2021); Dai et al., [Promptagator](https://arxiv.org/abs/2209.11755) (2022)
- Moreira et al., [NV-Retriever](https://arxiv.org/abs/2407.15831) (2024): hard-negative mining done right
- Yu et al., [Arctic-Embed 2.0](https://arxiv.org/abs/2412.04506) (2024): an open multilingual retriever with Matryoshka and quantization-friendly vectors
- Hugging Face, [Train 400x faster Static Embedding Models](https://huggingface.co/blog/static-embeddings) and [Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference)

## Check yourself

1. List five factors besides benchmark score that decide which embedding model you deploy.
2. Retrieval quality is poor on internal product names. Order these by cost and try them: reranker, hybrid search, fine-tuning, a different model.
3. You have 20,000 unlabeled internal documents and no queries. Describe how to create training data and train a domain embedder.
4. Why is a query-only adapter attractive for a very large index? What can it not fix?
5. Estimate the storage for 30M chunks at 1,536 dimensions in float32, and the cost of embedding them at $0.02 per million tokens with 400 tokens per chunk.
6. What must you record with an index so that a future engineer can safely add documents to it? What happens if one item is wrong?
7. A vendor says "we only store your embeddings, not your text, so your data is safe". Respond.
