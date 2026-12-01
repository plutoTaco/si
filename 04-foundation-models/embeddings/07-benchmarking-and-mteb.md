# Benchmarking Embeddings: MTEB and Its Pitfalls

> The MTEB leaderboard is where most people start choosing an embedding model, and where many stop too early. This chapter explains what MTEB, MMTEB, BEIR and the specialized benchmarks measure, the retrieval metrics behind the numbers, and the ways leaderboard scores mislead: contamination, averaging, noise and selection, task mismatch, and blind spots like long documents, reasoning and the single-vector limit. It ends with how to build the evaluation that actually decides: your own.

Run alongside: [`code/26_embeddings_from_scratch.py`](../../code/26_embeddings_from_scratch.py) part 11 (metrics checked by hand, and a simulation of the winner's curse). General evaluation practice is in [13-evaluation](../../13-evaluation/); RAG-specific evaluation in [09-rag/04](../../09-rag/04-evaluating-rag.md).

## 1. The benchmark landscape

```mermaid
flowchart TB
    MTEB["MTEB (2022)<br/>8 task types, 58 datasets, 112 languages"] --> MMTEB["MMTEB (2025)<br/>500+ tasks, 250+ languages,<br/>curated sub-benchmarks"]
    BEIR["BEIR (2021)<br/>18 zero-shot retrieval datasets"] --> MTEB
    MMTEB --> LB["Leaderboard<br/>(English, Multilingual, Code,<br/>domain and language benchmarks)"]
    subgraph SPEC["Specialized"]
        direction LR
        LONG["LongEmbed, LoCo:<br/>long documents"]
        RSN["BRIGHT:<br/>reasoning-intensive retrieval"]
        LIM["LIMIT:<br/>single-vector capacity"]
        MM["MIEB, MMEB, ViDoRe:<br/>images, multimodal,<br/>visual documents"]
    end
    LB -.-> SPEC
```

| Benchmark | What it covers | Source |
|-----------|----------------|--------|
| **BEIR** | 18 retrieval datasets across domains (bio-medical, finance, argument, fact-checking, entity, QA), evaluated zero-shot with nDCG@10. Showed BM25 is a robust baseline and that late interaction and reranking generalize best | [Thakur et al., 2021](https://arxiv.org/abs/2104.08663) |
| **MTEB** | 8 task types (bitext mining, classification, clustering, pair classification, reranking, retrieval, STS, summarization) over 58 datasets and 112 languages. Found that no single method dominated every task | [Muennighoff et al., 2022](https://arxiv.org/abs/2210.07316) |
| **MMTEB** | Community-driven expansion to 500+ quality-controlled tasks in 250+ languages, including instruction following, long-document and code retrieval, with downsampled benchmarks that keep model rankings but cost far less to run | [Enevoldsen et al., 2025](https://arxiv.org/abs/2502.13595) |
| **LongEmbed**, **LoCo** | Retrieval where the answer is buried in long documents | [Zhu et al., 2024](https://arxiv.org/abs/2404.12096); [Saad-Falcon et al., 2024](https://arxiv.org/abs/2402.07440) |
| **BRIGHT** | 1,384 real queries (coding, math, economics, psychology...) whose relevant documents can only be found by reasoning | [Su et al., 2024](https://arxiv.org/abs/2407.12883) |
| **LIMIT** | Simple queries that combine documents in ways single vectors cannot represent | [Weller et al., 2025](https://arxiv.org/abs/2508.21038) |
| **MIEB**, **MMEB**, **ViDoRe** | Image embeddings, multimodal tasks, visual document retrieval | [Xiao et al., 2025](https://arxiv.org/abs/2504.10471); [VLM2Vec](https://arxiv.org/abs/2410.05160); [ColPali](https://arxiv.org/abs/2407.01449) |

The [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) and the [`mteb` library](https://github.com/embeddings-benchmark/mteb) are the standard tools; the library runs any model on any task with the same protocol, which is its real value.

## 2. How each task type is scored

| Task | Protocol | Metric |
|------|----------|--------|
| **Retrieval** | Embed queries and corpus, rank by similarity | nDCG@10 (main), recall@k, MRR, MAP |
| **Reranking** | Rank a given candidate list per query | MAP / MRR |
| **STS** | Cosine of sentence pairs vs human similarity ratings | Spearman correlation |
| **Classification** | Train logistic regression on frozen embeddings | Accuracy / F1 |
| **Clustering** | k-means on embeddings | V-measure |
| **Pair classification** | Threshold the similarity of two texts (duplicate or not) | Average precision |
| **Bitext mining** | Find each sentence's translation by nearest neighbor | F1 |

For RAG, the **retrieval** columns (and your own retrieval eval) matter; STS and classification measure different properties, and a model can be excellent at one and mediocre at the other.

### The retrieval metrics

```math
\text{recall@}k = \frac{|\text{relevant} \cap \text{top-}k|}{|\text{relevant}|}, \qquad \text{MRR} = \frac{1}{|Q|}\sum_{q} \frac{1}{\text{rank of first relevant}}
```

```math
\text{nDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}, \qquad \text{DCG@}k = \sum_{i=1}^{k} \frac{\text{rel}_i}{\log_2(i + 1)}
```

nDCG uses graded relevance and rewards putting the most relevant documents first; IDCG is the DCG of the ideal ordering, so nDCG lies in $[0, 1]$. `code/26` part 11 checks all three against hand computation (for example, a ranking `[d3, d1, d7, d2]` with relevance `d1 = 3, d2 = 1` has nDCG@4 = 0.640). Which to watch: **recall@k at the k you pass to the reranker or the LLM** is the number that bounds your pipeline; nDCG@10 is a reasonable single summary.

## 3. The pitfalls

### 3.1 Contamination: the benchmark was in the training data

Many retrieval tasks in MTEB come with training splits (MS MARCO, Natural Questions, HotpotQA, FEVER and others), and many models train on them, or on data derived from them, or on synthetic data generated by LLMs that saw them. Scores on those tasks are then in-domain, not zero-shot. The current leaderboard reports how much of each benchmark a model's declared training data overlaps with (a "zero-shot" percentage); filter on it. The deeper problem is undeclared overlap, which no leaderboard can detect.

### 3.2 The average hides what you need

A single "average score" mixes STS, classification, clustering and retrieval across dozens of datasets and languages. A model can rank first on average and be worse at retrieval in your language and domain than the tenth model. Always look at the task type and the datasets nearest your use case.

### 3.3 Noise, selection and the winner's curse

Many retrieval datasets have only a few hundred test queries. Differences of a point or two between top models are often within noise, and **picking the best of many models on the same test set inflates the winner's score**. `code/26` part 11 simulates 40 models of essentially equal true quality (70% ± 1 point) on a 60-query benchmark: the observed winner's score is inflated by **12.0 points** on average, and on fresh queries it scores exactly its true quality. Leaderboards add a second layer of selection: model builders tune on the same public tasks they report.

### 3.4 Your queries are not benchmark queries

| Your traffic | What benchmarks under-represent |
|--------------|--------------------------------|
| Short keyword queries, product names, SKUs, error codes | Most benchmark queries are natural-language questions |
| Domain jargon (legal, clinical, internal product names) | Domain tasks exist but rarely match yours |
| Mixed languages, code-switching | Many languages appear, but mostly one per query |
| Long documents chunked your way | Benchmarks use their own passage segmentation |
| Instructions or prefixes exactly as you send them | Benchmarks use the model author's preferred prompts |
| Freshness, duplicates, boilerplate, access control | Absent |

### 3.5 Blind spots

- **Reasoning.** On BRIGHT, the model that then led MTEB (nDCG@10 of 59.0) scored 18.3; adding explicit reasoning about the query improved results by up to 12.2 points. If your queries need inference ("which function handles this error?"), expect embedders alone to struggle and plan for query rewriting or agentic search ([09](09-embeddings-in-rag.md)).
- **Long documents.** Short-passage benchmarks hide truncation and dilution ([04](04-instruction-llm-and-long-context.md)).
- **Combinatorial relevance.** LIMIT ([01](01-geometry-and-similarity.md#6-what-one-vector-cannot-do)).
- **Cost.** Scores ignore latency, memory, dimension and price; a 0.5-point gain from a model 20× larger is rarely worth it. The leaderboard shows size and memory columns, so use them.

## 4. Build your own evaluation

The benchmark that decides is the one built from your data. A few hundred queries are enough to separate models that differ meaningfully.

```mermaid
flowchart LR
    LOGS["real queries<br/>(logs, tickets, search bar)<br/>+ synthetic for gaps"] --> SAMPLE["sample 200-500,<br/>stratified by query type"]
    SAMPLE --> POOL["pool candidates from<br/>several retrievers<br/>(BM25, 2-3 embedders)"]
    POOL --> LABEL["label relevance<br/>(LLM judge + human spot checks,<br/>graded 0-3)"]
    LABEL --> RUN["run every candidate model<br/>with its exact prefixes, dims,<br/>quantization"]
    RUN --> MET["recall@k at your k, nDCG@10,<br/>per-slice results,<br/>bootstrap confidence intervals"]
    MET --> DEC["decide; keep the set<br/>as a regression suite"]
```

Rules that keep it honest:
1. **Pool candidates from several systems** before labeling. Labeling only what one model retrieves biases the eval toward that model.
2. **Slice the results** by query type (keyword vs question, language, product area). Averages hide regressions here too.
3. **Use paired comparisons and confidence intervals.** Run both models on the same queries and bootstrap the difference; if the interval spans zero, you have not found a winner.
4. **Evaluate the configuration you will ship**: same chunking, prefixes, dimension, quantization and ANN settings.
5. **Keep a frozen test split** that is never used for tuning prompts, thresholds or fine-tuning, so it stays honest over time.
6. **Measure end to end too**: retrieval metrics bound the answer quality, but the RAG answer metrics in [09-rag/04](../../09-rag/04-evaluating-rag.md) are what users feel.

Running your own data through the `mteb` library's retrieval task format gives you the same protocol and metrics as the leaderboard on your data.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [MTEB: Massive Text Embedding Benchmark \| Video Summary](https://www.youtube.com/watch?v=Tilgr1hjziw) | Niklas Muennighoff | 11:40 | The benchmark's design and key findings, from its first author |
| [Evaluating Embeddings with MTEB Massive text embeddings benchmark - Nils Reimers](https://www.youtube.com/watch?v=S6XY9mFRHGs) | Cohere | 5:05 | The creator of Sentence-BERT on why embeddings needed a broad benchmark |
| [Embedding Models Explained: How to Choose the Right One](https://www.youtube.com/watch?v=YXjX3u4LZdQ) | Pooja's Playground | 24:06 | Why "pick the top of MTEB" is not enough, and how to evaluate with recall@k, nDCG and hard negatives on your own data |

## Key resources

- ⭐ Muennighoff et al., [MTEB: Massive Text Embedding Benchmark](https://arxiv.org/abs/2210.07316) (2022); Enevoldsen et al., [MMTEB](https://arxiv.org/abs/2502.13595) (2025)
- ⭐ Thakur et al., [BEIR](https://arxiv.org/abs/2104.08663) (2021)
- Su et al., [BRIGHT: A Realistic and Challenging Benchmark for Reasoning-Intensive Retrieval](https://arxiv.org/abs/2407.12883) (2024)
- Zhu et al., [LongEmbed](https://arxiv.org/abs/2404.12096) (2024); Saad-Falcon et al., [LoCo and M2-BERT](https://arxiv.org/abs/2402.07440) (2024)
- Weller et al., [LIMIT: On the Theoretical Limitations of Embedding-Based Retrieval](https://arxiv.org/abs/2508.21038) (2025)
- Xiao et al., [MIEB: Massive Image Embedding Benchmark](https://arxiv.org/abs/2504.10471) (2025)
- [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) and [`mteb` library](https://github.com/embeddings-benchmark/mteb)

## Check yourself

1. Which MTEB task types matter for RAG, and why can a model lead the average while losing on retrieval?
2. Compute nDCG@3 for the ranking `[b, a, c]` with relevance `a = 2, b = 0, c = 1`.
3. Explain the winner's curse. Two models differ by 1.5 points on a 300-query dataset; what would you need to believe the gap?
4. What is benchmark contamination for embedders, and how does the leaderboard try to surface it?
5. Your users search with product codes and two-word phrases. Which benchmark results would you trust least, and what would you measure instead?
6. Describe how to build a 300-query evaluation set without biasing it toward the model you already use.
