# Contrastive Training: InfoNCE, Negatives and the Training Pipeline

> Almost every modern embedding model, text or image, is trained the same way: show the model a query and its matching document among many non-matching ones, and train it to pick the right one. This chapter derives that loss (InfoNCE), explains why the temperature, the number of negatives and the *quality* of negatives matter so much, and walks through the multi-stage pipeline that produces today's embedders: weakly supervised pretraining, fine-tuning with hard negatives, distillation from rerankers, synthetic data and model merging.

Run alongside: [`code/26_embeddings_from_scratch.py`](../../code/26_embeddings_from_scratch.py) parts 3, 4 and 5, which train a bi-encoder with hand-derived gradients on a toy world where queries use synonyms of the words in documents.

## 1. The setup

A training example is a pair $(q, d^+)$: a query and a document that answers it (a question and its answer, a title and its body, a search query and the clicked page, an image and its caption). An encoder $f$ embeds both, and the score is a temperature-scaled cosine:

```math
s(q, d) = \frac{\cos\big(f(q), f(d)\big)}{\tau}
```

Usually the same encoder embeds queries and documents (a **Siamese** or shared bi-encoder), sometimes with a task prefix to make it asymmetric ([04](04-instruction-llm-and-long-context.md)). CLIP-style models use two different encoders, one per modality ([06](06-multimodal-embeddings.md)).

## 2. InfoNCE: "which of these is mine?"

Give the model the positive and $N$ negatives $d^-_1, \dots, d^-_N$, and treat retrieval as a classification problem over the $N+1$ candidates:

```math
\mathcal{L}_{\text{InfoNCE}} = -\log \frac{e^{s(q, d^+)}}{e^{s(q, d^+)} + \sum_{j=1}^{N} e^{s(q, d^-_j)}}
```

This is softmax cross-entropy ([00-math/04](../../00-math/04-information-theory.md)) where the "classes" are the candidate documents. The name comes from Contrastive Predictive Coding ([van den Oord et al., 2018](https://arxiv.org/abs/1807.03748)), which showed that minimizing it maximizes a lower bound on the mutual information between $q$ and $d^+$: $I(q; d^+) \ge \log(N+1) - \mathcal{L}$. Two consequences follow straight from that bound: more negatives allow a tighter bound, and a random encoder starts at $\mathcal{L} \approx \log(N+1)$ (`code/26` part 3 prints 4.16 = ln 64 for a batch of 64).

**The gradient tells you what the loss does.** With $p_j$ the softmax probability of candidate $j$:

```math
\frac{\partial \mathcal{L}}{\partial s(q, d^+)} = p_+ - 1, \qquad \frac{\partial \mathcal{L}}{\partial s(q, d^-_j)} = p_j
```

The positive is pulled closer with strength $1 - p_+$, and each negative is pushed away **in proportion to its own probability**. Negatives the model already ranks far below the positive have $p_j \approx 0$ and contribute nothing. All the learning signal comes from the negatives that currently look relevant, which is the whole argument for hard negatives (section 5). Because the score is a cosine, the gradient then passes through the normalization $x \mapsto x / \lVert x \rVert$, which removes the component along $x$: the loss can only rotate vectors, not lengthen them. `code/26` part 3 implements this backward pass by hand and checks it against finite differences (max error ~5e-10).

```mermaid
flowchart LR
    subgraph BATCH["One batch of B pairs"]
        direction TB
        Q["queries q1 ... qB"] --> S["B x B similarity matrix<br/>S[i, j] = cos(qi, dj) / tau"]
        D["positives d1 ... dB"] --> S
    end
    S --> DIAG["diagonal S[i, i]:<br/>the positives"]
    S --> OFF["off-diagonal S[i, j]:<br/>B - 1 free negatives per query"]
    DIAG & OFF --> CE["row-wise softmax<br/>cross-entropy, label = i"]
```

## 3. Temperature

$\tau$ divides every cosine before the softmax, so it sets how peaked the distribution over candidates is.

- **Too high** (e.g. $\tau = 1$): cosines span at most $[-1, 1]$, the softmax is nearly flat, every negative gets about the same push, and the model barely learns to separate near misses.
- **Too low** (e.g. $\tau = 0.01$): the softmax is almost a hard max, so training focuses on the single hardest negative, which is noisy and, if that negative is actually relevant, harmful.
- Typical text embedders use $\tau \approx 0.01$–$0.05$. CLIP learns it, starting at 0.07 ([06](06-multimodal-embeddings.md)).

From `code/26` part 4 (same data, 800 steps, batch 128):

| $\tau$ | 0.01 | 0.05 | 0.2 | 1.0 |
|--------|-----:|-----:|----:|----:|
| recall@1 | 76.6% | **89.6%** | 85.2% | 34.4% |

A side effect worth knowing: a low training temperature also packs the model's cosine scores into a narrow band near the top ([01](01-geometry-and-similarity.md#5-anisotropy-when-every-cosine-is-high)), so absolute scores from such models look high even for weak matches.

## 4. In-batch negatives and why batch size matters

Mining negatives explicitly is expensive. The trick that made dense retrieval practical: in a batch of $B$ pairs, **every other positive in the batch is a negative for this query**. One $B \times B$ matrix multiply scores all of them, so you get $B - 1$ negatives per query for free. This is the "multiple negatives ranking loss" of [Henderson et al. (2017)](https://arxiv.org/abs/1705.00652), `MultipleNegativesRankingLoss` in Sentence Transformers, and the loss behind DPR ([Karpukhin et al., 2020](https://arxiv.org/abs/2004.04906)), E5, GTE, BGE and CLIP. A **symmetric** version adds the transposed loss (each document must also pick its query), which CLIP uses.

More negatives per query means a tighter bound and better embeddings. `code/26` part 4 keeps 16 positives per batch and adds random extra negatives:

| Negatives per query | 15 | 63 | 255 |
|---------------------|---:|---:|----:|
| recall@1 | 52.0% | 71.0% | 80.8% |

That is why embedding models train with batches of thousands to tens of thousands, and why several engineering tricks exist to fit them:

| Trick | Idea |
|-------|------|
| **Cross-device negatives** | Gather embeddings from all GPUs before computing the similarity matrix, so the effective batch is the global batch (RocketQA's "cross-batch negatives", [Qu et al., 2020](https://arxiv.org/abs/2010.08191)) |
| **GradCache** ([Gao et al., 2021](https://arxiv.org/abs/2101.06983)) | Compute all embeddings without gradients, compute the loss and the gradient with respect to each embedding, then re-run the encoder in small chunks to backpropagate. A huge batch in constant memory. `CachedMultipleNegativesRankingLoss` in Sentence Transformers |
| **Memory queue** (MoCo, [He et al., 2019](https://arxiv.org/abs/1911.05722)) | Keep embeddings from recent batches (from a slowly updated momentum encoder) as extra negatives |

Two batch-composition details matter in practice:
- **Duplicates in a batch are false negatives.** If two pairs share a positive, or two queries are paraphrases, the loss pushes apart things that should be together. Sentence Transformers has a no-duplicates batch sampler for this.
- **Homogeneous batches.** Mixing tasks in one batch makes negatives trivially easy (a code snippet is an easy negative for a medical question). Multi-task embedders typically draw each batch from a single dataset so in-batch negatives stay informative.

## 5. Hard negatives, and the false-negative trap

Random in-batch negatives are mostly easy: in `code/26`, 7 of 8 in-batch negatives come from a different topic entirely. The model learns topic, but not the fine distinctions that decide the top result. **Hard negatives** are documents that look relevant but are not: same topic, shared keywords, wrong answer.

How they are mined:
- **BM25 negatives**: top lexical matches that are not labeled positive. DPR adds one per query.
- **Self-mined (ANCE)**: retrieve with the current model from an ANN index that is refreshed during training ([Xiong et al., 2020](https://arxiv.org/abs/2007.00808)), so negatives keep pace with the model.
- **Teacher-mined**: retrieve with a stronger embedder or a cross-encoder, the most common recipe today.

The trap: **many "negatives" are unlabeled positives.** Datasets like MS MARCO label one relevant passage per query, and the corpus contains others. The more relevant a mined candidate looks, the more likely it is actually relevant. Training on a false negative teaches the model to separate texts that mean the same thing, which damages the very similarity you want. RocketQA ([Qu et al., 2020](https://arxiv.org/abs/2010.08191)) filters mined negatives with a cross-encoder ("denoised hard negatives"). NV-Retriever ([Moreira et al., 2024](https://arxiv.org/abs/2407.15831)) uses the positive's score as an anchor: drop any candidate scoring above, say, 95% of the positive ("positive-aware" mining, TopK-PercPos).

`code/26` part 5 builds exactly this situation: 600 training documents have a reworded duplicate in the pool, and other documents happen to contain every concept a query asks for.

| Mining strategy | Mined "negatives" that are really relevant | recall@1 after training |
|-----------------|-------------------------------------------:|------------------------:|
| In-batch negatives only | n/a | 89.6% |
| + naive: top-ranked non-positive | 27.5% | 87.6% |
| + positive-aware: drop > 95% of positive | 17.4% | 88.4% |
| + positive-aware: drop > 90% of positive | 11.5% | 90.2% |
| + skip the top 10, take rank 11 | 0.1% | **92.4%** |

Naive mining makes the model **worse** than no mining at all; once the false negatives are removed, hard negatives help. Which filter wins depends on the data, so tune it on a validation set. [Robinson et al. (2020)](https://arxiv.org/abs/2010.04592) give the theory: sample negatives in proportion to their hardness, but correct for the chance that they are positives.

## 6. Distillation from a cross-encoder

A cross-encoder reranker ([05](05-late-interaction-and-sparse.md)) is much more accurate than a bi-encoder but too slow for first-stage retrieval. Use it as a teacher:

- **Margin-MSE** ([Hofstätter et al., 2020](https://arxiv.org/abs/2010.02666)): train the student so that its margin $s(q, d^+) - s(q, d^-)$ matches the teacher's margin. It transfers *how much* better the positive is, not just that it is better.
- **Listwise KL**: score a list of candidates with the teacher, turn the scores into a distribution, and minimize the KL divergence from the student's softmax over the same list.

Distillation also solves the false-negative problem gracefully: if the teacher thinks a "negative" is relevant, the student is taught that too. ColBERTv2, SPLADE v2 and most leading text embedders since 2023 use some form of it.

## 7. The modern training pipeline

```mermaid
flowchart LR
    P["Pretrained LM<br/>(BERT-style encoder<br/>or decoder LLM)"] --> W["Stage 1: weakly supervised<br/>contrastive pretraining<br/>hundreds of millions of pairs,<br/>in-batch negatives, huge batches"]
    W --> F["Stage 2: supervised fine-tuning<br/>curated labeled pairs,<br/>mined + filtered hard negatives,<br/>task instructions"]
    F --> DST["Distillation<br/>from a cross-encoder<br/>or larger embedder"]
    DST --> M["Model merging<br/>average checkpoints trained<br/>on different data mixes"]
    SYN["Synthetic data<br/>LLM-generated queries<br/>and tasks"] -.-> F
    M --> OUT["Embedding model<br/>(+ Matryoshka, quantization-aware)"]
```

| Stage | What and why | Examples |
|-------|--------------|----------|
| **Weakly supervised pretraining** | Mine natural pairs at web scale: title–body, question–answer, post–comment, query–click, citation–abstract. Noisy but enormous; teaches general semantics | E5's CCPairs ([Wang et al., 2022](https://arxiv.org/abs/2212.03533)): first model to beat BM25 on BEIR zero-shot without labeled data. GTE ([Li et al., 2023](https://arxiv.org/abs/2308.03281)), BGE ([Xiao et al., 2023](https://arxiv.org/abs/2309.07597)) |
| **Supervised fine-tuning** | Smaller, cleaner labeled data (MS MARCO, NQ, NLI, domain sets) with hard negatives; task instructions for multi-task models | Every leading embedder |
| **Synthetic data** | Use an LLM to generate queries for passages, or whole tasks. Covers languages and domains without labels | E5-Mistral ([Wang et al., 2023](https://arxiv.org/abs/2401.00368)): synthetic data for hundreds of thousands of tasks across 93 languages, under 1k training steps. Qwen3 Embedding ([Zhang et al., 2025](https://arxiv.org/abs/2506.05176)) |
| **Distillation** | Learn from a reranker or a bigger embedder | EmbeddingGemma ([Vera et al., 2025](https://arxiv.org/abs/2509.20354)) distills geometry from a larger model |
| **Model merging** | Average weights of checkpoints fine-tuned on different mixtures for robustness | Qwen3 Embedding, EmbeddingGemma |

**Unsupervised variants** exist for when you have no pairs at all. SimCSE ([Gao et al., 2021](https://arxiv.org/abs/2104.08821)) feeds the same sentence through the encoder twice; the two dropout masks make two slightly different embeddings, which serve as the positive pair. It works surprisingly well and shows that the contrastive objective itself repairs anisotropy. For domain adaptation without labels, see GPL in [08](08-choosing-fine-tuning-and-serving.md).

## 8. Pitfalls

| Pitfall | Symptom | Fix |
|---------|---------|-----|
| False negatives (duplicates, unlabeled positives) | Hard-negative training makes things worse | Positive-aware filtering, cross-encoder denoising, dedupe batches |
| Batch too small | Embeddings fail on near misses | Cached/GradCache loss, cross-device negatives |
| Temperature off | Flat (too high) or unstable (too low) training | Sweep $\tau$ in 0.01–0.1, or learn it |
| Train/serve mismatch | Good offline, bad online | Same prefixes, pooling, normalization and max length at train and inference |
| Mixed-task batches | Loss falls fast, quality does not | One dataset per batch |
| Eval data leaking into training | Benchmark numbers too good to be true | Dedupe training data against eval sets ([07](07-benchmarking-and-mteb.md)) |

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Fine-tune High Performance Sentence Transformers (with Multiple Negatives Ranking)](https://www.youtube.com/watch?v=or5ew7dqA-c) | James Briggs | 36:52 | Why MNR loss with in-batch negatives overtook the original SBERT training, with code |
| [Multiple Negatives Ranking Loss for Sentence Embeddings](https://www.youtube.com/watch?v=b_2v9Hpfnbw) | Nicholas Broad | 6:45 | The in-batch-negatives loss explained in under seven minutes |
| [Retrieval Augmented Generation (RAG) Explained: Embedding, Sentence BERT, Vector Database (HNSW)](https://www.youtube.com/watch?v=rhZgXNdhWDY) | Umar Jamil | 49:24 | How Sentence-BERT is built and trained, then how its vectors are searched |
| [Learn SBERT Sentence Transformers: TSDAE, SimCSE and CT #sbert #deeplearning (SBERT 15)](https://www.youtube.com/watch?v=6yPWtdgs5Sg) | Discover AI | 18:39 | Unsupervised training (SimCSE, TSDAE, CT) when you have no labeled pairs |

## Key resources

- ⭐ van den Oord et al., [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) (InfoNCE, 2018)
- ⭐ Karpukhin et al., [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906) (2020); Reimers & Gurevych, [Sentence-BERT](https://arxiv.org/abs/1908.10084) (2019)
- Henderson et al., [Efficient Natural Language Response Suggestion for Smart Reply](https://arxiv.org/abs/1705.00652) (in-batch negatives, 2017)
- Xiong et al., [ANCE](https://arxiv.org/abs/2007.00808) (2020); Qu et al., [RocketQA](https://arxiv.org/abs/2010.08191) (2020); Moreira et al., [NV-Retriever](https://arxiv.org/abs/2407.15831) (2024)
- Gao et al., [Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup](https://arxiv.org/abs/2101.06983) (GradCache, 2021)
- Hofstätter et al., [Cross-Architecture Knowledge Distillation](https://arxiv.org/abs/2010.02666) (Margin-MSE, 2020)
- Gao et al., [SimCSE](https://arxiv.org/abs/2104.08821) (2021); Chen et al., [SimCLR](https://arxiv.org/abs/2002.05709) (2020)
- Wang et al., [E5](https://arxiv.org/abs/2212.03533) (2022); Li et al., [GTE](https://arxiv.org/abs/2308.03281) (2023)
- Lilian Weng, [Contrastive Representation Learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/) (a thorough survey post)
- [Sentence Transformers loss overview](https://sbert.net/docs/package_reference/sentence_transformer/losses.html)

## Check yourself

1. Write InfoNCE for one query with $N$ negatives. What is its value for a random encoder, and why?
2. Derive the gradient with respect to a negative's score. Which negatives produce no learning signal?
3. Why do larger batches give better embeddings, and how does GradCache get a large batch without the memory?
4. Your hard-negative mining made recall worse. Give the most likely cause and two fixes.
5. What does Margin-MSE distillation transfer that a binary relevance label does not?
6. Sketch the stages of a modern embedder's training pipeline and say what each contributes.
