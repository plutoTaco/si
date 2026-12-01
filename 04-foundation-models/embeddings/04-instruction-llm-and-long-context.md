# Instruction-Tuned, LLM-Based and Long-Context Embedders

> Three shifts define embedding models since 2023. **Instructions**: one model serves many tasks because you tell it, in words, what the embedding is for. **LLM backbones**: decoder-only language models, retrained as encoders, now top most benchmarks. **Long context**: encoders that read 8K–32K tokens, plus techniques like late chunking that let short chunks remember the document they came from. This chapter explains how each works, what it costs and when it is worth it.

## 1. Why one embedding is not enough: asymmetric tasks

"What is the capital of France?" and "Paris is the capital and largest city of France" are not paraphrases, yet a retrieval model must put them close. A paraphrase-detection model should not. Clustering news by topic wants yet another notion of similarity. Early embedders handled this with separate models; modern ones take a **task description** as part of the input.

| Style | Query side | Document side | Examples |
|-------|-----------|---------------|----------|
| **Fixed prefixes** | `query: how do I reset my router` | `passage: To reset the router, hold...` | E5 ([Wang et al., 2022](https://arxiv.org/abs/2212.03533)) |
| **Query instruction only** | `Represent this sentence for searching relevant passages: ...` | plain text | BGE v1.5 |
| **Free-form task instructions** | `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ...` | plain text | INSTRUCTOR ([Su et al., 2022](https://arxiv.org/abs/2212.09741)), E5-Mistral, Qwen3-Embedding, Gemini Embedding |
| **Task adapters** | Choose a LoRA adapter per task (`retrieval.query`, `retrieval.passage`, `classification`...) | matching adapter | jina-embeddings-v3 ([Sturua et al., 2024](https://arxiv.org/abs/2409.10173)) |
| **Per-query instructions** | The user's own constraints: "...documents that mention a 2025 study, not news articles" | plain text | Promptriever ([Weller et al., 2024](https://arxiv.org/abs/2409.11136)) |

INSTRUCTOR annotated instructions for 330 tasks and trained one model on the mixture; it matched or beat specialized models across 70 evaluation tasks, 66 of them unseen. The lesson that has held since: **instructions let one model learn many notions of similarity without the tasks interfering.**

**The most common production bug with these models is a missing or wrong prefix.** Embedding documents with the query prefix, or queries without it, still returns plausible results, just worse ones, and nothing errors. Put the exact strings from the model card in code, next to the model name, and version them with the index ([08](08-choosing-fine-tuning-and-serving.md)).

## 2. LLM-based embedders

Since E5-Mistral ([Wang et al., 2023](https://arxiv.org/abs/2401.00368)), the strongest embedders on public benchmarks have mostly been decoder-only LLMs (Mistral, Qwen, Gemma, Gemini) fine-tuned with contrastive loss. They bring broad world knowledge, many languages, code, and long context. But a decoder is built to predict the next token, not to summarize a text into one vector, and three design problems have to be solved.

**Problem 1: causal attention.** Under a causal mask, token $t$ sees only tokens $1..t$. Mean pooling then averages many vectors that never saw the end of the text. The solutions:

| Approach | How | Source |
|----------|-----|--------|
| **Last-token pooling** | Append an EOS token and use its hidden state, the only one that has seen everything | E5-Mistral, Qwen3-Embedding |
| **Turn on bidirectional attention** | Remove the causal mask, then adapt with masked next-token prediction and unsupervised SimCSE | LLM2Vec ([BehnamGhader et al., 2024](https://arxiv.org/abs/2404.05961)) |
| **Bidirectional + latent attention** | Remove the causal mask during contrastive training, and pool with a small trainable attention layer instead of mean or last token | NV-Embed ([Lee et al., 2024](https://arxiv.org/abs/2405.17428)) |
| **Echo embeddings** | Feed the text twice and pool over the second copy, whose tokens have all seen the full first copy. No architecture change | [Springer et al., 2024](https://arxiv.org/abs/2402.15449) |
| **Encoder–decoder initialization** | Start the embedder from an encoder adapted from the LLM | EmbeddingGemma ([Vera et al., 2025](https://arxiv.org/abs/2509.20354)) |

**Problem 2: training data.** The LLM era brought synthetic data. E5-Mistral generated training examples for hundreds of thousands of tasks in 93 languages with a proprietary LLM and needed fewer than 1k fine-tuning steps; Qwen3 Embedding uses Qwen3 itself to synthesize multilingual, multi-domain pairs ([Zhang et al., 2025](https://arxiv.org/abs/2506.05176)).

**Problem 3: one model, many jobs.** GritLM ([Muennighoff et al., 2024](https://arxiv.org/abs/2402.09906)) trains one model to both generate and embed, switched by instructions, so a RAG system can use a single set of weights (and reuse its cache) for retrieval and generation.

```mermaid
flowchart LR
    LLM["decoder LLM<br/>(causal attention)"] --> FIX{"make it an encoder"}
    FIX -->|"keep causal mask"| LT["last-token / EOS pooling<br/>or echo the input"]
    FIX -->|"remove the mask"| BI["bidirectional attention<br/>+ mean or latent-attention pooling"]
    LT & BI --> CT["contrastive training<br/>with task instructions,<br/>hard negatives, synthetic data"]
    CT --> MRG["merge checkpoints,<br/>Matryoshka head"]
    MRG --> EMB["LLM embedder<br/>(0.3B - 8B params,<br/>1024 - 4096 dims)"]
```

### The 2025–2026 landscape

| Model family | What is distinctive | Source |
|--------------|---------------------|--------|
| **Gemini Embedding** | Built on Gemini; set the state of the art on MMTEB's multilingual, English and code benchmarks at release (2025) | [Lee et al., 2025](https://arxiv.org/abs/2503.07891) |
| **Gemini Embedding 2** | Natively multimodal: text, image, video and audio, including interleaved inputs, in one space (2026) | [Shanbhogue et al., 2026](https://arxiv.org/abs/2605.27295) |
| **Qwen3 Embedding** | Open weights (Apache 2.0) at 0.6B, 4B and 8B, plus matching rerankers; multi-stage training with synthetic data and merging | [Zhang et al., 2025](https://arxiv.org/abs/2506.05176) |
| **EmbeddingGemma** | 300M parameters for on-device use; distilled from a larger model, robust to weight quantization and Matryoshka truncation | [Vera et al., 2025](https://arxiv.org/abs/2509.20354) |
| **NV-Embed, LLM2Vec, GritLM** | The research recipes above | see table |
| **BERT-style encoders** (BGE, E5, GTE, Nomic, Arctic-Embed, ModernBERT-based models) | 100M–600M parameters, much cheaper to run, still the default for high-throughput indexing | [08](08-choosing-fine-tuning-and-serving.md) |

Leaderboards move every few months; [07](07-benchmarking-and-mteb.md) explains how to read them, and [08](08-choosing-fine-tuning-and-serving.md) how to choose.

**The cost.** A 7–8B embedder is 20–70× the parameters of a base-size encoder, so embedding a large corpus takes far more GPU time, query latency rises, and the vectors are often wide (3,584–4,096 dimensions, so Matryoshka truncation matters more). For many corpora a well-chosen 300M–600M model plus a reranker beats a giant embedder alone on quality per dollar. Measure on your data.

## 3. Long-context embedders

Classic BERT encoders read at most 512 tokens; anything longer is **silently truncated**. Long-context embedders extend that to 8,192 tokens and beyond:

| Model or method | How | Source |
|-----------------|-----|--------|
| jina-embeddings-v2 | ALiBi attention bias instead of learned positions, so it extrapolates; 8,192 tokens | [Günther et al., 2023](https://arxiv.org/abs/2310.19923) |
| Nomic Embed | Rotary positions, 8,192 tokens, fully open data and training code | [Nussbaum et al., 2024](https://arxiv.org/abs/2402.01613) |
| M2-BERT and the LoCo benchmark | A sub-quadratic architecture for 32K-token retrieval | [Saad-Falcon et al., 2024](https://arxiv.org/abs/2402.07440) |
| ModernBERT | A modern encoder (RoPE, alternating local/global attention, FlashAttention, unpadding) with native 8,192 context; a popular new backbone for embedders | [Warner et al., 2024](https://arxiv.org/abs/2412.13663) |
| LongEmbed | Training-free context extension (position interpolation) that stretches existing embedders several-fold, and a benchmark for it | [Zhu et al., 2024](https://arxiv.org/abs/2404.12096) |
| LLM-based embedders | Inherit the LLM's long context (32K for Qwen3-Embedding and Qwen3-VL-Embedding) | above |

**Long input is not the same as a good long-document embedding.** One vector for a 30-page contract has to average many topics, and a question about clause 14 matches it weakly. `code/26` part 8 shows the dilution: on documents made of four short documents glued together, a single mean-pooled vector gets recall@1 of 30.0%, versus 54.6% for token-level matching. That is why chunking is still the default and why the interesting question is how chunks keep their context.

## 4. Chunks that remember their document

A chunk saying "Its population grew 4% last year" is useless on its own: *its* refers to a city named three paragraphs earlier. Three ways to fix that:

```mermaid
flowchart TB
    subgraph NAIVE["Naive chunking"]
        direction LR
        D1["document"] --> C1["split into chunks"] --> E1["embed each chunk alone<br/>('Its population grew...')"]
    end
    subgraph CR["Contextual retrieval (LLM rewrite)"]
        direction LR
        D2["document"] --> C2["split into chunks"] --> L2["LLM writes 1-2 sentences of<br/>context per chunk, prepended"] --> E2["embed context + chunk"]
    end
    subgraph LC["Late chunking"]
        direction LR
        D3["whole document"] --> E3["long-context encoder<br/>over all tokens"] --> P3["mean-pool token vectors<br/>per chunk span"]
    end
```

| Method | Cost | Notes |
|--------|------|-------|
| **Contextual retrieval** ([Anthropic, 2024](https://www.anthropic.com/news/contextual-retrieval)) | One LLM call per chunk at indexing (cheap with prompt caching) | Works with any embedder and with BM25; covered in [09-rag/02](../../09-rag/02-building-the-pipeline.md) |
| **Late chunking** ([Günther et al., 2024](https://arxiv.org/abs/2409.04701)) | One long-context forward pass per document | Chunk after the transformer, just before pooling, so each chunk's token vectors have attended to the whole document. No training required, and a dedicated fine-tune improves it further |
| **Contextualized chunk embedding models** | An API or model trained to embed chunks given their document (for example Voyage's [contextualized chunk embeddings](https://docs.voyageai.com/docs/contextualized-chunk-embeddings)) | Same goal, learned end to end |

Late chunking in code is small, given an encoder that returns token embeddings and a tokenizer that returns character offsets:

```python
import numpy as np

def late_chunk(token_vecs, offsets, chunk_spans):
    """token_vecs: (n_tokens, d) from ONE pass over the full document.
    offsets: (n_tokens, 2) character span of each token. chunk_spans: [(start, end)] in characters."""
    out = []
    for start, end in chunk_spans:
        inside = (offsets[:, 0] >= start) & (offsets[:, 1] <= end)
        v = token_vecs[inside].mean(0)
        out.append(v / np.linalg.norm(v))
    return np.stack(out)          # one context-aware vector per chunk
```

The catch: it needs a model whose context covers the document (or a sliding window with overlap) and the model's pooling must be mean pooling.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Stop Losing Context! How Late Chunking Can Enhance Your Retrieval Systems](https://www.youtube.com/watch?v=Hj7PuK1bMZU) | Prompt Engineering | 16:48 | Late chunking with a long-context embedder, compared with contextual retrieval, with a Colab notebook |
| [Can This FIX Context Loss in RAG?](https://www.youtube.com/watch?v=GFITotKju_k) | Prompt Engineering | 19:54 | Contextualized chunk embeddings (voyage-context-3) that keep document-level information in each chunk |
| [Qwen3 Embedding: New Text & Rerank Models](https://www.youtube.com/watch?v=LiYWZ4SLP1s) | AI Research Roundup | 4:02 | A four-minute summary of the Qwen3 Embedding report: LLM backbone, synthetic data, merging |

## Key resources

- ⭐ Su et al., [One Embedder, Any Task: Instruction-Finetuned Text Embeddings](https://arxiv.org/abs/2212.09741) (INSTRUCTOR, 2022)
- ⭐ Wang et al., [Improving Text Embeddings with Large Language Models](https://arxiv.org/abs/2401.00368) (E5-Mistral, 2023)
- BehnamGhader et al., [LLM2Vec](https://arxiv.org/abs/2404.05961) (2024); Lee et al., [NV-Embed](https://arxiv.org/abs/2405.17428) (2024); Springer et al., [Echo embeddings](https://arxiv.org/abs/2402.15449) (2024); Muennighoff et al., [GritLM](https://arxiv.org/abs/2402.09906) (2024)
- Zhang et al., [Qwen3 Embedding](https://arxiv.org/abs/2506.05176) (2025); Lee et al., [Gemini Embedding](https://arxiv.org/abs/2503.07891) (2025); Vera et al., [EmbeddingGemma](https://arxiv.org/abs/2509.20354) (2025)
- Günther et al., [Late Chunking](https://arxiv.org/abs/2409.04701) (2024); Zhu et al., [LongEmbed](https://arxiv.org/abs/2404.12096) (2024); Warner et al., [ModernBERT](https://arxiv.org/abs/2412.13663) (2024)
- Weller et al., [Promptriever](https://arxiv.org/abs/2409.11136) (2024)

## Check yourself

1. Why do retrieval embedders need different treatment for queries and documents? Give three ways models implement that.
2. What goes wrong if you embed documents with the query instruction? Why is the bug hard to notice?
3. Under a causal mask, why is mean pooling a poor choice, and what are three fixes?
4. Your corpus is 50M short support articles and your latency budget is 30 ms. Argue for or against an 8B LLM-based embedder.
5. A long-context embedder reads 8K tokens. Why might you still chunk a 6K-token document?
6. Explain late chunking. What property of the model does it require, and how does it differ from contextual retrieval?
