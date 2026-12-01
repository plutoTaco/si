# 04 · Foundation Models

> A **foundation model** is a model trained on broad data at scale, usually with self-supervision, that can be adapted to a wide range of downstream tasks ([Bommasani et al., 2021](https://arxiv.org/abs/2108.07258)). LLMs are the most prominent kind; vision, audio, multimodal, embedding, code, robotics and science models follow the same paradigm.

## The paradigm shift

```mermaid
flowchart LR
    subgraph OLD["Before (~2018): one model per task"]
        direction TB
        d1["Labeled data A"] --> m1["Model A"]
        d2["Labeled data B"] --> m2["Model B"]
        d3["Labeled data C"] --> m3["Model C"]
    end
    subgraph NEW["After: one foundation, many adaptations"]
        direction TB
        big["Broad unlabeled data<br/>(trillions of tokens, billions of images)"] --> fm["Foundation model"]
        fm --> a1["Prompting"]
        fm --> a2["RAG / tools"]
        fm --> a3["Fine-tuning / LoRA"]
        fm --> a4["Distillation into small models"]
    end
```

Two properties define the paradigm (Bommasani et al.):
- **Emergence**: behavior arises from scale and data rather than being explicitly designed.
- **Homogenization**: the same few models and methods underlie a huge range of applications. That is powerful, but it also means their flaws propagate everywhere.

## The foundation-model lifecycle

```mermaid
flowchart LR
    DATA["Data<br/>collection, filtering,<br/>dedup, mixing"] --> PRE["Pretraining<br/>self-supervised"]
    PRE --> MID["Mid-training<br/>long context, code/math,<br/>high-quality anneal"]
    MID --> POST["Post-training<br/>SFT, preference opt., RL,<br/>safety"]
    POST --> EVAL["Evaluation<br/>capabilities + safety"]
    EVAL --> DEPLOY["Deployment<br/>API / open weights"]
    DEPLOY --> ADAPT["Adaptation<br/>prompting, RAG, agents,<br/>fine-tuning"]
    ADAPT -. "usage data, failures" .-> DATA
```

Modules [05](../05-training/) (training) and [06](../06-reasoning/) (reasoning) cover the middle; [08](../08-context-engineering/)–[14](../14-production/) cover adaptation and deployment.

## Reading order

1. [The Model Landscape](01-model-landscape.md): frontier labs, open-weight families, how to choose a model
2. [Multimodal Models](02-multimodal-models.md): ViT, CLIP, vision-language models, speech, diffusion and flow matching, omni models
3. [Embedding Models](03-embedding-models.md): the overview and map, then a nine-chapter deep dive in [`embeddings/`](embeddings/):
   1. [Geometry](embeddings/01-geometry-and-similarity.md): cosine vs dot product, normalization, pooling, anisotropy and whitening, the single-vector limit (LIMIT)
   2. [Contrastive Training](embeddings/02-contrastive-training.md): InfoNCE, temperature, in-batch and hard negatives, false negatives, distillation, the training pipeline
   3. [Matryoshka and Quantization](embeddings/03-matryoshka-and-quantization.md): truncatable vectors, int8, binary, rescoring
   4. [Instruction-Tuned, LLM-Based and Long-Context Embedders](embeddings/04-instruction-llm-and-long-context.md): prefixes, decoder LLMs as encoders, long context, late chunking
   5. [Late Interaction and Learned Sparse](embeddings/05-late-interaction-and-sparse.md): ColBERT, PLAID, MUVERA, SPLADE, BGE-M3
   6. [Multimodal Embeddings](embeddings/06-multimodal-embeddings.md): CLIP, SigLIP, the modality gap, ColPali
   7. [Benchmarking and MTEB](embeddings/07-benchmarking-and-mteb.md): MTEB, MMTEB, BEIR, BRIGHT, the pitfalls, your own eval
   8. [Choosing, Fine-Tuning and Serving](embeddings/08-choosing-fine-tuning-and-serving.md): selection, fine-tuning with and without labels, serving, cost, index operations, privacy
   9. [Embeddings in RAG](embeddings/09-embeddings-in-rag.md): how embedders meet chunking, hybrid search and reranking in [09-rag](../09-rag/)
4. [Open vs Closed Models](04-open-vs-closed-models.md): open-weight vs open-source vs closed, the openness spectrum, licenses, the capability gap, a decision framework, deployment options, API vs self-hosting economics, safety and the openness debate, supply-chain security, hybrid strategies

## Hands-on

- [`code/15_model_sizing.py`](../code/15_model_sizing.py): GPU memory for open models (weights + KV cache) and the break-even point between self-hosting and an API
- [`code/26_embeddings_from_scratch.py`](../code/26_embeddings_from_scratch.py): embedding models in NumPy with hand-derived gradients: similarity and anisotropy, a bi-encoder trained with InfoNCE, temperature and negatives, hard and false negatives, Matryoshka, int8 and binary quantization with rescoring, ColBERT MaxSim, SPLADE-style sparse vectors, a tiny CLIP, retrieval metrics and the winner's curse, the single-vector dimension limit, and cost

## Types of foundation models

| Type | Input → Output | Examples (families) |
|------|----------------|---------------------|
| Language (LLM) | text → text | GPT, Claude, Gemini, Llama, Qwen, DeepSeek, Mistral |
| Reasoning | text → long thinking → text | o-series / GPT-5 thinking, Claude extended thinking, Gemini thinking, DeepSeek-R1, Qwen3 thinking |
| Code | text/code → code | Codex-style and coder variants of the above |
| Vision-language (VLM) | image + text → text | GPT-4o-class, Claude, Gemini, Qwen-VL, LLaVA lineage |
| Image/video generation | text → image/video | Diffusion / flow-matching models (Stable Diffusion, FLUX, Imagen, Veo, Sora-class) |
| Speech | audio ↔ text | Whisper (ASR), neural TTS, native speech-to-speech models |
| Embedding | text/image → vector | OpenAI/Cohere/Voyage/Google embeddings, BGE, E5, GTE, Jina, Nomic |
| Omni / any-to-any | text+image+audio(+video) ↔ same | GPT-4o-class, Gemini, Qwen-Omni |
| Science & robotics | domain data | AlphaFold (protein structure), vision-language-action robot models |

## Must-read papers

- ⭐ Bommasani et al., [On the Opportunities and Risks of Foundation Models](https://arxiv.org/abs/2108.07258) (2021)
- ⭐ Radford et al., [CLIP: Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) (2021)
- ⭐ Dosovitskiy et al., [ViT: An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) (2020)
- Liu et al., [LLaVA: Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) (2023)
- Reimers & Gurevych, [Sentence-BERT](https://arxiv.org/abs/1908.10084) (2019) and Muennighoff et al., [MTEB](https://arxiv.org/abs/2210.07316) (2022): the starting points for embedding models; the full list is in [the embeddings series](embeddings/)
- Rombach et al., [Latent Diffusion Models](https://arxiv.org/abs/2112.10752) (2021)
- OpenAI, [GPT-4 Technical Report](https://arxiv.org/abs/2303.08774) (2023)
- Gemini Team, [Gemini: A Family of Highly Capable Multimodal Models](https://arxiv.org/abs/2312.11805) (2023)
- Kapoor et al., [On the Societal Impact of Open Foundation Models](https://arxiv.org/abs/2403.07918) (2024) and the OSI's [Open Source AI Definition](https://opensource.org/ai/open-source-ai-definition) (2024)
