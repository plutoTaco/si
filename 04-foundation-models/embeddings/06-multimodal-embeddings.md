# Multimodal Embeddings: CLIP, SigLIP and Beyond

> Put images and text in **one** vector space and you can search photos with sentences, classify images with no labeled examples, find a slide by describing its chart, and feed visual documents to RAG without OCR. The recipe is the same contrastive loss as text embedders, applied across modalities: CLIP and its successors for photos, ColPali for document pages, and natively multimodal LLM embedders that put text, images, video and audio in one space. This chapter builds on [04-foundation-models/02](../02-multimodal-models.md) (ViT, CLIP's place in multimodal models) and [02](02-contrastive-training.md) (InfoNCE).

Run alongside: [`code/26_embeddings_from_scratch.py`](../../code/26_embeddings_from_scratch.py) part 10, a tiny CLIP trained from scratch.

## 1. CLIP: two encoders, one space

CLIP ([Radford et al., 2021](https://arxiv.org/abs/2103.00020)) trains an image encoder (a ViT or ResNet) and a text encoder (a transformer) **from scratch** on 400 million (image, caption) pairs from the web. The task: given a batch of $B$ images and $B$ captions, predict which caption goes with which image.

```mermaid
flowchart LR
    I["B images"] --> IE["image encoder<br/>(ViT)"] --> IV["B image vectors<br/>(normalized)"]
    T["B captions"] --> TE["text encoder<br/>(transformer)"] --> TV["B text vectors<br/>(normalized)"]
    IV & TV --> S["B x B cosine matrix x learned scale"]
    S --> L1["row softmax: image -> its caption"]
    S --> L2["column softmax: caption -> its image"]
    L1 & L2 --> L["average of the two cross-entropies"]
```

The loss is **symmetric InfoNCE**, with a learned temperature:

```math
\mathcal{L} = \frac{1}{2B}\sum_{i=1}^{B}\left[-\log\frac{e^{s_{ii}/\tau}}{\sum_{j} e^{s_{ij}/\tau}} \;-\; \log\frac{e^{s_{ii}/\tau}}{\sum_{j} e^{s_{ji}/\tau}}\right], \qquad s_{ij} = \cos(\text{img}_i, \text{txt}_j)
```

CLIP trained with a batch of 32,768, so each image had 32,767 negative captions, and learned $\tau$ starting from 0.07 (stored as a log-parameterized logit scale, clipped at 100 to keep training stable).

**Zero-shot classification** falls out for free. Write one text prompt per class ("a photo of a {class}"), embed the prompts, and label each image with the nearest prompt. CLIP matched the original ResNet-50's ImageNet accuracy without using any of its 1.28 million labeled training images. Prompt wording matters (averaging several templates, "prompt ensembling", helps), and so does the class name itself.

`code/26` part 10 trains a tiny CLIP: a linear "image" encoder over synthetic pixel features and a bag-of-words text encoder, with the symmetric loss and hand-derived gradients.

| Task on 500 held-out pairs | Result | Chance |
|----------------------------|-------:|-------:|
| Image → its exact caption, recall@1 | 48.8% | 0.2% |
| Caption → its exact image, recall@1 | 50.4% | 0.2% |
| Zero-shot class from a text prompt ("a photo of <class>") | 99.8% | 12.5% |

No image was ever labeled with its class; the class names were only ever seen inside captions. Note the gap between the rows: captions mention only some of the objects in a scene, so matching the exact caption is hard while getting the gist is easy. Real CLIP models have the same character.

## 2. Scaling and improving the recipe

| Model | Key idea | Source |
|-------|----------|--------|
| **ALIGN** | 1.8B noisy alt-text pairs with minimal filtering: scale beats curation | [Jia et al., 2021](https://arxiv.org/abs/2102.05918) |
| **LiT** | Lock a pretrained image encoder and train only the text side; cheaper and often better zero-shot | [Zhai et al., 2021](https://arxiv.org/abs/2111.07991) |
| **OpenCLIP scaling laws** | Open reproductions on LAION data show power-law gains in data, model and compute | [Cherti et al., 2022](https://arxiv.org/abs/2212.07143); [open_clip](https://github.com/mlfoundations/open_clip) |
| **SigLIP** | Replace the softmax with a per-pair sigmoid loss | [Zhai et al., 2023](https://arxiv.org/abs/2303.15343) |
| **SigLIP 2** | Multilingual, adds captioning-based pretraining, self-distillation and masked prediction for better dense features and localization | [Tschannen et al., 2025](https://arxiv.org/abs/2502.14786) |

**The sigmoid loss.** Softmax InfoNCE needs every similarity in the row to normalize, which forces an all-to-all gather across devices. SigLIP treats every (image, text) pair as an independent binary question, "do these match?":

```math
\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B}\sum_{j=1}^{B} \log \sigma\!\big(z_{ij}\,(t\, x_i \cdot y_j + b)\big), \qquad z_{ij} = \begin{cases} +1 & i = j \\ -1 & i \ne j \end{cases}
```

with learned scale $t$ and bias $b$ (the bias starts very negative because almost all pairs are negatives). No global normalization means memory-efficient chunked computation, better results at small batch sizes, and the ability to study batch size on its own: SigLIP found gains flatten out around a batch of 32k. SigLIP-family encoders are now the vision towers of many vision-language models.

## 3. The modality gap

Even after training, image vectors and text vectors occupy **different regions** of the shared sphere. [Liang et al. (2022)](https://arxiv.org/abs/2203.02053) traced this to two causes: each freshly initialized deep encoder maps all inputs into a narrow cone (a different cone per encoder), and contrastive training with a low temperature keeps the modalities a fixed distance apart, because the loss only compares similarities *within* a row and a constant shift between modalities barely changes those comparisons. Changing the gap measurably affects zero-shot accuracy and fairness.

Practical consequences:
- **Do not compare scores across modalities.** In a mixed index of images and text, a text query will usually score text documents higher than equally relevant images, just because of the gap. Use separate indexes and fuse rankings (for example with RRF, [09-rag/01](../../09-rag/01-retrieval-fundamentals.md#3-hybrid-search)), or calibrate per modality.
- **Thresholds are per modality.** A cosine of 0.3 between an image and a caption can be a strong match.

## 4. Known weaknesses of CLIP-style models

| Weakness | Example | Mitigation |
|----------|---------|-----------|
| **Bag-of-words behavior**: weak on word order, relations and attribute binding | "a horse eating grass" vs "grass eating a horse" score similarly ([Yuksekgonul et al., 2022](https://arxiv.org/abs/2210.01936)) | Hard negatives made by reordering captions; VLM-based embedders |
| Counting, negation, spatial relations | "three cups", "no dog", "left of" | A VLM reranker or VLM-based embedder |
| Text inside images, small details | Receipts, charts, screenshots | OCR, or document-specific models (ColPali, section 5) |
| Web-data biases | Demographic and cultural skews in what is "typical" | Evaluate on your population; fairness audits |

## 5. Visual document retrieval: ColPali

Enterprise documents are PDFs, slides and scans where layout, tables and figures carry meaning. The traditional pipeline (OCR, layout detection, table extraction, chunking, text embedding) is slow and brittle. **ColPali** ([Faysse et al., 2024](https://arxiv.org/abs/2407.01449)) skips it: embed the **page image** directly with a vision-language model (PaliGemma), keep one 128-dimensional vector per image patch, and score with ColBERT's MaxSim against the query's token vectors ([05](05-late-interaction-and-sparse.md)).

```mermaid
flowchart LR
    subgraph OLD["Text pipeline"]
        direction LR
        P1["PDF page"] --> OCR["OCR + layout<br/>+ table parsing"] --> CH["chunks"] --> TE["text embedder"]
    end
    subgraph NEW["ColPali"]
        direction LR
        P2["page image"] --> VLM["vision-language model"] --> PV["~1,000 patch vectors"]
        Q["query"] --> QV["query token vectors"]
        PV & QV --> MS["MaxSim late interaction"]
    end
```

ColPali introduced the **ViDoRe** benchmark and largely outperformed OCR-based pipelines while being simpler and end-to-end trainable. Its MaxSim maps also show *which* regions of the page matched, which is useful for citations. The cost is the multi-vector index (about a thousand vectors per page), which is why binary quantization and token pooling are standard companions (see the Qdrant video below).

## 6. Natively multimodal embedders

The newest models start from a vision-language or omni model instead of two separate towers, and accept interleaved inputs (a screenshot plus a question, a video clip plus a transcript):

| Model | What it covers | Source |
|-------|----------------|--------|
| **VLM2Vec** | Converts a VLM into an embedder with task instructions; introduced the MMEB benchmark | [Jiang et al., 2024](https://arxiv.org/abs/2410.05160) |
| **Qwen3-VL-Embedding** (+ reranker) | Text, images, document images and video in one space; 2B and 8B; Matryoshka; 32K inputs | [Li et al., 2026](https://arxiv.org/abs/2601.04720) |
| **Gemini Embedding 2** | Text, image, video and audio, including arbitrary interleaved combinations | [Shanbhogue et al., 2026](https://arxiv.org/abs/2605.27295) |
| **ImageBind** | Six modalities (image, text, audio, depth, thermal, IMU) bound together using images as the hub, so audio and text align without paired audio–text data | [Girdhar et al., 2023](https://arxiv.org/abs/2305.05665) |

Benchmarks: [MIEB](https://arxiv.org/abs/2504.10471) for image embeddings, MMEB for multimodal tasks, ViDoRe for visual documents ([07](07-benchmarking-and-mteb.md)).

## 7. Choosing for multimodal RAG

| Content | Reach for |
|---------|-----------|
| Photos, product images, "find images like this" | CLIP/SigLIP-family dual encoder; fast and cheap |
| Scanned PDFs, slides, charts, forms | ColPali-style visual late interaction, or a VLM embedder on page images |
| Mixed text + images in one result list | Separate indexes per modality, fused ranking ([09-rag/03](../../09-rag/03-advanced-rag.md)) |
| Video and audio | Natively multimodal embedders, or transcripts + text embeddings |
| Fine-grained relations, counting, negation | A VLM reranker on top of any of the above |

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [OpenAI CLIP: ConnectingText and Images (Paper Explained)](https://www.youtube.com/watch?v=T9XSU0pKX2E) | Yannic Kilcher | 48:06 | The CLIP paper: contrastive pretraining, zero-shot prompts, robustness results |
| [#308 SigLIP and SigLIP2](https://www.youtube.com/watch?v=7dTAS2Y8M28) | Data Science Gems | 17:52 | The sigmoid loss vs softmax contrastive learning, and what SigLIP 2 added |
| [ColPali: Vision Language Models for Efficient Document Retrieval](https://www.youtube.com/watch?v=rhJJynv47Pw) | Prompt Engineering | 17:35 | The ColPali paper with a demo, including the patch-level match maps |
| [Optimizing Document Retrieval with ColPali and Qdrant's Binary Quantization](https://www.youtube.com/watch?v=_A90A-grwIc) | Qdrant Vector Search | 8:46 | Making ColPali's multi-vector index affordable with binary quantization |

## Key resources

- ⭐ Radford et al., [CLIP: Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) (2021)
- ⭐ Faysse et al., [ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449) (2024)
- Zhai et al., [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343) (SigLIP, 2023); Tschannen et al., [SigLIP 2](https://arxiv.org/abs/2502.14786) (2025)
- Liang et al., [Mind the Gap: the Modality Gap in Multi-modal Contrastive Representation Learning](https://arxiv.org/abs/2203.02053) (2022)
- Jia et al., [ALIGN](https://arxiv.org/abs/2102.05918) (2021); Zhai et al., [LiT](https://arxiv.org/abs/2111.07991) (2021); Cherti et al., [Reproducible scaling laws for contrastive language-image learning](https://arxiv.org/abs/2212.07143) (2022)
- Yuksekgonul et al., [When and why vision-language models behave like bags-of-words](https://arxiv.org/abs/2210.01936) (2022)
- Girdhar et al., [ImageBind](https://arxiv.org/abs/2305.05665) (2023); Jiang et al., [VLM2Vec](https://arxiv.org/abs/2410.05160) (2024)

## Check yourself

1. Write CLIP's symmetric loss. Why both directions?
2. How does CLIP classify images it was never trained to classify? What can go wrong with the prompt?
3. What problem does SigLIP's sigmoid loss solve, and what does the bias term do?
4. Explain the modality gap and one practical consequence for a search system that indexes both images and text.
5. Give two kinds of query CLIP handles badly and what you would add to fix them.
6. Compare an OCR-plus-text-embedding pipeline with ColPali for a corpus of 2M slide decks: quality, cost and operational complexity.
