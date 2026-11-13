# Multimodal Models

The transformer is modality-agnostic: if you can turn something into a sequence of vectors, a transformer can process it. Multimodal models are mostly about **how to turn images, audio and video into tokens** (and back).

## 1. Vision Transformer (ViT)

[Dosovitskiy et al. (2020)](https://arxiv.org/abs/2010.11929): cut an image into patches, flatten each patch, linearly project it into an embedding: each patch is a "token."

```mermaid
flowchart LR
    IMG["224×224 image"] --> P["Split into 16×16 patches<br/>→ 14×14 = 196 patches"]
    P --> LIN["Flatten + linear projection<br/>each patch → d-dim vector"]
    LIN --> POS["+ position embeddings<br/>(+ [CLS] token)"]
    POS --> ENC["Transformer encoder"]
    ENC --> OUT["Patch features / [CLS] embedding"]
```

With enough data, ViTs match or beat CNNs, which is another case of a weak inductive bias winning at scale.

## 2. CLIP: aligning images and text

[Radford et al. (2021)](https://arxiv.org/abs/2103.00020) trained an image encoder and a text encoder **contrastively** on 400M (image, caption) pairs: matching pairs should have high cosine similarity, mismatched pairs low.

```mermaid
flowchart LR
    I["N images"] --> IE["Image encoder (ViT)"] --> IV["I₁ … I_N"]
    T["N captions"] --> TE["Text encoder"] --> TV["T₁ … T_N"]
    IV --> S["N×N similarity matrix<br/>maximize diagonal (true pairs),<br/>minimize off-diagonal"]
    TV --> S
```

Loss: symmetric cross-entropy (InfoNCE) over rows and columns of the similarity matrix ([00-math/04](../00-math/04-information-theory.md)). SigLIP replaces the softmax with a pairwise sigmoid loss, which scales better ([Zhai et al., 2023](https://arxiv.org/abs/2303.15343)).

Uses: zero-shot classification ("a photo of a {label}"), image search, the vision encoder inside most VLMs, and text conditioning for image generators.

## 3. Vision-language models (VLMs)

### The dominant recipe: encoder + projector + LLM

```mermaid
flowchart LR
    IMG["Image"] --> VE["Vision encoder<br/>(CLIP/SigLIP ViT)"]
    VE --> PR["Projector<br/>(MLP or resampler)"]
    PR --> VT["Visual tokens<br/>(e.g., 256–2,000+ per image)"]
    TXT["Text prompt"] --> TT["Text tokens"]
    VT --> LLM["Decoder LLM"]
    TT --> LLM
    LLM --> ANS["Text answer"]
```

Training typically goes in stages: (1) train only the projector on caption data to align spaces, (2) unfreeze more and train on visual instruction data, (3) post-train like a text LLM.

| Approach | How images enter the LLM | Examples |
|----------|-------------------------|----------|
| Projector / "LLaVA-style" | Visual tokens concatenated with text tokens | LLaVA ([Liu et al., 2023](https://arxiv.org/abs/2304.08485)), Qwen-VL, many open VLMs |
| Cross-attention | LLM layers cross-attend to image features | Flamingo ([Alayrac et al., 2022](https://arxiv.org/abs/2204.14198)), Llama 3.2 Vision |
| Query transformer | Learned queries compress image features to a fixed number of tokens | BLIP-2 ([Li et al., 2023](https://arxiv.org/abs/2301.12597)) |
| Early fusion / native | Images tokenized into the same sequence from pretraining onward | Chameleon ([2024](https://arxiv.org/abs/2405.09818)), frontier "omni" models |

**Resolution matters:** documents, charts and UIs need high resolution. Modern VLMs tile images or use dynamic resolution, which can mean thousands of visual tokens per image, a real cost and latency factor.

**Computer use / GUI agents** are VLMs that read screenshots and output actions (clicks, keystrokes). See [10-agents](../10-agents/).

## 4. Speech and audio

- **ASR:** Whisper ([Radford et al., 2022](https://arxiv.org/abs/2212.04356)) is an encoder–decoder transformer on log-mel spectrograms, trained on 680K hours of weakly supervised audio.
- **Neural audio codecs** (SoundStream, EnCodec, Mimi) compress audio into discrete tokens at a low frame rate, so an LM can generate audio as token sequences.
- **Speech-to-speech models** process and generate audio tokens directly instead of chaining ASR → LLM → TTS, which cuts latency and keeps prosody and emotion. Cascades remain common in production because they are easier to control and debug.

```mermaid
flowchart LR
    subgraph CASCADE["Cascade (controllable)"]
        direction LR
        a1["Speech"] --> a2["ASR"] --> a3["LLM"] --> a4["TTS"] --> a5["Speech"]
    end
    subgraph NATIVE["Native speech-to-speech (low latency)"]
        direction LR
        b1["Speech"] --> b2["Audio tokenizer"] --> b3["Multimodal LM"] --> b4["Audio decoder"] --> b5["Speech"]
    end
```

## 5. Image and video generation: diffusion and flow matching

### Diffusion

**Forward process:** gradually add Gaussian noise to an image $\mathbf{x}_0$ over $T$ steps until it becomes pure noise:

```math
\mathbf{x}_t = \sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\,\boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon}\sim\mathcal{N}(0, I)
```

**Reverse process:** train a network to predict the noise and remove it step by step ([Ho et al., 2020, DDPM](https://arxiv.org/abs/2006.11239)):

```math
\mathcal{L} = \mathbb{E}_{\mathbf{x}_0, \boldsymbol\epsilon, t}\left[\big\|\boldsymbol\epsilon - \boldsymbol\epsilon_\theta(\mathbf{x}_t, t, \mathbf{c})\big\|^2\right]
```

```mermaid
flowchart LR
    N["Pure noise x_T"] -->|"denoise"| X3["x_(T−1)"] -->|"denoise"| X2["…"] -->|"denoise"| X0["Image x₀"]
    C["Text condition c<br/>(text encoder)"] -.-> X3
    C -.-> X2
    C -.-> X0
```

Key developments:
- **Latent diffusion** ([Rombach et al., 2021](https://arxiv.org/abs/2112.10752)): diffuse in a compressed VAE latent space, not pixels. This is the basis of Stable Diffusion. (VAEs, and the GAN losses used to train their decoders, are covered in [01-ml-foundations/06](../01-ml-foundations/06-generative-models.md).)
- **Classifier-free guidance** ([Ho & Salimans, 2022](https://arxiv.org/abs/2207.12598)): mix conditional and unconditional predictions, $\hat\epsilon = \epsilon_\theta(\mathbf{x}_t,\varnothing) + w\,[\epsilon_\theta(\mathbf{x}_t,\mathbf{c}) - \epsilon_\theta(\mathbf{x}_t,\varnothing)]$, to trade diversity for prompt adherence.
- **Diffusion Transformers (DiT)** ([Peebles & Xie, 2022](https://arxiv.org/abs/2212.09748)): replace the U-Net with a transformer over latent patches. This scales like LLMs and underlies most modern image and video models.
- **Flow matching / rectified flow** ([Lipman et al., 2022](https://arxiv.org/abs/2210.02747); [Liu et al., 2022](https://arxiv.org/abs/2209.03003)): learn a velocity field that transports noise to data along (nearly) straight paths. Fewer sampling steps, simpler training. Used in Stable Diffusion 3 ([Esser et al., 2024](https://arxiv.org/abs/2403.03206)) and FLUX.
- **Video** = DiT over spatio-temporal latent patches, with much larger compute.

Autoregressive image generation (images as discrete tokens predicted by an LLM) has also become competitive and is used by some native "omni" models.

## 6. Any-to-any ("omni") models

Frontier models increasingly take text, images, audio and video as input and produce text, images and audio as output, sharing one backbone. Benefits: lower latency, cross-modal reasoning, a single API. Costs: harder evaluation and safety (new attack surfaces such as prompt injection inside images or audio).

## 7. Engineering considerations

- **Token cost of images**: check how many tokens your provider charges per image at the resolution you send. Downscale when detail doesn't matter.
- **OCR vs VLM**: for clean documents, dedicated OCR/layout models may be cheaper and more accurate; VLMs win on messy, visual, or reasoning-heavy documents.
- **Multimodal RAG**: embed page images directly (e.g., ColPali, [Faysse et al., 2024](https://arxiv.org/abs/2407.01449)) instead of extracting text first.
- **Security**: text inside images is an injection vector; treat images from untrusted sources like untrusted text ([12-guardrails-and-safety](../12-guardrails-and-safety/)).

## Key resources

- ⭐ Dosovitskiy et al., [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) (2020)
- ⭐ Radford et al., [CLIP](https://arxiv.org/abs/2103.00020) (2021)
- ⭐ Liu et al., [LLaVA: Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) (2023)
- ⭐ Ho et al., [DDPM](https://arxiv.org/abs/2006.11239) (2020) and Rombach et al., [Latent Diffusion](https://arxiv.org/abs/2112.10752) (2021)
- Peebles & Xie, [DiT: Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748) (2022)
- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) (2022)
- Lilian Weng, [What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)
- Hugging Face, [Vision Language Models Explained](https://huggingface.co/blog/vlms)

## Check yourself

1. How does a ViT turn an image into tokens? How many tokens is a 224×224 image with 16×16 patches?
2. Explain CLIP's training objective and how it enables zero-shot classification.
3. Draw the encoder–projector–LLM VLM architecture and describe its training stages.
4. What does a diffusion model learn to predict, and what does classifier-free guidance do?
5. What is the trade-off between a speech cascade and a native speech-to-speech model?
