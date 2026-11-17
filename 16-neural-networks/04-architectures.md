# The Architecture Zoo

Every architecture is the same recipe (layers of learned linear maps plus nonlinearities, trained by backprop) with a different **inductive bias**: a built-in assumption about the structure of the data. Pick the architecture whose assumptions match your data.

```mermaid
flowchart TB
    NN["Neural network architectures"] --> FF["Feedforward<br/>MLP"]
    NN --> GRID["Grids<br/>CNN, U-Net, ResNet"]
    NN --> SEQ["Sequences<br/>RNN, LSTM, GRU"]
    NN --> ATT["Attention<br/>Transformer, ViT, MoE"]
    NN --> REC["Linear recurrences<br/>SSMs / Mamba, linear attention"]
    NN --> GR["Graphs<br/>GCN, GAT, graph transformers"]
    NN --> GEN["Generative<br/>Autoencoder, VAE, GAN,<br/>diffusion, flows, autoregressive"]
    NN --> PAIR["Similarity<br/>Siamese / two-tower, contrastive"]
    NN --> RL["Decision making<br/>policy & value networks"]
    NN --> OTHER["Others<br/>energy-based, spiking, neural ODEs,<br/>KANs, implicit fields"]
```

## Quick chooser

| Your data | Start with | Why |
|-----------|-----------|-----|
| Tabular (rows of features) | Gradient-boosted trees first; then an MLP | Trees are often stronger on small tabular data; MLPs win with lots of data or mixed inputs |
| Images, video, spectrograms | CNN or Vision Transformer | Locality and translation equivariance (CNN); scale and flexibility (ViT) |
| Text, code, any token sequence | Transformer | Long-range dependencies, parallel training, pretrained models available |
| Very long sequences, streaming | Transformer + efficient attention, or a hybrid with SSM / linear-attention layers | Bounded memory per step |
| Time series | Gradient boosting, simple MLP/CNN baselines, transformers or foundation models for time series | Strong baselines are surprisingly hard to beat |
| Graphs (molecules, networks) | GNN or graph transformer | Permutation symmetry, message passing |
| Sets / point clouds | DeepSets, PointNet, transformers without positions | Order-invariant |
| Pairs to compare (search, matching) | Two-tower (bi-encoder) + cross-encoder reranker | Precompute embeddings, rerank precisely |
| Generate images/audio/video | Diffusion or flow matching (often in a VAE latent space) | Best quality and diversity |
| Generate text | Autoregressive transformer | The LLM recipe |
| Sequential decisions | Policy/value networks trained with RL | Learn from reward |

## 1. Multilayer perceptron (MLP)

```mermaid
flowchart LR
    X["features"] --> L1["Linear → ReLU"] --> L2["Linear → ReLU"] --> O["Linear → output"]
```

Fully connected layers with no structural assumption. The building block of every other architecture: the "feed-forward" sublayer of a transformer is an MLP. **Use for** tabular data, small problems, heads on top of other networks. **Deep dive:** [01-ml-foundations/02](../01-ml-foundations/02-neural-networks.md).

## 2. Convolutional neural networks (CNN)

```mermaid
flowchart LR
    I["image"] --> C1["conv 3×3 → ReLU → pool"] --> C2["conv → ReLU → pool"] --> C3["conv blocks<br/>(residual)"] --> G["global pool"] --> H["classifier"]
```

Small learned filters slid across a grid, sharing weights everywhere. **Inductive bias:** locality and translation equivariance. **Key models:** LeNet, AlexNet, VGG, ResNet, U-Net, MobileNet, EfficientNet, ConvNeXt, YOLO (detection). **Use for** vision on limited compute, edge devices, segmentation, the encoders and decoders of image generators. **Deep dive:** [01-ml-foundations/05](../01-ml-foundations/05-convolutional-networks.md).

## 3. Recurrent networks (RNN, LSTM, GRU)

```mermaid
flowchart LR
    x1["x₁"] --> h1["h₁"] --> h2["h₂"] --> h3["h₃"]
    x2["x₂"] --> h2
    x3["x₃"] --> h3
```

Process a sequence one step at a time, carrying a hidden state. LSTMs and GRUs add gates so information survives many steps. **Limits:** sequential (slow to train), struggle with very long dependencies. **Use for** small streaming or on-device sequence tasks; mostly replaced by transformers, but their ideas returned in modern linear recurrences. **Deep dive:** [01-ml-foundations/04](../01-ml-foundations/04-sequence-models.md).

## 4. Transformers

```mermaid
flowchart LR
    T["tokens"] --> E["embeddings + positions"] --> B["N × (attention + MLP,<br/>residuals, normalization)"] --> O["output head"]
```

Every token attends to every other token; layers alternate attention (communication between positions) and MLPs (computation within each position). **Inductive bias:** very weak, so they need lots of data, and with it they win almost everywhere. **Variants:** decoder-only (GPT, LLMs), encoder-only (BERT, embedding models), encoder–decoder (T5, Whisper), Vision Transformer (images as patches), multimodal models. **Deep dive:** [02-transformers](../02-transformers/), [03-llms](../03-llms/).

## 5. Mixture of Experts (MoE)

A router sends each token to a few of many expert MLPs, so total parameters (knowledge) grow without growing compute per token. Used in most frontier LLMs. **Deep dive:** [02-transformers/06](../02-transformers/06-architecture-variants.md).

## 6. State-space models and linear attention

Mamba, Gated DeltaNet and related layers process sequences with a **fixed-size recurrent state** but train in parallel like transformers. Hybrids that mix a few attention layers with many linear-recurrent layers are a 2025–26 trend for long contexts. **Deep dive:** [02-transformers/06](../02-transformers/06-architecture-variants.md).

## 7. Graph neural networks (GNN)

Nodes repeatedly aggregate messages from their neighbors. **Inductive bias:** permutation symmetry over graph structure. **Key models:** GCN, GraphSAGE, GAT, GIN, graph transformers. **Use for** molecules, social and transaction networks, recommendation, knowledge graphs, weather and physics meshes. **Deep dive:** [01-ml-foundations/07](../01-ml-foundations/07-graph-neural-networks.md).

## 8. Autoencoders and VAEs

```mermaid
flowchart LR
    X["x"] --> ENC["encoder"] --> Z["latent z<br/>(bottleneck)"] --> DEC["decoder"] --> XH["x̂"]
```

Compress, then reconstruct. **VAEs** make the latent space smooth and sampleable; **VQ-VAEs** make it discrete (tokens); **sparse autoencoders** decompose LLM activations into interpretable features. **Use for** compression, anomaly detection, latent spaces for diffusion models, tokenizers for images and audio, interpretability. **Deep dive:** [01-ml-foundations/06](../01-ml-foundations/06-generative-models.md).

## 9. Generative adversarial networks (GANs)

A generator learns to fool a discriminator. Sharp samples, fast one-pass generation, unstable training and mode collapse. Today mostly used as a **loss** inside other systems (image tokenizers, vocoders, few-step diffusion). **Deep dive:** [01-ml-foundations/06](../01-ml-foundations/06-generative-models.md).

## 10. Diffusion and flow-matching models

Learn to reverse a gradual noising process (or a learned velocity field), generating by iterative denoising, usually with a transformer backbone (DiT) in a VAE's latent space. The state of the art for images, video and audio. **Deep dive:** [04-foundation-models/02](../04-foundation-models/02-multimodal-models.md).

## 11. Siamese and two-tower networks

Two copies of an encoder map items into a shared space; train with a contrastive loss so matching pairs end up close. The basis of CLIP, embedding models, face verification and recommendation retrieval. **Deep dive:** [04-foundation-models/03](../04-foundation-models/03-embedding-models.md).

## 12. Policy and value networks

Networks that output action probabilities (policies) or expected returns (values), trained with reinforcement learning: DQN, PPO, AlphaZero's policy-value network, and LLMs during RLHF. **Deep dive:** [01-ml-foundations/08](../01-ml-foundations/08-reinforcement-learning.md), [09](../01-ml-foundations/09-deep-rl-and-policy-gradients.md).

## 13. Structural patterns used everywhere

| Pattern | Idea | Where |
|---------|------|-------|
| **Residual connection** | $y = x + F(x)$ | ResNets, transformers, almost everything deep |
| **Encoder–decoder** | Compress input, then generate output | Translation, speech recognition, U-Net, autoencoders |
| **U-Net** | Encoder–decoder with skip connections at every resolution | Segmentation, diffusion denoisers |
| **Attention** | Content-based weighted averaging | Transformers, now inside CNNs and GNNs too |
| **Gating** | Multiply by a learned 0–1 signal | LSTM, GRU, SwiGLU, gated attention, Mamba |
| **Normalization** | Keep activations well-scaled | BatchNorm (CNNs), LayerNorm/RMSNorm (transformers) |
| **Weight sharing** | Reuse the same weights | Convolutions, RNNs, tied embeddings |
| **Bottleneck** | Narrow layer to compress | Autoencoders, LoRA, ResNet blocks |

## 14. Other families worth knowing

| Family | Idea | Status |
|--------|------|--------|
| **Hopfield networks / energy-based models** | Networks that settle into low-energy states (associative memory); Boltzmann machines are their stochastic cousins | Historically central (2024 Nobel Prize in Physics); modern Hopfield layers relate to attention |
| **Spiking neural networks** | Neurons communicate with discrete spikes over time, like biological ones | Niche; promising for ultra-low-power neuromorphic chips |
| **Neural ODEs** | Treat depth as continuous time; the layer defines a differential equation ([Chen et al., 2018](https://arxiv.org/abs/1806.07366)) | Research; ideas live on in flow matching |
| **Kolmogorov–Arnold Networks (KANs)** | Learnable activation functions on edges instead of fixed ones on nodes ([Liu et al., 2024](https://arxiv.org/abs/2404.19756)) | Research; debated benefits beyond small scientific problems |
| **Capsule networks** | Groups of neurons representing parts and their poses ([Sabour et al., 2017](https://arxiv.org/abs/1710.09829)) | Largely superseded |
| **Physics-informed neural networks (PINNs)** | Add the residual of a physical equation to the loss ([Raissi et al., 2017](https://arxiv.org/abs/1711.10561)) | Used in scientific computing |
| **Implicit neural representations** | A small MLP represents a signal or scene, e.g. NeRF ([Mildenhall et al., 2020](https://arxiv.org/abs/2003.08934)) | 3D vision; partly displaced by Gaussian splatting |
| **Hypernetworks** | One network generates the weights of another ([Ha et al., 2016](https://arxiv.org/abs/1609.09106)) | Research, adapters, personalization |

## Key resources

- ⭐ Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/): chapters on each family with consistent notation
- ⭐ Bronstein et al., [Geometric Deep Learning](https://arxiv.org/abs/2104.13478) (2021): why each architecture's symmetry assumptions matter
- Fjodor van Veen, [The Neural Network Zoo](https://www.asimovinstitute.org/neural-network-zoo/): a visual chart of architectures
- Sebastian Raschka, [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/): how modern LLM architectures differ

## Check yourself

1. What inductive bias does a CNN build in, and why does a ViT need more data to compete?
2. Which architecture would you choose for (a) fraud detection over a transaction network, (b) speech-to-text, (c) predicting house prices from a table?
3. Name three structural patterns shared by CNNs and transformers.
4. Why did transformers replace RNNs, and why are linear recurrences coming back?
5. When would you pick a diffusion model over a GAN, and vice versa?
