# Neural Networks

> This chapter is the compact version. For the complete A–Z treatment (history, backprop in matrix form, a full from-scratch library, the architecture zoo, frameworks and a practical training guide), see [16-neural-networks](../16-neural-networks/).

## 1. The neuron

A neuron computes a weighted sum of its inputs plus a bias, then applies a nonlinearity:

```math
y = \phi\Big(\sum_i w_i x_i + b\Big) = \phi(\mathbf{w}^\top\mathbf{x} + b)
```

```mermaid
flowchart LR
    x1((x₁)) -- w₁ --> S["Σ + b"]
    x2((x₂)) -- w₂ --> S
    x3((x₃)) -- w₃ --> S
    S --> A["φ(·)<br/>activation"] --> Y((y))
```

A **layer** is many neurons in parallel: $\mathbf{y} = \phi(W\mathbf{x} + \mathbf{b})$, one matrix multiply.

## 2. The multilayer perceptron (MLP)

Stack layers:

```math
\mathbf{h}_1 = \phi(W_1\mathbf{x} + \mathbf{b}_1), \quad \mathbf{h}_2 = \phi(W_2\mathbf{h}_1 + \mathbf{b}_2), \quad \hat{\mathbf{y}} = W_3\mathbf{h}_2 + \mathbf{b}_3
```

```mermaid
flowchart LR
    X["x<br/>input, d values"] -->|"W₁, b₁ then φ"| H1["h₁<br/>hidden layer 1"]
    H1 -->|"W₂, b₂ then φ"| H2["h₂<br/>hidden layer 2"]
    H2 -->|"W₃, b₃"| Y["ŷ<br/>output logits"]
```

**Why nonlinearity is essential:** without $\phi$, a stack of linear layers collapses to a single linear map ($W_3W_2W_1 = W'$). Nonlinearity lets depth build increasingly abstract features.

**Universal approximation:** an MLP with one hidden layer and enough units can approximate any continuous function on a compact domain ([Cybenko, 1989](https://link.springer.com/article/10.1007/BF02551274); [Hornik, 1991](https://www.sciencedirect.com/science/article/abs/pii/089360809190009T)). This says nothing about how many units you need or whether gradient descent finds them. Depth is what makes it efficient in practice.

> **In transformers:** every block contains an MLP (the "feed-forward network", FFN) that expands width 4× (or ~2.7× with SwiGLU), applies a nonlinearity, and projects back. About **two-thirds of a dense transformer's parameters live in these MLPs**, and interpretability research suggests they store much of the model's factual knowledge ([Geva et al., 2020, "Transformer Feed-Forward Layers Are Key-Value Memories"](https://arxiv.org/abs/2012.14913)).

## 3. Activation functions

| Activation | Formula | Notes |
|-----------|---------|-------|
| Sigmoid | $\frac{1}{1+e^{-x}}$ | Saturates → vanishing gradients; now used for gates |
| Tanh | $\frac{e^x - e^{-x}}{e^x + e^{-x}}$ | Zero-centered; used in LSTMs |
| ReLU | $\max(0, x)$ | Cheap, non-saturating for $x>0$; "dead ReLU" problem |
| GELU | $x\,\Phi(x)$ | Smooth ReLU; BERT, GPT-2/3 ([Hendrycks & Gimpel, 2016](https://arxiv.org/abs/1606.08415)) |
| SiLU / Swish | $x\,\sigma(x)$ | Smooth; used inside SwiGLU |
| **SwiGLU** | $(\text{SiLU}(xW_1) \odot xW_3)\,W_2$ | Gated; the standard FFN in modern LLMs (Llama, Qwen, DeepSeek, Mistral) ([Shazeer, 2020](https://arxiv.org/abs/2002.05202)) |

Gating ($\odot$ = elementwise product) lets the network multiplicatively control information flow. Gating reappears in LSTMs, SwiGLU, Mamba, gated attention and gated linear attention.

The complete guide to activations (20 functions with plots and derivatives, what each model family uses, GLU parameter matching, SwiGLU's outlier problem, and initialization) is [16-neural-networks/08](../16-neural-networks/08-activation-functions.md).

## 4. Output layers

- **Regression:** linear output, MSE loss
- **Classification over $V$ classes:** linear layer to $V$ logits → softmax → cross-entropy
- **Language modeling:** the same as classification, where the classes are the **vocabulary** (32K–256K tokens). The final linear layer is the "LM head" or "unembedding." It is often tied to (shares weights with) the input embedding matrix in smaller models.

## 5. Backprop through an MLP: worked example

Two-layer network, one example: $\mathbf{z}_1 = W_1\mathbf{x}$, $\mathbf{h} = \text{ReLU}(\mathbf{z}_1)$, $\mathbf{z}_2 = W_2\mathbf{h}$, $\mathbf{p} = \text{softmax}(\mathbf{z}_2)$, $L = -\log p_y$.

Backward, applying the chain rule from the output:

```math
\begin{aligned}
\delta_2 &= \frac{\partial L}{\partial \mathbf{z}_2} = \mathbf{p} - \mathbf{y} \\
\frac{\partial L}{\partial W_2} &= \delta_2\,\mathbf{h}^\top \\
\delta_h &= W_2^\top \delta_2 \\
\delta_1 &= \delta_h \odot \mathbb{1}[\mathbf{z}_1 > 0] \quad\text{(ReLU derivative)} \\
\frac{\partial L}{\partial W_1} &= \delta_1\,\mathbf{x}^\top
\end{aligned}
```

Each layer's backward step: (1) multiply by the transposed weight to send the error backward, (2) multiply elementwise by the activation's derivative, (3) take the outer product with the layer input to get the weight gradient. That is all of backprop.

```mermaid
flowchart RL
    L["L"] -- "p − y" --> Z2["z₂"]
    Z2 -- "W₂ᵀ δ₂" --> H["h"]
    H -- "⊙ ReLU′(z₁)" --> Z1["z₁"]
    Z2 -. "δ₂ hᵀ" .-> GW2["∂L/∂W₂"]
    Z1 -. "δ₁ xᵀ" .-> GW1["∂L/∂W₁"]
```

## 6. Embeddings: neural networks for discrete inputs

Words and tokens are discrete IDs. An **embedding layer** is a lookup table $E \in \mathbb{R}^{V\times d}$: token $i$ maps to row $E_i$. Mathematically it is a linear layer applied to a one-hot vector, but implemented as indexing. Embeddings are learned by backprop like any other weight, and similar tokens end up nearby in the space.

## 7. Inductive biases: why architectures differ

An architecture encodes assumptions about the data:

| Architecture | Inductive bias | Best for |
|--------------|----------------|----------|
| MLP | None (fully connected) | Tabular, small inputs |
| CNN ([deep dive](05-convolutional-networks.md)) | Locality + translation equivariance (weight sharing over space) | Images (pre-ViT), audio |
| RNN | Sequential processing, shared weights over time | Sequences (pre-transformer) |
| Transformer | Almost none: all-to-all interaction, learned via attention | Everything, given enough data |
| GNN ([deep dive](07-graph-neural-networks.md)) | Permutation invariance over graph neighbors | Molecules, graphs |

The transformer's weak inductive bias is why it needs lots of data, and why with lots of data it wins: it learns the right structure instead of having it imposed. This is one instance of Sutton's ["The Bitter Lesson"](http://www.incompleteideas.net/IncIdeas/BitterLesson.html) (2019): general methods that scale with compute beat clever hand-engineering.

## Key resources

- ⭐ 3Blue1Brown, [Neural Networks series](https://www.3blue1brown.com/topics/neural-networks): chapters 1–4
- ⭐ Karpathy, [micrograd](https://github.com/karpathy/micrograd) and [makemore](https://github.com/karpathy/makemore) lectures
- Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) (free online book)
- Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) (2020)
- Sutton, [The Bitter Lesson](http://www.incompleteideas.net/IncIdeas/BitterLesson.html) (2019)

## Check yourself

1. Why does a deep network without nonlinearities collapse to a single linear layer?
2. Write the backward pass for a 2-layer ReLU MLP with softmax output.
3. What is an embedding layer mathematically, and how is it trained?
4. What is SwiGLU and why does gating help?
5. What fraction of a dense transformer's parameters are in its MLP blocks, roughly?
