# How Neural Networks Learn

Training is a loop: **predict, measure the error, work out how each weight contributed to it, nudge every weight to reduce it, repeat** millions of times.

```mermaid
flowchart LR
    D["Batch of examples<br/>(x, y)"] --> F["Forward pass<br/>ŷ = f(x; θ)"]
    F --> L["Loss<br/>ℓ(ŷ, y)"]
    L --> B["Backward pass<br/>∂ℓ/∂θ for every weight<br/>(backpropagation)"]
    B --> O["Optimizer step<br/>θ ← θ − η · update"]
    O --> D
```

## 1. Loss functions: defining "wrong"

| Loss | Formula | Use |
|------|---------|-----|
| Mean squared error | $\frac{1}{N}\sum (\hat y - y)^2$ | Regression |
| Huber | quadratic near 0, linear far away | Regression with outliers |
| Cross-entropy | $-\log \hat p_y$ | Classification; the LLM training loss |
| Binary cross-entropy | $-[y \log \hat p + (1-y)\log(1-\hat p)]$ | Binary / multi-label |
| Contrastive (InfoNCE) | cross-entropy over "which item is the match" | Embeddings ([04-foundation-models/03](../04-foundation-models/03-embedding-models.md)) |
| Hinge | $\max(0, 1 - y\hat y)$ | Margin classifiers |

Cross-entropy comes from maximum likelihood ([00-math/03](../00-math/03-probability-and-statistics.md)), and paired with softmax it has the remarkably simple gradient $\partial \ell / \partial \mathbf{z} = \hat{\mathbf{p}} - \mathbf{y}$: prediction minus truth.

## 2. Gradient descent

The gradient $\nabla_\theta \ell$ points uphill on the loss surface, so step the other way:

```math
\theta \leftarrow \theta - \eta \, \nabla_\theta \ell
```

| Variant | Gradient from | Notes |
|---------|--------------|-------|
| Batch GD | Whole dataset | Exact, too slow for real data |
| **Mini-batch SGD** | 32–4,096 examples | The standard; noise helps escape poor regions |
| Momentum | Running average of gradients | Faster along consistent directions |
| **Adam / AdamW** | Per-parameter adaptive step sizes | The default for most networks ([00-math/05](../00-math/05-optimization.md)) |

The **learning rate** $\eta$ is the most important hyperparameter: too high and training diverges, too low and it crawls.

## 3. Backpropagation in matrix form

For an $L$-layer network with pre-activations $\mathbf{z}^l = W^l \mathbf{a}^{l-1} + \mathbf{b}^l$, activations $\mathbf{a}^l = \phi(\mathbf{z}^l)$, input $\mathbf{a}^0 = \mathbf{x}$, define the **error signal** of layer $l$ as $\boldsymbol{\delta}^l = \partial \ell / \partial \mathbf{z}^l$. Then the four equations of backpropagation are:

```math
\begin{aligned}
\boldsymbol{\delta}^L &= \nabla_{\mathbf{a}^L}\ell \odot \phi'(\mathbf{z}^L) &&\text{(1) error at the output}\\
\boldsymbol{\delta}^{l} &= \big((W^{l+1})^\top \boldsymbol{\delta}^{l+1}\big) \odot \phi'(\mathbf{z}^l) &&\text{(2) send the error back one layer}\\
\frac{\partial \ell}{\partial W^l} &= \boldsymbol{\delta}^l\, (\mathbf{a}^{l-1})^\top &&\text{(3) weight gradient}\\
\frac{\partial \ell}{\partial \mathbf{b}^l} &= \boldsymbol{\delta}^l &&\text{(4) bias gradient}
\end{aligned}
```

For softmax + cross-entropy, equation (1) simplifies to $\boldsymbol{\delta}^L = \hat{\mathbf{p}} - \mathbf{y}$.

```mermaid
flowchart RL
    LOSS["loss"] -- "δᴸ = p̂ − y" --> ZL["layer L"]
    ZL -- "δᴸ⁻¹ = (Wᴸ)ᵀ δᴸ ⊙ φ′(zᴸ⁻¹)" --> ZL1["layer L−1"]
    ZL1 -- "…" --> Z1["layer 1"]
    ZL -. "∂ℓ/∂Wᴸ = δᴸ (aᴸ⁻¹)ᵀ" .-> GW["weight gradients"]
    ZL1 -. "∂ℓ/∂Wᴸ⁻¹ = δᴸ⁻¹ (aᴸ⁻²)ᵀ" .-> GW
```

In words: each layer receives an error signal from above, multiplies it by its local derivative, uses it (with the input it saw during the forward pass) to compute its weight gradients, and passes the error down through its transposed weights. **This is exactly what each layer's `backward` method does** in [`code/19_nn_from_scratch.py`](../code/19_nn_from_scratch.py) and what autograd does automatically in frameworks ([00-math/02](../00-math/02-calculus-and-autodiff.md), [15-frameworks/01](../15-frameworks/01-how-frameworks-work.md)).

Cost: the backward pass costs about twice the forward pass, and it needs the forward pass's activations, which is why training uses far more memory than inference.

## 4. Why deep networks were hard to train, and the fixes

| Problem | Cause | Fix |
|---------|-------|-----|
| **Vanishing gradients** | Repeated multiplication by small derivatives (saturating sigmoid/tanh) shrinks the error signal toward zero in early layers | ReLU-family activations, residual connections, normalization, careful initialization, LSTM gates |
| **Exploding gradients** | Repeated multiplication by large weights blows the signal up | Gradient clipping, initialization, normalization |
| **Dead ReLUs** | Units stuck outputting 0 never get gradients | Leaky ReLU / GELU, lower learning rate, good initialization |
| **Poor conditioning** | Features on very different scales | Input normalization, batch/layer normalization, adaptive optimizers |

### Initialization

Weights must start small and random (identical weights would make all units learn the same thing). The scale matters: keep activation variance roughly constant through depth.

| Scheme | Weight variance | For |
|--------|----------------|-----|
| Xavier / Glorot | $2 / (n_{in} + n_{out})$ | tanh, sigmoid |
| He / Kaiming | $2 / n_{in}$ | ReLU family |

### Normalization

Normalize activations so each layer sees a well-scaled input: **BatchNorm** (over the batch; CNNs), **LayerNorm** and **RMSNorm** (over features; transformers). Details in [01-ml-foundations/03](../01-ml-foundations/03-training-deep-networks.md).

### Residual connections

$\mathbf{y} = \mathbf{x} + F(\mathbf{x})$ gives gradients a direct path through the network, which is what made 100+ layer networks trainable ([ResNet](https://arxiv.org/abs/1512.03385)).

## 5. Generalization and regularization

The goal is low error on **new** data, not the training set.

```mermaid
flowchart LR
    U["Underfitting<br/>train error high,<br/>val error high"] --> G["Good fit<br/>both low,<br/>small gap"] --> O["Overfitting<br/>train error low,<br/>val error high"]
```

| Technique | How it helps |
|-----------|-------------|
| More (or augmented) data | The best regularizer of all |
| Weight decay (L2) | Prefers small weights |
| Dropout | Randomly zeroes units during training, preventing co-adaptation |
| Early stopping | Stop when validation loss stops improving |
| Data augmentation | Random crops, flips, noise, mixup: teach invariances |
| Smaller model / fewer epochs | Less capacity to memorize |
| Label smoothing | Softer targets; less overconfidence |
| Batch normalization | Mild regularizing effect from batch noise |

Always keep a **validation set** for decisions and a **test set** you touch once ([01-ml-foundations/01](../01-ml-foundations/01-learning-from-data.md)).

## 6. Hyperparameters, in rough order of importance

| Hyperparameter | Typical starting point |
|----------------|------------------------|
| Learning rate | AdamW 1e-3 (small nets) to 3e-4 (larger); SGD+momentum 0.01–0.1 |
| Batch size | 32–512 for small tasks; as large as memory allows for big models (scale LR accordingly) |
| Architecture size (depth, width) | Start small; grow until validation stops improving |
| LR schedule | Warmup + cosine decay |
| Weight decay | 0.01–0.1 with AdamW |
| Dropout | 0–0.3 |
| Epochs | Until validation loss plateaus (early stopping) |
| Optimizer betas, epsilon | Defaults are usually fine |

How to tune them is covered in [06-practical-guide](06-practical-guide.md).

## 7. Reading training curves

```mermaid
flowchart TD
    C{"What do the loss curves show?"}
    C -- "train loss doesn't decrease" --> A1["Bug or LR too low/high:<br/>overfit one batch first"]
    C -- "train loss decreases, val loss rises" --> A2["Overfitting: regularize,<br/>more data, early stop"]
    C -- "both plateau high" --> A3["Underfitting: bigger model,<br/>longer training, better features"]
    C -- "loss spikes or NaN" --> A4["LR too high, bad data,<br/>numerical issues: clip, lower LR"]
    C -- "both decrease steadily" --> A5["Keep going; consider<br/>more capacity"]
```

## Key resources

- ⭐ 3Blue1Brown, [Backpropagation, intuitively](https://www.3blue1brown.com/lessons/backpropagation) and [Backpropagation calculus](https://www.3blue1brown.com/lessons/backpropagation-calculus)
- ⭐ Nielsen, [How the backpropagation algorithm works](http://neuralnetworksanddeeplearning.com/chap2.html) (the four equations, derived)
- Stanford CS231n, [Backprop notes](https://cs231n.github.io/optimization-2/) and [Neural Networks Part 2: setting up the data and the loss](https://cs231n.github.io/neural-networks-2/)
- Karpathy, [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)
- Glorot & Bengio, [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html) (2010)

## Check yourself

1. Write the four backpropagation equations and explain each in words.
2. Why is the output error for softmax + cross-entropy just $\hat{\mathbf{p}} - \mathbf{y}$?
3. Why can't all weights start at zero?
4. What causes vanishing gradients, and name three fixes.
5. Your training loss falls but validation loss rises after epoch 10. What do you do?
