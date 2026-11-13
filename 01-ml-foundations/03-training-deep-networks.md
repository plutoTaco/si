# Training Deep Networks

Getting a deep network to train *at all* took two decades of tricks. Transformers rely on all of them. This file covers the ones that matter.

## 1. Initialization

If weights start too large, activations and gradients explode through depth. Too small, and they vanish. The goal is to keep the **variance of activations roughly constant** from layer to layer.

| Scheme | Weight variance | For |
|--------|----------------|-----|
| Xavier/Glorot ([2010](https://proceedings.mlr.press/v9/glorot10a.html)) | $\frac{2}{n_{in} + n_{out}}$ | tanh/sigmoid |
| He/Kaiming ([2015](https://arxiv.org/abs/1502.01852)) | $\frac{2}{n_{in}}$ | ReLU |
| GPT-2 style | $\mathcal{N}(0, 0.02^2)$, residual projections scaled by $1/\sqrt{2L}$ | Transformers |

The $1/\sqrt{2L}$ scaling on the output projection of each residual branch keeps the residual stream from growing with depth $L$ (each block adds two branches: attention + MLP).

## 2. Residual connections

```math
\mathbf{x}_{l+1} = \mathbf{x}_l + F_l(\mathbf{x}_l)
```

```mermaid
flowchart LR
    X["x_l"] --> F["F(x)<br/>attention or MLP"] --> ADD(("+"))
    X -- "identity / skip" --> ADD
    ADD --> Y["x_(l+1)"]
```

Introduced in ResNet ([He et al., 2015](https://arxiv.org/abs/1512.03385)). Benefits:
- **Gradient highway:** $\partial \mathbf{x}_{l+1}/\partial \mathbf{x}_l = I + \partial F/\partial \mathbf{x}_l$, so gradients reach early layers undiminished.
- **Easy identity:** each block only needs to learn a *correction*.
- **The residual stream view:** in transformers, think of $\mathbf{x}$ as a shared communication channel that every layer reads from and writes to ([Elhage et al., 2021](https://transformer-circuits.pub/2021/framework/index.html)). This is the central mental model of mechanistic interpretability.

## 3. Normalization

Normalization keeps activation scales stable so that the optimizer sees a well-conditioned problem.

| | BatchNorm | LayerNorm | RMSNorm |
|---|-----------|-----------|---------|
| Normalizes over | Batch dimension (per feature) | Feature dimension (per token) | Feature dimension (per token) |
| Formula | $\frac{x - \mu_B}{\sigma_B}\gamma + \beta$ | $\frac{x - \mu}{\sigma}\gamma + \beta$ | $\frac{x}{\sqrt{\frac{1}{d}\sum x_i^2 + \epsilon}}\gamma$ |
| Depends on other examples? | Yes (bad for variable-length sequences, small batches, inference) | No | No |
| Used in | CNNs | Original Transformer, BERT, GPT-2 | **Llama, Qwen, DeepSeek, Mistral, Gemma**: modern default |
| Paper | [Ioffe & Szegedy, 2015](https://arxiv.org/abs/1502.03167) | [Ba et al., 2016](https://arxiv.org/abs/1607.06450) | [Zhang & Sennrich, 2019](https://arxiv.org/abs/1910.07467) |

RMSNorm drops the mean-centering and bias. It is cheaper and works just as well.

### Pre-norm vs post-norm

```mermaid
flowchart TB
    subgraph POST["Post-norm (original 2017)"]
        direction TB
        a1["x"] --> a2["Sublayer"] --> a3(("+")) --> a4["LayerNorm"] --> a5["out"]
        a1 --> a3
    end
    subgraph PRE["Pre-norm (GPT-2 onward, modern default)"]
        direction TB
        b1["x"] --> b2["RMSNorm"] --> b3["Sublayer"] --> b4(("+")) --> b5["out"]
        b1 --> b4
    end
```

Pre-norm leaves the residual path clean (pure identity), which makes deep models train stably without careful warmup ([Xiong et al., 2020](https://arxiv.org/abs/2002.04745)). Some recent models add extra norms (e.g., after the sublayer as well, "sandwich" norm, or QK-norm inside attention) for stability at scale.

## 4. Regularization recap

- **Weight decay** via AdamW (0.1 is typical for LLMs)
- **Dropout** is mostly off in large-scale pretraining and sometimes used in fine-tuning
- **Label smoothing** is common in older seq2seq, rare in LLMs
- **Data**: more, deduplicated, diverse data is the strongest regularizer ([05-training/01](../05-training/01-data.md))

## 5. Mixed precision

| Format | Bits (sign/exp/mantissa) | Range | Use |
|--------|------------------------|-------|-----|
| FP32 | 1/8/23 | ~1e±38 | Master weights, optimizer state, reductions |
| FP16 | 1/5/10 | ~6e±4 | Older mixed precision; needs loss scaling |
| **BF16** | 1/8/7 | same as FP32 | **Default training format**: FP32's range, less precision |
| FP8 (E4M3/E5M2) | 1/4/3, 1/5/2 | small | Training matmuls on H100+ with per-tensor/block scaling ([Micikevicius et al., 2022](https://arxiv.org/abs/2209.05433); DeepSeek-V3) |
| FP4 / MXFP4 / NVFP4 | 4 bits + shared scales | tiny | Inference, and emerging training on Blackwell-class GPUs |

The recipe ([Micikevicius et al., 2017](https://arxiv.org/abs/1710.03740)): do matmuls in low precision, keep a **master copy of weights in FP32**, accumulate in FP32, keep numerically sensitive ops (softmax, norms, loss) in FP32.

## 6. Debugging training: a field guide

```mermaid
flowchart TD
    S["Loss not behaving"] --> A{"Loss is NaN/inf?"}
    A -- yes --> A1["Check LR (too high), fp16 overflow,<br/>log of zero, division by zero;<br/>add grad clipping; use bf16"]
    A -- no --> B{"Loss not decreasing at all?"}
    B -- yes --> B1["Overfit ONE batch first.<br/>If you can't, it's a bug:<br/>wrong labels, detached graph,<br/>LR too low, frozen params"]
    B -- no --> C{"Loss spikes?"}
    C -- yes --> C1["Lower LR / longer warmup, clip grads,<br/>QK-norm, z-loss, skip bad batches,<br/>roll back to checkpoint"]
    C -- no --> D{"Train ↓ but val ↑?"}
    D -- yes --> D1["Overfitting: more data, regularize,<br/>fewer epochs, smaller model"]
    D -- no --> E["Plateau: check data quality,<br/>LR schedule, model capacity"]
```

The single best debugging habit (from Karpathy's ["A Recipe for Training Neural Networks"](https://karpathy.github.io/2019/04/25/recipe/)): **overfit a single small batch to ~zero loss before anything else.** If the model can't memorize 16 examples, nothing else matters.

Other habits:
- Check the loss at initialization: for $V$ classes, it should be ≈ $\ln V$ (e.g., $\ln 50257 \approx 10.8$ for GPT-2's vocab). If not, the init or output layer is wrong.
- Log gradient norms per layer, the update/weight ratio (~1e-3 is healthy), and activation statistics.
- Visualize inputs *right before* they enter the model. Most bugs are in the data pipeline.

## Key resources

- ⭐ Karpathy, [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) (2019)
- ⭐ He et al., [Deep Residual Learning](https://arxiv.org/abs/1512.03385) (2015)
- Ba, Kiros & Hinton, [Layer Normalization](https://arxiv.org/abs/1607.06450) (2016)
- Zhang & Sennrich, [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) (2019)
- Xiong et al., [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) (2020)
- Micikevicius et al., [Mixed Precision Training](https://arxiv.org/abs/1710.03740) (2017)
- Google, [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)

## Check yourself

1. Why does GPT-2 scale residual-branch output projections by $1/\sqrt{2L}$?
2. Why did LLMs move from LayerNorm to RMSNorm, and from post-norm to pre-norm?
3. Why is BatchNorm a poor fit for language models?
4. Why is BF16 preferred over FP16 for training?
5. Your new model's initial loss is 3.2 with a 50K vocabulary. What's wrong?
