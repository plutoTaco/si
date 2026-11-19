# Activation Functions: The Complete Guide

> An activation function is the small nonlinear function applied after a layer's weighted sum. It is the only thing that stops a deep network from collapsing into one matrix multiply, and the choice of activation decides how gradients flow, how weights must be initialized, how fast inference runs and how well the model quantizes. This chapter covers every activation in real use today, from sigmoid to SwiGLU, and shows which models use which and why.

Run alongside: [`code/20_activation_functions.py`](../code/20_activation_functions.py). It implements all 20 activations below, checks every derivative against finite differences, and reproduces each experiment in this chapter in about 15 seconds.

## 1. What an activation does

A layer computes $\mathbf{z} = W\mathbf{x} + \mathbf{b}$ (a linear map) and then $\mathbf{a} = \phi(\mathbf{z})$, applying $\phi$ to every element. Without $\phi$, stacked layers collapse into one: $W_3 W_2 W_1 \mathbf{x} = W' \mathbf{x}$ ([01, section 6](01-what-is-a-neural-network.md#6-activation-functions)). With it, a network can approximate any continuous function given enough units (the universal approximation theorem).

```mermaid
flowchart LR
    X["input x"] --> L["linear: z = W x + b"] --> A["activation: a = φ(z)<br/>(element by element)"] --> N["next layer"]
    A -. "backward pass multiplies<br/>the gradient by φ′(z)" .-> L
```

The backward pass multiplies every gradient by $\phi'(\mathbf{z})$ ([02, backprop](02-how-neural-networks-learn.md#3-backpropagation-in-matrix-form)), so the *derivative* matters as much as the function itself.

### The properties that matter

| Property | Why it matters | Good | Bad |
|----------|----------------|------|-----|
| **Gradient size** | Backprop multiplies by $\phi'$ once per layer; values far below 1 vanish, far above 1 explode | ReLU ($\phi' = 1$ for $z>0$) | Sigmoid ($\phi' \le 0.25$) |
| **Saturation** | Flat regions give near-zero gradients and stall learning | Unbounded above: ReLU, GELU | Sigmoid, tanh at large $\lvert z \rvert$ |
| **Zero-centered output** | Outputs all of one sign make gradient updates zig-zag | tanh, GELU, SiLU | Sigmoid, ReLU |
| **Smoothness** | A continuous derivative gives smoother optimization | GELU, SiLU, Mish | ReLU (kink at 0) |
| **Sparsity** | Exact zeros let inference skip work | ReLU, squared ReLU | GELU, SiLU (almost never exactly 0) |
| **Cost** | Runs on every element of every hidden layer | ReLU (a comparison) | GELU with exact `erf` |
| **Bounded range** | Helps low-precision and quantized inference | ReLU6, hard-swish, tanh | SwiGLU (grows like $x^2$) |
| **Monotonic** | Not required; the best modern ones are not | — | — |

## 2. The family tree

```mermaid
flowchart TB
    C["<b>Squashing</b> (1980s–2000s)<br/>sigmoid · tanh · hard-sigmoid · hard-tanh"]
    R["<b>Rectifiers</b> (2010–2017)<br/>ReLU · Leaky ReLU · PReLU · ReLU6 · ELU · SELU"]
    S["<b>Smooth, self-gated</b> (2016–2019)<br/>GELU · SiLU / Swish · Mish · hard-swish"]
    P["<b>Power and sparse</b> (2021–today)<br/>squared ReLU · xIELU"]
    G["<b>Gated linear units</b> (2016–today)<br/>GLU · ReGLU · GeGLU · SwiGLU (the LLM default)"]
    O["<b>Output and normalizing</b><br/>softmax · sigmoid · softplus · tanh soft-capping"]
    X["<b>Special purpose</b><br/>Snake (audio) · sine (SIREN) · learnable (KAN)"]
    C -->|"saturation fixed by"| R
    R -->|"smoothed into"| S
    R -->|"raised to a power"| P
    S -->|"used as the gate in"| G
    O ~~~ X
```

All the hidden-layer activations, with their derivatives:

![Sixteen activation functions plotted with their derivatives](images/activation-zoo.svg)

## 3. Squashing functions: sigmoid and tanh

```math
\sigma(x) = \frac{1}{1+e^{-x}}, \qquad \sigma'(x) = \sigma(x)\,\bigl(1-\sigma(x)\bigr) \le \tfrac14
```

```math
\tanh(x) = 2\sigma(2x) - 1, \qquad \tanh'(x) = 1 - \tanh^2(x) \le 1
```

Sigmoid maps to (0, 1); tanh is the same S-curve stretched to (−1, 1) and centered on zero. Both **saturate**: for $\lvert x \rvert > 4$ the slope is almost zero. Sigmoid's slope never exceeds 0.25, so ten stacked sigmoid layers shrink a gradient by at least $0.25^{10} \approx 10^{-6}$. That is the classic **vanishing-gradient problem**, and the reason sigmoid hidden layers disappeared after 2010.

They are far from dead, though. They are the right tool wherever you need a value in a fixed range:

| Where | Function | Why |
|-------|----------|-----|
| LSTM and GRU gates | sigmoid | A gate is a 0–1 "how much to let through" |
| LSTM cell output, RNN state | tanh | Bounded and zero-centered |
| Binary and multi-label outputs | sigmoid | Each output is an independent probability |
| Mixture-of-experts routers | sigmoid (DeepSeek-V3) or softmax | Affinity score per expert ([section 8](#8-output-activations-and-normalizers)) |
| Bounded actions in RL (SAC, PPO policies) | tanh | Squash to the action range |
| GAN generator output (DCGAN) | tanh | Pixel values in [−1, 1] |
| Logit soft-capping (Gemma 2) | tanh | Smoothly limit how large logits can get |

**Hard-sigmoid** $\text{clip}\bigl(\tfrac{x+3}{6}, 0, 1\bigr)$ and **hard-tanh** $\text{clip}(x, -1, 1)$ are piecewise-linear approximations for phones and integer hardware, used inside MobileNetV3's hard-swish and squeeze-and-excitation blocks.

## 4. Rectifiers: ReLU and its variants

```math
\text{ReLU}(x) = \max(0, x), \qquad \text{ReLU}'(x) = \begin{cases} 1 & x > 0 \\ 0 & x < 0 \end{cases}
```

ReLU ([Nair & Hinton, 2010](https://www.cs.toronto.edu/~fritz/absps/reluICML.pdf); [Glorot, Bordes & Bengio, 2011](https://proceedings.mlr.press/v15/glorot11a.html)) made deep networks trainable. Its slope is exactly 1 for positive inputs, so gradients pass through active units undiminished. It costs one comparison, and about half its outputs are exactly zero, so representations are sparse. It is also **scale-invariant**: $\text{ReLU}(cz) = c\,\text{ReLU}(z)$ for $c>0$, which is why He initialization keeps the signal at a constant size through any depth ([section 9](#9-activations-and-initialization-are-one-decision)).

Its weakness is the **dying ReLU**. A unit whose pre-activation is negative for every input outputs 0 everywhere, gets exactly zero gradient, and can never recover. In `code/20`, one burst of Adam at learning rate 0.3 left **73 of 128 units permanently dead**: 1,000 further gentle steps revived none of them. Leaky ReLU units knocked into the same state still have slope 0.01, and 48 of 68 recovered.

| Variant | Formula | Notes | Used in |
|---------|---------|-------|---------|
| **Leaky ReLU** ([Maas et al., 2013](https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf)) | $\max(\alpha x, x)$, $\alpha \approx 0.01$–$0.2$ | Never fully dead | GAN discriminators, HiFi-GAN, older YOLO versions |
| **PReLU** ([He et al., 2015](https://arxiv.org/abs/1502.01852)) | Leaky ReLU with a learned $\alpha$ (one per channel) | The paper that first beat human-level ImageNet accuracy | Some CNNs, super-resolution models |
| **ReLU6** ([MobileNetV2](https://arxiv.org/abs/1801.04381)) | $\min(\max(0,x), 6)$ | Bounded, so it quantizes well | MobileNetV2, mobile CNNs |
| **ELU** ([Clevert et al., 2015](https://arxiv.org/abs/1511.07289)) | $x$ if $x>0$, else $\alpha(e^x - 1)$ | Smooth negative side; mean activation closer to 0 | Less common today |
| **SELU** ([Klambauer et al., 2017](https://arxiv.org/abs/1706.02515)) | $\lambda \cdot \text{ELU}_\alpha(x)$, $\lambda \approx 1.0507$, $\alpha \approx 1.6733$ | **Self-normalizing**: with LeCun init, activations converge to mean 0 and variance 1 | Deep MLPs without normalization layers |

ReLU is still the default for MLPs on tabular data, most CNNs (ResNet and its descendants) and NeRF. It is also making a comeback in efficient LLMs, because its exact zeros can be skipped at inference time ([section 7](#7-power-and-sparse-activations)).

## 5. Smooth, self-gated activations: GELU, SiLU, Mish

These multiply the input by a smooth gate between 0 and 1 that depends on the input itself:

```math
\text{GELU}(x) = x\,\Phi(x) = \tfrac12 x\Bigl(1 + \operatorname{erf}\bigl(x/\sqrt2\bigr)\Bigr) \qquad \text{SiLU}(x) = x\,\sigma(x) \qquad \text{Mish}(x) = x \tanh\bigl(\text{softplus}(x)\bigr)
```

$\Phi$ is the standard normal CDF. GELU ([Hendrycks & Gimpel, 2016](https://arxiv.org/abs/1606.08415)) can be read as "keep $x$ with probability $\Phi(x)$": a smooth, deterministic version of dropout-like gating. SiLU appeared in [Elfwing et al. (2017)](https://arxiv.org/abs/1702.03118) and was rediscovered by an automated search as **Swish**, $x\,\sigma(\beta x)$ ([Ramachandran et al., 2017](https://arxiv.org/abs/1710.05941)); with $\beta = 1$ the two are identical. Mish ([Misra, 2019](https://arxiv.org/abs/1908.08681)) is a close cousin.

![ReLU, Softplus, GELU, SiLU and Mish near zero](images/smooth-relus.svg)

What they share:

- **Smooth everywhere**, so there is no kink at 0 and no dead units.
- **Non-monotonic**: a small **negative dip** (GELU's minimum is −0.17 at x = −0.75; SiLU's is −0.28 at x = −1.28), so small negative inputs pass a small negative signal.
- **Slope 0.5 at 0**, which matters for initialization ([section 9](#9-activations-and-initialization-are-one-decision)).
- **ReLU-like for large inputs**, so there is no saturation on the positive side.

| Activation | Used in |
|------------|---------|
| **GELU** | BERT, RoBERTa, GPT-2, GPT-3, ViT, ConvNeXt, Whisper, DiT |
| **SiLU / Swish** | EfficientNet, YOLOv5–v8, Stable Diffusion's U-Net, Mamba, and the gate inside SwiGLU |
| **Mish** | YOLOv4 |
| **Hard-swish** $x \cdot \text{ReLU6}(x+3)/6$ ([MobileNetV3](https://arxiv.org/abs/1905.02244)) | MobileNetV3 and other phone-sized CNNs |

### Approximations you will meet in real code

| Form | Formula | Max error vs exact | Where |
|------|---------|--------------------|-------|
| **tanh-GELU** | $\tfrac12 x\bigl(1 + \tanh\bigl(\sqrt{2/\pi}\,(x + 0.044715x^3)\bigr)\bigr)$ | $4.7\times10^{-4}$ | GPT-2 (`gelu_new`), Gemma (`gelu_pytorch_tanh`), DiT |
| **QuickGELU** | $x\,\sigma(1.702x)$ | $2.0\times10^{-2}$ | OpenAI's CLIP |
| **Hard-swish** | $x \cdot \text{ReLU6}(x+3)/6$ | $0.14$ (vs SiLU) | MobileNetV3 |

(Errors measured in `code/20`.) The practical lesson: a checkpoint trained with one form should be run with the same form. Hugging Face configs name it in `hidden_act` / `hidden_activation`; swapping `gelu` for `gelu_pytorch_tanh` silently changes every output slightly.

## 6. Gated linear units: why every modern LLM uses SwiGLU

A **gated linear unit** multiplies two linear projections of the same input, one of them passed through an activation ([Dauphin et al., 2016](https://arxiv.org/abs/1612.08083)):

```math
\text{GLU}(\mathbf{x}) = \phi(\mathbf{x}W_{\text{gate}}) \odot (\mathbf{x}W_{\text{up}})
```

[Shazeer (2020)](https://arxiv.org/abs/2002.05202) tried every choice of $\phi$ inside a transformer's feed-forward block and found the gated versions clearly better than the plain ReLU/GELU MLP. Famously, the paper offers no theory and attributes their success "as all else, to divine benevolence."

| Variant | $\phi$ | Used in |
|---------|--------|---------|
| GLU | sigmoid | Gated CNNs for language (2016) |
| Bilinear | none | Research |
| ReGLU | ReLU | Research |
| **GeGLU** | GELU | T5 v1.1, Gemma 1–3, ModernBERT, Stable Diffusion's transformer blocks |
| **SwiGLU** | SiLU (Swish) | PaLM, Llama 1–4, Mistral and Mixtral, Qwen 2.5 and 3, DeepSeek-V3 and R1, OLMo 2, gpt-oss (clamped) |

The full transformer feed-forward block with SwiGLU:

```math
\text{FFN}_{\text{SwiGLU}}(\mathbf{x}) = \Bigl(\text{SiLU}(\mathbf{x}W_{\text{gate}}) \odot \mathbf{x}W_{\text{up}}\Bigr)\,W_{\text{down}}
```

```mermaid
flowchart LR
    X["x<br/>(d)"] --> G["W_gate<br/>d → d_ff"] --> S["SiLU"] --> M(("⊙"))
    X --> U["W_up<br/>d → d_ff"] --> M
    M --> D["W_down<br/>d_ff → d"] --> Y["output<br/>(d)"]
```

**Three matrices instead of two.** A plain FFN has $W_1$ and $W_2$ with $d_{ff} = 4d$, so $8d^2$ weights. SwiGLU has three, so to keep the same budget $d_{ff} = \tfrac{8}{3}d$. For $d = 4096$ that is 10,922, which Llama rounds up to 11,008 for hardware efficiency.

**Why it works.** A plain MLP can only add up piecewise-linear bumps, so a product of two inputs takes many units to approximate. A GLU multiplies two projections directly, so products are cheap to represent. In `code/20`, on a target built from products of inputs, every gated variant beat every plain MLP at the same parameter count:

| Model (≈645 parameters each) | Test MSE |
|-------------------------------|---------:|
| MLP, ReLU | 0.159 |
| MLP, GELU | 0.090 |
| MLP, SiLU | 0.064 |
| GLU (sigmoid gate) | 0.020 |
| GeGLU | 0.027 |
| **SwiGLU** | **0.025** |
| ReGLU | 0.037 |
| Bilinear (no activation; cannot fit the sin term) | 0.114 |

Gating is a recurring idea: LSTM gates, SwiGLU, Mamba's output gate, and gated attention all multiply a signal by a learned, input-dependent factor. For a walkthrough of SwiGLU in Llama, see Umar Jamil's [LLaMA explained, SwiGLU section](https://www.youtube.com/watch?v=Mn_9W1nCFLo&t=3847s).

### The catch: SwiGLU grows like a square

For large inputs SiLU behaves like the identity, so when the gate and up projections align, SwiGLU ≈ $x \cdot x = x^2$. At $x = 100$ a ReLU MLP outputs 100 and SwiGLU outputs 10,000. Over long training runs this amplifies rare outliers:

- **FP8 training.** [Fishman et al. (2024)](https://arxiv.org/abs/2409.12517) traced divergence in trillion-token FP8 runs, appearing after about 200B tokens, to SwiGLU outlier amplification, and fixed it with **Smooth-SwiGLU**, a rescaling that leaves the function unchanged.
- **gpt-oss** clamps both branches, with $\alpha = 1.702$ and limit 7 (from the reference implementation; see the [model card](https://arxiv.org/abs/2508.10925)):

```math
g = \min(x W_{\text{gate}},\, 7), \quad u = \operatorname{clip}(x W_{\text{up}},\, -7,\, 7), \quad \text{out} = g\,\sigma(1.702\,g)\,(u + 1)
```

  The output can never exceed about $7 \times 8 = 56$ (checked in `code/20`).
- **Newer proposals** such as [PowLU (2026)](https://arxiv.org/abs/2605.25704) target the same instability. They are research preprints, not yet standard.

## 7. Power and sparse activations

**Squared ReLU**, $\max(0, x)^2$, was found by an architecture search in [Primer (So et al., 2021)](https://arxiv.org/abs/2109.08668) and is used in NVIDIA's hybrid Mamba–Transformer [Nemotron-H](https://arxiv.org/abs/2504.03624). It has the power-law growth of a GLU without a third matrix, and it keeps ReLU's exact zeros.

**Activation sparsity is a speed feature.** If a hidden unit is exactly 0, its whole row of $W_{\text{down}}$ can be skipped. In `code/20`, ReLU and squared ReLU produce about 50% exact zeros on random inputs; GELU and SiLU produce none. [ReLU Strikes Back (Mirzadeh et al., 2023)](https://arxiv.org/abs/2310.04564) showed that swapping LLM activations back to ReLU costs little accuracy and greatly reduces inference compute; [ReLU² Wins (Zhang et al., 2024)](https://arxiv.org/abs/2402.03804) found squared ReLU the best trade-off for sparse LLMs.

**xIELU** ([Huang & Schlag, 2024](https://arxiv.org/abs/2411.13010)), used in the Swiss open model [Apertus](https://arxiv.org/abs/2509.14233), extends squared ReLU to negative inputs with trainable per-layer parameters:

```math
\text{xIELU}(x) = \begin{cases} \alpha_p x^2 + 0.5\,x & x > 0 \\ \alpha_n (e^{x} - 1) - \alpha_n x + 0.5\,x & x \le 0 \end{cases}
```

with $\alpha_p > 0$ and $\alpha_n > 0.5$ enforced through softplus. The authors report lower perplexity than both squared ReLU and SwiGLU at equal compute and parameters. It is not gated, so it needs only two matrices.

## 8. Output activations and normalizers

The last layer's activation is set by the task, not by trainability ([01, output layers](01-what-is-a-neural-network.md#8-matching-the-output-layer-to-the-task)):

| Task | Output activation | Loss |
|------|-------------------|------|
| Regression | none (identity) | MSE |
| Binary or multi-label | sigmoid per output | Binary cross-entropy |
| One-of-K classification, next-token prediction | softmax | Cross-entropy |
| Positive quantity (variance, rate, Mamba's step size Δ) | softplus $\log(1+e^x)$ or exp | Depends |
| Bounded value (actions, pixels) | tanh | Depends |

**Softmax** turns a vector of logits into a probability distribution, with temperature $T$:

```math
\operatorname{softmax}(\mathbf{z})_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}
```

Always compute it as $e^{z_i - \max z}/\sum_j e^{z_j - \max z}$. In `code/20`, a naive softmax of [1000, 999, 998] returns NaN, while the stable form returns [0.665, 0.245, 0.090]. In a loss, use **log-softmax** ($z_i - \log\sum_j e^{z_j}$) fused with cross-entropy; frameworks do this for you (`F.cross_entropy` takes logits). A sigmoid is exactly a two-class softmax: $\sigma(x) = \operatorname{softmax}([x, 0])_0$. For a visual explanation of temperature, see 3Blue1Brown's [softmax with temperature](https://www.youtube.com/watch?v=wjZofJX0v4M&t=1342s).

Softmax is also the nonlinearity *inside* attention ([02-transformers/03](../02-transformers/03-attention.md)) and inside most mixture-of-experts routers. Variations in production and research:

- **Logit soft-capping**, $c \cdot \tanh(z/c)$, smoothly bounds logits. Gemma 2 used $c = 50$ on attention scores and $c = 30$ on final logits ([Gemma 2 report](https://arxiv.org/abs/2408.00118)); Gemma 3 replaced it with QK-norm ([Gemma 3 report](https://arxiv.org/abs/2503.19786)).
- **Sigmoid routing**: DeepSeek-V3 scores each expert with a sigmoid instead of a softmax over experts ([DeepSeek-V3 report](https://arxiv.org/abs/2412.19437)), so experts don't compete for a fixed total of 1.
- **Sigmoid attention** replaces the softmax over keys with an elementwise sigmoid; [Ramapuram et al. (2024)](https://arxiv.org/abs/2409.04431) show it can match softmax with the right normalization. It is research, not yet mainstream.

## 9. Activations and initialization are one decision

Initialization scales the weights so the signal keeps a constant size from layer to layer ([02, initialization](02-how-neural-networks-learn.md#initialization)). The right scale depends on the activation. `code/20` pushes a batch through a 50-layer network with no normalization and no residual connections:

![Forward activation scale and backward gradient size through 50 layers](images/signal-propagation.svg)

| Activation + init | Activation std at layer 50 | Gradient, layer 1 vs layer 50 |
|-------------------|----------------------------:|------------------------------:|
| Sigmoid + Xavier | 0.12 | $3\times10^{-31}$ (vanished) |
| Tanh + Xavier | 0.09 | 1.2 |
| ReLU + He | 0.64 | 1.3 |
| ReLU + Xavier | ≈ 0 (halves every layer) | 1.3 |
| SELU + LeCun | 1.00 | 6.3 |
| GELU + He | ≈ 0 | 2.5 |
| SiLU + He | ≈ 0 | 1.5 |
| SiLU + unit-variance gain (2.81) | 2,034 (exploded) | 1.9 |

What this shows:

- **ReLU + He works at any depth** because ReLU is scale-invariant: He's factor of 2 exactly compensates for ReLU zeroing half the inputs.
- **SELU self-normalizes**: unit variance is an attracting fixed point, by design.
- **GELU and SiLU have no stable initialization**. Near zero they act like $x/2$, so small signals shrink. For large inputs they act like ReLU, so with any gain above 2 large signals grow. Even the gain that exactly preserves unit variance is a knife-edge.

This is why GELU and SiLU live in architectures with **normalization layers and residual connections**, which re-scale the signal at every block. It is also why the activation, the initialization and the normalization should be chosen together. For the same lesson told through debugging plots, see Karpathy's [fixing the saturated tanh](https://www.youtube.com/watch?v=P6sfmUTpUmc&t=779s) and [Kaiming init](https://www.youtube.com/watch?v=P6sfmUTpUmc&t=1673s) in makemore Part 3.

## 10. Special-purpose activations

| Activation | Formula | Why | Used in |
|------------|---------|-----|---------|
| **Snake** ([Ziyin et al., 2020](https://arxiv.org/abs/2006.08195)) | $x + \tfrac1a\sin^2(ax)$ | A periodic bias suits periodic signals | [BigVGAN](https://arxiv.org/abs/2206.04658) audio vocoders |
| **Sine** ([SIREN, 2020](https://arxiv.org/abs/2006.09661)) | $\sin(\omega_0 x)$, $\omega_0 = 30$ in the first layer | Represents fine detail and smooth derivatives | Implicit neural representations of images, audio, shapes |
| **Learnable splines** ([KAN, 2024](https://arxiv.org/abs/2404.19756)) | A learned 1-D function on every edge | Interpretability, symbolic regression | Research ([04, other families](04-architectures.md#14-other-families-worth-knowing)) |
| **PReLU, Swish-β, xIELU** | An activation with learned parameters | Let training pick the shape | Various |

## 11. What industry uses today

| Domain | Hidden activation | Notes |
|--------|-------------------|-------|
| **Decoder LLMs** | SwiGLU (most), GeGLU (Gemma), squared ReLU (Nemotron-H), xIELU (Apertus), clamped SwiGLU (gpt-oss) | Older: GELU (GPT-2/3), ReLU (OPT) |
| **Encoder models** | GELU (BERT, RoBERTa), GeGLU (ModernBERT) | |
| **Attention** | softmax over keys | Soft-capping (Gemma 2), sigmoid attention (research) |
| **MoE routers** | softmax (Mixtral), sigmoid (DeepSeek-V3) | |
| **State-space models** | SiLU gates, softplus for the step size Δ | Mamba, Mamba-2 |
| **Vision transformers** | GELU (ViT, DiT, ConvNeXt), QuickGELU (CLIP) | |
| **CNNs** | ReLU (ResNet), SiLU (EfficientNet, YOLOv5–v8), Mish (YOLOv4) | |
| **Mobile and edge** | ReLU6, hard-swish, hard-sigmoid | Bounded and cheap, so they quantize well |
| **Diffusion** | SiLU (U-Net blocks), GeGLU (transformer blocks), GELU (DiT) | |
| **Speech and audio** | GELU (Whisper), Leaky ReLU (HiFi-GAN), Snake (BigVGAN) | |
| **GANs** | ReLU or Leaky ReLU hidden, tanh output | Leaky ReLU in discriminators |
| **RNNs** | sigmoid gates, tanh states | LSTM, GRU |
| **RL policies** | tanh or ReLU hidden, tanh-squashed actions | |
| **Tabular MLPs** | ReLU, GELU | |

Snapshot as of late 2026: SwiGLU is still described as the most widely adopted gated variant in modern LLMs (for example in [this July 2026 paper](https://arxiv.org/abs/2607.27591)), and none of the newer proposals has displaced it in frontier open models.

## 12. Choosing an activation

```mermaid
flowchart TD
    START["Which layer?"] --> OUTQ{"Output layer?"}
    OUTQ -->|yes| TASK["Match the task:<br/>softmax / sigmoid / identity / softplus / tanh<br/>(section 8)"]
    OUTQ -->|no| ARCH{"What architecture?"}
    ARCH -->|"transformer FFN"| TF["SwiGLU (or GeGLU)<br/>with d_ff ≈ 8/3 · d"]
    ARCH -->|"CNN or MLP"| CNN{"Has normalization<br/>and residuals?"}
    CNN -->|yes| SMOOTH["GELU or SiLU"]
    CNN -->|no| RELU["ReLU + He init<br/>(SELU + LeCun if very deep)"]
    ARCH -->|"gates in RNNs or routers"| GATE["sigmoid (and tanh for states)"]
    ARCH -->|"phone / int8 deployment"| MOB["ReLU6 or hard-swish"]
    ARCH -->|"inference speed via sparsity"| SPARSE["ReLU or squared ReLU"]
    ARCH -->|"periodic signals, coordinates"| PER["Snake or sine"]
```

Defaults that are hard to go wrong with: **SwiGLU** in transformers, **ReLU with He init** in plain MLPs and CNNs, **GELU or SiLU** when the network already has normalization and residual connections.

## 13. Practical pitfalls

- **Match the checkpoint.** Use exactly the activation (and approximation) the model was trained with. Check `hidden_act` in the config.
- **Pair the activation with its initialization**: He for the ReLU family, Xavier/LeCun for tanh and sigmoid, LeCun for SELU. Frameworks default to settings tuned for ReLU-like activations.
- **Watch for dead units.** If many ReLU units output 0 for a whole batch, lower the learning rate, warm it up, or switch to Leaky ReLU or GELU. Plot the fraction of exact zeros per layer.
- **Watch for saturation.** If tanh or sigmoid units sit at ±1 or 0/1 most of the time, the inputs are too large: fix the initialization or add normalization. Karpathy's [activation statistics plots](https://www.youtube.com/watch?v=P6sfmUTpUmc&t=5211s) show how.
- **Never write softmax by hand without subtracting the max**, and pass logits (not probabilities) to cross-entropy.
- **Fuse for speed.** On GPUs the activation is memory-bound: computing SiLU, the multiply and the projection together (fused SwiGLU kernels, `torch.compile`) avoids extra trips to memory ([15-frameworks/01](../15-frameworks/01-how-frameworks-work.md)).
- **Quantization.** Bounded activations (ReLU6, hard-swish) quantize easily. Transformers develop rare huge activations ([outlier features](https://arxiv.org/abs/2208.07339), [massive activations](https://arxiv.org/abs/2402.17762)) that need special handling in INT8 and FP8 ([07-inference/02](../07-inference/02-quantization.md)).

## 14. A short history

```mermaid
timeline
    title Activation functions
    1943 : Threshold units (McCulloch and Pitts)
    1986 : Sigmoid and tanh with backpropagation
    2010 : ReLU (Nair and Hinton)
    2013 : Leaky ReLU
    2015 : PReLU · ELU
    2016 : GELU · Gated linear units
    2017 : SELU · Swish rediscovers SiLU
    2019 : Mish · Hard-swish (MobileNetV3)
    2020 : GLU variants in transformers (SwiGLU, GeGLU) · SIREN · Snake
    2021 : Squared ReLU (Primer)
    2022 : PaLM ships SwiGLU at 540B parameters
    2023 : Llama makes SwiGLU the open-model default · ReLU strikes back for sparsity
    2024 : Gemma 2 soft-capping · xIELU · Smooth-SwiGLU for FP8
    2025 : gpt-oss clamped SwiGLU · Apertus uses xIELU · Nemotron-H uses squared ReLU
```

## Videos

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Activation Functions (C1W3L06)](https://www.youtube.com/watch?v=Xvg00QnyaIY) | DeepLearningAI | 10:57 | Andrew Ng on sigmoid, tanh, ReLU and Leaky ReLU, and when to use each |
| [Why Non-linear Activation Functions (C1W3L07)](https://www.youtube.com/watch?v=NkOv_k7r6no) | DeepLearningAI | 5:36 | Why linear layers collapse |
| [Derivatives Of Activation Functions (C1W3L08)](https://www.youtube.com/watch?v=P7_jFxTtJEo) | DeepLearningAI | 7:57 | The derivatives backprop needs |
| [Neural Networks Pt. 3: ReLU In Action!!!](https://www.youtube.com/watch?v=68BZ5f7P94E) | StatQuest with Josh Starmer | 8:58 | How ReLUs bend lines into curves |
| [Neural Networks Part 5: ArgMax and SoftMax](https://www.youtube.com/watch?v=KpKog-L9veg) | StatQuest with Josh Starmer | 14:03 | Softmax as an output layer |
| [Activation Functions - EXPLAINED!](https://www.youtube.com/watch?v=s-V7gKrsels) | CodeEmporium | 10:05 | A tour of the main families |
| [ReLU Activation Function Variants Explained](https://www.youtube.com/watch?v=ScGmrFBmoVI) | DataMListic | 9:04 | Leaky ReLU, ELU, SELU, GELU, SiLU compared |
| ⭐ [Building makemore Part 3: Activations & Gradients, BatchNorm](https://www.youtube.com/watch?v=P6sfmUTpUmc) | Andrej Karpathy | 1:55:57 | Saturation, initialization and activation statistics, by hand |
| [LLaMA explained: SwiGLU section](https://www.youtube.com/watch?v=Mn_9W1nCFLo&t=3847s) | Umar Jamil | from 1:04:07 | SwiGLU inside a real LLM |
| [Transformers, the tech behind LLMs: softmax with temperature](https://www.youtube.com/watch?v=wjZofJX0v4M&t=1342s) | 3Blue1Brown | from 22:22 | Softmax and temperature, visualized |

More in [VIDEOS.md](../VIDEOS.md#16--neural-networks-az).

## Key papers

- ⭐ Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) (2020): why LLMs use SwiGLU
- ⭐ Hendrycks & Gimpel, [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415) (2016)
- Glorot, Bordes & Bengio, [Deep Sparse Rectifier Neural Networks](https://proceedings.mlr.press/v15/glorot11a.html) (2011)
- He et al., [Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852) (2015): PReLU and He initialization
- Klambauer et al., [Self-Normalizing Neural Networks](https://arxiv.org/abs/1706.02515) (2017): SELU
- Ramachandran, Zoph & Le, [Searching for Activation Functions](https://arxiv.org/abs/1710.05941) (2017): Swish
- Dauphin et al., [Language Modeling with Gated Convolutional Networks](https://arxiv.org/abs/1612.08083) (2016): GLU
- So et al., [Primer](https://arxiv.org/abs/2109.08668) (2021): squared ReLU
- Mirzadeh et al., [ReLU Strikes Back](https://arxiv.org/abs/2310.04564) (2023): activation sparsity in LLMs
- Fishman et al., [Scaling FP8 training to trillion-token LLMs](https://arxiv.org/abs/2409.12517) (2024): SwiGLU outliers and Smooth-SwiGLU
- Huang & Schlag, [Deriving Activation Functions Using Integration](https://arxiv.org/abs/2411.13010) (2024): xIELU
- Dubey, Singh & Chaudhuri, [Activation Functions in Deep Learning: A Comprehensive Survey and Benchmark](https://arxiv.org/abs/2109.14545) (2021)

## Check yourself

1. Why can a 10-layer sigmoid network barely train, while a 10-layer ReLU network can? Give the number.
2. What is a dead ReLU, why can't it recover, and name two fixes.
3. Why does ReLU pair with He initialization, and why does that same initialization fail for GELU and SiLU in a deep network without normalization?
4. Write SwiGLU. Why does it need $d_{ff} = \tfrac83 d$ rather than $4d$ to match a plain FFN's parameter count?
5. Why does SwiGLU cause trouble in long FP8 training runs, and what does gpt-oss do about it?
6. Your model's config says `gelu_pytorch_tanh`, and your reimplementation uses exact GELU. What happens?
7. When would you choose squared ReLU over SwiGLU?
8. Why does a softmax need the max subtracted before exponentiating, and how is a sigmoid related to a softmax?
