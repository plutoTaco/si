# Convolutional Neural Networks (CNNs)

## 1. Intuition

An MLP treats an image as a flat list of numbers: a 224×224×3 image feeding a 1,000-unit layer needs 150 million weights, and the network has to learn separately that a cat in the top-left corner is the same as a cat in the bottom-right. Images have structure an MLP ignores:

- **Locality**: nearby pixels are related; meaningful patterns (edges, textures) are small.
- **Translation equivariance**: a pattern means the same thing wherever it appears.
- **Hierarchy**: edges combine into textures, textures into parts, parts into objects.

A **convolution** builds those assumptions in. It slides one small learned filter across the whole image, so the same weights detect the same pattern everywhere. CNNs dominated computer vision from AlexNet (2012) until Vision Transformers (2020), and they remain everywhere: phones, cameras, medical imaging, the U-Nets inside many diffusion models, the encoders and decoders of image VAEs, audio models, and even the short convolutions inside modern linear-attention and Mamba layers.

## 2. The convolution operation

For an input with $C_{in}$ channels and a filter (kernel) of size $K \times K$, one output value at position $(i, j)$ for output channel $o$ is:

```math
Y_{o,i,j} = b_o + \sum_{c=1}^{C_{in}} \sum_{u=0}^{K-1} \sum_{v=0}^{K-1} W_{o,c,u,v}\; X_{c,\; i\cdot S + u,\; j\cdot S + v}
```

It is a dot product between the filter and the patch of input under it, repeated at every position. (Strictly, deep learning "convolution" is **cross-correlation**: the kernel isn't flipped. Since the kernel is learned, it makes no difference.)

```mermaid
flowchart LR
    X["Input<br/>C_in × H × W"] --> P["Take a K × K × C_in patch<br/>at each position (stride S)"]
    P --> D["Dot product with each of<br/>C_out filters (+ bias)"]
    D --> A["Nonlinearity<br/>(ReLU / GELU)"]
    A --> Y["Feature maps<br/>C_out × H′ × W′"]
```

### Shapes, parameters and compute

With padding $P$ and stride $S$:

```math
H_{out} = \left\lfloor \frac{H + 2P - K}{S} \right\rfloor + 1
```

| Quantity | Formula | Example: 3×3 conv, 64 → 128 channels, 56×56 output |
|----------|---------|----------------------------------------------------|
| Parameters | $K^2 \cdot C_{in} \cdot C_{out} + C_{out}$ | 9 · 64 · 128 + 128 = **73,856** |
| Multiply-adds | $K^2 \cdot C_{in} \cdot C_{out} \cdot H_{out} \cdot W_{out}$ | ≈ 231M (≈ 0.46 GFLOPs) |

Compare a fully connected layer between two 64×56×56 and 128×56×56 tensors: ~80 *billion* weights. **Weight sharing** is what makes CNNs feasible.

Common settings: "same" padding $P = (K-1)/2$ keeps the spatial size; stride 2 halves it.

### Key properties

- **Sparse connectivity**: each output depends only on a $K \times K$ neighborhood.
- **Weight sharing**: the same filter is used at every position.
- **Translation equivariance**: shift the input and the feature map shifts the same way. Pooling then adds a small amount of translation *invariance*.

## 3. The building blocks

| Block | What it does | Why |
|-------|-------------|-----|
| **Convolution** | Learned local filters | Feature extraction |
| **Stride > 1** | Skip positions | Downsample, cheaper later layers |
| **Padding** | Add zeros at the border | Control output size; use edge pixels |
| **Pooling** (max / average) | Summarize each window | Downsampling, some invariance; global average pooling replaces big FC heads |
| **Dilation** | Spread kernel taps apart | Larger receptive field without more parameters ([Yu & Koltun, 2015](https://arxiv.org/abs/1511.07122); WaveNet) |
| **1×1 convolution** | Per-pixel linear layer across channels | Mix or reduce channels cheaply ("network in network") |
| **Depthwise separable** | Per-channel spatial conv, then a 1×1 conv | Far cheaper: MobileNet, Xception |
| **Batch normalization** | Normalize each channel over the batch | Faster, more stable training |
| **Residual connection** | $y = x + F(x)$ | Makes 100+ layers trainable |
| **Transposed convolution / upsampling** | Increase spatial size | Segmentation, decoders, U-Nets |

**Depthwise separable cost** vs a standard conv:

```math
\frac{K^2 C_{in} + C_{in} C_{out}}{K^2 C_{in} C_{out}} = \frac{1}{C_{out}} + \frac{1}{K^2} \qquad (\approx 8\text{–}9\times \text{ cheaper for } K=3)
```

## 4. Receptive field and the feature hierarchy

The **receptive field** is the region of the input that can influence one output unit. It grows with depth:

```math
r_l = r_{l-1} + (k_l - 1)\prod_{i<l} s_i, \qquad r_0 = 1
```

Three stacked 3×3 convolutions (stride 1) see a 7×7 region with 27·C² weights, versus 49·C² for a single 7×7 conv, and they add two extra nonlinearities. That's the VGG insight.

```mermaid
flowchart LR
    I["Pixels"] --> L1["Early layers<br/>edges, colors, blobs<br/>(small receptive field)"]
    L1 --> L2["Middle layers<br/>textures, simple patterns"]
    L2 --> L3["Deeper layers<br/>parts: eyes, wheels, letters"]
    L3 --> L4["Last layers<br/>whole objects, scenes<br/>(receptive field ≈ whole image)"]
    L4 --> H["Global average pool → linear → softmax"]
```

Visualizations of trained CNNs show exactly this progression ([Zeiler & Fergus, 2013](https://arxiv.org/abs/1311.2901); [Olah et al., Feature Visualization](https://distill.pub/2017/feature-visualization/)). The first layer of almost any vision CNN learns Gabor-like edge detectors, much like the receptive fields Hubel and Wiesel found in the cat visual cortex.

## 5. Backpropagation through a convolution

A convolution is a linear layer with shared, sparse weights, so backprop works exactly as in [02-neural-networks](02-neural-networks.md), summing over every position where a weight was used:

```math
\frac{\partial L}{\partial W_{o,c,u,v}} = \sum_{i,j} \frac{\partial L}{\partial Y_{o,i,j}}\; X_{c,\, iS+u,\, jS+v}, \qquad
\frac{\partial L}{\partial X} = \text{(transposed convolution of } \partial L/\partial Y \text{ with } W)
```

- The **weight gradient** correlates the input with the output gradient.
- The **input gradient** is a "full" convolution of the output gradient with the 180°-rotated kernel. That's why transposed convolutions appear in decoders: they are the backward pass of a convolution used as a forward layer.

In practice, frameworks implement convolution as one big matrix multiply (**im2col**: unroll every patch into a row, then multiply by the filter matrix) or with FFT/Winograd algorithms, which is why convolutions run efficiently on GPUs. See [`code/09_conv_numpy.py`](../code/09_conv_numpy.py).

## 6. The architectures that defined the field

```mermaid
timeline
    title CNN milestones
    1980 : Neocognitron (Fukushima)
    1998 : LeNet-5, handwritten digits (LeCun et al.)
    2012 : AlexNet wins ImageNet by a huge margin, GPUs + ReLU + dropout
    2014 : VGG (deep stacks of 3x3) · GoogLeNet / Inception (multi-branch, 1x1 convs)
    2015 : ResNet (residual connections, 152 layers) · U-Net (segmentation) · BatchNorm
    2017 : MobileNet (depthwise separable, on-device)
    2019 : EfficientNet (compound scaling of depth, width, resolution)
    2020 : Vision Transformer
    2022 : ConvNeXt (a CNN modernized with transformer-era design choices)
```

| Model | Key idea | Paper |
|-------|---------|-------|
| LeNet-5 | Conv → pool → conv → pool → FC, trained with backprop | [LeCun et al., 1998](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf) |
| **AlexNet** | Deep CNN on GPUs, ReLU, dropout, data augmentation; ImageNet top-5 error 15.3% vs 26.2% for the runner-up | [Krizhevsky et al., 2012](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) |
| VGG | Only 3×3 convs, very deep and uniform | [Simonyan & Zisserman, 2014](https://arxiv.org/abs/1409.1556) |
| GoogLeNet / Inception | Parallel branches of different kernel sizes; 1×1 bottlenecks | [Szegedy et al., 2014](https://arxiv.org/abs/1409.4842) |
| **ResNet** | Residual blocks $y = x + F(x)$; trained 152 layers | [He et al., 2015](https://arxiv.org/abs/1512.03385) |
| U-Net | Encoder–decoder with skip connections at every scale | [Ronneberger et al., 2015](https://arxiv.org/abs/1505.04597) |
| MobileNet | Depthwise separable convs for phones | [Howard et al., 2017](https://arxiv.org/abs/1704.04861) |
| EfficientNet | Scale depth, width and resolution together | [Tan & Le, 2019](https://arxiv.org/abs/1905.11946) |
| ConvNeXt | ResNet updated with ViT-era choices (big kernels, LayerNorm, GELU, fewer activations) | [Liu et al., 2022](https://arxiv.org/abs/2201.03545) |

### The ResNet block

```mermaid
flowchart LR
    X["x"] --> C1["3×3 conv → BN → ReLU"] --> C2["3×3 conv → BN"] --> ADD(("+"))
    X -- "identity shortcut<br/>(1×1 conv if shape changes)" --> ADD
    ADD --> R["ReLU"] --> Y["y"]
```

The residual connection was invented here and then adopted by the transformer, where it became the residual stream ([03-training-deep-networks](03-training-deep-networks.md)).

### The U-Net

```mermaid
flowchart LR
    I["Input"] --> E1["Encoder 1<br/>full res"] --> E2["Encoder 2<br/>1/2 res"] --> E3["Encoder 3<br/>1/4 res"] --> B["Bottleneck<br/>1/8 res"]
    B --> D3["Decoder 3<br/>1/4 res"] --> D2["Decoder 2<br/>1/2 res"] --> D1["Decoder 1<br/>full res"] --> O["Per-pixel output"]
    E3 -. "skip" .-> D3
    E2 -. "skip" .-> D2
    E1 -. "skip" .-> D1
```

The encoder captures context, the decoder restores resolution, and skips carry fine detail across. U-Nets are the standard for segmentation and were the denoising backbone of the first wave of diffusion models (DDPM, Stable Diffusion 1–2 and SDXL) before Diffusion Transformers took over ([04-foundation-models/02](../04-foundation-models/02-multimodal-models.md)).

## 7. CNNs vs Vision Transformers

| | CNN | Vision Transformer (ViT) |
|---|-----|------------------------|
| Inductive bias | Strong: locality, translation equivariance | Weak: all patches interact via attention |
| Data efficiency | Good with less data | Needs large datasets or strong pretraining |
| Global context | Builds up slowly with depth | Available from layer 1 |
| Compute vs resolution | Linear in pixels | Quadratic in number of patches (unless windowed) |
| Typical home today | Edge/mobile, real-time detection, medical imaging, U-Nets, VAE encoders/decoders | Large-scale pretraining, vision encoders inside VLMs, DiTs |

With enough data and compute, the two reach similar accuracy: modernized CNNs such as ConvNeXt are competitive with ViTs, and CNNs pretrained at scale match ViTs at comparable compute ([Smith et al., 2023](https://arxiv.org/abs/2310.16764)). The choice is now mostly about data, compute and deployment constraints. Many systems mix the two: convolutional "stems" that turn pixels into patches, windowed attention (Swin), and short convolutions in sequence models.

**1-D convolutions** apply the same ideas to sequences: audio (WaveNet, [van den Oord et al., 2016](https://arxiv.org/abs/1609.03499)), time series, and the short causal convolutions (kernel size ~4) that Mamba and Gated DeltaNet layers apply before their recurrent update ([02-transformers/06](../02-transformers/06-architecture-variants.md)).

## Key resources

- ⭐ Stanford [CS231n: Convolutional Neural Networks for Visual Recognition](https://cs231n.github.io/convolutional-networks/): the classic notes
- ⭐ Krizhevsky, Sutskever & Hinton, [ImageNet Classification with Deep CNNs (AlexNet)](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) (2012)
- ⭐ He et al., [Deep Residual Learning (ResNet)](https://arxiv.org/abs/1512.03385) (2015)
- Dumoulin & Visin, [A guide to convolution arithmetic for deep learning](https://arxiv.org/abs/1603.07285) (2016): every padding/stride/transposed case, with pictures
- Olah et al., [Feature Visualization](https://distill.pub/2017/feature-visualization/) (Distill, 2017)
- Liu et al., [A ConvNet for the 2020s (ConvNeXt)](https://arxiv.org/abs/2201.03545) (2022)
- Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), ch. 10

## Check yourself

1. Why does weight sharing make CNNs both cheaper and better suited to images than MLPs?
2. Compute the output size of a 5×5 conv with stride 2 and padding 2 on a 128×128 input.
3. How many parameters does a 3×3 conv from 256 to 256 channels have? How much does a depthwise separable version save?
4. What is the receptive field of four stacked 3×3 convs where the second has stride 2?
5. Why can transposed convolutions be described as "the backward pass of a convolution"?
6. When would you still choose a CNN over a ViT in 2026?
