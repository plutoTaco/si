# Generative Models: Autoencoders, VAEs and GANs

## 1. Intuition

A **discriminative** model learns $p(y \mid x)$: given an image, is it a cat? A **generative** model learns the data distribution $p(x)$ itself, so it can produce new samples that look like the training data. LLMs are generative models of text. This file covers the three families that came before diffusion and that still live inside today's image, video and audio systems.

```mermaid
flowchart TB
    G["Generative models: learn p(x), sample new x"] --> EX["Explicit likelihood"]
    G --> IM["Implicit (sampling only)"]
    EX --> AR["Autoregressive<br/>p(x) = Π p(x_t | x_<t)<br/>GPT, PixelCNN, WaveNet"]
    EX --> VAE["Variational autoencoders<br/>lower bound on log p(x)"]
    EX --> NF["Normalizing flows<br/>exact likelihood via invertible maps"]
    EX --> DM["Diffusion / score models<br/>learn to denoise (see module 04)"]
    IM --> GAN["GANs<br/>generator vs discriminator"]
```

## 2. Autoencoders

An **autoencoder** compresses its input into a small code and reconstructs it:

```math
z = f_\phi(x) \quad (\text{encoder}), \qquad \hat x = g_\theta(z) \quad (\text{decoder}), \qquad \mathcal{L} = \|x - \hat x\|^2
```

```mermaid
flowchart LR
    X["x<br/>(e.g., 784 pixels)"] --> E["Encoder"] --> Z["z<br/>bottleneck (e.g., 32 dims)"] --> D["Decoder"] --> XH["x̂ reconstruction"]
```

The bottleneck forces the network to keep only the most important structure, a nonlinear generalization of PCA ([Hinton & Salakhutdinov, 2006](https://www.science.org/doi/10.1126/science.1127647)).

| Variant | Idea | Use |
|---------|------|-----|
| Undercomplete | Small bottleneck | Compression, dimensionality reduction |
| Denoising ([Vincent et al., 2008](https://www.cs.toronto.edu/~larocheh/publications/icml-2008-denoising-autoencoders.pdf)) | Corrupt the input, reconstruct the clean version | Robust features; a direct ancestor of diffusion's denoising objective and of BERT's masked prediction |
| **Sparse** | Penalize active code units (wide code, few active) | Interpretable features; **sparse autoencoders are now the main tool for decomposing LLM activations** ([12-guardrails-and-safety/04](../12-guardrails-and-safety/04-alignment-and-interpretability.md)) |
| Anomaly detection | High reconstruction error = unusual input | Fraud, defects, monitoring |

**Why a plain autoencoder can't generate:** its latent space has no structure you can sample from. Pick a random $z$ and the decoder produces garbage, because nothing forced the codes to fill a known region. The VAE fixes this.

## 3. Variational autoencoders (VAEs)

[Kingma & Welling (2013)](https://arxiv.org/abs/1312.6114) and [Rezende et al. (2014)](https://arxiv.org/abs/1401.4082) made the autoencoder probabilistic:

- **Prior** over latents: $p(z) = \mathcal{N}(0, I)$
- **Decoder** (likelihood): $p_\theta(x \mid z)$
- **Encoder** (approximate posterior): $q_\phi(z \mid x) = \mathcal{N}(\mu_\phi(x), \text{diag}\,\sigma^2_\phi(x))$

```mermaid
flowchart LR
    X["x"] --> ENC["Encoder q(z|x)"]
    ENC --> MU["μ(x)"]
    ENC --> SG["σ(x)"]
    EPS["ε ~ N(0, I)"] --> RP["z = μ + σ ⊙ ε<br/>(reparameterization)"]
    MU --> RP
    SG --> RP
    RP --> DEC["Decoder p(x|z)"] --> XH["x̂"]
    MU -.-> KL["KL( q(z|x) ‖ N(0,I) )"]
    SG -.-> KL
```

### The ELBO

We want to maximize $\log p_\theta(x) = \log \int p_\theta(x \mid z)\,p(z)\,dz$, which is intractable. For any $q_\phi(z \mid x)$:

```math
\log p_\theta(x) = \underbrace{\mathbb{E}_{q_\phi(z|x)}\big[\log p_\theta(x \mid z)\big] - D_{\mathrm{KL}}\big(q_\phi(z \mid x)\,\|\,p(z)\big)}_{\text{ELBO (evidence lower bound)}} \;+\; \underbrace{D_{\mathrm{KL}}\big(q_\phi(z \mid x)\,\|\,p_\theta(z \mid x)\big)}_{\ge 0}
```

So the ELBO is a lower bound on the log-likelihood, and maximizing it both improves the model and tightens the bound. Its two terms pull in opposite directions:

- **Reconstruction**: decode $z$ back into $x$ well. With a Gaussian decoder this is essentially mean squared error.
- **KL regularizer**: keep each $q(z \mid x)$ close to the prior, so the latent space is smooth and densely packed and you can **sample** $z \sim \mathcal{N}(0, I)$ and decode it.

For Gaussians the KL term has a closed form (connects to [00-math/04](../00-math/04-information-theory.md)):

```math
D_{\mathrm{KL}}\big(\mathcal{N}(\mu, \sigma^2)\,\|\,\mathcal{N}(0, 1)\big) = \tfrac{1}{2}\sum_j \left(\mu_j^2 + \sigma_j^2 - \log\sigma_j^2 - 1\right)
```

### The reparameterization trick

Sampling $z \sim q_\phi(z \mid x)$ is not differentiable with respect to $\phi$. Rewrite it as a deterministic function of the parameters plus independent noise:

```math
z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)
```

Now gradients flow through $\mu$ and $\sigma$ by ordinary backprop, and the randomness sits in $\epsilon$. This trick is one of the most reused ideas in deep learning.

### Strengths, weaknesses and variants

- **Strengths**: stable training (one loss, no adversary), a likelihood bound, a smooth latent space you can interpolate in, a fast single-pass decoder.
- **Weaknesses**: samples tend to be **blurry**, because the Gaussian likelihood (MSE) averages over plausible outputs; **posterior collapse**, where a powerful decoder ignores $z$ and the KL term goes to zero.
- **β-VAE** ([Higgins et al., 2017](https://openreview.net/forum?id=Sy2fzU9gl)): weight the KL term by β > 1 to encourage disentangled latents.
- **VQ-VAE** ([van den Oord et al., 2017](https://arxiv.org/abs/1711.00937)): a **discrete** latent codebook (each latent snaps to its nearest codebook vector). This turns images and audio into sequences of discrete tokens that a transformer can model autoregressively. It is the basis of image tokenizers (VQGAN, [Esser et al., 2020](https://arxiv.org/abs/2012.09841)) and neural audio codecs.

### Where VAEs live today

**Latent diffusion** ([Rombach et al., 2021](https://arxiv.org/abs/2112.10752)): a VAE compresses images (e.g., 512×512×3 → 64×64×4), the diffusion model works in that small latent space, and the VAE decoder turns the result back into pixels. Stable Diffusion, FLUX and most video generators use this design, and the VAE's quality caps the fine detail the whole system can produce. See [04-foundation-models/02](../04-foundation-models/02-multimodal-models.md).

## 4. Generative adversarial networks (GANs)

[Goodfellow et al. (2014)](https://arxiv.org/abs/1406.2661) set up a game between two networks:
- A **generator** $G(z)$ turns noise $z \sim p(z)$ into fake samples.
- A **discriminator** $D(x) \in [0, 1]$ estimates the probability that $x$ is real.

```mermaid
flowchart LR
    Z["noise z"] --> G["Generator G"] --> F["fake x̃"]
    R["real x (data)"] --> D["Discriminator D"]
    F --> D
    D --> P["P(real)"]
    P -- "D learns to tell real from fake" --> D
    P -- "G learns to fool D<br/>(gradients flow through D into G)" --> G
```

### The objective

```math
\min_G \max_D \; V(D, G) = \mathbb{E}_{x\sim p_{\text{data}}}\big[\log D(x)\big] + \mathbb{E}_{z\sim p(z)}\big[\log\big(1 - D(G(z))\big)\big]
```

For a fixed generator the optimal discriminator is $D^*(x) = \dfrac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}$. Plugging it in gives:

```math
V(D^*, G) = -\log 4 + 2\, D_{\mathrm{JS}}\big(p_{\text{data}} \,\|\, p_g\big)
```

So training the generator minimizes the **Jensen–Shannon divergence** between the data and generated distributions, and the global optimum is $p_g = p_{\text{data}}$, where $D^* = \tfrac{1}{2}$ everywhere.

**Non-saturating loss:** early in training $D$ easily rejects fakes, $\log(1 - D(G(z)))$ flattens out, and the generator gets almost no gradient. In practice the generator instead **maximizes $\log D(G(z))$**, which has the same fixed point and much stronger gradients.

### Why GANs are hard to train

| Problem | What happens | Fixes |
|---------|-------------|-------|
| **Mode collapse** | $G$ produces a few convincing outputs and ignores the rest of the distribution | Minibatch discrimination, unrolled GANs, Wasserstein loss, diverse conditioning |
| **Instability / non-convergence** | Two-player gradient dynamics oscillate instead of converging | Careful architectures (DCGAN), TTUR learning rates, spectral normalization |
| **Vanishing gradients** | A too-strong $D$ gives $G$ no signal | Non-saturating loss, gradient penalties, label smoothing |
| **No likelihood** | Hard to evaluate or compare models | Sample-based metrics: FID ([Heusel et al., 2017](https://arxiv.org/abs/1706.08500)), Inception Score, precision/recall |

### Key milestones

| Model | Contribution |
|-------|-------------|
| DCGAN ([Radford et al., 2015](https://arxiv.org/abs/1511.06434)) | Convolutional architecture guidelines that made GANs train reliably |
| Conditional GAN ([Mirza & Osindero, 2014](https://arxiv.org/abs/1411.1784)) | Condition $G$ and $D$ on a label or input |
| pix2pix ([Isola et al., 2016](https://arxiv.org/abs/1611.07004)), CycleGAN ([Zhu et al., 2017](https://arxiv.org/abs/1703.10593)) | Image-to-image translation, paired and unpaired |
| WGAN ([Arjovsky et al., 2017](https://arxiv.org/abs/1701.07875)), WGAN-GP ([Gulrajani et al., 2017](https://arxiv.org/abs/1704.00028)) | Wasserstein distance for smoother gradients |
| Spectral normalization ([Miyato et al., 2018](https://arxiv.org/abs/1802.05957)) | Simple, effective discriminator regularization |
| Progressive GAN ([Karras et al., 2017](https://arxiv.org/abs/1710.10196)), StyleGAN ([Karras et al., 2018](https://arxiv.org/abs/1812.04948)) | Photorealistic high-resolution faces; style-based control |
| BigGAN ([Brock et al., 2018](https://arxiv.org/abs/1809.11096)) | Class-conditional generation at ImageNet scale |

### Where GANs live today

Diffusion models overtook GANs on image quality and diversity around 2021 ([Dhariwal & Nichol, 2021](https://arxiv.org/abs/2105.05233)), but the **adversarial loss** is everywhere as a component:
- **Image tokenizers and VAE decoders**: VQGAN and the autoencoders behind latent diffusion add an adversarial loss (with a perceptual loss) so decoded images are sharp rather than blurry.
- **Few-step diffusion**: adversarial distillation trains fast one- to four-step generators ([Sauer et al., 2023](https://arxiv.org/abs/2311.17042)).
- **Audio**: GAN vocoders such as HiFi-GAN ([Kong et al., 2020](https://arxiv.org/abs/2010.05646)) turn spectrograms into waveforms in real time.
- **Super-resolution, real-time effects, and domain translation** where one fast forward pass matters.

## 5. Normalizing flows (briefly)

Transform simple noise into data with a chain of **invertible** functions with tractable Jacobian determinants, which gives an **exact** log-likelihood via the change-of-variables formula:

```math
\log p_X(x) = \log p_Z\big(f(x)\big) + \log\left|\det \frac{\partial f(x)}{\partial x}\right|
```

Examples: RealNVP ([Dinh et al., 2016](https://arxiv.org/abs/1605.08803)), Glow ([Kingma & Dhariwal, 2018](https://arxiv.org/abs/1807.03039)). The invertibility constraint limits architectures, so flows lost to diffusion for images. Note that **flow matching** ([Lipman et al., 2022](https://arxiv.org/abs/2210.02747)), used in modern image generators, is a different idea: it learns a continuous velocity field, closer to diffusion than to these discrete flows.

## 6. Comparing the families

| | Autoregressive | VAE | GAN | Flow | Diffusion |
|---|---|---|---|---|---|
| Training stability | High | High | **Low** | High | High |
| Sample quality (images) | Good | Blurry | **Sharp** | Moderate | **Best** |
| Mode coverage / diversity | High | High | **Can collapse** | High | High |
| Likelihood | Exact | Lower bound | None | Exact | Bound |
| Sampling speed | Slow (sequential) | **Fast** (one pass) | **Fast** (one pass) | Fast | Slow (many steps), faster with distillation |
| Typical role in 2026 | LLMs, audio/image tokens | Latent spaces for diffusion, tokenizers | Losses inside other systems, vocoders | Niche | Image, video, audio generation |

The modern generation stack combines them: a **VAE** (trained with **GAN** and perceptual losses) defines the latent space, a **diffusion transformer** generates in it, and **adversarial distillation** makes it fast. Meanwhile **autoregressive** transformers dominate text and increasingly generate image and audio tokens produced by **VQ-VAE**-style tokenizers.

> Build it: [`code/10_vae_gan.py`](../code/10_vae_gan.py) trains a VAE and a GAN on the same 2-D dataset and measures what this section describes: the VAE covers every mode with blurrier samples, while the GAN's samples are sharper but it may miss modes.

## Key resources

- ⭐ Kingma & Welling, [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) (2013)
- ⭐ Goodfellow et al., [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661) (2014)
- ⭐ Kingma & Welling, [An Introduction to Variational Autoencoders](https://arxiv.org/abs/1906.02691) (2019): the authors' own tutorial
- Goodfellow, [NIPS 2016 Tutorial: Generative Adversarial Networks](https://arxiv.org/abs/1701.00160) (2016)
- van den Oord et al., [VQ-VAE](https://arxiv.org/abs/1711.00937) (2017)
- Lilian Weng, [From Autoencoder to Beta-VAE](https://lilianweng.github.io/posts/2018-08-12-vae/) and [From GAN to WGAN](https://lilianweng.github.io/posts/2017-08-20-gan/)
- Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), ch. 14–17 (GANs, flows, VAEs, diffusion)

## Check yourself

1. Why can't you generate new images by decoding random codes from a plain autoencoder?
2. Derive the ELBO and explain what each of its two terms does.
3. What problem does the reparameterization trick solve, and how?
4. Show that the optimal GAN discriminator is $p_{\text{data}} / (p_{\text{data}} + p_g)$ and that the generator then minimizes the JS divergence.
5. Why do VAE samples look blurry and GAN samples look sharp?
6. Name three places adversarial losses or VAEs still appear inside 2026 generative systems.
