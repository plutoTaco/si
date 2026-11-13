# Optimization

## 1. Intuition

Training is a search for weights $\theta$ that minimize a loss $L(\theta)$ over a landscape with billions of dimensions. We can't see the landscape; we can only feel the local slope (the gradient) from a small, noisy batch of data. Optimizers are strategies for walking downhill quickly and stably under those conditions.

## 2. Gradient descent and SGD

```math
\theta_{t+1} = \theta_t - \eta\, \nabla_\theta L(\theta_t)
```

- **Full-batch GD:** exact gradient; far too expensive for large datasets.
- **Stochastic GD (SGD):** gradient from a **mini-batch** $B$: $g_t = \frac{1}{|B|}\sum_{i\in B}\nabla \ell_i(\theta_t)$. Unbiased but noisy. The noise is partly a feature: it helps escape sharp minima and saddle points.
- **Learning rate** $\eta$ is the single most important hyperparameter. Too high → divergence/loss spikes. Too low → slow progress and wasted compute.

## 3. Momentum

Average gradients over time to smooth noise and accelerate along consistent directions:

```math
m_t = \beta m_{t-1} + g_t, \qquad \theta_{t+1} = \theta_t - \eta\, m_t
```

Like a ball rolling downhill, it builds speed in valleys and dampens oscillation across them.

## 4. Adam and AdamW: the default

Adam keeps an exponential moving average of the gradient (first moment) and of the squared gradient (second moment), and gives each parameter its own effective step size:

```math
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \\
\hat m_t &= m_t/(1-\beta_1^t), \quad \hat v_t = v_t/(1-\beta_2^t) \quad \text{(bias correction)} \\
\theta_{t+1} &= \theta_t - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\,\theta_t\right)
\end{aligned}
```

The $\lambda\theta_t$ term outside the adaptive scaling is **AdamW**'s *decoupled* weight decay ([Loshchilov & Hutter, 2017](https://arxiv.org/abs/1711.05101)). It is the standard for transformers.

Typical LLM settings: $\beta_1 = 0.9$, $\beta_2 = 0.95$ (lower than the 0.999 default, for stability at scale), $\epsilon = 10^{-8}$, weight decay 0.1, gradient clipping at norm 1.0.

**Memory cost:** Adam stores 2 extra values per parameter ($m$, $v$), usually in fp32. With fp32 master weights and bf16 weights and gradients, a model needs ~16 bytes/parameter for training state. A 70B model needs ~1.1 TB before activations. This is why ZeRO/FSDP sharding exists ([05-training/03](../05-training/03-distributed-training.md)).

## 5. Learning-rate schedules

```mermaid
xychart-beta
    title "Warmup + cosine decay (schematic)"
    x-axis "training step (% of run)" [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    y-axis "learning rate (× peak)" 0 --> 1
    line [0, 0.5, 1.0, 0.97, 0.9, 0.79, 0.65, 0.5, 0.35, 0.21, 0.1, 0.1]
```

- **Warmup** (linear ramp over the first ~0.5–2% of steps): early on, Adam's second-moment estimates are poor and activations are unstable. Warmup prevents early divergence.
- **Cosine decay** to ~10% of peak: the classic schedule.
- **Warmup–Stable–Decay (WSD)**: hold the peak LR constant, then decay sharply in the last ~10–20%. It lets you branch checkpoints for any token budget without retraining and is now common in open model recipes ([MiniCPM, 2024](https://arxiv.org/abs/2404.06395)).
- Annealing the LR at the end gives a large loss drop. Many labs mix high-quality data into this phase ("mid-training"/annealing; see [05-training/02](../05-training/02-pretraining.md)).

## 6. Batch size

- Larger batches reduce gradient noise. Beyond the **critical batch size**, doubling the batch no longer halves the number of steps needed, so you waste compute ([McCandlish et al., 2018](https://arxiv.org/abs/1812.06162)).
- The critical batch size grows as loss decreases, which is why LLM runs often ramp batch size up during training.
- Rule of thumb when scaling batch size $k\times$: scale LR by roughly $\sqrt{k}$ for Adam (linear scaling for SGD), then re-tune.

## 7. Stability tools

| Problem | Tool |
|---------|------|
| Occasional huge gradients / loss spikes | Gradient-norm clipping; skipping bad batches; lowering LR; restarting from an earlier checkpoint |
| Attention logits growing unbounded | QK-norm (normalize queries and keys); logit soft-capping |
| Output logits drifting | z-loss: penalize $(\log\sum e^{z})^2$ ([PaLM, 2022](https://arxiv.org/abs/2204.02311)) |
| Hyperparameters not transferring across model sizes | µP (Maximal Update Parametrization) ([Yang et al., 2022](https://arxiv.org/abs/2203.03466)) |
| Low-precision overflow | bf16 instead of fp16; loss scaling; fp32 master weights and optimizer state |

## 8. The loss landscape

- High-dimensional landscapes are dominated by **saddle points** rather than bad local minima. SGD noise escapes them.
- **Flat minima** generalize better than sharp ones (an informal but useful heuristic).
- Over-parameterized networks have many equally good minima connected by low-loss paths, which is part of why model merging and weight averaging work.
- **Double descent:** test error can fall again as models grow past the interpolation threshold ([Nakkiran et al., 2019](https://arxiv.org/abs/1912.02292)).

## 9. Beyond Adam

- **Muon** (2024–25): for 2-D weight matrices, take the momentum matrix and approximately **orthogonalize** it (Newton–Schulz iterations) before applying it, so the update has equal "strength" in every direction. It has shown ~2× compute efficiency over AdamW in several reports and has been used in large production runs ([Jordan et al., 2024](https://kellerjordan.github.io/posts/muon/); [Moonshot AI, "Muon is Scalable for LLM Training", 2025](https://arxiv.org/abs/2502.16982)).
- **Second-order / preconditioned methods** (Shampoo, SOAP) approximate curvature for better steps at more cost per step.
- **Schedule-free** optimizers remove the need to pick a schedule length in advance ([Defazio et al., 2024](https://arxiv.org/abs/2405.15682)).

Practical advice: use AdamW with warmup + cosine or WSD until you have a reason not to. Optimizer research results often fail to replicate under well-tuned baselines.

## Key resources

- ⭐ Kingma & Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) (2014)
- ⭐ Loshchilov & Hutter, [Decoupled Weight Decay Regularization (AdamW)](https://arxiv.org/abs/1711.05101) (2017)
- Ruder, [An overview of gradient descent optimization algorithms](https://arxiv.org/abs/1609.04747) (2016)
- McCandlish et al., [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162) (2018)
- Yang et al., [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (µP)](https://arxiv.org/abs/2203.03466) (2022)
- Liu et al., [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) (2025)
- Google, [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)

## Check yourself

1. Write the AdamW update. What does "decoupled" weight decay mean, and why does it matter?
2. Why do LLM runs use warmup?
3. Estimate the memory for weights + grads + Adam state of a 7B model in mixed precision.
4. What is the critical batch size, and why does it matter for compute efficiency?
5. Name three techniques to recover from or prevent loss spikes.
