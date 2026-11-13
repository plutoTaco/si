# Calculus & Automatic Differentiation

## 1. Intuition

Training a network means asking: *if I nudge each of these billions of weights a tiny bit, how does the loss change?* The answer is the **gradient**. Backpropagation computes it for all weights at once, at roughly the cost of two forward passes, by applying the **chain rule** backwards through the computation.

## 2. Derivatives, partials, gradients

- Derivative: $f'(x) = \lim_{h\to 0} \frac{f(x+h)-f(x)}{h}$, the local slope.
- Partial derivative $\frac{\partial f}{\partial x_i}$: slope along one coordinate, holding others fixed.
- **Gradient** $\nabla_\theta L = \left[\frac{\partial L}{\partial \theta_1}, \dots, \frac{\partial L}{\partial \theta_n}\right]$: points in the direction of steepest *increase*. So we step the other way:

```math
\theta \leftarrow \theta - \eta \, \nabla_\theta L
```

- **Jacobian** $J \in \mathbb{R}^{m\times n}$ of $f:\mathbb{R}^n\to\mathbb{R}^m$: $J_{ij} = \partial f_i / \partial x_j$.

Derivatives you will use constantly:

| $f(x)$ | $f'(x)$ |
|--------|---------|
| $x^n$ | $n x^{n-1}$ |
| $e^x$ | $e^x$ |
| $\ln x$ | $1/x$ |
| $\sigma(x) = \frac{1}{1+e^{-x}}$ | $\sigma(x)(1-\sigma(x))$ |
| $\tanh x$ | $1 - \tanh^2 x$ |
| $\text{ReLU}(x)=\max(0,x)$ | $1$ if $x>0$ else $0$ |

## 3. The chain rule

If $y = f(u)$ and $u = g(x)$, then $\frac{dy}{dx} = \frac{dy}{du}\cdot\frac{du}{dx}$.

For a network $L = \ell(f_3(f_2(f_1(x))))$, the gradient with respect to early layers is a **product** of local derivatives:

```math
\frac{\partial L}{\partial x} = \frac{\partial \ell}{\partial f_3}\,\frac{\partial f_3}{\partial f_2}\,\frac{\partial f_2}{\partial f_1}\,\frac{\partial f_1}{\partial x}
```

Products of many numbers shrink to zero or blow up, which is the origin of vanishing/exploding gradients. **Residual connections** ($y = x + f(x)$, so $\partial y/\partial x = I + \partial f/\partial x$) give the gradient an identity "highway" and are why deep transformers train at all.

## 4. Computational graphs and reverse-mode autodiff

Any computation can be drawn as a directed acyclic graph of primitive operations.

```mermaid
flowchart LR
    x((x)) --> mul["*"]
    w((w)) --> mul
    mul --> add["+"]
    b((b)) --> add
    add --> tanh["tanh"]
    tanh --> L((L))
```

**Forward pass:** compute values left to right and store intermediates.
**Backward pass:** start with $\partial L/\partial L = 1$ and walk right to left. Each node multiplies the incoming gradient by its *local* derivative and passes it to its inputs. When a value feeds several nodes, the gradients **add up**.

```mermaid
sequenceDiagram
    participant F as Forward (store activations)
    participant B as Backward (chain rule)
    F->>F: u = w·x
    F->>F: z = u + b
    F->>F: L = tanh(z)
    B->>B: dL/dz = 1 − tanh²(z)
    B->>B: dL/db = dL/dz · 1
    B->>B: dL/du = dL/dz · 1
    B->>B: dL/dw = dL/du · x  and  dL/dx = dL/du · w
```

- **Forward-mode** autodiff computes one input's influence on all outputs per pass. That is efficient when inputs ≪ outputs.
- **Reverse-mode** (backprop) computes all inputs' influence on one output per pass. That is efficient when there are many parameters and one scalar loss, which is exactly deep learning.

Cost: the backward pass costs about **2× the forward pass**. So a training step is ≈ 3× forward FLOPs. This is where the famous **6·N·D** training-compute rule comes from (2 FLOPs per parameter per token forward, 4 backward; see [02-transformers/05](../02-transformers/05-transformer-arithmetic.md)).

Memory: reverse mode must **store activations** from the forward pass. For large models, activation memory often dominates, motivating *activation checkpointing* (recompute instead of store; see [05-training/03](../05-training/03-distributed-training.md)).

> Build it yourself: [`code/01_micrograd.py`](../code/01_micrograd.py) implements a scalar `Value` class with `backward()` in ~150 lines, following Karpathy's micrograd.

## 5. Two gradients you must be able to derive

### 5a. Linear layer

$Y = XW$, with $X \in \mathbb{R}^{N\times C_{in}}$, $W \in \mathbb{R}^{C_{in}\times C_{out}}$. Given upstream gradient $G = \partial L/\partial Y$:

```math
\frac{\partial L}{\partial W} = X^\top G, \qquad \frac{\partial L}{\partial X} = G\,W^\top
```

Check with shapes: $X^\top G$ is $(C_{in}\times N)(N\times C_{out}) = C_{in}\times C_{out}$ ✓. Two matmuls in the backward pass for one in the forward pass is the "backward ≈ 2× forward" rule.

### 5b. Softmax + cross-entropy

Logits $\mathbf{z} \in \mathbb{R}^V$, probabilities $p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$, true class $y$ (one-hot $\mathbf{y}$). Loss $L = -\log p_y$.

```math
\frac{\partial L}{\partial z_i} = p_i - y_i
```

*Derivation:* $L = -z_y + \log\sum_j e^{z_j}$. Differentiate: $\partial L/\partial z_i = -\mathbb{1}[i=y] + \frac{e^{z_i}}{\sum_j e^{z_j}} = p_i - y_i$. ∎

The gradient is "what you predicted minus what was true." It is bounded in $[-1, 1]$, numerically stable when computed from logits, and is why every LLM is trained with this exact loss.

## 6. Numerical stability

- **Log-sum-exp trick:** compute $\log\sum_j e^{z_j} = m + \log\sum_j e^{z_j - m}$ with $m = \max_j z_j$ to avoid overflow. Every softmax kernel does this, including FlashAttention's "online softmax".
- **Gradient checking:** compare autodiff against $\frac{f(x+h)-f(x-h)}{2h}$ with $h \approx 10^{-5}$ in float64 when writing custom backward passes.
- **Gradient clipping:** rescale $\mathbf{g}$ if $\|\mathbf{g}\| > \tau$ (typically $\tau = 1.0$) to survive loss spikes.

## 7. Taylor expansion: why small steps work

```math
L(\theta + \Delta) \approx L(\theta) + \nabla L^\top \Delta + \tfrac{1}{2}\Delta^\top H \Delta
```

With $\Delta = -\eta\nabla L$, the first-order term is $-\eta\|\nabla L\|^2 < 0$, so the loss goes down *if $\eta$ is small enough* that the second-order (curvature, Hessian $H$) term doesn't dominate. That is the whole theory of learning-rate choice in one line. See [05-optimization](05-optimization.md).

## Key resources

- ⭐ Karpathy, [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0)
- ⭐ Parr & Howard, [The Matrix Calculus You Need for Deep Learning](https://arxiv.org/abs/1802.01528)
- Rumelhart, Hinton & Williams, [Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0) (Nature, 1986)
- Baydin et al., [Automatic Differentiation in Machine Learning: a Survey](https://arxiv.org/abs/1502.05767) (2015)
- CS231n, [Backpropagation, intuitions](https://cs231n.github.io/optimization-2/)

## Check yourself

1. Why is reverse-mode autodiff, not forward-mode, used to train neural networks?
2. Derive $\partial L/\partial z = p - y$ for softmax cross-entropy.
3. For $Y = XW$, what are $\partial L/\partial W$ and $\partial L/\partial X$? Verify with shapes.
4. Why does a residual connection help gradients flow through 100 layers?
5. Why does training need to store activations, and what is the trade-off of recomputing them?
