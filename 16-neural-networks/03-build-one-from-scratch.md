# Build a Neural Network from Scratch

This chapter builds a small but real neural-network library in NumPy, one piece at a time: the same design PyTorch and Keras use, minus the GPU and the automatic differentiation. The finished code is [`code/19_nn_from_scratch.py`](../code/19_nn_from_scratch.py) (about 400 lines, runs in about 3 seconds):

```bash
python code/19_nn_from_scratch.py
```

## The design

```mermaid
flowchart TB
    subgraph LIB["tiny neural-network library"]
        direction TB
        LAYER["Layer (base class)<br/>forward(x) · backward(grad) · params() · grads()"]
        LAYER --> LIN["Linear"]
        LAYER --> ACTS["ReLU · Tanh · Sigmoid"]
        LAYER --> REG["Dropout · BatchNorm"]
        LAYER --> SEQ["Sequential<br/>(a list of layers)"]
        LOSS["Losses<br/>SoftmaxCrossEntropy · MSE<br/>forward(pred, y) · backward()"]
        OPT["Optimizers<br/>SGD (+momentum) · AdamW<br/>step()"]
        FIT["fit(): batches → forward → loss → backward → step"]
    end
    SEQ --> FIT
    LOSS --> FIT
    OPT --> FIT
```

Every layer follows one contract:
- `forward(x)` computes the output **and remembers what backward will need** (its input, a mask, the output).
- `backward(g)` receives $\partial \ell / \partial \text{output}$, stores gradients for its own parameters, and returns $\partial \ell / \partial \text{input}$ for the layer below.

That contract is backpropagation ([02-how-neural-networks-learn](02-how-neural-networks-learn.md) §3) broken into reusable pieces.

## Step 1: the Linear layer

```python
class Linear(Layer):
    def __init__(self, d_in, d_out, init="he"):
        scale = np.sqrt(2.0 / d_in) if init == "he" else np.sqrt(1.0 / d_in)
        self.W = rng.normal(0, scale, (d_in, d_out))
        self.b = np.zeros(d_out)
        self.dW, self.db = np.zeros_like(self.W), np.zeros_like(self.b)

    def forward(self, x):            # x: (batch, d_in)
        self.x = x                   # remember the input for backward
        return x @ self.W + self.b   # (batch, d_out)

    def backward(self, g):           # g: (batch, d_out) = dL/d(output)
        self.dW[...] = self.x.T @ g  # (d_in, batch) @ (batch, d_out) -> (d_in, d_out)
        self.db[...] = g.sum(0)      # bias gets the sum over the batch
        return g @ self.W.T          # dL/d(input): (batch, d_in)
```

Check the shapes of every line: they're the whole derivation. (`dW[...] = ` writes into the existing array, so the optimizer, which holds references to these arrays, sees the new values.)

## Step 2: activations

Activations have no parameters; backward just multiplies by the local derivative:

```python
class ReLU(Layer):
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask
    def backward(self, g):
        return g * self.mask                      # derivative is 1 where x > 0, else 0

class Tanh(Layer):
    def forward(self, x):
        self.y = np.tanh(x); return self.y
    def backward(self, g):
        return g * (1 - self.y ** 2)              # d tanh = 1 − tanh²
```

## Step 3: a container

```python
class Sequential(Layer):
    def __init__(self, *layers): self.layers = list(layers)
    def forward(self, x):
        for l in self.layers: x = l.forward(x)
        return x
    def backward(self, g):
        for l in reversed(self.layers): g = l.backward(g)   # reverse order: the chain rule
        return g
    def params(self): return [p for l in self.layers for p in l.params()]
    def grads(self):  return [g for l in self.layers for g in l.grads()]
```

## Step 4: the loss

Softmax and cross-entropy together have the clean gradient "prediction minus truth":

```python
class SoftmaxCrossEntropy:
    def forward(self, logits, y):
        z = logits - logits.max(1, keepdims=True)           # numerical stability
        self.p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        self.y = y
        return -np.log(self.p[np.arange(len(y)), y]).mean()
    def backward(self):
        g = self.p.copy()
        g[np.arange(len(self.y)), self.y] -= 1              # p − onehot(y)
        return g / len(self.y)                              # mean over the batch
```

## Step 5: optimizers

```python
class SGD:
    def step(self):
        for p, g, v in zip(self.params, self.grads, self.v):
            v[...] = self.momentum * v + g          # momentum = running sum of past gradients
            p -= self.lr * v

class AdamW:
    def step(self):
        self.t += 1
        for p, g, m, v in zip(self.params, self.grads, self.m, self.v):
            m[...] = self.b1 * m + (1 - self.b1) * g        # first moment
            v[...] = self.b2 * v + (1 - self.b2) * g * g    # second moment
            m_hat, v_hat = m / (1 - self.b1 ** self.t), v / (1 - self.b2 ** self.t)   # bias correction
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            if p.ndim > 1: p -= self.lr * self.wd * p       # decoupled weight decay on weights only
```

Optimizers update parameters **in place** (`p -= ...`), which is why layers must keep using the same arrays.

## Step 6: the training loop

```python
def fit(model, loss_fn, optimizer, X, y, epochs=100, batch_size=64):
    model.train(True)
    for _ in range(epochs):
        for xb, yb in batches(X, y, batch_size):          # shuffled mini-batches
            loss = loss_fn.forward(model(xb), yb)        # 1. forward
            model.backward(loss_fn.backward())           # 2. backward
            optimizer.step()                             # 3. update
    model.train(False)                                   # switch Dropout/BatchNorm to inference mode
```

Compare this with the PyTorch loop in [15-frameworks/03](../15-frameworks/03-pytorch-walkthrough.md): it is the same three steps. PyTorch's `loss.backward()` replaces our hand-written `backward` methods, and `optimizer.zero_grad()` is needed there because PyTorch *accumulates* gradients, whereas our layers overwrite theirs.

## Step 7: verify with gradient checking

Never trust a hand-written backward pass until it matches finite differences:

```math
\frac{\partial \ell}{\partial \theta_i} \approx \frac{\ell(\theta_i + h) - \ell(\theta_i - h)}{2h}, \qquad h \approx 10^{-6} \text{ (in float64)}
```

```python
def gradient_check(model, loss_fn, X, y, h=1e-6):
    loss_fn.forward(model(X), y); model.backward(loss_fn.backward())
    for p, g in zip(model.params(), [g.copy() for g in model.grads()]):
        i = random_index(p.shape)
        old = p[i]
        p[i] = old + h; up = loss_fn.forward(model(X), y)
        p[i] = old - h; down = loss_fn.forward(model(X), y)
        p[i] = old
        rel_error = abs((up - down) / (2 * h) - g[i]) / (abs((up - down) / (2 * h)) + abs(g[i]))
```

Relative errors around 1e-7 mean the backward pass is right; 1e-3 or worse means a bug. The script checks every layer type this way, including BatchNorm, whose backward pass is the trickiest because each output depends on every input in the batch through the mean and variance.

## Step 8: regularization layers

```python
class Dropout(Layer):                       # "inverted" dropout
    def forward(self, x):
        if not self.training: return x      # no-op at inference
        self.mask = (rng.random(x.shape) > self.p) / (1 - self.p)   # rescale so the expected value is unchanged
        return x * self.mask
    def backward(self, g): return g * self.mask
```

BatchNorm normalizes each feature over the batch during training and switches to running averages at inference; see the full code for its forward and backward.

## Step 9: what the script demonstrates

| Demo | Result (test run) | Lesson |
|------|-------------------|--------|
| Gradient check | Worst relative error ≈ 1e-7 across all layer types | The backward passes are correct |
| XOR | Linear model 50%, one hidden tanh layer 100% | Nonlinearity and a hidden layer are essential |
| Regression on sin(x) | MSE 0.17 → 0.00003; predictions match sin(x) to two decimals | Same library, different loss (MSE) |
| Spirals: SGD vs momentum vs AdamW | Loss after 10 epochs: 0.68 vs 0.05 vs 0.08 | Optimizer choice changes training speed dramatically |
| BatchNorm + Dropout network | ~100% test accuracy | Normalization and regularization layers plug into the same contract |
| Save and reload (`np.savez`) | Identical predictions | A model is just its architecture plus its arrays (including BatchNorm's running stats) |

## Step 10: the same network in real frameworks

**PyTorch**

```python
model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
for xb, yb in loader:
    loss = F.cross_entropy(model(xb), yb)
    opt.zero_grad(); loss.backward(); opt.step()
```

**Keras**

```python
model = keras.Sequential([keras.Input((2,)), keras.layers.Dense(64, activation="relu"),
                          keras.layers.Dense(64, activation="relu"), keras.layers.Dense(3)])
model.compile(keras.optimizers.AdamW(3e-3, weight_decay=1e-4),
              keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
model.fit(X, y, epochs=60, batch_size=64)
```

| Our library | PyTorch | Keras |
|-------------|---------|-------|
| `Linear(d_in, d_out)` | `nn.Linear(d_in, d_out)` | `Dense(d_out)` (infers `d_in`) |
| `layer.backward(g)` written by hand | Autograd records the graph and runs it | `GradientTape` / built into `fit` |
| `SoftmaxCrossEntropy` | `F.cross_entropy` | `SparseCategoricalCrossentropy(from_logits=True)` |
| `AdamW(params, grads)` | `torch.optim.AdamW(model.parameters())` | `keras.optimizers.AdamW` |
| `fit()` | Your own loop | `model.fit()` |
| `model.train(False)` | `model.eval()` | `training=False` |
| `np.savez` | `torch.save(model.state_dict())` | `model.save("m.keras")` |
| CPU only | CPU, GPUs, compilation, multi-GPU | CPU, GPUs, TPUs, multiple backends |

The frameworks add four big things: **automatic differentiation** (no hand-written `backward`), **hardware acceleration**, **compilation**, and **scale-out** ([15-frameworks](../15-frameworks/)).

## Exercises

1. Add a `LeakyReLU` and a `GELU` layer, and gradient-check them.
2. Add `LayerNorm` (normalize over features instead of the batch) and compare it with `BatchNorm` on the spirals.
3. Implement a learning-rate schedule (warmup + cosine) inside `fit`.
4. Replace hand-written backward passes with the scalar autograd engine from [`code/01_micrograd.py`](../code/01_micrograd.py), then see why vectorized backward passes are thousands of times faster.
5. Add a 2-D convolution layer using the im2col approach from [`code/09_conv_numpy.py`](../code/09_conv_numpy.py).
6. Train on a real dataset such as MNIST (download it with your framework of choice and convert it to NumPy arrays).

## Key resources

- ⭐ Karpathy, [micrograd](https://github.com/karpathy/micrograd) and the [building makemore](https://karpathy.ai/zero-to-hero.html) lectures (especially "Becoming a Backprop Ninja")
- ⭐ Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/), ch. 1–3 (a from-scratch network for MNIST)
- Stanford [CS231n](https://cs231n.github.io/) assignments: modular layers, BatchNorm and Dropout from scratch, with gradient checks
- tinygrad, [source code](https://github.com/tinygrad/tinygrad): a small but real framework worth reading next

## Check yourself

1. Why must `forward` store its input, and what would break if it didn't?
2. Derive `Linear.backward` from $Y = XW + b$ using shapes.
3. Why does the loss's backward divide by the batch size?
4. What's the difference between our layers overwriting gradients and PyTorch accumulating them?
5. What would you need to add to this library to train a small convolutional network?
