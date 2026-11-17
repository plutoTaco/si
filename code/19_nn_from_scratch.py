"""
19_nn_from_scratch.py: a small but complete neural-network library in NumPy, built from scratch.

The design mirrors real frameworks: layers with forward/backward, a Sequential container, losses,
optimizers, a training loop, and saving/loading. Then we use it:

    1. gradient checks: every layer's backward pass vs finite differences
    2. XOR: why you need a hidden layer and a nonlinearity
    3. regression: fit sin(x) with mean squared error
    4. classification: 3 spiral arms; SGD vs momentum vs Adam; BatchNorm + Dropout
    5. save and reload the trained weights

Read alongside: 16-neural-networks/03-build-one-from-scratch.md

Run:  python 19_nn_from_scratch.py      (needs numpy; about 15 seconds)
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

rng = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# Layers: each implements forward(x) and backward(grad_out) and exposes params/grads
# ---------------------------------------------------------------------------


class Layer:
    training = True

    def params(self):
        return []

    def grads(self):
        return []

    def forward(self, x):
        raise NotImplementedError

    def backward(self, grad_out):
        raise NotImplementedError


class Linear(Layer):
    """y = x W + b. Stores the input so backward can compute dW = x^T g."""

    def __init__(self, d_in, d_out, init="he"):
        scale = np.sqrt(2.0 / d_in) if init == "he" else np.sqrt(1.0 / d_in)   # He for ReLU, Xavier-ish otherwise
        self.W = rng.normal(0, scale, (d_in, d_out))
        self.b = np.zeros(d_out)
        self.dW, self.db = np.zeros_like(self.W), np.zeros_like(self.b)

    def params(self):
        return [self.W, self.b]

    def grads(self):
        return [self.dW, self.db]

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, g):
        self.dW[...] = self.x.T @ g
        self.db[...] = g.sum(0)
        return g @ self.W.T                                  # gradient w.r.t. the layer's input


class ReLU(Layer):
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, g):
        return g * self.mask


class Tanh(Layer):
    def forward(self, x):
        self.y = np.tanh(x)
        return self.y

    def backward(self, g):
        return g * (1 - self.y ** 2)


class Sigmoid(Layer):
    def forward(self, x):
        self.y = 1 / (1 + np.exp(-x))
        return self.y

    def backward(self, g):
        return g * self.y * (1 - self.y)


class Dropout(Layer):
    """Inverted dropout: zero units with probability p during training and scale the rest by 1/(1-p)."""

    def __init__(self, p=0.1):
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            self.mask = np.ones_like(x)
            return x
        self.mask = (rng.random(x.shape) > self.p) / (1 - self.p)
        return x * self.mask

    def backward(self, g):
        return g * self.mask


class BatchNorm(Layer):
    """Normalize each feature over the batch, then scale and shift. Keeps running stats for inference."""

    def __init__(self, d, momentum=0.1, eps=1e-5):
        self.gamma, self.beta = np.ones(d), np.zeros(d)
        self.dgamma, self.dbeta = np.zeros(d), np.zeros(d)
        self.run_mean, self.run_var = np.zeros(d), np.ones(d)
        self.momentum, self.eps = momentum, eps

    def params(self):
        return [self.gamma, self.beta]

    def grads(self):
        return [self.dgamma, self.dbeta]

    def forward(self, x):
        if self.training:
            mu, var = x.mean(0), x.var(0)
            self.run_mean = (1 - self.momentum) * self.run_mean + self.momentum * mu
            self.run_var = (1 - self.momentum) * self.run_var + self.momentum * var
        else:
            mu, var = self.run_mean, self.run_var
        self.inv_std = 1 / np.sqrt(var + self.eps)
        self.x_hat = (x - mu) * self.inv_std
        return self.gamma * self.x_hat + self.beta

    def backward(self, g):
        self.dgamma[...] = (g * self.x_hat).sum(0)
        self.dbeta[...] = g.sum(0)
        dx_hat = g * self.gamma
        n = g.shape[0]
        # standard batch-norm backward: accounts for mu and var depending on every x in the batch
        return self.inv_std / n * (n * dx_hat - dx_hat.sum(0) - self.x_hat * (dx_hat * self.x_hat).sum(0))


class Sequential(Layer):
    def __init__(self, *layers):
        self.layers = list(layers)

    def params(self):
        return [p for l in self.layers for p in l.params()]

    def grads(self):
        return [g for l in self.layers for g in l.grads()]

    def train(self, mode=True):
        for l in self.layers:
            l.training = mode
        return self

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def backward(self, g):
        for l in reversed(self.layers):
            g = l.backward(g)
        return g

    __call__ = forward


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


class SoftmaxCrossEntropy:
    def forward(self, logits, y):
        z = logits - logits.max(1, keepdims=True)              # log-sum-exp trick
        self.p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        self.y = y
        return float(-np.log(self.p[np.arange(len(y)), y] + 1e-12).mean())

    def backward(self):
        g = self.p.copy()
        g[np.arange(len(self.y)), self.y] -= 1                 # dL/dlogits = p - onehot(y)
        return g / len(self.y)


class MSE:
    def forward(self, pred, y):
        self.diff = pred - y
        return float((self.diff ** 2).mean())

    def backward(self):
        return 2 * self.diff / self.diff.size


# ---------------------------------------------------------------------------
# Optimizers
# ---------------------------------------------------------------------------


class SGD:
    def __init__(self, params, grads, lr=0.1, momentum=0.0, weight_decay=0.0):
        self.params, self.grads = params, grads
        self.lr, self.momentum, self.wd = lr, momentum, weight_decay
        self.v = [np.zeros_like(p) for p in params]

    def step(self):
        for p, g, v in zip(self.params, self.grads, self.v):
            g = g + self.wd * p if p.ndim > 1 else g            # L2 penalty on weights only
            v[...] = self.momentum * v + g
            p -= self.lr * v


class AdamW:
    def __init__(self, params, grads, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.params, self.grads = params, grads
        self.lr, (self.b1, self.b2), self.eps, self.wd = lr, betas, eps, weight_decay
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self):
        self.t += 1
        for p, g, m, v in zip(self.params, self.grads, self.m, self.v):
            m[...] = self.b1 * m + (1 - self.b1) * g
            v[...] = self.b2 * v + (1 - self.b2) * g * g
            m_hat, v_hat = m / (1 - self.b1 ** self.t), v / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            if p.ndim > 1:
                p -= self.lr * self.wd * p                      # decoupled weight decay (the "W" in AdamW)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------


def batches(X, y, batch_size, shuffle=True):
    idx = rng.permutation(len(X)) if shuffle else np.arange(len(X))
    for i in range(0, len(X), batch_size):
        j = idx[i:i + batch_size]
        yield X[j], y[j]


def fit(model, loss_fn, optimizer, X, y, epochs=100, batch_size=64):
    model.train(True)
    history = []
    for _ in range(epochs):
        total = 0.0
        for xb, yb in batches(X, y, batch_size):
            loss = loss_fn.forward(model(xb), yb)              # 1. forward
            model.backward(loss_fn.backward())                 # 2. backward (fills every layer's grads)
            optimizer.step()                                    # 3. update
            total += loss * len(xb)
        history.append(total / len(X))
    model.train(False)
    return history


def accuracy(model, X, y):
    model.train(False)
    return float((model(X).argmax(1) == y).mean())


def gradient_check(model, loss_fn, X, y, h=1e-6):
    model.train(True)
    loss_fn.forward(model(X), y)
    model.backward(loss_fn.backward())
    worst = 0.0
    for p, g in zip(model.params(), [g.copy() for g in model.grads()]):
        for _ in range(5):                                     # spot-check 5 random entries per tensor
            i = tuple(rng.integers(0, s) for s in p.shape)
            old = p[i]
            p[i] = old + h; up = loss_fn.forward(model(X), y)
            p[i] = old - h; down = loss_fn.forward(model(X), y)
            p[i] = old
            numeric = (up - down) / (2 * h)
            worst = max(worst, abs(numeric - g[i]) / max(1e-8, abs(numeric) + abs(g[i])))
    return worst


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def spirals(n=1500, k=3, noise=0.2):
    y = rng.integers(0, k, n)
    r = rng.uniform(0.1, 1.0, n)
    t = y * 2 * np.pi / k + r * 5 + rng.normal(0, noise, n)
    return np.stack([r * np.cos(t), r * np.sin(t)], 1), y


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------


def demo_gradient_check():
    print("1) gradient check: analytic backward vs finite differences (relative error)")
    X, y = rng.normal(size=(16, 4)), rng.integers(0, 3, 16)
    nets = {
        "Linear + ReLU": Sequential(Linear(4, 8), ReLU(), Linear(8, 3)),
        "Linear + Tanh + Sigmoid": Sequential(Linear(4, 8, "xavier"), Tanh(), Linear(8, 8, "xavier"), Sigmoid(),
                                              Linear(8, 3)),
        "Linear + BatchNorm + ReLU": Sequential(Linear(4, 8), BatchNorm(8), ReLU(), Linear(8, 3)),
    }
    for name, net in nets.items():
        err = gradient_check(net, SoftmaxCrossEntropy(), X, y)
        print(f"  {name:28} worst relative error {err:.1e}  {'OK' if err < 1e-5 else 'FAIL'}")
        assert err < 1e-5
    err = gradient_check(Sequential(Linear(4, 8), Tanh(), Linear(8, 1, "xavier")), MSE(), X, rng.normal(size=(16, 1)))
    print(f"  {'MSE regression net':28} worst relative error {err:.1e}  OK")


def demo_xor():
    print("\n2) XOR: a linear model can't separate it; one hidden layer with a nonlinearity can")
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    y = np.array([0, 1, 1, 0])
    linear = Sequential(Linear(2, 2, "xavier"))
    fit(linear, SoftmaxCrossEntropy(), SGD(linear.params(), linear.grads(), lr=0.5), X, y, epochs=2000, batch_size=4)
    mlp = Sequential(Linear(2, 8, "xavier"), Tanh(), Linear(8, 2, "xavier"))
    fit(mlp, SoftmaxCrossEntropy(), SGD(mlp.params(), mlp.grads(), lr=0.5), X, y, epochs=2000, batch_size=4)
    print(f"  linear model accuracy {accuracy(linear, X, y):.0%} (at most 75% is possible)   "
          f"2-layer MLP accuracy {accuracy(mlp, X, y):.0%}")
    assert accuracy(mlp, X, y) == 1.0


def demo_regression():
    print("\n3) regression: fit y = sin(x) on [-3, 3]")
    X = rng.uniform(-3, 3, (512, 1))
    y = np.sin(X)
    net = Sequential(Linear(1, 32, "xavier"), Tanh(), Linear(32, 32, "xavier"), Tanh(), Linear(32, 1, "xavier"))
    hist = fit(net, MSE(), AdamW(net.params(), net.grads(), lr=1e-2), X, y, epochs=300, batch_size=64)
    X_test = np.linspace(-3, 3, 7)[:, None]
    pred = net(X_test).ravel()
    print(f"  MSE: epoch 1 {hist[0]:.3f} -> epoch 300 {hist[-1]:.5f}")
    print("  x      " + " ".join(f"{v:6.2f}" for v in X_test.ravel()))
    print("  sin(x) " + " ".join(f"{v:6.2f}" for v in np.sin(X_test).ravel()))
    print("  net(x) " + " ".join(f"{v:6.2f}" for v in pred))
    assert hist[-1] < 1e-3


def demo_classification(tmp_dir):
    print("\n4) classification: 3 spiral arms, same architecture and initialization, different optimizers")
    X, y = spirals()
    Xtr, ytr, Xte, yte = X[:1200], y[:1200], X[1200:], y[1200:]

    def make_net(seed, regularized=False):
        global rng
        rng = np.random.default_rng(seed)                     # same seed -> identical initial weights
        if regularized:
            return Sequential(Linear(2, 64), BatchNorm(64), ReLU(), Dropout(0.1),
                              Linear(64, 64), BatchNorm(64), ReLU(), Dropout(0.1), Linear(64, 3))
        return Sequential(Linear(2, 64), ReLU(), Linear(64, 64), ReLU(), Linear(64, 3))

    results = {}
    for name, make_opt in [("SGD", lambda n: SGD(n.params(), n.grads(), lr=0.05)),
                           ("SGD + momentum 0.9", lambda n: SGD(n.params(), n.grads(), lr=0.05, momentum=0.9)),
                           ("AdamW", lambda n: AdamW(n.params(), n.grads(), lr=3e-3, weight_decay=1e-4))]:
        net = make_net(1)
        hist = fit(net, SoftmaxCrossEntropy(), make_opt(net), Xtr, ytr, epochs=60)
        results[name] = accuracy(net, Xte, yte)
        print(f"  {name:20} loss after 10 epochs {hist[9]:.3f}, after 60 {hist[-1]:.3f}   test accuracy {results[name]:.1%}")
    assert results["AdamW"] > results["SGD"]

    net = make_net(2, regularized=True)
    fit(net, SoftmaxCrossEntropy(), AdamW(net.params(), net.grads(), lr=3e-3, weight_decay=1e-4), Xtr, ytr, epochs=60)
    acc = accuracy(net, Xte, yte)
    print(f"  {'+ BatchNorm + Dropout':20} test accuracy {acc:.1%}  "
          f"({len(net.params())} parameter tensors, {sum(p.size for p in net.params()):,} parameters)")
    assert acc > 0.9

    print("\n5) save and reload")
    path = os.path.join(tmp_dir, "weights.npz")
    np.savez(path, *net.params(), *[a for l in net.layers if isinstance(l, BatchNorm) for a in (l.run_mean, l.run_var)])
    saved = np.load(path)
    clone = make_net(3, regularized=True)                    # fresh random weights, then overwrite them
    arrays = [saved[f"arr_{i}"] for i in range(len(saved.files))]
    for p, a in zip(clone.params(), arrays):
        p[...] = a
    bn_stats = iter(arrays[len(clone.params()):])
    for l in clone.layers:
        if isinstance(l, BatchNorm):
            l.run_mean, l.run_var = next(bn_stats), next(bn_stats)
    clone.train(False)
    same = np.allclose(clone(Xte), net(Xte))
    print(f"  reloaded network reproduces the predictions: {same}")
    assert same


if __name__ == "__main__":
    demo_gradient_check()
    demo_xor()
    demo_regression()
    with tempfile.TemporaryDirectory() as tmp:
        demo_classification(tmp)
    print("\ndone.")
