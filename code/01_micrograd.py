"""
01_micrograd.py: reverse-mode automatic differentiation (backpropagation) from scratch.

A scalar `Value` records the operation that produced it. Calling `.backward()` on the loss
walks the computation graph in reverse topological order, applying the chain rule.
Then we build neurons, layers and an MLP on top and train it with gradient descent.

Inspired by Andrej Karpathy's micrograd (https://github.com/karpathy/micrograd).
Read alongside: 00-math/02-calculus-and-autodiff.md and 01-ml-foundations/02-neural-networks.md

Run:  python 01_micrograd.py      (standard library only)
"""

from __future__ import annotations

import math
import random


class Value:
    def __init__(self, data: float, _children: tuple = (), _op: str = ""):
        self.data = float(data)
        self.grad = 0.0                      # dL/d(self), filled in by backward()
        self._backward = lambda: None        # local chain-rule step
        self._prev = set(_children)
        self._op = _op

    # --- operations: each defines its forward value and its local derivative ---
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad            # d(a+b)/da = 1
            other.grad += out.grad           # gradients ACCUMULATE when a value is reused
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad   # d(ab)/da = b
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k: float):
        out = Value(self.data ** k, (self,), f"**{k}")

        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1 - t * t) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), "relu")

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")

        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += (1.0 / self.data) * out.grad
        out._backward = _backward
        return out

    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __truediv__(self, other): return self * (other if isinstance(other, Value) else Value(other)) ** -1
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other
    def __rsub__(self, other): return Value(other) - self
    def __rtruediv__(self, other): return Value(other) / self
    def __repr__(self): return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # --- reverse-mode autodiff ---
    def backward(self):
        topo, seen = [], set()

        def build(v):
            if v not in seen:
                seen.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        self.grad = 1.0                      # dL/dL = 1
        for v in reversed(topo):             # outputs before inputs
            v._backward()


# ---------------------------------------------------------------------------
# A tiny neural-network library on top of Value
# ---------------------------------------------------------------------------


class Neuron:
    def __init__(self, n_in: int, nonlin: bool = True):
        self.w = [Value(random.uniform(-1, 1) / math.sqrt(n_in)) for _ in range(n_in)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh() if self.nonlin else act

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, n_in: int, n_out: int, nonlin: bool = True):
        self.neurons = [Neuron(n_in, nonlin) for _ in range(n_out)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    def __init__(self, n_in: int, sizes: list[int]):
        dims = [n_in] + sizes
        self.layers = [Layer(dims[i], dims[i + 1], nonlin=i < len(sizes) - 1) for i in range(len(sizes))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


def softmax_cross_entropy(logits: list[Value], target: int) -> Value:
    m = max(l.data for l in logits)                     # log-sum-exp trick for stability
    exps = [(l - m).exp() for l in logits]
    total = sum(exps, Value(0.0))
    return -((exps[target] / total).log())


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------


def gradient_check():
    """Compare autodiff with numerical finite differences."""
    def f(a, b, c):
        return ((a * b + c).tanh() * a + b ** 2).relu()

    a, b, c = Value(0.7), Value(-1.3), Value(0.4)
    out = f(a, b, c)
    out.backward()
    h = 1e-6
    for name, v in [("a", a), ("b", b), ("c", c)]:
        args = {"a": a.data, "b": b.data, "c": c.data}
        args[name] += h
        up = f(Value(args["a"]), Value(args["b"]), Value(args["c"])).data
        args[name] -= 2 * h
        down = f(Value(args["a"]), Value(args["b"]), Value(args["c"])).data
        numeric = (up - down) / (2 * h)
        print(f"  d/d{name}: autodiff={v.grad:+.6f}  numeric={numeric:+.6f}")
        assert abs(v.grad - numeric) < 1e-4


def softmax_grad_check():
    """Verify dL/dz = p - y for softmax cross-entropy (00-math/02, section 5b)."""
    z = [Value(1.0), Value(2.0), Value(0.5)]
    loss = softmax_cross_entropy(z, target=1)
    loss.backward()
    exps = [math.exp(v.data) for v in z]
    p = [e / sum(exps) for e in exps]
    expected = [p[0], p[1] - 1, p[2]]
    print("  dL/dz =", [round(v.grad, 4) for v in z], " p - y =", [round(e, 4) for e in expected])
    assert all(abs(v.grad - e) < 1e-9 for v, e in zip(z, expected))


def make_rings(n_per_class: int = 20, seed: int = 0):
    """An inner disc vs an outer ring: not linearly separable, so the MLP must learn a nonlinear boundary."""
    rng = random.Random(seed)
    X, y = [], []
    for cls, (r_lo, r_hi) in enumerate([(0.0, 0.5), (0.8, 1.2)]):
        for _ in range(n_per_class):
            r, t = rng.uniform(r_lo, r_hi), rng.uniform(0, 2 * math.pi)
            X.append([r * math.cos(t), r * math.sin(t)])
            y.append(cls)
    return X, y


def accuracy(model, X, y):
    correct = 0
    for x, t in zip(X, y):
        out = model(x)
        correct += (out[1].data > out[0].data) == bool(t)
    return correct / len(X)


def train():
    random.seed(1)
    X, y = make_rings()
    model = MLP(2, [8, 8, 2])
    params = model.parameters()
    print(f"  model has {len(params)} parameters, {len(X)} training points (pure Python, so keep it small)")
    lr = 0.5
    for step in range(101):
        # forward: average cross-entropy over the dataset (full-batch gradient descent)
        loss = sum((softmax_cross_entropy(model(x), t) for x, t in zip(X, y)), Value(0.0)) / len(X)
        # backward
        for p in params:
            p.grad = 0.0                      # zero grads (they accumulate otherwise!)
        loss.backward()
        # update: SGD
        for p in params:
            p.data -= lr * p.grad
        if step % 20 == 0:
            print(f"  step {step:3d}  loss {loss.data:.4f}  accuracy {accuracy(model, X, y):.0%}")
    return accuracy(model, X, y)


if __name__ == "__main__":
    print("1) gradient check (autodiff vs finite differences)")
    gradient_check()
    print("2) softmax cross-entropy gradient equals p - y")
    softmax_grad_check()
    print("3) train an MLP on a nonlinear 2-class dataset with our autodiff engine")
    final_acc = train()
    assert final_acc > 0.9, "training should separate the two classes"
    print("done.")
