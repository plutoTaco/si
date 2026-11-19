"""
Activation functions: the zoo, their derivatives, and what they do to training.

Pairs with 16-neural-networks/08-activation-functions.md.

1. The zoo: 20 activations used in industry, each with an analytic derivative
   that is checked against finite differences.
2. Signal propagation: push a batch through a 50-layer network and watch
   activations and gradients vanish, explode or stay healthy.
3. Dead ReLUs: a large learning rate kills ReLU units for good.
4. Gated linear units: a SwiGLU block vs a plain MLP with the same number of
   parameters on a target with multiplicative interactions.
5. Approximations: how far the cheap versions (tanh-GELU, hard-swish,
   hard-sigmoid) are from the real thing.
6. Sparsity: how many exact zeros each activation produces.
7. Output activations: stable softmax, temperature, sigmoid vs softmax,
   logit soft-capping.
8. Large inputs: why SwiGLU can blow up (outliers) and how gpt-oss clamps it.

Run:  python 20_activation_functions.py      (NumPy only, a few seconds)
"""
import math

import numpy as np

rng = np.random.default_rng(0)
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_erf = np.vectorize(math.erf, otypes=[float])


def header(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# --------------------------------------------------------------------------
# 1. The zoo. Each entry: (f, f', kinks) where kinks are points where f is
#    not differentiable (skipped by the gradient check).
# --------------------------------------------------------------------------
def sigmoid(x):
    e = np.exp(-np.abs(x))                      # never overflows
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def softplus(x):
    return np.logaddexp(0.0, x)                 # log(1 + e^x), stable


SELU_L, SELU_A = 1.0507009873554805, 1.6732632423543772   # Klambauer et al. 2017
XIELU_AP, XIELU_AN, XIELU_B = 0.8, 0.8, 0.5              # illustrative xIELU parameters


def gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(SQRT_2_OVER_PI * (x + 0.044715 * x ** 3)))


def d_gelu_tanh(x):
    u = SQRT_2_OVER_PI * (x + 0.044715 * x ** 3)
    t = np.tanh(u)
    return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * SQRT_2_OVER_PI * (1 + 3 * 0.044715 * x * x)


def silu(x):
    return x * sigmoid(x)


def d_silu(x):
    s = sigmoid(x)
    return s * (1 + x * (1 - s))


def mish(x):
    return x * np.tanh(softplus(x))


def d_mish(x):
    t = np.tanh(softplus(x))
    return t + x * (1 - t * t) * sigmoid(x)


def hard_swish(x):
    return x * np.clip(x + 3, 0, 6) / 6


def d_hard_swish(x):
    return np.where(x < -3, 0.0, np.where(x > 3, 1.0, (2 * x + 3) / 6))


ZOO = {
    # name: (f, f', kinks)
    "identity":      (lambda x: x, lambda x: np.ones_like(x), []),
    "sigmoid":       (sigmoid, lambda x: sigmoid(x) * (1 - sigmoid(x)), []),
    "tanh":          (np.tanh, lambda x: 1 - np.tanh(x) ** 2, []),
    "hard_sigmoid":  (lambda x: np.clip((x + 3) / 6, 0, 1), lambda x: ((x > -3) & (x < 3)) / 6.0, [-3, 3]),
    "hard_tanh":     (lambda x: np.clip(x, -1, 1), lambda x: ((x > -1) & (x < 1)) * 1.0, [-1, 1]),
    "relu":          (lambda x: np.maximum(0, x), lambda x: (x > 0) * 1.0, [0]),
    "leaky_relu":    (lambda x: np.where(x > 0, x, 0.01 * x), lambda x: np.where(x > 0, 1.0, 0.01), [0]),
    "relu6":         (lambda x: np.clip(x, 0, 6), lambda x: ((x > 0) & (x < 6)) * 1.0, [0, 6]),
    "elu":           (lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0))),
                      lambda x: np.where(x > 0, 1.0, np.exp(np.minimum(x, 0))), [0]),
    "selu":          (lambda x: SELU_L * np.where(x > 0, x, SELU_A * np.expm1(np.minimum(x, 0))),
                      lambda x: SELU_L * np.where(x > 0, 1.0, SELU_A * np.exp(np.minimum(x, 0))), [0]),
    "gelu":          (gelu, lambda x: 0.5 * (1 + _erf(x / math.sqrt(2))) + x * np.exp(-x * x / 2) / math.sqrt(2 * math.pi), []),
    "gelu_tanh":     (gelu_tanh, d_gelu_tanh, []),
    "silu (swish)":  (silu, d_silu, []),
    "mish":          (mish, d_mish, []),
    "hard_swish":    (hard_swish, d_hard_swish, [-3, 3]),
    "softplus":      (softplus, sigmoid, []),
    "squared_relu":  (lambda x: np.maximum(0, x) ** 2, lambda x: 2 * np.maximum(0, x), [0]),
    "xielu":         (lambda x: np.where(x > 0, XIELU_AP * x * x + XIELU_B * x,
                                         XIELU_AN * np.expm1(np.minimum(x, 0)) - XIELU_AN * x + XIELU_B * x),
                      lambda x: np.where(x > 0, 2 * XIELU_AP * x + XIELU_B,
                                         XIELU_AN * np.expm1(np.minimum(x, 0)) + XIELU_B), [0]),
    "snake (a=1)":   (lambda x: x + np.sin(x) ** 2, lambda x: 1 + np.sin(2 * x), []),
    "sine":          (np.sin, np.cos, []),
}


def part1_zoo():
    header("1. The zoo: values, derivatives, and a finite-difference check of every f'")
    grid = np.linspace(-6, 6, 24001)
    print(f"{'activation':14} {'f(-2)':>8} {'f(-0.5)':>8} {'f(0.5)':>8} {'f(2)':>8} {'f`(0)':>7} "
          f"{'min f':>8} {'monotonic':>10} {'smooth':>7} {'grad-check':>11}")
    for name, (f, df, kinks) in ZOO.items():
        vals = f(np.array([-2.0, -0.5, 0.5, 2.0]))
        d0 = df(np.array([1e-12]))[0] if 0 not in kinks else float("nan")
        fg, dg = f(grid), df(grid)
        monotonic = bool(np.all(dg >= -1e-12))
        # smooth = derivative continuous: no jump in f' across the grid
        smooth = bool(np.max(np.abs(np.diff(dg))) < 1e-2)
        # finite-difference check away from kinks
        x = rng.uniform(-4, 4, 400)
        for k in kinks:
            x = x[np.abs(x - k) > 1e-3]
        h = 1e-5
        num = (f(x + h) - f(x - h)) / (2 * h)
        err = np.max(np.abs(num - df(x)) / (np.abs(num) + np.abs(df(x)) + 1e-8))
        assert err < 1e-5, (name, err)
        print(f"{name:14} {vals[0]:8.4f} {vals[1]:8.4f} {vals[2]:8.4f} {vals[3]:8.4f} {d0:7.3f} "
              f"{fg.min():8.4f} {str(monotonic):>10} {str(smooth):>7} {err:11.1e}")
    # facts the chapter states
    x = np.linspace(-10, 10, 200001)
    assert abs(ZOO["sigmoid"][1](x).max() - 0.25) < 1e-6          # sigmoid' <= 1/4
    assert abs(ZOO["tanh"][1](x).max() - 1.0) < 1e-6              # tanh' <= 1
    assert np.allclose(np.tanh(x), 2 * sigmoid(2 * x) - 1)        # tanh is a rescaled sigmoid
    i = np.argmin(gelu(x)); j = np.argmin(silu(x)); k = np.argmin(mish(x))
    print(f"\nminimum of GELU {gelu(x)[i]:.4f} at x={x[i]:.3f}; SiLU {silu(x)[j]:.4f} at x={x[j]:.3f}; "
          f"Mish {mish(x)[k]:.4f} at x={x[k]:.3f}  (the 'negative dip')")
    print("sigmoid' peaks at 0.25 and tanh' at 1.0: stacking 10 sigmoid layers multiplies gradients by at most 0.25^10 =",
          f"{0.25 ** 10:.1e}")


# --------------------------------------------------------------------------
# 2. Signal propagation through a deep network
# --------------------------------------------------------------------------
def matched_gain(f, n=2_000_000):
    """Weight variance multiplier c (Var W = c / fan_in) that keeps E[a^2] fixed: c = 1 / E[f(z)^2]."""
    z = np.random.default_rng(9).standard_normal(n)
    return 1.0 / np.mean(f(z) ** 2)


def part2_depth(depth=50, width=256, batch=256):
    header(f"2. Signal propagation: {depth} layers, width {width}, no normalization, no residuals")
    c_gelu, c_silu = matched_gain(gelu_tanh), matched_gain(silu)
    setups = [  # name, f, f', init variance multiplier (var = c / fan_in), init name
        ("sigmoid", *ZOO["sigmoid"][:2], 1.0, "Xavier"),
        ("tanh", *ZOO["tanh"][:2], 1.0, "Xavier"),
        ("relu", *ZOO["relu"][:2], 2.0, "He"),
        ("relu", *ZOO["relu"][:2], 1.0, "Xavier"),
        ("leaky_relu", *ZOO["leaky_relu"][:2], 2.0, "He"),
        ("selu", *ZOO["selu"][:2], 1.0, "LeCun"),
        ("gelu_tanh", gelu_tanh, d_gelu_tanh, 2.0, "He"),
        ("gelu_tanh", gelu_tanh, d_gelu_tanh, c_gelu, f"c={c_gelu:.2f}"),
        ("silu", silu, d_silu, 2.0, "He"),
        ("silu", silu, d_silu, c_silu, f"c={c_silu:.2f}"),
    ]
    x0 = rng.standard_normal((batch, width))
    print(f"{'activation':14} {'init':>12} {'std(a) L1':>10} {'L10':>8} {'L50':>8} "
          f"{'|grad W1| / |grad W50|':>24}")
    results = {}
    for name, f, df, c, init in setups:
        r = np.random.default_rng(1)
        Ws = [r.standard_normal((width, width)) * math.sqrt(c / width) for _ in range(depth)]
        a, zs, acts, stds = x0, [], [x0], []
        for W in Ws:
            z = a @ W
            a = f(z)
            zs.append(z); acts.append(a); stds.append(a.std())
        delta = np.random.default_rng(2).standard_normal(a.shape)       # dL/da at the top
        gnorms = [0.0] * depth
        for l in range(depth - 1, -1, -1):
            dz = delta * df(zs[l])
            gnorms[l] = np.linalg.norm(acts[l].T @ dz) / batch
            delta = dz @ Ws[l].T
        ratio = gnorms[0] / gnorms[-1]
        results[(name, init.split("=")[0])] = (stds, gnorms)
        print(f"{name:14} {init:>12} {stds[0]:10.3f} {stds[9]:8.3f} {stds[-1]:8.3f} {ratio:24.2e}")
    s, g = results[("sigmoid", "Xavier")]
    assert g[0] / g[-1] < 1e-10                       # sigmoid: gradients vanish
    s, g = results[("selu", "LeCun")]
    assert 0.8 < s[-1] < 1.2                          # SELU: self-normalizing
    s, g = results[("relu", "He")]
    assert 0.1 < g[0] / g[-1] < 10 and s[-1] > 0.3    # ReLU + He: healthy
    s, g = results[("relu", "Xavier")]
    assert s[-1] < 1e-3                               # ReLU + Xavier: signal halves each layer
    for name in ["gelu_tanh", "silu"]:
        assert results[(name, "He")][0][-1] < 1e-2    # He init: GELU/SiLU signal collapses
        assert results[(name, "c")][0][-1] > 3        # unit-variance gain: signal explodes instead
    print("Takeaway: activation and initialization are one decision.")
    print("- Sigmoid kills gradients (its slope is at most 0.25).")
    print("- ReLU is scale-invariant (relu(cz) = c*relu(z)), so He init preserves any signal size; Xavier halves it each layer.")
    print("- SELU was designed so unit variance is an attracting fixed point: it self-normalizes.")
    print(f"- GELU and SiLU act like z/2 near zero (small signals shrink) and like ReLU for large inputs (large")
    print(f"  signals grow if the gain is above 2). Even the gain that preserves unit variance (c = {c_gelu:.2f} for")
    print(f"  GELU, {c_silu:.2f} for SiLU) is an unstable balance point. Deep GELU/SiLU stacks need normalization and")
    print(f"  residual connections, which is exactly what transformers have.")
    return results


# --------------------------------------------------------------------------
# A tiny MLP trainer used by parts 3 and 4
# --------------------------------------------------------------------------
def spirals(n_per_class=200, classes=3, noise=0.2, seed=0):
    r = np.random.default_rng(seed)
    X, y = [], []
    for c in range(classes):
        t = np.linspace(0, 1, n_per_class)
        angle = t * 4 + c * 2 * math.pi / classes + r.standard_normal(n_per_class) * noise
        X.append(np.c_[t * np.sin(angle), t * np.cos(angle)])
        y.append(np.full(n_per_class, c))
    return np.vstack(X), np.concatenate(y)


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m[...] = b1 * m + (1 - b1) * g
            v[...] = b2 * v + (1 - b2) * g * g
            p -= self.lr * (m / (1 - b1 ** self.t)) / (np.sqrt(v / (1 - b2 ** self.t)) + eps)


def part3_dead_relus():
    header("3. Dead ReLUs: a too-large learning rate kills units permanently")
    X, y = spirals()
    H = 128

    def train(f, df, params, lr, steps):
        W1, b1, W2, b2 = params
        opt = Adam(params, lr)                          # fresh optimizer state for each phase
        for _ in range(steps):
            z = X @ W1 + b1; a = f(z); logits = a @ W2 + b2
            p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            d = p.copy(); d[np.arange(len(y)), y] -= 1; d /= len(y)
            dz = (d @ W2.T) * df(z)
            opt.step([X.T @ dz, dz.sum(0), a.T @ d, d.sum(0)])

    def negative_everywhere(params):                    # pre-activation <= 0 on every training point
        return int(np.sum(np.all(X @ params[0] + params[1] <= 0, axis=0)))

    print(f"{'activation':12} {'phase 1 lr':>10} {'units off everywhere':>22} {'after 1000 gentle steps':>24}")
    out = {}
    for act in ["relu", "leaky_relu"]:
        f, df, _ = ZOO[act]
        for lr in [0.003, 0.3]:
            r = np.random.default_rng(3)
            params = [r.standard_normal((2, H)), np.zeros(H),
                      r.standard_normal((H, 3)) * math.sqrt(2 / H), np.zeros(3)]
            train(f, df, params, lr, 100)               # phase 1: careful or reckless
            off1 = negative_everywhere(params)
            train(f, df, params, 0.003, 1000)           # phase 2: gentle training for everyone
            off2 = negative_everywhere(params)
            out[(act, lr)] = (off1, off2)
            print(f"{act:12} {lr:10.3f} {off1:15d}/{H:<6} {off2:17d}/{H}")
    relu_off1, relu_off2 = out[("relu", 0.3)]
    leaky_off1, leaky_off2 = out[("leaky_relu", 0.3)]
    assert relu_off1 > out[("relu", 0.003)][0] and relu_off2 == relu_off1   # dead ReLUs never come back
    assert leaky_off2 < leaky_off1                                         # leaky units can recover
    print("A ReLU unit that is off for every input gets exactly zero gradient, so no amount of further")
    print(f"training revives it: {relu_off1} of {H} units are wasted capacity. Leaky ReLU units in the same")
    print("state still get a small gradient (slope 0.01), and some of them climb back.")


# --------------------------------------------------------------------------
# 4. Gated linear units vs plain MLPs at equal parameter count
# --------------------------------------------------------------------------
def product_task(n, seed):
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, 8))
    y = X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3] - X[:, 4] * X[:, 5] + 0.5 * np.sin(2 * X[:, 6])
    return X, y[:, None]


def minibatches(n, steps, batch, seed):
    r = np.random.default_rng(seed)
    for _ in range(steps):
        yield r.integers(0, n, batch)


def train_mlp(act, H, X, y, Xt, yt, steps=3000, lr=3e-3, batch=128, seed=0):
    f, df = act
    r = np.random.default_rng(seed)
    d = X.shape[1]
    W1 = r.standard_normal((d, H)) * math.sqrt(2 / d); b1 = np.zeros(H)
    W2 = r.standard_normal((H, 1)) * math.sqrt(1 / H); b2 = np.zeros(1)
    params = [W1, b1, W2, b2]
    opt = Adam(params, lr)
    for idx in minibatches(len(X), steps, batch, seed):
        xb, yb = X[idx], y[idx]
        z = xb @ W1 + b1; a = f(z); out = a @ W2 + b2
        g = 2 * (out - yb) / batch
        dz = (g @ W2.T) * df(z)
        opt.step([xb.T @ dz, dz.sum(0), a.T @ g, g.sum(0)])
    pred = f(Xt @ W1 + b1) @ W2 + b2
    return float(np.mean((pred - yt) ** 2)), sum(p.size for p in params)


def glu_forward(X, W_gate, W_up, W_down, b_gate, b_up, b_down, gate_f):
    a = X @ W_gate + b_gate               # gate pre-activation
    u = X @ W_up + b_up                   # "up" (value) projection
    h = gate_f[0](a) * u                  # the GLU: activation(gate) * value
    return a, u, h, h @ W_down + b_down


def train_glu(gate_f, H, X, y, Xt, yt, steps=3000, lr=3e-3, batch=128, seed=0):
    r = np.random.default_rng(seed)
    d = X.shape[1]
    Wg = r.standard_normal((d, H)) * math.sqrt(1 / d)
    Wu = r.standard_normal((d, H)) * math.sqrt(1 / d)
    Wd = r.standard_normal((H, 1)) * math.sqrt(1 / H)
    bg, bu, bd = np.zeros(H), np.zeros(H), np.zeros(1)
    params = [Wg, Wu, Wd, bg, bu, bd]
    opt = Adam(params, lr)
    for idx in minibatches(len(X), steps, batch, seed):
        xb, yb = X[idx], y[idx]
        a, u, h, out = glu_forward(xb, *params, gate_f)
        g = 2 * (out - yb) / batch
        dh = g @ Wd.T
        da = dh * u * gate_f[1](a)
        du = dh * gate_f[0](a)
        opt.step([xb.T @ da, xb.T @ du, h.T @ g, da.sum(0), du.sum(0), g.sum(0)])
    pred = glu_forward(Xt, *params, gate_f)[3]
    return float(np.mean((pred - yt) ** 2)), sum(p.size for p in params)


def check_glu_gradient():
    r = np.random.default_rng(5)
    X = r.standard_normal((7, 4)); y = r.standard_normal((7, 1))
    params = [r.standard_normal(s) * 0.5 for s in [(4, 3), (4, 3), (3, 1), (3,), (3,), (1,)]]
    gate = (silu, d_silu)

    def loss(ps):
        return float(np.mean((glu_forward(X, *ps, gate)[3] - y) ** 2))

    a, u, h, out = glu_forward(X, *params, gate)
    g = 2 * (out - y) / len(y)
    dh = g @ params[2].T
    da = dh * u * d_silu(a); du = dh * silu(a)
    analytic = [X.T @ da, X.T @ du, h.T @ g, da.sum(0), du.sum(0), g.sum(0)]
    worst = 0.0
    for i, p in enumerate(params):
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + 1e-6; lp = loss(params)
            p[idx] = old - 1e-6; lm = loss(params)
            p[idx] = old
            num = (lp - lm) / 2e-6
            worst = max(worst, abs(num - analytic[i][idx]) / (abs(num) + abs(analytic[i][idx]) + 1e-10))
    assert worst < 1e-5, worst
    return worst


def part4_glu():
    header("4. Gated linear units: SwiGLU vs plain MLPs with the same parameter budget")
    print(f"SwiGLU backward pass gradient check: max relative error {check_glu_gradient():.1e}")
    X, y = product_task(4000, 0)
    Xt, yt = product_task(2000, 1)
    print(f"target: y = x0*x1 + x2*x3 - x4*x5 + 0.5*sin(2*x6), 8 inputs; baseline MSE (predict mean) = {yt.var():.3f}\n")
    print(f"{'model':28} {'hidden':>7} {'params':>7} {'test MSE':>9}")
    rows = []
    for name, act in [("MLP, ReLU", ZOO["relu"][:2]), ("MLP, GELU (tanh)", (gelu_tanh, d_gelu_tanh)),
                      ("MLP, SiLU", (silu, d_silu))]:
        mse, n = train_mlp(act, 64, X, y, Xt, yt)
        rows.append((name, 64, n, mse))
    for name, gate in [("GLU (sigmoid gate)", ZOO["sigmoid"][:2]), ("ReGLU (ReLU gate)", ZOO["relu"][:2]),
                       ("GeGLU (GELU gate)", (gelu_tanh, d_gelu_tanh)), ("SwiGLU (SiLU gate)", (silu, d_silu)),
                       ("Bilinear (no activation)", ZOO["identity"][:2])]:
        mse, n = train_glu(gate, 34, X, y, Xt, yt)
        rows.append((name, 34, n, mse))
    for name, h, n, mse in rows:
        print(f"{name:28} {h:7d} {n:7d} {mse:9.4f}")
    plain = min(r[3] for r in rows[:3])
    gated = [r[3] for r in rows[3:7]]                    # the four GLUs with a nonlinear gate
    swiglu = rows[6][3]
    assert max(gated) < plain
    print(f"\nEvery gated variant beats every plain MLP; SwiGLU's error is {plain / swiglu:.1f}x lower than the best one.")
    print("A GLU multiplies two linear projections, so products of inputs are easy for it to represent;")
    print("a plain MLP has to approximate each product with many piecewise-linear pieces. (The bilinear GLU has")
    print("no nonlinearity at all, so it cannot fit the sin term.) The ranking among GLU variants at this tiny")
    print("scale is noisy; at LLM scale, Shazeer (2020) found GeGLU and SwiGLU best.")
    d = 4096
    print(f"\nParameter matching in LLMs: a plain FFN with d_ff = 4d has 2*d*4d = {8 * d * d / 1e6:.1f}M weights at d={d};")
    print(f"SwiGLU has 3 matrices, so d_ff = (8/3)d = {8 * d // 3} keeps it at 3*d*(8d/3) = {8 * d * d / 1e6:.1f}M"
          " (Llama rounds 10922 up to 11008).")


# --------------------------------------------------------------------------
# 5-8. Approximations, sparsity, output activations, large inputs
# --------------------------------------------------------------------------
def part5_approximations():
    header("5. Cheap approximations: how close are they?")
    x = np.linspace(-8, 8, 160001)
    pairs = [("gelu_tanh vs gelu (erf)", gelu_tanh(x), gelu(x)),
             ("x*sigmoid(1.702x) vs gelu", x * sigmoid(1.702 * x), gelu(x)),
             ("hard_swish vs silu", hard_swish(x), silu(x)),
             ("hard_sigmoid vs sigmoid", ZOO["hard_sigmoid"][0](x), sigmoid(x))]
    for name, a, b in pairs:
        print(f"{name:28} max |difference| = {np.max(np.abs(a - b)):.2e}")
    assert np.max(np.abs(gelu_tanh(x) - gelu(x))) < 1e-3
    print("The tanh form of GELU is accurate to ~5e-4, which is why GPT-2 and Gemma use it. Mixing up exact")
    print("and tanh GELU when porting weights (Hugging Face 'gelu' vs 'gelu_pytorch_tanh') changes outputs slightly.")


def part6_sparsity():
    header("6. Sparsity: what fraction of hidden activations are exactly zero?")
    z = rng.standard_normal(1_000_000)
    for name in ["relu", "squared_relu", "relu6", "gelu_tanh", "silu (swish)", "leaky_relu"]:
        f = ZOO[name][0] if name in ZOO else gelu_tanh
        a = f(z)
        print(f"{name:14} exactly zero: {np.mean(a == 0):6.1%}   |a| < 0.01: {np.mean(np.abs(a) < 0.01):6.1%}")
    print("Exact zeros let inference skip work (whole rows of the down-projection), which is why ReLU and")
    print("squared ReLU are back in efficiency-focused LLMs. GELU and SiLU produce almost no exact zeros.")


def part7_outputs():
    header("7. Output activations: softmax, temperature, sigmoid, soft-capping")
    logits = np.array([1000.0, 999.0, 998.0])
    with np.errstate(over="ignore", invalid="ignore"):
        naive = np.exp(logits) / np.exp(logits).sum()
    stable = np.exp(logits - logits.max()); stable /= stable.sum()
    print(f"naive softmax of {logits}: {naive}   <- overflow")
    print(f"stable softmax (subtract the max first): {np.round(stable, 4)}")
    assert np.all(np.isnan(naive)) and np.isclose(stable.sum(), 1)
    z = np.array([2.0, 1.0, 0.0, -1.0])
    for T in [0.5, 1.0, 2.0]:
        p = np.exp(z / T - (z / T).max()); p /= p.sum()
        print(f"temperature {T}: p = {np.round(p, 3)}  entropy = {-(p * np.log(p)).sum():.3f} nats")
    x = rng.standard_normal(5)
    two_class = np.exp(np.c_[x, np.zeros(5)]); two_class /= two_class.sum(1, keepdims=True)
    assert np.allclose(two_class[:, 0], sigmoid(x))
    print("sigmoid(x) == softmax([x, 0])[0]: a sigmoid is a 2-class softmax (checked)")
    caps = np.array([10.0, 50.0, 200.0])
    print(f"logit soft-capping 30*tanh(x/30) on {caps}: {np.round(30 * np.tanh(caps / 30), 2)}  (Gemma 2, final logits)")
    scores = rng.standard_normal(8)
    soft = np.exp(scores) / np.exp(scores).sum()
    print(f"MoE router over 8 experts, top-2: softmax picks {np.argsort(-soft)[:2]}, sigmoid picks "
          f"{np.argsort(-sigmoid(scores))[:2]} (same experts; sigmoid scores don't compete for a fixed total)")


def part8_large_inputs():
    header("8. Large inputs: SwiGLU grows like x^2; gpt-oss clamps it")
    for v in [1.0, 10.0, 100.0]:
        print(f"gate = up = {v:6.1f}:  SwiGLU = silu(gate)*up = {silu(np.array(v)) * v:10.1f}   "
              f"ReLU MLP would give {v:6.1f}")

    def gpt_oss_swiglu(gate, up, alpha=1.702, limit=7.0):
        gate = np.minimum(gate, limit)                # clamp gate from above only
        up = np.clip(up, -limit, limit)               # clamp up both ways
        return gate * sigmoid(alpha * gate) * (up + 1)

    big = gpt_oss_swiglu(np.array(100.0), np.array(100.0))
    print(f"gpt-oss clamped SwiGLU at gate = up = 100: {big:.1f} (bounded by about 7*8 = 56)")
    assert big < 57
    print("When the gate and up weights align, SwiGLU acts like a square, which amplifies rare outliers;")
    print("this is what broke long FP8 training runs (Smooth-SwiGLU fixes it) and why gpt-oss clamps.")


if __name__ == "__main__":
    part1_zoo()
    part2_depth()
    part3_dead_relus()
    part4_glu()
    part5_approximations()
    part6_sparsity()
    part7_outputs()
    part8_large_inputs()
    print("\ndone.")
