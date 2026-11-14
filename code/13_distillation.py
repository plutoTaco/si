"""
13_distillation.py: knowledge distillation from scratch in NumPy.

    1. dark knowledge: how temperature reveals what a teacher knows about the wrong classes
    2. the KD gradient (q - p) / tau, checked numerically, and why the loss is scaled by tau^2
    3. forward vs reverse KL: what a too-small student does with a two-mode teacher
    4. teacher -> student on a classification task: hard labels vs soft labels vs soft labels on a transfer set

Read alongside: 05-training/08-knowledge-distillation.md

Run:  python 13_distillation.py      (needs numpy; about 30 seconds)
"""

from __future__ import annotations

import numpy as np

rng = np.random.default_rng(0)


def softmax(z, tau=1.0, axis=-1):
    z = z / tau
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def kl(p, q):
    return float(np.sum(np.where(p > 0, p * (np.log(p + 1e-300) - np.log(q + 1e-300)), 0.0)))


# ---------------------------------------------------------------------------
# 1. Dark knowledge
# ---------------------------------------------------------------------------


def demo_dark_knowledge():
    classes = ["dog", "wolf", "fox", "cat", "truck"]
    teacher_logits = np.array([9.0, 6.5, 5.0, 3.0, -4.0])
    for tau in [1, 2, 5]:
        p = softmax(teacher_logits, tau)
        shown = "  ".join(f"{c}={v:.3f}" for c, v in zip(classes, p))
        print(f"  tau={tau}:  {shown}")
    print("  At tau=1 the wrong classes look like zeros; at higher tau the student can see that a dog\n"
          "  resembles a wolf far more than a truck. That ranking is the dark knowledge.")


# ---------------------------------------------------------------------------
# 2. The gradient
# ---------------------------------------------------------------------------


def demo_gradient():
    zt, zs = rng.normal(0, 3, 6), rng.normal(0, 3, 6)
    for tau in [1.0, 2.0, 4.0, 8.0]:
        p = softmax(zt, tau)

        def loss(z):
            return kl(p, softmax(z, tau))

        analytic = (softmax(zs, tau) - p) / tau
        h = 1e-6
        numeric = np.array([(loss(zs + h * e) - loss(zs - h * e)) / (2 * h) for e in np.eye(6)])
        assert np.allclose(analytic, numeric, atol=1e-6)
        print(f"  tau={tau:3.0f}: |grad| = {np.linalg.norm(analytic):.4f}   tau^2 * |grad| = "
              f"{tau ** 2 * np.linalg.norm(analytic):.4f}")
    print("  gradient (q - p)/tau matches finite differences; it shrinks ~1/tau^2, so the loss is scaled by tau^2")


# ---------------------------------------------------------------------------
# 3. Forward vs reverse KL with a student that is too simple
# ---------------------------------------------------------------------------


def demo_kl_direction():
    x = np.linspace(-6, 6, 601)

    def gauss(mu, sigma):
        g = np.exp(-0.5 * ((x - mu) / sigma) ** 2)
        return g / g.sum()

    teacher = 0.5 * gauss(-2.5, 0.6) + 0.5 * gauss(2.5, 0.6)       # two modes, e.g. two valid phrasings
    best = {}
    for name, objective in [("forward KL(teacher || student)", lambda q: kl(teacher, q)),
                            ("reverse KL(student || teacher)", lambda q: kl(q, teacher))]:
        scores = [(objective(gauss(mu, s)), mu, s) for mu in np.linspace(-4, 4, 81) for s in np.linspace(0.3, 4, 38)]
        _, mu, s = min(scores)
        best[name] = (mu, s)
        mass_between = gauss(mu, s)[np.abs(x) < 1.0].sum()
        print(f"  {name:32} -> student mean {mu:+.1f}, std {s:.2f}; "
              f"{mass_between:.0%} of its mass in the gap between the modes (teacher: "
              f"{teacher[np.abs(x) < 1.0].sum():.0%})")
    (mu_f, s_f), (mu_r, s_r) = best.values()
    assert abs(mu_f) < 0.5 and s_f > 2 and abs(abs(mu_r) - 2.5) < 0.5 and s_r < 1
    print("  Forward KL covers both modes by sitting between them (mode-covering); reverse KL picks one\n"
          "  mode and stays on it (mode-seeking). For a small LM, the gap is where nonsense lives.")


# ---------------------------------------------------------------------------
# 4. Teacher -> student on a classification task
# ---------------------------------------------------------------------------


def make_spirals(n, k=4, turns=8.0, noise=0.2):
    """k interleaved spiral arms: easy for a big model with lots of data, hard to learn from a few labels."""
    y = rng.integers(0, k, n)
    r = rng.uniform(0.15, 1.0, n)
    theta = y * 2 * np.pi / k + r * turns + rng.normal(0, noise, n)
    X = np.stack([r * np.cos(theta), r * np.sin(theta)], 1)
    return X, y


class MLP:
    def __init__(self, sizes):
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0

    def forward(self, X):
        self.acts = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            X = X @ W + b
            if i < len(self.W) - 1:
                X = np.maximum(0, X)
            self.acts.append(X)
        return X

    def step(self, dZ, lr=3e-3):
        grads_W, grads_b = [], []
        for i in reversed(range(len(self.W))):
            grads_W.insert(0, self.acts[i].T @ dZ)
            grads_b.insert(0, dZ.sum(0))
            if i > 0:
                dZ = (dZ @ self.W[i].T) * (self.acts[i] > 0)
        self.t += 1
        for j, (p, g) in enumerate(zip(self.W + self.b, grads_W + grads_b)):   # Adam
            self.m[j] = 0.9 * self.m[j] + 0.1 * g
            self.v[j] = 0.999 * self.v[j] + 0.001 * g * g
            mh, vh = self.m[j] / (1 - 0.9 ** self.t), self.v[j] / (1 - 0.999 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)


def train(model, X, hard=None, soft=None, tau=4.0, alpha=0.3, steps=1500):
    """hard: integer labels or None. soft: teacher probabilities at temperature tau, or None.
    Loss = alpha * CE(hard) + (1 - alpha) * tau^2 * KL(soft || student_tau); gradient w.r.t. logits:
    alpha * (q - y) + (1 - alpha) * tau * (q_tau - p_tau)."""
    n, k = len(X), model.W[-1].shape[1]
    for _ in range(steps):
        z = model.forward(X)
        dZ = np.zeros_like(z)
        if hard is not None:
            a = alpha if soft is not None else 1.0
            dZ += a * (softmax(z) - np.eye(k)[hard])
        if soft is not None:
            a = (1 - alpha) if hard is not None else 1.0
            dZ += a * tau * (softmax(z, tau) - soft)
        model.step(dZ / n)
    return model


def accuracy(model, X, y):
    return float((model.forward(X).argmax(1) == y).mean())


def demo_classifier():
    k = 4
    X_big, y_big = make_spirals(4000, k)
    X_test, y_test = make_spirals(3000, k)
    teacher = train(MLP([2, 128, 128, k]), X_big, hard=y_big, steps=1000)
    tau = 4.0

    X_lab, y_lab = make_spirals(80, k)               # the student only gets 80 labeled examples
    X_transfer, _ = make_spirals(2000, k)            # plus, optionally, unlabeled inputs the teacher can label
    soft_lab = softmax(teacher.forward(X_lab), tau)
    soft_tr = softmax(teacher.forward(X_transfer), tau)

    results = {}
    for name, fn in [
        ("student, hard labels only", lambda m: train(m, X_lab, hard=y_lab)),
        ("student, KD on the same 80", lambda m: train(m, X_lab, hard=y_lab, soft=soft_lab, tau=tau)),
        ("student, KD + 2,000 transfer set", lambda m: train(m, np.vstack([X_lab, X_transfer]),
                                                               soft=np.vstack([soft_lab, soft_tr]), tau=tau)),
    ]:
        accs = [accuracy(fn(MLP([2, 32, 32, k])), X_test, y_test) for _ in range(3)]
        results[name] = float(np.mean(accs))
    n_t = sum(w.size + b.size for w, b in zip(teacher.W, teacher.b))
    student = MLP([2, 32, 32, k])
    n_s = sum(w.size + b.size for w, b in zip(student.W, student.b))
    print(f"  teacher: {n_t:,} params, trained on 4,000 labels -> test accuracy {accuracy(teacher, X_test, y_test):.1%}")
    print(f"  students: {n_s:,} params ({n_s / n_t:.1%} of the teacher), averaged over 3 seeds:")
    for name, acc in results.items():
        print(f"    {name:34} {acc:.1%}")
    vals = list(results.values())
    assert vals[2] > vals[0] + 0.05, "a teacher-labeled transfer set should help a lot"
    print("  The teacher can label inputs nobody labeled by hand. That transfer set is where most of the gain\n"
          "  comes from, which is why real LLM distillation is mostly about choosing the right inputs.")


if __name__ == "__main__":
    print("1) dark knowledge")
    demo_dark_knowledge()
    print("\n2) the distillation gradient")
    demo_gradient()
    print("\n3) forward vs reverse KL")
    demo_kl_direction()
    print("\n4) distilling a classifier")
    demo_classifier()
    print("\ndone.")
