"""
05_sampling.py: how decoding strategies reshape a next-token distribution.

    temperature · top-k · top-p (nucleus) · min-p · repetition penalty · entropy

Read alongside: 03-llms/02-decoding-and-sampling.md

Run:  python 05_sampling.py      (needs numpy)
"""

from __future__ import annotations

import numpy as np

VOCAB = ["Paris", "London", "the", "a", "Lyon", "Berlin", "France", "banana", "quantum", "<eos>"]
LOGITS = np.array([6.0, 3.5, 3.0, 2.6, 2.2, 1.8, 1.5, -1.0, -2.0, 0.5])


def softmax(z, temperature=1.0):
    if temperature == 0:                       # greedy: all mass on the argmax
        p = np.zeros_like(z)
        p[np.argmax(z)] = 1.0
        return p
    z = z / temperature
    e = np.exp(z - z.max())
    return e / e.sum()


def top_k(p, k):
    keep = np.argsort(p)[::-1][:k]
    out = np.zeros_like(p)
    out[keep] = p[keep]
    return out / out.sum()


def top_p(p, threshold):
    order = np.argsort(p)[::-1]
    cum = np.cumsum(p[order])
    cutoff = np.searchsorted(cum, threshold) + 1          # smallest set whose mass >= threshold
    out = np.zeros_like(p)
    out[order[:cutoff]] = p[order[:cutoff]]
    return out / out.sum()


def min_p(p, ratio):
    out = np.where(p >= ratio * p.max(), p, 0.0)
    return out / out.sum()


def repetition_penalty(logits, seen_ids, penalty=1.3):
    z = logits.copy()
    for i in seen_ids:                                    # CTRL-style: shrink positive logits, grow negative
        z[i] = z[i] / penalty if z[i] > 0 else z[i] * penalty
    return z


def entropy_bits(p):
    nz = p[p > 0]
    return max(0.0, float(-(nz * np.log2(nz)).sum()))


def show(name, p):
    kept = int((p > 0).sum())
    bars = "  ".join(f"{VOCAB[i]}:{p[i]:.2f}" for i in np.argsort(p)[::-1][:5] if p[i] > 0)
    print(f"{name:28} kept={kept:2d}  H={entropy_bits(p):4.2f} bits   {bars}")


if __name__ == "__main__":
    print('Context: "The capital of France is ..."\n')
    for t in [0, 0.5, 1.0, 1.5, 3.0]:
        show(f"temperature={t}", softmax(LOGITS, t))
    print()
    base = softmax(LOGITS, 1.0)
    show("top-k (k=3)", top_k(base, 3))
    show("top-p (p=0.9)", top_p(base, 0.9))
    show("min-p (0.05)", min_p(base, 0.05))
    hot = softmax(LOGITS, 2.0)
    print("\nAt a high temperature (2.0), the truncation samplers matter more:")
    show("temperature=2.0 alone", hot)
    show("temperature=2.0 + top-p 0.9", top_p(hot, 0.9))
    show("temperature=2.0 + min-p 0.1", min_p(hot, 0.1))
    print("\nRepetition penalty after 'Paris' was already generated:")
    show("with penalty 1.3", softmax(repetition_penalty(LOGITS, [VOCAB.index("Paris")]), 1.0))

    rng = np.random.default_rng(0)
    p = top_p(softmax(LOGITS, 1.0), 0.9)
    draws = rng.choice(len(VOCAB), size=10_000, p=p)
    counts = {VOCAB[i]: int((draws == i).sum()) for i in np.argsort(p)[::-1] if p[i] > 0}
    print("\n10,000 samples with top-p 0.9:", counts)
    assert counts.get("banana", 0) == 0, "the nonsense tail must never be sampled after truncation"
