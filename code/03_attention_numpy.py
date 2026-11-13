"""
03_attention_numpy.py: the transformer's core operations in plain NumPy, with checks.

    softmax · scaled dot-product attention · causal mask · multi-head attention · grouped-query attention
    RoPE (and a check that scores depend only on relative position) · RMSNorm · SwiGLU · a full block
    KV cache (and a check that incremental decoding equals the full forward pass)

Read alongside: 02-transformers/03-attention.md and 04-the-transformer-block.md

Run:  python 03_attention_numpy.py      (needs numpy)
"""

from __future__ import annotations

import numpy as np

rng = np.random.default_rng(0)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)          # numerical stability
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(T: int) -> np.ndarray:
    return np.triu(np.full((T, T), -np.inf), k=1)    # -inf above the diagonal


def attention(q, k, v, mask=None):
    """q: (..., Tq, d)  k, v: (..., Tk, d)  ->  (..., Tq, d)"""
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    if mask is not None:
        scores = scores + mask
    return softmax(scores) @ v


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------


def rope(x: np.ndarray, positions: np.ndarray, base: float = 10000.0) -> np.ndarray:
    """Rotate each consecutive pair of dims (2i, 2i+1) by angle pos * base^(-2i/d).  x: (..., T, d)"""
    d = x.shape[-1]
    inv_freq = base ** (-np.arange(0, d, 2) / d)                 # (d/2,)
    ang = positions[:, None] * inv_freq[None, :]                 # (T, d/2)
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


# ---------------------------------------------------------------------------
# A modern decoder block: RMSNorm -> GQA attention with RoPE -> residual -> RMSNorm -> SwiGLU -> residual
# ---------------------------------------------------------------------------


def rmsnorm(x, weight, eps=1e-6):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * weight


def silu(x):
    return x / (1 + np.exp(-x))


class Block:
    def __init__(self, d: int, n_heads: int, n_kv_heads: int, d_ff: int):
        assert d % n_heads == 0 and n_heads % n_kv_heads == 0
        self.d, self.h, self.kv, self.dh = d, n_heads, n_kv_heads, d // n_heads
        s = 0.02
        self.wq = rng.normal(0, s, (d, n_heads * self.dh))
        self.wk = rng.normal(0, s, (d, n_kv_heads * self.dh))
        self.wv = rng.normal(0, s, (d, n_kv_heads * self.dh))
        self.wo = rng.normal(0, s, (n_heads * self.dh, d))
        self.w_gate = rng.normal(0, s, (d, d_ff))
        self.w_up = rng.normal(0, s, (d, d_ff))
        self.w_down = rng.normal(0, s, (d_ff, d))
        self.norm1, self.norm2 = np.ones(d), np.ones(d)

    def n_params(self) -> int:
        return sum(w.size for w in [self.wq, self.wk, self.wv, self.wo, self.w_gate, self.w_up, self.w_down,
                                    self.norm1, self.norm2])

    def _qkv(self, x, positions):
        T = x.shape[0]
        q = (x @ self.wq).reshape(T, self.h, self.dh).transpose(1, 0, 2)    # (H, T, dh)
        k = (x @ self.wk).reshape(T, self.kv, self.dh).transpose(1, 0, 2)   # (KV, T, dh)
        v = (x @ self.wv).reshape(T, self.kv, self.dh).transpose(1, 0, 2)
        return rope(q, positions), rope(k, positions), v

    def _attend(self, q, k, v, mask):
        group = self.h // self.kv                           # GQA: each KV head serves `group` query heads
        k, v = np.repeat(k, group, axis=0), np.repeat(v, group, axis=0)
        out = attention(q, k, v, mask)                      # (H, Tq, dh)
        return out.transpose(1, 0, 2).reshape(q.shape[1], -1) @ self.wo

    def _mlp(self, x):
        return (silu(x @ self.w_gate) * (x @ self.w_up)) @ self.w_down    # SwiGLU

    def forward(self, x):
        """Full causal forward pass over a whole sequence. x: (T, d)"""
        T = x.shape[0]
        q, k, v = self._qkv(rmsnorm(x, self.norm1), np.arange(T))
        h = x + self._attend(q, k, v, causal_mask(T))
        return h + self._mlp(rmsnorm(h, self.norm2))

    def decode_step(self, x_t, pos, cache):
        """Process ONE new token using cached keys/values of all earlier tokens. x_t: (1, d)"""
        q, k, v = self._qkv(rmsnorm(x_t, self.norm1), np.array([pos]))
        cache["k"] = k if cache.get("k") is None else np.concatenate([cache["k"], k], axis=1)
        cache["v"] = v if cache.get("v") is None else np.concatenate([cache["v"], v], axis=1)
        h = x_t + self._attend(q, cache["k"], cache["v"], mask=None)   # new token may see everything so far
        return h + self._mlp(rmsnorm(h, self.norm2))


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_attention_basics():
    T, d = 5, 8
    x = rng.normal(size=(T, d))
    out = attention(x, x, x, causal_mask(T))
    assert out.shape == (T, d)
    weights = softmax(x @ x.T / np.sqrt(d) + causal_mask(T))
    assert np.allclose(weights.sum(-1), 1) and np.allclose(np.triu(weights, 1), 0)
    assert np.allclose(out[0], x[0])  # token 0 can only attend to itself
    print("  causal attention: rows sum to 1, no attention to the future, token 0 sees only itself  OK")


def check_scaling():
    d = 512
    q, k = rng.normal(size=(10000, d)), rng.normal(size=(10000, d))
    raw = (q * k).sum(-1)
    print(f"  var(q.k) = {raw.var():.0f} (theory: d = {d});  var(q.k / sqrt(d)) = {(raw / np.sqrt(d)).var():.2f}")


def check_rope_relative():
    d = 16
    q, k = rng.normal(size=(1, d)), rng.normal(size=(1, d))
    def score(m, n):
        return (rope(q, np.array([m])) @ rope(k, np.array([n])).T).item()
    s1, s2, s3 = score(3, 7), score(103, 107), score(3, 8)
    assert np.isclose(s1, s2) and not np.isclose(s1, s3)
    print(f"  RoPE: score(3,7)={s1:.4f} == score(103,107)={s2:.4f}; score(3,8)={s3:.4f} differs  OK")


def check_kv_cache():
    d, T = 64, 12
    block = Block(d=d, n_heads=8, n_kv_heads=2, d_ff=172)
    x = rng.normal(size=(T, d))
    full = block.forward(x)
    cache: dict = {}
    incremental = np.concatenate([block.decode_step(x[t:t + 1], t, cache) for t in range(T)])
    assert np.allclose(full, incremental, atol=1e-10)
    kv_bytes = 2 * block.kv * block.dh * 2  # K and V, bf16, one layer, per token
    print(f"  KV cache: incremental decode == full forward over {T} tokens  OK")
    print(f"  block params: {block.n_params():,};  cache shape per layer: K {cache['k'].shape}, "
          f"{kv_bytes} bytes/token/layer in bf16 (GQA: {block.kv} KV heads for {block.h} query heads)")


if __name__ == "__main__":
    print("1) scaled dot-product attention with a causal mask")
    check_attention_basics()
    print("2) why divide by sqrt(d_k)")
    check_scaling()
    print("3) RoPE makes scores depend only on relative position")
    check_rope_relative()
    print("4) a modern block (RMSNorm, GQA, RoPE, SwiGLU) and the KV cache")
    check_kv_cache()
    print("done.")
