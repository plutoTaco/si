"""
04_mini_gpt.py: a small but modern GPT, trained from scratch on this repository's text.

Architecture (the "modern block" of 02-transformers/04):
    token embedding -> L x [RMSNorm -> causal multi-head attention with RoPE -> residual
                            RMSNorm -> SwiGLU MLP -> residual] -> RMSNorm -> tied LM head
Training (05-training/02): AdamW (no decay on norms), warmup + cosine LR, gradient clipping, train/val split.
Generation (03-llms/02): temperature + top-k sampling.

Character-level so there is no tokenizer dependency; swap in 02_bpe_tokenizer.py as an exercise.

Run:  pip install torch numpy
      python 04_mini_gpt.py                 # a few minutes on a laptop CPU; val loss falls from ~4.8 to ~1.6
      python 04_mini_gpt.py --steps 3000    # better samples (use a GPU if you have one)
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 128
    block_size: int = 128     # context length T
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    rope_base: float = 10000.0


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_cache(T: int, d_head: int, base: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = base ** (-torch.arange(0, d_head, 2, device=device).float() / d_head)   # (d_head/2,)
    ang = torch.arange(T, device=device).float()[:, None] * inv_freq[None, :]           # (T, d_head/2)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x: (B, H, T, d_head). Rotate each (even, odd) pair of dims by a position-dependent angle."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.h, self.dh = cfg.n_head, cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v))   # (B, H, T, dh)
        q, k = apply_rope(q, cos[:T], sin[:T]), apply_rope(k, cos[:T], sin[:T])
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # fused (Flash) attention when available
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        hidden = int(8 * d / 3)
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1, self.attn = RMSNorm(cfg.d_model), CausalSelfAttention(cfg)
        self.norm2, self.mlp = RMSNorm(cfg.d_model), SwiGLU(cfg.d_model)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)   # communication between positions
        return x + self.mlp(self.norm2(x))           # computation within each position


class GPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight                      # weight tying
        cos, sin = rope_cache(cfg.block_size, cfg.d_model // cfg.n_head, cfg.rope_base, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():                   # GPT-2 style: scale residual projections
            if name.endswith(("proj.weight", "down.weight")):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None):
        x = self.embed(idx)                                       # (B, T, C)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        logits = self.head(self.norm(x))                          # (B, T, V)
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 0.8, top_k: int = 20):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size:])       # (no KV cache here, for clarity)
            logits = logits[:, -1, :] / temperature
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float("inf")           # top-k truncation
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


def load_text() -> str:
    root = Path(__file__).resolve().parent.parent
    text = "\n".join(p.read_text(encoding="utf-8") for p in sorted(root.rglob("*.md")))
    return "".join(ch for ch in text if ord(ch) < 128)            # ASCII only -> vocab of 128 chars


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))   # cosine to 10% of peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-3)
    args = ap.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text = load_text()
    data = torch.tensor([ord(c) for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train, val = data[:n], data[n:]
    cfg = Config()
    model = GPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"data: {len(text):,} chars | model: {n_params:,} params | device: {device}")
    print(f"initial loss should be ~ln(V) = {math.log(cfg.vocab_size):.2f}")

    def batch(split):
        src = train if split == "train" else val
        ix = torch.randint(len(src) - cfg.block_size - 1, (args.batch,))
        x = torch.stack([src[i:i + cfg.block_size] for i in ix])
        y = torch.stack([src[i + 1:i + cfg.block_size + 1] for i in ix])   # targets = inputs shifted by one
        return x.to(device), y.to(device)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]                 # norms
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))

    @torch.no_grad()
    def evaluate():
        model.eval()
        losses = [model(*batch("val"))[1].item() for _ in range(10)]
        model.train()
        return sum(losses) / len(losses)

    t0 = time.time()
    for step in range(args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, args.lr, warmup=max(1, args.steps // 20))
        x, y = batch("train")
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % max(1, args.steps // 6) == 0:
            print(f"step {step:5d} | train loss {loss.item():.3f} | val loss {evaluate():.3f} | "
                  f"grad norm {gnorm:.2f} | lr {opt.param_groups[0]['lr']:.2e} | {time.time() - t0:.0f}s")

    prompt = "## Attention\n\n"
    idx = torch.tensor([[ord(c) for c in prompt]], device=device)
    out = model.generate(idx, max_new_tokens=300)[0].tolist()
    print("\n--- sample ---\n" + "".join(chr(i) for i in out))


if __name__ == "__main__":
    main()
