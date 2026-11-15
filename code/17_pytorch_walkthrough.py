"""
17_pytorch_walkthrough.py: a complete PyTorch walkthrough in one runnable script.

    1. tensors: dtypes, devices, views and strides, broadcasting, in-place ops
    2. autograd: gradients, no_grad, detach, gradient accumulation, a custom autograd.Function, hooks
    3. nn.Module: a model, parameters, buffers, state_dict, train/eval
    4. data: a custom Dataset, random_split, DataLoader
    5. a production-style training loop: device selection, AdamW with parameter groups, warmup + cosine LR,
       mixed precision (autocast), gradient clipping, evaluation, checkpointing and resuming
    6. torch.compile (falls back gracefully if no compiler toolchain is available)
    7. torch.export: capture a full graph for deployment
    8. the profiler: where does the time go?

Read alongside: 15-frameworks/03-pytorch-walkthrough.md

Run:  pip install torch
      python 17_pytorch_walkthrough.py      (CPU is fine; uses a GPU or Apple MPS automatically if present)
"""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split

torch.manual_seed(0)
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def section(title: str) -> None:
    print(f"\n{'=' * 8} {title} {'=' * (70 - len(title))}")


# ---------------------------------------------------------------------------
# 1. Tensors
# ---------------------------------------------------------------------------


def tensors() -> None:
    section("1. tensors")
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    print(f"x = {x.tolist()}  shape {tuple(x.shape)}  strides {x.stride()}  dtype {x.dtype}  device {x.device}")
    xt = x.t()                                                    # transpose is a VIEW (no copy)
    print(f"x.t(): shape {tuple(xt.shape)} strides {xt.stride()} contiguous={xt.is_contiguous()} "
          f"shares memory={xt.data_ptr() == x.data_ptr()}")
    xt[0, 1] = 100.0                                              # writing through the view changes x
    print(f"after writing through the view, x[1, 0] = {x[1, 0].item()}")
    row = torch.tensor([1.0, 10.0, 100.0])
    print(f"broadcasting (2,3) + (3,) -> {(x + row).shape}")
    y = torch.ones(3)
    y.mul_(2)                                                     # in-place ops end with an underscore
    print(f"in-place mul_: {y.tolist()};  bf16 copy: {y.to(torch.bfloat16).dtype};  on {DEVICE}: "
          f"{y.to(DEVICE).device}")


# ---------------------------------------------------------------------------
# 2. Autograd
# ---------------------------------------------------------------------------


class SquareWithCustomGrad(torch.autograd.Function):
    """y = x^2 with a hand-written backward, to show how custom ops plug into autograd."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * x

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return grad_out * 2 * x


def autograd() -> None:
    section("2. autograd")
    w = torch.tensor([2.0, -1.0], requires_grad=True)
    x = torch.tensor([3.0, 4.0])
    loss = ((w * x).sum() - 1.0) ** 2                  # L = (w.x - 1)^2
    loss.backward()
    analytic = 2 * ((w * x).sum() - 1.0) * x            # dL/dw = 2(w.x - 1) x
    print(f"dL/dw autograd {w.grad.tolist()}  analytic {analytic.tolist()}  grad_fn of loss: "
          f"{type(loss.grad_fn).__name__}")
    assert torch.allclose(w.grad, analytic.detach())

    loss2 = ((w * x).sum() - 1.0) ** 2
    loss2.backward()                                    # gradients ACCUMULATE into .grad
    print(f"after a second backward without zero_grad: {w.grad.tolist()} (doubled)")
    w.grad = None                                       # what optimizer.zero_grad() does by default

    with torch.no_grad():                               # no graph is recorded inside
        z = w * 2
    print(f"inside no_grad: requires_grad={z.requires_grad};  detach(): {w.detach().requires_grad}")

    a = torch.tensor([1.5, -2.0], requires_grad=True)
    SquareWithCustomGrad.apply(a).sum().backward()
    print(f"custom autograd.Function d(x^2)/dx at {a.tolist()} = {a.grad.tolist()}")

    seen = []
    h = torch.tensor([1.0, 2.0], requires_grad=True)
    out = h * 3
    out.register_hook(lambda g: seen.append(g.clone()))  # inspect gradients flowing through a tensor
    out.sum().backward()
    print(f"hook saw gradient {seen[0].tolist()} flowing into `out`")


# ---------------------------------------------------------------------------
# 3. A model
# ---------------------------------------------------------------------------


class Classifier(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, n_classes: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_hidden, n_classes),
        )
        self.register_buffer("input_scale", torch.tensor(1.0))   # saved with the model, not trained

    def forward(self, x):
        return self.net(x * self.input_scale)


def model_basics() -> Classifier:
    section("3. nn.Module")
    model = Classifier(2, 64, 3)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}  trainable tensors: {len(list(model.parameters()))}  "
          f"buffers: {[n for n, _ in model.named_buffers()]}")
    print(f"state_dict keys (first 4): {list(model.state_dict())[:4]} ...")
    model.eval()
    with torch.no_grad():
        a, b = model(torch.ones(1, 2)), model(torch.ones(1, 2))
    print(f"eval() disables dropout -> identical outputs: {torch.equal(a, b)}")
    return model


# ---------------------------------------------------------------------------
# 4. Data
# ---------------------------------------------------------------------------


class Spirals(Dataset):
    """Three interleaved spiral arms in 2-D: a small, non-linear classification task."""

    def __init__(self, n: int = 3000, k: int = 3, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.y = torch.randint(0, k, (n,), generator=g)
        r = torch.rand(n, generator=g) * 0.9 + 0.1
        theta = self.y * 2 * math.pi / k + r * 5 + torch.randn(n, generator=g) * 0.15
        self.x = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def make_loaders(batch_size: int = 128):
    section("4. Dataset and DataLoader")
    ds = Spirals()
    train_ds, val_ds = random_split(ds, [2400, 600], generator=torch.Generator().manual_seed(0))
    # num_workers > 0 loads batches in parallel worker processes; on Windows/macOS that requires the
    # `if __name__ == "__main__":` guard (present at the bottom of this file).
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0,
                          pin_memory=DEVICE == "cuda", drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=512)
    xb, yb = next(iter(train_dl))
    print(f"{len(train_ds)} train / {len(val_ds)} val samples; one batch: x {tuple(xb.shape)}, y {tuple(yb.shape)}")
    return train_dl, val_dl


# ---------------------------------------------------------------------------
# 5. The training loop
# ---------------------------------------------------------------------------


def build_optimizer(model: nn.Module, lr: float, weight_decay: float = 0.05):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)       # no weight decay on biases and norm weights
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))


def warmup_cosine(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    model.train()
    return loss_sum / total, correct / total


def train(model: nn.Module, train_dl, val_dl, epochs: int = 30, lr: float = 3e-3, ckpt: Path | None = None):
    section("5. training loop")
    model.to(DEVICE).train()
    opt = build_optimizer(model, lr)
    total_steps = epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, total_steps, warmup=total_steps // 20))
    amp_dtype = torch.bfloat16 if DEVICE in ("cuda", "cpu") else torch.float16
    print(f"device={DEVICE}  autocast dtype={amp_dtype}  steps={total_steps}")
    best, t0 = 0.0, time.time()
    for epoch in range(1, epochs + 1):
        for x, y in train_dl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type=DEVICE, dtype=amp_dtype, enabled=DEVICE != "mps"):
                loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            sched.step()
        if epoch % 5 == 0 or epoch == 1:
            val_loss, val_acc = evaluate(model, val_dl)
            print(f"  epoch {epoch:3d}  train loss {loss.item():.3f}  val loss {val_loss:.3f}  "
                  f"val acc {val_acc:.1%}  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.1f}s")
            if ckpt and val_acc > best:
                best = val_acc
                torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                            "scheduler": sched.state_dict(), "epoch": epoch, "val_acc": val_acc}, ckpt)
    return best


def resume(ckpt: Path) -> None:
    state = torch.load(ckpt, map_location=DEVICE)                  # weights_only=True is the safe default
    model = Classifier(2, 64, 3).to(DEVICE)
    model.load_state_dict(state["model"])
    opt = build_optimizer(model, 3e-3)
    opt.load_state_dict(state["optimizer"])                        # restores Adam moments too
    print(f"  reloaded checkpoint from epoch {state['epoch']} (val acc {state['val_acc']:.1%}); "
          f"optimizer state for {len(opt.state)} tensors restored")


# ---------------------------------------------------------------------------
# 6-8. Compile, export, profile
# ---------------------------------------------------------------------------


def try_compile(model: nn.Module, x: torch.Tensor) -> None:
    section("6. torch.compile")
    model.eval()
    try:
        compiled = torch.compile(model)
        t0 = time.time()
        with torch.no_grad():
            out = compiled(x)                                     # first call compiles
        first = time.time() - t0
        t0 = time.time()
        with torch.no_grad():
            for _ in range(20):
                compiled(x)
        print(f"  compiled OK: first call {first:.1f}s (compilation), then {(time.time() - t0) / 20 * 1e3:.2f} ms/call; "
              f"matches eager: {torch.allclose(out, model(x), atol=1e-5)}")
    except Exception as e:                                        # e.g. no C++ compiler for the CPU backend
        print(f"  torch.compile unavailable here ({type(e).__name__}). On CPU, TorchInductor needs a C++ toolchain;\n"
              f"  on Linux with a GPU it generates Triton kernels. The eager model works the same either way.")


def export(model: nn.Module, x: torch.Tensor) -> None:
    section("7. torch.export")
    model.eval()
    ep = torch.export.export(model, (x,))
    ops = sorted({n.target.__name__ if hasattr(n.target, "__name__") else str(n.target)
                  for n in ep.graph.nodes if n.op == "call_function"})
    print(f"  ExportedProgram with {sum(n.op == 'call_function' for n in ep.graph.nodes)} ops, e.g. {ops[:4]}")
    with torch.no_grad():
        assert torch.allclose(ep.module()(x), model(x), atol=1e-5)
    print("  the exported graph runs without the original Python class and matches the model's outputs")


def profile(model: nn.Module, x: torch.Tensor) -> None:
    section("8. profiler")
    from torch.profiler import ProfilerActivity, profile as prof
    model.eval()
    with prof(activities=[ProfilerActivity.CPU]) as p, torch.no_grad():
        for _ in range(10):
            model(x)
    rows = sorted(p.key_averages(), key=lambda e: e.cpu_time_total, reverse=True)[:5]
    for e in rows:
        print(f"  {e.key:28} calls {e.count:4d}  total {e.cpu_time_total / 1e3:7.2f} ms")


if __name__ == "__main__":
    print(f"PyTorch {torch.__version__}, device: {DEVICE}")
    tensors()
    autograd()
    model = model_basics()
    train_dl, val_dl = make_loaders()
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "best.pt"
        best = train(model, train_dl, val_dl, ckpt=ckpt)
        resume(ckpt)
    assert best > 0.9, "the classifier should learn the spirals"
    x = torch.randn(256, 2, device=DEVICE)
    try_compile(model, x)
    export(model, x)
    profile(model, x)
    print("\ndone.")
