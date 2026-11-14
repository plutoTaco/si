"""
15_model_sizing.py: can I self-host this open model, and when is it cheaper than an API?

    1. GPU memory = weights (params x bytes/param) + KV cache (2 x layers x kv_heads x head_dim x bytes
       per token, per concurrent sequence) + overhead, for several precisions
    2. how many GPUs of each size that takes
    3. self-hosting cost per million tokens at different utilization levels, and the monthly traffic
       where self-hosting breaks even with an API price

All prices and throughputs are ILLUSTRATIVE placeholders: replace them with your own quotes and measured
throughput before making a decision. Model configs are approximations of public architectures.

Read alongside: 04-foundation-models/04-open-vs-closed-models.md and 02-transformers/05-transformer-arithmetic.md

Run:  python 15_model_sizing.py
      python 15_model_sizing.py --context 131072 --users 8
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

GIB = 1024 ** 3


@dataclass
class ModelConfig:
    name: str
    total_params: float      # all parameters (what must sit in memory)
    active_params: float     # parameters used per token (what drives compute; differs for MoE)
    layers: int
    kv_heads: int
    head_dim: int


MODELS = [
    ModelConfig("8B dense, GQA (Llama-3-8B-like)", 8.0e9, 8.0e9, 32, 8, 128),
    ModelConfig("70B dense, GQA (Llama-3-70B-like)", 70.6e9, 70.6e9, 80, 8, 128),
    ModelConfig("~30B MoE, ~3B active (illustrative)", 30.5e9, 3.3e9, 48, 4, 128),
    ModelConfig("~117B MoE, ~5B active (gpt-oss-120b-like)", 117e9, 5.1e9, 36, 8, 64),
]
PRECISIONS = {"BF16": 2.0, "FP8/INT8": 1.0, "4-bit": 0.5}
GPUS = {"24 GB (consumer)": 24, "80 GB (H100-class)": 80, "141 GB (H200-class)": 141, "192 GB (B200-class)": 192}
OVERHEAD = 1.10              # activations, CUDA graphs, fragmentation: ~10% on top


def weights_gib(m: ModelConfig, bytes_per_param: float) -> float:
    return m.total_params * bytes_per_param / GIB


def kv_cache_gib(m: ModelConfig, context: int, users: int, kv_bytes: float = 2.0) -> float:
    per_token = 2 * m.layers * m.kv_heads * m.head_dim * kv_bytes      # K and V for every layer
    return per_token * context * users / GIB


def gpus_needed(total_gib: float, gpu_gib: int, usable: float = 0.9) -> int:
    return math.ceil(total_gib / (gpu_gib * usable))


def sizing_table(context: int, users: int) -> None:
    print(f"Memory needed for {users} concurrent sequences of {context:,} tokens (KV cache in BF16):\n")
    header = (f"{'model':42} {'weights':>9} {'weights':>9} {'KV cache':>9} {'total':>8}   "
              + "  ".join(f"{g.split()[0]:>5}" for g in GPUS))
    print(f"{'':42} {'format':>9}" + " " * 39 + "GPUs needed per GPU size (GB)")
    print(header)
    for m in MODELS:
        kv = kv_cache_gib(m, context, users)
        for i, (prec, b) in enumerate(PRECISIONS.items()):
            w = weights_gib(m, b)
            total = (w + kv) * OVERHEAD
            counts = "  ".join(f"{gpus_needed(total, g):>5}" for g in GPUS.values())
            label = m.name if i == 0 else ""
            print(f"{label:42} {prec:>9} {w:8.1f}G {kv:8.1f}G {total:7.1f}G   {counts}")
        print()
    print("Notes: MoE models must hold ALL experts in memory even though only a few run per token, so they need\n"
          "big-memory GPUs but are cheap per token. Long contexts and many users can make the KV cache larger\n"
          "than the weights. Quantizing the KV cache (FP8) halves that part.\n")


def cost_table(api_price_per_m: float, gpu_hour: float, n_gpus: int, tokens_per_s: float,
               ops_per_month: float) -> None:
    hours = 730
    fixed = gpu_hour * n_gpus * hours + ops_per_month
    capacity_m = tokens_per_s * 3600 * hours / 1e6                     # million tokens/month at 100% load
    print(f"Self-hosting: {n_gpus} GPU(s) at ${gpu_hour:.2f}/h, {tokens_per_s:,.0f} tokens/s at full load, "
          f"+ ${ops_per_month:,.0f}/month ops overhead")
    print(f"  fixed cost ${fixed:,.0f}/month; full-load capacity {capacity_m:,.0f}M tokens/month")
    print(f"  {'utilization':>12} {'tokens/month':>14} {'self-host $/M':>14}   vs API ${api_price_per_m:.2f}/M")
    for u in [0.05, 0.10, 0.25, 0.50, 0.80]:
        used = capacity_m * u
        per_m = fixed / used
        verdict = "self-host cheaper" if per_m < api_price_per_m else "API cheaper"
        print(f"  {u:>11.0%} {used:>13,.0f}M {per_m:>13.2f}    {verdict}")
    breakeven = fixed / api_price_per_m
    if breakeven <= capacity_m:
        print(f"  break-even at about {breakeven:,.0f}M tokens/month ({breakeven / capacity_m:.0%} utilization)\n")
    else:
        print(f"  this setup can never beat the API price (needs {breakeven:,.0f}M tokens/month, "
              f"capacity is {capacity_m:,.0f}M)\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--users", type=int, default=16)
    args = ap.parse_args()

    # sanity check against the table in 02-transformers/05: Llama-3-70B-like, 128K context, BF16 KV = 40 GiB
    assert abs(kv_cache_gib(MODELS[1], 131072, 1) - 40.0) < 1e-9

    sizing_table(args.context, args.users)

    print("Cost comparison (ILLUSTRATIVE numbers: plug in your quotes and measured throughput)\n")
    print("A) small open model on one GPU vs a low-cost API model")
    cost_table(api_price_per_m=0.60, gpu_hour=2.50, n_gpus=1, tokens_per_s=2500, ops_per_month=1500)
    print("B) large open MoE on 8 GPUs vs a frontier API model")
    cost_table(api_price_per_m=10.0, gpu_hour=2.50, n_gpus=8, tokens_per_s=12000, ops_per_month=4000)
    print("Takeaway: against a cheap API, self-hosting needs very high, steady utilization to pay off. Against\n"
          "frontier API prices it pays off quickly, but only if the open model is good enough for the task, which\n"
          "your eval set has to show. Inference providers hosting open models are often the middle ground.")
