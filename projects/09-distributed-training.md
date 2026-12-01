# 09 · Distributed Training of a Small LM in PyTorch

> Take your GPT from project 01 (or a similar model) and train it efficiently on several GPUs: data parallelism, then FSDP, mixed precision, activation checkpointing, `torch.compile`, profiling, and fault-tolerant checkpointing, with model-FLOPs utilization (MFU) and scaling efficiency measured at each step.

**Difficulty:** ★★★★ · **Time:** 4 weeks · **Roles:** ML systems engineer, pretraining and infrastructure teams · **Modules:** [05/03](../05-training/03-distributed-training.md), [15](../15-frameworks/), [16](../16-neural-networks/) · **Starter code:** [`code/17_pytorch_walkthrough.py`](../code/17_pytorch_walkthrough.py), [`code/04_mini_gpt.py`](../code/04_mini_gpt.py)

## Why it impresses

Few candidates have actually made a training job scale. Showing **MFU, scaling efficiency from 1 to N GPUs, a profiler trace you understood, and a run that survives being killed** demonstrates hands-on systems skill that pretraining and infra teams look for.

## Architecture

```mermaid
flowchart TB
    DATA["Tokenized shards<br/>(streaming, deterministic order)"] --> LOAD["Per-rank data loader"]
    subgraph M["Model wrapped in DDP → FSDP2"]
        direction TB
        P["bf16 compute, fp32 master weights"] --> AC["Activation checkpointing"] --> C["torch.compile"]
    end
    LOAD --> M
    M --> COMM["NCCL all-reduce /<br/>reduce-scatter + all-gather"]
    M --> CK["Sharded checkpoints<br/>(resume on failure)"]
    M --> PROF["Profiler + MFU logging"]
```

## Milestones

1. **Single-GPU baseline** with bf16 autocast, fused AdamW, `torch.compile`, and a profiler trace ([PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html)). Compute MFU.
2. **DDP** across 2–8 GPUs (rent them for a few hours). Check the loss curve matches single-GPU at the same global batch size.
3. **FSDP** ([tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)): shard parameters, gradients and optimizer state; measure memory per GPU and the largest model that fits.
4. **Memory tools**: activation checkpointing, gradient accumulation; chart memory versus throughput trade-offs.
5. **Fault tolerance**: sharded checkpoints every N steps; kill a rank mid-run and resume to the same loss curve.
6. **Scaling study**: throughput and MFU at 1, 2, 4, 8 GPUs; explain where efficiency is lost (communication, data loading, small batch).

## Measure

| GPUs | Strategy | Tokens/s | MFU | Memory/GPU | Scaling efficiency |
|------|----------|----------|-----|------------|--------------------|
| 1 | single | | | | 100% |
| 2–8 | DDP | | | | |
| 2–8 | FSDP | | | | |
| 2–8 | FSDP + checkpointing | | | | |

## Stretch goals

- Tensor or pipeline parallelism, or try [torchtitan](https://github.com/pytorch/torchtitan) and compare with your implementation.
- FP8 training for the matmuls and its effect on loss.
- A data-loading bottleneck study: deliberately slow data and fix it.
- Determinism: bit-identical resume, and what breaks it.

## Pitfalls

- Comparing runs with different global batch sizes or learning rates.
- MFU computed with the wrong FLOP count (forgetting attention or counting the backward pass wrong).
- Profiling the first steps (compile and warmup) instead of steady state.
- Checkpoints that save the model but not optimizer, scheduler, data-loader and RNG state.

## Résumé bullets

- Scaled training of a [N]M-parameter GPT from 1 to 8 GPUs with FSDP, bf16, activation checkpointing and `torch.compile`, reaching [x]% MFU and [y]% scaling efficiency; profiled and removed a data-loading bottleneck worth [z]% throughput.
- Implemented sharded, fault-tolerant checkpointing that resumes a killed multi-GPU run to an identical loss curve.

## Interview questions

1. What does FSDP shard, when are parameters gathered, and what does it cost in communication?
2. How do you compute MFU for a transformer?
3. Your 8-GPU run is only 4× faster than 1 GPU. How do you find out why?
4. What state must a checkpoint hold for an exact resume?

## Read first

[05/03 Distributed training](../05-training/03-distributed-training.md) · [15/02 PyTorch deep dive](../15-frameworks/02-pytorch-deep-dive.md) · [15/03 PyTorch walkthrough](../15-frameworks/03-pytorch-walkthrough.md) · [`torch.compile` docs](https://docs.pytorch.org/docs/stable/torch.compiler.html)
