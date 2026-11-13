# Quantization

## 1. Why quantize

Decode is memory-bandwidth-bound: tokens/s ≈ bandwidth ÷ bytes read per step. **Fewer bytes per weight means proportionally faster decode and more room for KV cache.** Quantization also lets models fit on smaller or fewer GPUs.

| Format | Bytes/param | 70B weights | Typical quality impact |
|--------|------------|-------------|------------------------|
| BF16 | 2 | 140 GB | Reference |
| FP8 (E4M3) | 1 | 70 GB | Near-lossless with good scaling; standard on H100+ |
| INT8 (W8A8) | 1 | 70 GB | Near-lossless with outlier handling |
| INT4 / FP4 weight-only (W4A16) | 0.5 | 35 GB | Small loss (~1–2 points on hard evals); good for decode-heavy, small batches |
| MXFP4 / NVFP4 (W4A4) | ~0.5 | ~35–40 GB | Hardware-native on Blackwell; increasingly common for serving, e.g. gpt-oss shipped MXFP4 MoE weights |
| 2–3 bit | < 0.4 | < 28 GB | Noticeable degradation; research / edge |

## 2. The basics

Map real values $x$ to integers $q$ with a **scale** $s$ (and optionally a zero-point $z$):

```math
q = \text{round}\!\left(\frac{x}{s}\right) + z, \qquad \hat x = s\,(q - z), \qquad s = \frac{\max|x|}{2^{b-1}-1}\;\text{(symmetric)}
```

**Granularity** of the scale is the main quality knob:
- Per-tensor: one scale for a whole matrix (cheapest, worst)
- Per-channel: one scale per output row
- **Per-group / block-wise**: one scale per 32–128 values (the standard for 4-bit)
- **Microscaling (MX) formats**: hardware-supported shared exponent per block of 32 (MXFP4, MXFP8); NVFP4 uses 16-element blocks with FP8 scales

**What gets quantized:**
- **Weight-only** (W4A16, W8A16): dequantize weights on the fly and compute in BF16. Speeds up memory-bound decode.
- **Weights + activations** (W8A8, FP8, W4A4): matmuls run in low precision, which also speeds up compute-bound prefill and large batches. Harder because activations have outliers.
- **KV cache** (FP8/INT8/INT4): more concurrent sequences and longer contexts.

## 3. The outlier problem

LLM activations contain a few channels with values 100× larger than the rest ([Dettmers et al., 2022, LLM.int8()](https://arxiv.org/abs/2208.07339)). A single per-tensor scale wastes almost all integer levels on them.

Solutions:
- **LLM.int8()**: keep outlier channels in FP16, quantize the rest.
- **SmoothQuant** ([Xiao et al., 2022](https://arxiv.org/abs/2211.10438)): mathematically migrate difficulty from activations to weights: $Y = (X\,\text{diag}(s)^{-1})(\text{diag}(s)\,W)$.
- **Rotation-based** (QuaRot, SpinQuant): multiply by orthogonal (Hadamard) matrices to spread outliers evenly before quantizing.

## 4. Post-training quantization (PTQ) methods

| Method | Idea | Notes |
|--------|------|-------|
| Round-to-nearest (RTN) | Just round | Fine at 8-bit; degrades at 4-bit |
| **GPTQ** ([Frantar et al., 2022](https://arxiv.org/abs/2210.17323)) | Quantize weights column by column, updating remaining weights to compensate for error using second-order (Hessian) information from calibration data | Classic 4-bit weight-only method |
| **AWQ** ([Lin et al., 2023](https://arxiv.org/abs/2306.00978)) | Protect the ~1% of weight channels that matter most (by activation magnitude) via per-channel scaling | Robust, fast, popular |
| GGUF k-quants (llama.cpp) | Block-wise mixed-precision schemes | CPU/Apple Silicon/local inference |
| FP8 with per-tensor/per-block scales | Direct cast with calibrated scales | Default for H100-class serving |

All need a small **calibration set** (hundreds of samples). Use data resembling your real traffic.

## 5. Quantization-aware training (QAT)

Simulate quantization during training (fake-quant in the forward pass, straight-through estimator in the backward) so the model learns to be robust. More expensive but recovers most of the 4-bit quality gap; several labs now release QAT checkpoints for 4-bit deployment. Training natively in low precision (FP8, and increasingly FP4) blurs the line further.

## 6. How to choose

```mermaid
flowchart TD
    A["Have H100/H200/B200-class GPUs?"] -- yes --> B["Start with FP8 weights + activations<br/>(+ FP8 KV cache)"]
    A -- "no / smaller GPUs / edge" --> C["4-bit weight-only (AWQ / GPTQ / GGUF)"]
    B --> D{"Decode-bound at small batch,<br/>or memory-limited?"}
    D -- yes --> E["Consider 4-bit weights (W4A8 / FP4)"]
    B --> F["Evaluate on YOUR tasks vs BF16 baseline"]
    C --> F
    E --> F
    F --> G{"Regression acceptable?"}
    G -- no --> H["Higher precision for sensitive layers,<br/>better method, or QAT checkpoint"]
```

**Always evaluate quantized models on your own tasks.** Average benchmark scores hide regressions in long-context, multilingual, code and reasoning-heavy tasks, which tend to be the most sensitive.

## Key resources

- ⭐ Dettmers et al., [LLM.int8()](https://arxiv.org/abs/2208.07339) (2022)
- ⭐ Frantar et al., [GPTQ](https://arxiv.org/abs/2210.17323) (2022)
- ⭐ Lin et al., [AWQ](https://arxiv.org/abs/2306.00978) (2023)
- Xiao et al., [SmoothQuant](https://arxiv.org/abs/2211.10438) (2022)
- Ashkboos et al., [QuaRot](https://arxiv.org/abs/2404.00456) (2024)
- Maarten Grootendorst, [A Visual Guide to Quantization](https://www.maartengrootendorst.com/blog/quantization/)
- Open Compute Project, [Microscaling (MX) Formats Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

## Check yourself

1. Why does 4-bit weight-only quantization speed up decode but not prefill much?
2. What is per-group quantization and why is it necessary at 4 bits?
3. Explain the activation outlier problem and two methods that address it.
4. How does GPTQ use calibration data?
5. Which tasks would you test first when validating a quantized model, and why?
