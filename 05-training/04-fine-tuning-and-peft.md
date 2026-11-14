# Fine-Tuning & Parameter-Efficient Fine-Tuning (PEFT)

## 1. Should you fine-tune at all?

```mermaid
flowchart TD
    A["Model fails at your task"] --> B{"Is it missing knowledge<br/>(facts, docs, fresh data)?"}
    B -- yes --> RAG["Use RAG / tools<br/>(09-rag) — not fine-tuning"]
    B -- no --> C{"Can better prompting / examples /<br/>context engineering fix it?"}
    C -- yes --> PR["Prompt & context engineering (08)"]
    C -- no --> D{"Is the gap behavior / format / style /<br/>a narrow skill / latency-cost?"}
    D -- yes --> FT["Fine-tune (SFT, then maybe DPO/RL)<br/>often to make a SMALL model match a big one"]
    D -- no --> E["Reconsider: bigger model,<br/>reasoning mode, task decomposition"]
```

| Fine-tuning is good for | Fine-tuning is bad for |
|-------------------------|------------------------|
| Consistent format, tone, persona | Teaching new facts reliably (use RAG) |
| Narrow, high-volume tasks (classification, extraction, routing) | Fast-changing information |
| Distilling a large model's behavior into a small, cheap one | Tasks where you lack quality data |
| Domain-specific language and conventions | "Making the model smarter" in general |
| Tool-calling conventions for your APIs | Fixing safety issues in a hurry |

Fine-tuning can inject knowledge, but it is inefficient and tends to increase hallucination about the new facts ([Gekhman et al., 2024](https://arxiv.org/abs/2405.05904)).

## 2. Supervised fine-tuning (SFT)

Same next-token loss as pretraining, but on (prompt, response) pairs formatted with the model's chat template, and **loss only on the response tokens**:

```math
\mathcal{L}_{\text{SFT}} = -\sum_{t \in \text{response}} \log \pi_\theta(y_t \mid x, y_{<t})
```

```
<|user|> Summarize: ... <|assistant|> The article argues ... <|end|>
 └──── masked (no loss) ────┘          └──── loss computed ────┘
```

Practical defaults: LR ~1e-5 to 2e-5 (full FT) or ~1e-4 to 2e-4 (LoRA), 1–3 epochs, cosine schedule, sequence packing. Watch held-out loss *and* task evals: SFT overfits quickly.

## 3. Full fine-tuning vs PEFT

Full fine-tuning updates all weights: best quality ceiling, but ~16 bytes/param of training state and a full model copy per task. **PEFT** freezes the base and trains a small number of new parameters.

| Method | Trainable params | Idea |
|--------|-----------------|------|
| Adapters ([Houlsby et al., 2019](https://arxiv.org/abs/1902.00751)) | ~1–5% | Small bottleneck MLPs inserted in each block |
| Prefix / prompt tuning ([Li & Liang, 2021](https://arxiv.org/abs/2101.00190); [Lester et al., 2021](https://arxiv.org/abs/2104.08691)) | <0.1% | Learn virtual tokens prepended to the input |
| **LoRA** ([Hu et al., 2021](https://arxiv.org/abs/2106.09685)) | ~0.1–1% | Low-rank update to weight matrices |
| **QLoRA** ([Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)) | same as LoRA | LoRA on a 4-bit quantized frozen base |
| DoRA ([Liu et al., 2024](https://arxiv.org/abs/2402.09353)) | ~LoRA | Decompose into magnitude + direction; LoRA on direction |

## 4. LoRA in detail

Freeze $W_0 \in \mathbb{R}^{d\times k}$. Learn a low-rank update:

```math
W = W_0 + \Delta W = W_0 + \frac{\alpha}{r}\,B A, \qquad B\in\mathbb{R}^{d\times r},\; A\in\mathbb{R}^{r\times k},\; r \ll \min(d,k)
```

```mermaid
flowchart LR
    X["x"] --> W0["W₀ (frozen)<br/>d × k"]
    X --> A["A (trainable)<br/>r × k, random init"]
    A --> B["B (trainable)<br/>d × r, zero init"]
    W0 --> SUM(("+"))
    B -->|"× α/r"| SUM
    SUM --> H["h = W₀x + (α/r)·BAx"]
```

- $B$ is initialized to **zero**, so training starts exactly at the base model.
- **Rank $r$**: 8–64 typical; higher for harder tasks or more data.
- **α**: scaling; common choices α = r or 2r. (rsLoRA scales by $\alpha/\sqrt{r}$ for stability at high rank.)
- **Target modules**: originally only $W_Q, W_V$; best practice now is **all linear layers** (attention + MLP), which matters more than rank ([Biderman et al., 2024](https://arxiv.org/abs/2405.09673); [Thinking Machines, "LoRA Without Regret", 2025](https://thinkingmachines.ai/blog/lora/)).
- **Zero inference overhead**: merge $W = W_0 + \frac{\alpha}{r}BA$ after training. Or keep adapters separate and **hot-swap many LoRAs on one base model** (multi-LoRA serving, e.g., S-LoRA/Punica in vLLM).

**Memory example (7B):** full FT ≈ 112 GB+ of state; LoRA (r=16, all linear) ≈ 40M trainable params → state of a few hundred MB plus the 14 GB frozen BF16 base. **QLoRA** stores the base in 4-bit NF4 (~4 GB for 7B; ~35 GB for 70B), with double quantization and paged optimizers, so a 70B model can be fine-tuned on a single 48–80 GB GPU.

**Quality:** LoRA roughly matches full fine-tuning for SFT and small-to-medium datasets and for RL (which carries few bits of information per episode). It underperforms on large-scale continued pretraining. "LoRA learns less and forgets less" ([Biderman et al., 2024](https://arxiv.org/abs/2405.09673)).

## 5. Catastrophic forgetting

Fine-tuning on a narrow distribution degrades general capabilities, including safety behavior: fine-tuning on even a few benign-looking examples can weaken refusals ([Qi et al., 2023](https://arxiv.org/abs/2310.03693)), and refusals in open weights can even be removed without training ([abliteration](../12-guardrails-and-safety/05-abliteration.md)). Narrow fine-tuning can also generalize in surprising ways ("emergent misalignment": training on insecure code produced broadly misaligned behavior; [Betley et al., 2025](https://arxiv.org/abs/2502.17424)). Mitigations:
- Mix in general instruction data (5–30%)
- Use LoRA, lower LR, fewer epochs
- Evaluate general and safety benchmarks before and after, not just the target task

## 6. The fine-tuning workflow

```mermaid
flowchart LR
    A["Collect 200–5,000 high-quality<br/>examples from real traffic"] --> B["Split train / held-out eval<br/>(no leakage)"]
    B --> C["Baseline: prompted base & frontier models"]
    C --> D["SFT with LoRA (all linear layers)"]
    D --> E["Evaluate: task metrics + general + safety"]
    E --> F{"Good enough?"}
    F -- no --> G["Error analysis → fix DATA<br/>(not hyperparameters) first"]
    G --> D
    F -- yes --> H["Optional: DPO / RL on failure modes"]
    H --> I["Serve (merged or multi-LoRA)"]
```

**Most fine-tuning wins come from data quality.** Read your examples. Remove contradictions. Make outputs exactly what you want the model to produce, every time.

## Key resources

- ⭐ Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (2021)
- ⭐ Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (2023)
- Biderman et al., [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673) (2024)
- Thinking Machines, [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) (2025)
- Zhou et al., [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206) (2023)
- Qi et al., [Fine-tuning Aligned Language Models Compromises Safety](https://arxiv.org/abs/2310.03693) (2023)
- Hugging Face [PEFT](https://huggingface.co/docs/peft) and [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) docs

## Check yourself

1. Your support bot gives outdated product info. Fine-tune or RAG? Why?
2. Write the LoRA forward pass. Why is $B$ initialized to zero?
3. How many trainable parameters does LoRA r=16 add to one 4096×4096 matrix?
4. What does QLoRA quantize, and what stays in higher precision?
5. How would you detect and limit catastrophic forgetting?
