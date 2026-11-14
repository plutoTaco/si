# 05 · Training & Alignment

> How a pile of text becomes a helpful, reasoning assistant: data, pretraining, distributed systems, fine-tuning, preference optimization and reinforcement learning.

## The modern LLM training pipeline

```mermaid
flowchart TB
    subgraph S0["Stage 0 · Data"]
        D1["Web crawl, code, books, papers,<br/>licensed & synthetic data"] --> D2["Extract → filter → dedup →<br/>decontaminate → mix → tokenize"]
    end
    subgraph S1["Stage 1 · Pretraining (≈90%+ of compute historically)"]
        P1["Next-token prediction on 10–40T tokens<br/>→ base model: knowledge + raw capability"]
    end
    subgraph S2["Stage 2 · Mid-training / annealing"]
        M1["High-quality data, code, math, reasoning traces,<br/>long-context extension, LR anneal"]
    end
    subgraph S3["Stage 3 · Supervised fine-tuning (SFT)"]
        F1["Instruction/response pairs, chat format, tool use,<br/>long chain-of-thought demonstrations"]
    end
    subgraph S4["Stage 4 · Preference optimization"]
        R1["RLHF (reward model + PPO) or DPO-family<br/>helpfulness, harmlessness, style"]
    end
    subgraph S5["Stage 5 · Reinforcement learning at scale"]
        RL1["RL from verifiable rewards (math, code, tools),<br/>agentic environments, rubric/model-graded rewards"]
    end
    subgraph S6["Stage 6 · Safety, evals, release"]
        E1["Red-teaming, safety training, capability &<br/>dangerous-capability evals, system card"]
    end
    S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6
    S5 -. "best outputs → new SFT data<br/>(rejection sampling, distillation)" .-> S3
```

| Stage | What the model learns | Data scale | Signal |
|-------|----------------------|------------|--------|
| Pretraining | Language, facts, code, reasoning patterns | Trillions of tokens | Next token |
| Mid-training | Sharper skills, long context, domain focus | 100B–1T+ tokens | Next token (curated data) |
| SFT | Format, instruction following, persona, tool syntax | 10K–10M examples | Demonstrations |
| Preference opt. | What humans prefer; refusing harmful requests | 100K–1M+ comparisons | Pairwise preferences |
| RL | Solving problems: reasoning, agentic tasks | Millions of rollouts | Reward (verifiers, rubrics, models) |

Since 2024–25, the post-training share of compute has grown sharply: RL on verifiable tasks is now a major scaling axis in its own right ([06-reasoning](../06-reasoning/)).

## Reading order

1. [Data](01-data.md): where training data comes from and how it is cleaned, deduplicated and mixed
2. [Pretraining](02-pretraining.md): the training loop, hyperparameters, stability, mid-training, long-context extension
3. [Distributed Training](03-distributed-training.md): data, tensor, pipeline, sequence and expert parallelism; ZeRO/FSDP; FP8
4. [Fine-Tuning & PEFT](04-fine-tuning-and-peft.md): when to fine-tune, SFT, LoRA/QLoRA, forgetting
5. [Alignment: RLHF, DPO & Constitutional AI](05-alignment-rlhf-dpo.md): reward models, PPO, DPO derivation, RLAIF
6. [RL for Reasoning & Agents](06-rl-for-reasoning.md): policy gradients, GRPO, RLVR, the DeepSeek-R1 recipe, agentic RL
7. [Distillation & Synthetic Data](07-distillation-and-synthetic-data.md): knowledge distillation, on-policy distillation, synthetic data pipelines, model collapse
8. [Knowledge Distillation (deep dive)](08-knowledge-distillation.md): dark knowledge, the temperature-scaled KD loss and its gradient, forward vs reverse KL, feature/relation/self-distillation, token-level, sequence-level and on-policy LLM distillation, reasoning and context distillation, distillation for retrieval, speculative decoding and diffusion, a practical recipe, risks

## Must-read papers

- ⭐ Grattafiori et al., [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024)
- ⭐ Ouyang et al., [InstructGPT](https://arxiv.org/abs/2203.02155) (2022)
- ⭐ Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) (2023)
- ⭐ Hu et al., [LoRA](https://arxiv.org/abs/2106.09685) (2021)
- ⭐ DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025)
- ⭐ Shao et al., [DeepSeekMath (introduces GRPO)](https://arxiv.org/abs/2402.03300) (2024)
- Bai et al., [Constitutional AI](https://arxiv.org/abs/2212.08073) (2022)
- Lambert et al., [Tülu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/abs/2411.15124) (2024): fully open post-training recipe; coined "RLVR"
- Penedo et al., [The FineWeb Datasets](https://arxiv.org/abs/2406.17557) (2024)
- Rajbhandari et al., [ZeRO](https://arxiv.org/abs/1910.02054) (2019)

## Best practical guides

- ⭐ Hugging Face, [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): distributed training from 1 to 1000s of GPUs
- ⭐ Nathan Lambert, [RLHF Book](https://rlhfbook.com/): free, thorough, current
- Google DeepMind, [How to Scale Your Model](https://jax-ml.github.io/scaling-book/)
- Stanford [CS336: Language Modeling from Scratch](https://stanford-cs336.github.io/)
- Karpathy, [nanochat](https://github.com/karpathy/nanochat): a full pretrain → SFT → RL pipeline you can run on one node
- Hugging Face [TRL](https://huggingface.co/docs/trl), [PEFT](https://huggingface.co/docs/peft); [Unsloth](https://github.com/unslothai/unsloth), [Axolotl](https://github.com/axolotl-ai-cloud/axolotl), [torchtune](https://github.com/pytorch/torchtune); [verl](https://github.com/volcengine/verl) and [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) for RL
