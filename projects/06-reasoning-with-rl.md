# 06 · Teach a Small Model to Reason with RL

> Train a small open model on problems with checkable answers using GRPO and a rule-based reward, compare it with supervised distillation from a stronger model, and analyze how its behavior changes.

**Difficulty:** ★★★★ · **Time:** 4–6 weeks · **Roles:** research engineer, post-training · **Modules:** [05](../05-training/06-rl-for-reasoning.md), [06](../06-reasoning/), [13](../13-evaluation/) · **Starter code:** [`code/14_rl_numpy.py`](../code/14_rl_numpy.py) (policy-gradient basics)

## Why it impresses

RL with verifiable rewards is how reasoning models are made. Doing it yourself at small scale, with **clean curves, a fair SFT comparison and honest analysis** of what changed, is a strong signal for post-training and research-engineering roles.

## Architecture

```mermaid
flowchart TB
    D["Prompts with checkable answers<br/>(math, logic, code with tests)"] --> S["Policy samples<br/>G completions per prompt"]
    S --> R["Rule-based reward:<br/>correct answer + format"]
    R --> A["Group-relative advantages<br/>(GRPO)"]
    A --> U["Policy update<br/>(KL to reference)"]
    U --> S
    U --> EV["Held-out eval:<br/>accuracy, length, behaviors"]
```

## Milestones

1. **Setup**: a 0.5–3B instruct model and a dataset with verifiable answers (for example [GSM8K](https://huggingface.co/datasets/openai/gsm8k) or a logic-puzzle generator). Hold out a test set.
2. **Baseline**: zero-shot and few-shot accuracy with a fixed prompt and parser.
3. **Reward**: exact-answer match plus a format reward; unit-test it on hand-made cases, including attempts to game it.
4. **GRPO** with TRL's [`GRPOTrainer`](https://huggingface.co/docs/trl/main/en/grpo_trainer) or [verl](https://github.com/volcengine/verl) ([DeepSeekMath](https://arxiv.org/abs/2402.03300) introduced GRPO). Log reward, accuracy, response length, KL and entropy.
5. **Comparison**: SFT on traces distilled from a stronger model, at matched compute or data.
6. **Analysis**: read samples over training. Do you see self-verification, longer reasoning, reward hacking? Quantify what you can.

## Measure

| Metric | Report |
|--------|--------|
| Held-out accuracy (pass@1, and pass@k) | Base vs SFT vs RL, with CIs over 3 seeds if you can afford it |
| Response length over training | Does reasoning lengthen? |
| Reward vs accuracy gap | Signs of reward hacking |
| Out-of-distribution transfer | A second, different benchmark |
| Compute | GPU-hours per run |

## Stretch goals

- Ablate group size, KL coefficient and the format reward.
- A curriculum (easy → hard) versus random order.
- A code domain with unit-test rewards in a sandbox.
- Multi-turn RL with a tool (calculator or code interpreter), as in [17/10](../17-agentic-engineering/10-training-agentic-models.md).

## Pitfalls

- A parser that's stricter or looser between baseline and trained model.
- Test-set contamination through the SFT traces.
- Over-reading single runs: RL is noisy. Several seeds or at least confidence intervals.
- Reward hacking (format-only answers, truncated outputs). Read samples every few hundred steps.

## Résumé bullets

- Trained a [1.5B] model with GRPO and a verifiable reward, raising held-out [benchmark] accuracy from [a]% to [b]% (3 seeds); compared with SFT on distilled traces ([c]%) at matched compute and analyzed emergent self-verification.
- Built reward functions with adversarial unit tests that caught [N] reward-hacking modes before training.

## Interview questions

1. Why does GRPO not need a value model? What does it lose?
2. How did you detect reward hacking?
3. Why might RL generalize differently from SFT on distilled traces?
4. What does the KL term do, and what happens when you remove it?

## Read first

[05/06 RL for reasoning](../05-training/06-rl-for-reasoning.md) · [06/03 Reasoning models](../06-reasoning/03-reasoning-models.md) · [01/09 Deep RL and policy gradients](../01-ml-foundations/09-deep-rl-and-policy-gradients.md)
