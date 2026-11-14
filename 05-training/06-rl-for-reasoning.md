# Reinforcement Learning for Reasoning & Agents

> The biggest shift in LLM training since ChatGPT: instead of imitating human answers, models are trained with RL to **solve problems whose answers can be checked**. That produced reasoning models (OpenAI o1, Sep 2024; DeepSeek-R1, Jan 2025) and now drives agentic coding and tool-use models.

## 1. RL in one page (for LLMs)

> New to RL? The fundamentals (MDPs, value functions, Q-learning) are in [01-ml-foundations/08](../01-ml-foundations/08-reinforcement-learning.md), and the policy gradient derivation, actor-critic and PPO in [01-ml-foundations/09](../01-ml-foundations/09-deep-rl-and-policy-gradients.md).

| RL concept | LLM meaning |
|-----------|-------------|
| State $s_t$ | Prompt + tokens generated so far (+ tool outputs, in agents) |
| Action $a_t$ | Next token (or next tool call / message) |
| Policy $\pi_\theta(a\mid s)$ | The language model |
| Episode / trajectory $\tau$ | One full completion (or multi-turn agent run) |
| Reward $R(\tau)$ | Usually sparse, at the end: correct answer? tests pass? judge score? |

**Policy gradient** (REINFORCE; [Williams, 1992](https://link.springer.com/article/10.1007/BF00992696)): increase the log-probability of trajectories in proportion to how much better than expected they were:

```math
\nabla_\theta J(\theta) = \mathbb{E}_{\tau\sim\pi_\theta}\Big[\sum_t \nabla_\theta \log\pi_\theta(a_t\mid s_t)\,A_t\Big], \qquad A_t = R - b
```

The **baseline** $b$ doesn't change the expected gradient but massively reduces variance. Choices of baseline define the algorithms:

| Algorithm | Baseline / advantage | Needs critic? |
|-----------|---------------------|---------------|
| PPO | Learned value function + GAE | Yes |
| RLOO ([Ahmadian et al., 2024](https://arxiv.org/abs/2402.14740)) | Mean reward of the *other* samples for the same prompt | No |
| **GRPO** ([Shao et al., 2024](https://arxiv.org/abs/2402.03300)) | Group mean, normalized by group std | No |

## 2. GRPO: Group Relative Policy Optimization

For each prompt $q$, sample a **group** of $G$ outputs $\{o_1,\dots,o_G\}$ (e.g., 8–64), score each with reward $r_i$, and compute a group-relative advantage shared by all tokens of output $i$:

```math
\hat A_i = \frac{r_i - \text{mean}(r_1,\dots,r_G)}{\text{std}(r_1,\dots,r_G)}
```

Objective (PPO-style clipping, KL to a reference):

```math
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\Big(\rho_{i,t}\hat A_i,\;\text{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_i\Big) - \beta\,\mathbb{D}_{\mathrm{KL}}[\pi_\theta\|\pi_{\text{ref}}]\right]
```

```mermaid
flowchart LR
    Q["Prompt q<br/>(math problem)"] --> S["Sample G answers<br/>from current policy"]
    S --> o1["o₁ → ✓ r=1"]
    S --> o2["o₂ → ✗ r=0"]
    S --> o3["o₃ → ✓ r=1"]
    S --> o4["o₄ → ✗ r=0"]
    o1 & o2 & o3 & o4 --> ADV["Advantage = (r − group mean) / std<br/>✓ → +1, ✗ → −1"]
    ADV --> UPD["Push up tokens of ✓ answers,<br/>push down tokens of ✗ answers"]
```

Why GRPO caught on: **no value network** (saves memory and a source of instability), and the group comparison is a natural fit for sparse 0/1 rewards. Note: if all $G$ samples get the same reward, the advantage is zero and the prompt gives **no learning signal**, so curricula target prompts the model solves *sometimes*.

### Refinements (2025)

- **DAPO** ([Yu et al., 2025](https://arxiv.org/abs/2503.14476)): decoupled clip ranges ("clip-higher" to keep exploration alive), dynamic sampling (drop all-correct/all-wrong groups), token-level loss averaging, overlong-response shaping.
- **Dr. GRPO** ([Liu et al., 2025](https://arxiv.org/abs/2503.20783)): removes the per-sequence length normalization and std normalization, which bias toward long wrong answers and toward easy or hard questions.
- **GSPO** ([Zheng et al., 2025](https://arxiv.org/abs/2507.18071)): sequence-level importance ratios for stability, especially for MoE models.
- Many labs drop the KL term entirely for reasoning RL, relying on clipping and data curation instead.

## 3. RLVR: Reinforcement Learning from Verifiable Rewards

Term popularized by [Tülu 3](https://arxiv.org/abs/2411.15124). Use **programmatic checks** instead of a learned reward model wherever possible:

| Domain | Verifier |
|--------|----------|
| Math | Exact match / symbolic equivalence of final answer |
| Code | Unit tests pass in a sandbox |
| Instruction following | Programmatic constraint checks ("exactly 3 bullet points", "no commas") |
| Formal proofs | Proof checker (Lean) |
| Agents | Task-success checks in an environment (tests pass, file state correct, website state reached) |
| Format | Regex: reasoning inside `<think>` tags, answer in a box |

Verifiable rewards are hard to hack compared to a neural reward model, so RL can run much longer without over-optimization. For **non-verifiable** domains (writing, advice, research), labs use **rubric-based rewards** graded by LLM judges, plus preference RMs.

## 4. The DeepSeek-R1 recipe

[DeepSeek-R1 (2025)](https://arxiv.org/abs/2501.12948) was the first fully documented open reasoning-model recipe.

**R1-Zero**: pure GRPO on the base model (DeepSeek-V3-Base) with only rule-based accuracy and format rewards, *no SFT*. Long chains of thought, self-verification, backtracking ("wait, let me recheck...") **emerged on their own**, and response length grew steadily during training. Downsides: poor readability, language mixing.

**R1**, the production version:

```mermaid
flowchart TB
    B["DeepSeek-V3-Base"] --> C1["① Cold-start SFT<br/>thousands of curated long-CoT examples<br/>(readability)"]
    C1 --> R1["② Reasoning RL (GRPO)<br/>math/code/logic with rule rewards<br/>+ language-consistency reward"]
    R1 --> RS["③ Rejection sampling<br/>~600K reasoning traces (verified)<br/>+ ~200K general SFT examples"]
    RS --> SFT2["④ SFT from the base model on ~800K"]
    SFT2 --> R2["⑤ RL for all scenarios<br/>rule rewards for reasoning +<br/>preference RMs for helpfulness/harmlessness"]
    R2 --> FINAL["DeepSeek-R1"]
    RS --> DIST["Distill: SFT small dense models (1.5B–70B)<br/>on the same 800K → strong small reasoners"]
```

Lessons reported:
- **Distillation beats RL for small models**: SFT on a strong model's traces outperformed running RL directly on small models.
- **Process reward models and MCTS didn't pay off** at their scale (reward hacking, cost, difficulty defining steps).
- The **base model** matters enormously: RL elicits and sharpens what pretraining put there.

## 5. Agentic RL

The same machinery extends to multi-turn, tool-using agents:

```mermaid
flowchart LR
    ENV["Environment<br/>(repo + sandbox, browser,<br/>simulated user, APIs)"] -->|"observation"| POL["Policy LLM"]
    POL -->|"action: tool call / code / message"| ENV
    ENV -->|"final reward:<br/>tests pass? task done?"| TR["Trainer (GRPO/PPO)"]
    TR -->|"updated weights"| POL
```

New challenges:
- **Long horizons and credit assignment**: one reward after 100+ tool calls
- **Environment engineering**: thousands of diverse, realistic, *un-hackable* tasks. Environments are now a core asset (and an industry)
- **Reward hacking in the wild**: agents special-casing tests, deleting failing tests, or editing the grader. Environments must be designed and monitored against this ([METR, 2025](https://metr.org/blog/2025-06-05-recent-reward-hacking/))
- **Infrastructure**: rollouts (inference) dominate RL compute, so systems run inference engines (vLLM/SGLang) inside the training loop, often **asynchronously** (slightly off-policy) to keep GPUs busy

## 6. Open questions

- **Does RL teach new capabilities or just sharpen existing ones?** RL-trained models beat base models at pass@1, but base models can match or beat them at large pass@k, which suggests RL mostly concentrates probability on reasoning paths the base model could already find ([Yue et al., 2025](https://arxiv.org/abs/2504.13837)). Prolonged RL with diverse tasks may expand the boundary ([ProRL, 2025](https://arxiv.org/abs/2505.24864)). The debate is ongoing.
- **Faithfulness of chain-of-thought**: reasoning traces do not always reflect the model's actual computation ([Chen et al., 2025](https://arxiv.org/abs/2505.05410)). See [06-reasoning/03](../06-reasoning/03-reasoning-models.md).
- **Generalization beyond verifiable domains**: how far math/code RL transfers to open-ended tasks.

## Key resources

- ⭐ DeepSeek-AI, [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via RL](https://arxiv.org/abs/2501.12948) (2025)
- ⭐ Shao et al., [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300) (2024)
- ⭐ OpenAI, [Learning to Reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/) (2024)
- Lambert et al., [Tülu 3 (RLVR)](https://arxiv.org/abs/2411.15124) (2024)
- Kimi Team, [Kimi k1.5: Scaling RL with LLMs](https://arxiv.org/abs/2501.12599) (2025)
- Yu et al., [DAPO](https://arxiv.org/abs/2503.14476) (2025); Liu et al., [Understanding R1-Zero-Like Training (Dr. GRPO)](https://arxiv.org/abs/2503.20783) (2025)
- Sutton & Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html) (free): RL foundations
- OpenAI, [Spinning Up in Deep RL](https://spinningup.openai.com/): policy gradients explained
- Frameworks: [verl](https://github.com/volcengine/verl), [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF), [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer)

## Check yourself

1. Write the policy-gradient estimator with a baseline. Why does the baseline reduce variance without adding bias?
2. How does GRPO compute advantages, and why does it not need a value model?
3. What happens to the learning signal when every sample in a group is correct?
4. Walk through the five stages of the DeepSeek-R1 pipeline.
5. Why are verifiable rewards less prone to reward hacking than learned reward models? Give an example of hacking that still happens.
