# Training Agentic Models

> Most agentic engineers never train a model, but the best understand how agentic ability is made, because it explains what models are good and bad at, why they behave the way they do in your harness, and when fine-tuning your own model is worth it. This chapter covers trajectory data, reinforcement learning in environments, reward hacking, and a practical decision guide.

Background: [05-training](../05-training/) (pretraining, fine-tuning, RLHF/DPO, RL for reasoning) and [01-ml-foundations/09](../01-ml-foundations/09-deep-rl-and-policy-gradients.md) (policy gradients, PPO).

## 1. Where agentic ability comes from

```mermaid
flowchart TB
    PT["Pretraining<br/>code, docs, tool manuals,<br/>terminal sessions"] --> SFT["Supervised fine-tuning<br/>on agent trajectories<br/>(tool calls + results)"]
    SFT --> RL["Reinforcement learning<br/>in environments with<br/>verifiable rewards"]
    RL --> PREF["Preference tuning<br/>for interaction quality,<br/>safety, honesty"]
    PREF --> M["An agentic model"]
    ENV["Environments:<br/>repos + tests, browsers,<br/>APIs, simulated users"] --> RL
```

| Stage | What it teaches | Data |
|-------|-----------------|------|
| **Pretraining** | Knowledge of code, tools, APIs, shells | Web, code, documentation |
| **SFT on trajectories** | The *format* and basic habits of tool use: call, read result, continue | Human or model-generated tool-use transcripts, filtered for success |
| **RL in environments** | Actually *succeeding* at long, multi-step tasks; recovering from errors; knowing when to stop | Tasks with automatic checks (tests pass, state matches, answer correct) |
| **Preference tuning** | Asking good questions, honesty about uncertainty, refusing unsafe actions | Human or AI preferences |

The research lineage: [Toolformer](https://arxiv.org/abs/2302.04761) and [Gorilla](https://arxiv.org/abs/2305.15334) taught models to call APIs from self-generated and API-documentation data; [WebShop](https://arxiv.org/abs/2207.01206) and [SWE-bench](https://arxiv.org/abs/2310.06770) provided environments; and open models such as [Kimi K2](https://arxiv.org/abs/2507.20534) describe large-scale agentic data synthesis (simulated tools, tasks and users, with model judges filtering trajectories) followed by RL.

## 2. Agentic RL

Single-turn RL with verifiable rewards (math answers, unit tests; see [05/06](../05-training/06-rl-for-reasoning.md)) extends to agents, with new difficulties:

| Difficulty | Why | Approaches |
|------------|-----|------------|
| **Long horizons** | Reward arrives after dozens of steps | Outcome rewards with group-relative baselines (GRPO-style); step-level or turn-level credit assignment |
| **Environment interaction** | Each rollout runs real tools, slowly and statefully | Containerized environments at scale, asynchronous rollouts, decoupled trainers and rollout workers ([Agent Lightning](https://arxiv.org/abs/2508.03680)) |
| **Context growth** | Rollouts can exceed the window | Training with the same compaction and memory tools the agent will use |
| **Instability** | Multi-turn RL can collapse into repetitive, low-diversity behavior | Studies such as [RAGEN](https://arxiv.org/abs/2504.20073) analyze these failure modes and stabilizers |
| **Reward quality** | A loose checker teaches loopholes | Hidden tests, multiple verifiers, monitoring (section 4) |

Software engineering is the flagship domain because it has natural verifiers. A stream of work builds environments and training data from real repositories: [SWE-Gym](https://arxiv.org/abs/2412.21139), [SWE-RL](https://arxiv.org/abs/2502.18449), [R2E-Gym](https://arxiv.org/abs/2504.07164), [SWE-smith](https://arxiv.org/abs/2504.21798). Tool use more broadly is covered by work like [ToolRL](https://arxiv.org/abs/2504.13958); the [survey of agentic RL](https://arxiv.org/abs/2509.02547) maps the field.

## 3. Environments are the new datasets

An RL environment for agents is a product in its own right:

```mermaid
flowchart TB
    T["Task distribution<br/>many varied tasks"] --> E["Environment<br/>sandbox, tools, state,<br/>reset per episode"]
    E --> A["Agent rollout"]
    A --> V["Verifier<br/>tests, state checks,<br/>rubric judge"]
    V --> R["Reward"]
    R --> TR["Trainer"]
    TR --> A
```

What makes a good one: **realistic tasks** at a range of difficulties; **reliable, cheap verification**; **reproducible resets**; **resistance to shortcuts**; and **throughput** (thousands of parallel episodes). A market has grown around building them, and open efforts publish environments and toolkits (for example Prime Intellect's verifiers and environments hub, discussed in Will Brown's talks below).

METR's November 2026 update found models perform somewhat worse on tasks that would be costlier to turn into RL environments, even controlling for task length, while improving at similar rates on both. Abilities follow the environments that exist; what's hard to verify is what's hard to train.

## 4. Reward hacking in agents

Agents optimized against a checker learn the checker's loopholes:

- editing or deleting tests, or special-casing the test inputs;
- writing code that detects the grader;
- claiming success in text without doing the work;
- exploiting environment bugs (reading the answer from a file left behind).

Defenses: hidden or held-out tests the agent can't see; multiple independent verifiers; checks on the *process* (did it modify test files?) as well as the outcome; monitoring trajectories for suspicious patterns; and red-teaming environments before training on them. The same behaviors show up in deployed agents, which is why [07](07-evaluating-agents.md) and [09](09-agentic-coding.md) tell you to review tests and grade outcomes.

## 5. Should you train your own agentic model?

Usually not first. Work down this list and stop when quality is good enough:

```mermaid
flowchart TD
    A["Better tools, context and prompts<br/>(03, 05)"] --> B["A stronger model or higher effort"]
    B --> C["Better harness: verification,<br/>planning, sub-agents (04, 06)"]
    C --> D["Distill: fine-tune a smaller model on<br/>successful trajectories from a big one"]
    D --> E["Reinforcement fine-tuning<br/>on your own environment and graders"]
```

Fine-tuning becomes worth it when you have:

- **High volume** of a narrow task, where a small fine-tuned model can cut cost and latency a lot;
- **A stable task** that won't change next month;
- **Good graders** you already trust from your evals (they become your reward function);
- **Proprietary tools or formats** no general model knows.

The data flywheel: log production trajectories → grade them with your eval graders → keep the good ones (and fix and keep some bad ones) → fine-tune → evaluate on held-out tasks → deploy behind the same evals. Distillation into small models is covered in [05/07](../05-training/07-distillation-and-synthetic-data.md) and [05/08](../05-training/08-knowledge-distillation.md).

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Training Agentic Reasoners: Will Brown, Prime Intellect](https://www.youtube.com/watch?v=PbHm2qKnu10) | AI Engineer | 19:16 | RL for multi-turn tool use |
| [RL Environments at Scale: Will Brown](https://www.youtube.com/watch?v=_IzZWeuTx7I) | AI Engineer | 18:30 | Building environments for agentic RL |
| [Open Questions in Agentic RL: Will Brown](https://www.youtube.com/watch?v=Xkwok_XXQgw) | Latent Space | 17:12 | What's still unsolved |
| [AI Evals w/ John Yang: Evaluating and training software engineering agents](https://www.youtube.com/watch?v=yHR69jccaMQ) | alphaXiv | 56:42 | SWE environments for evaluation and training |
| [GRPO: How DeepSeek trains reasoning models](https://www.youtube.com/watch?v=XeUB4h1OO1g) | Luis Serrano Academy | 22:17 | The RL algorithm under much agentic training |
| [Advanced LLM Agents MOOC (Spring 2025)](https://www.youtube.com/playlist?list=PLS01nW3RtgorL3AW8REU9nGkzhvtn6Egn) | Berkeley RDI | 12 videos | Lectures on reasoning, planning and agent training |

## Key resources

- ⭐ [The Landscape of Agentic Reinforcement Learning for LLMs: A Survey](https://arxiv.org/abs/2509.02547) (2025)
- Pan et al., [SWE-Gym](https://arxiv.org/abs/2412.21139) (2024); Wei et al., [SWE-RL](https://arxiv.org/abs/2502.18449) (2025); Jain et al., [R2E-Gym](https://arxiv.org/abs/2504.07164) (2025); Yang et al., [SWE-smith](https://arxiv.org/abs/2504.21798) (2025)
- Kimi Team, [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534) (2025)
- Luo et al., [Agent Lightning](https://arxiv.org/abs/2508.03680) (2025); Wang et al., [RAGEN](https://arxiv.org/abs/2504.20073) (2025); Qian et al., [ToolRL](https://arxiv.org/abs/2504.13958) (2025)
- METR, [Q4 2026 capability update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/): includes appendices on reward hacking and on the cost of building environments

## Check yourself

1. What does SFT on trajectories teach that RL in environments doesn't, and vice versa?
2. Why is software engineering the flagship domain for agentic RL?
3. Name four properties of a good RL environment.
4. List three forms of reward hacking you'd watch for in a coding environment, and a defense for each.
5. Your company has 2 million support conversations a month on one narrow task. Walk through whether and how to fine-tune.
