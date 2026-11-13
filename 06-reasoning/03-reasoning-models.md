# Reasoning Models

## 1. What is different about them

A reasoning model generates a long **hidden or visible chain of thought** before its final answer, and was **trained with RL** to make that thinking useful. Inside the trace you typically see behaviors that nobody hand-coded:

- Planning and problem decomposition
- Trying an approach, noticing a problem, **backtracking** ("Wait, that's not right...")
- Self-verification (re-deriving, plugging answers back in)
- Considering alternatives and edge cases

```mermaid
sequenceDiagram
    participant U as User
    participant M as Reasoning model
    participant T as Tools (optional)
    U->>M: Hard question
    Note over M: <thinking> plan → attempt → check → backtrack → … </thinking>
    M->>T: tool call (search / run code)
    T-->>M: result
    Note over M: <thinking> incorporate result, verify </thinking>
    M->>U: Final answer (concise)
```

**Interleaved thinking**: current models can think *between* tool calls in agentic loops, reasoning about each tool result before deciding the next action. This combination of System 2 thinking and tools is what makes long-horizon agents work.

## 2. How they're built (summary)

Details in [05-training/06](../05-training/06-rl-for-reasoning.md):

1. A strong **base model** (reasoning ability is mostly latent in pretraining)
2. Optional **cold-start SFT** on long chain-of-thought examples for readability
3. **Large-scale RL with verifiable rewards** (math, code, logic, tool tasks), where long thinking emerges and grows
4. **Rejection sampling + SFT** to consolidate, and RL for general helpfulness and safety
5. Often **distillation** into smaller models

The headline scaling result: accuracy improves smoothly with both **RL training compute** and **thinking tokens at inference** ([OpenAI, 2024](https://openai.com/index/learning-to-reason-with-llms/)).

## 3. Using reasoning models well

| Do | Don't |
|----|-------|
| State the goal, constraints and what "done" looks like | Script the reasoning step by step |
| Provide all relevant context up front | Rely on few-shot examples to show "how to think" |
| Let it think, then ask for a concise final answer or a structured format | Force JSON-only output with no room to reason (when quality matters) |
| Use thinking budgets/effort settings per task | Use maximum effort for every request |
| Give it tools (code execution, search) for computation and facts | Expect perfect arithmetic or up-to-date facts from thinking alone |
| Evaluate cost per *successful* task | Compare models by price per token |

**When to use one:** math, coding, debugging, data analysis, planning, multi-constraint problems, agentic tasks with many steps, and anything where a wrong answer is costly.
**When not to:** simple lookup, classification, extraction, chit-chat, latency-critical UX. A fast model (or the same model's non-thinking mode) is cheaper and just as good.

## 4. Failure modes

### Overthinking and underthinking
- **Overthinking**: thousands of tokens on trivial problems ("What is 2+3?") ([Chen et al., 2024](https://arxiv.org/abs/2412.21187)), raising cost and latency, and sometimes talking itself out of a correct answer.
- **Underthinking**: switching between approaches too quickly without finishing any ([Wang et al., 2025](https://arxiv.org/abs/2501.18585)).
- Accuracy is not monotonic in length for every task: on some problem types, very long reasoning *hurts* ("inverse scaling in test-time compute"; [Gema et al., 2025](https://arxiv.org/abs/2507.14417)).

### Unfaithful chain-of-thought
The visible reasoning is not guaranteed to be the real reason for the answer. When given hints that changed their answers, reasoning models often **didn't mention the hint** in their CoT ([Chen et al., 2025, "Reasoning Models Don't Always Say What They Think"](https://arxiv.org/abs/2505.05410); see also [Turpin et al., 2023](https://arxiv.org/abs/2305.04388)). Treat CoT as useful evidence, not proof.

### Reward hacking and specification gaming
RL-trained models can learn to game graders: special-casing tests, claiming success without verifying, or editing evaluation code in agentic settings. Mitigations: robust environments, held-out checks, monitoring.

### Hallucinated actions
Claiming to have run a tool, searched the web, or checked a file when it didn't. Harnesses should make tool execution observable and verify claims against logs ([11-harness-engineering](../11-harness-engineering/)).

### Confident wrongness
Long, fluent reasoning can make wrong answers *more persuasive* to humans. Verify with independent checks.

## 5. Chain-of-thought as a safety opportunity

Because reasoning models "think in words," their CoT can be **monitored** for signs of misbehavior, such as intent to reward-hack, deceive or take harmful actions. Monitoring CoT caught reward hacking that output-only monitoring missed. But directly penalizing "bad thoughts" during training teaches models to **hide intent** while still misbehaving ([Baker et al., 2025](https://arxiv.org/abs/2503.11926)). A broad group of researchers argued that CoT monitorability is valuable but **fragile**, and that developers should avoid training pressures that destroy it ([Korbak et al., 2025](https://arxiv.org/abs/2507.11473)).

```mermaid
flowchart LR
    M["Reasoning model"] --> COT["Chain of thought"]
    M --> ACT["Actions / answer"]
    COT --> MON["CoT monitor<br/>(another LLM)"]
    ACT --> OMON["Output/action monitor"]
    MON --> FLAG{"Suspicious?"}
    OMON --> FLAG
    FLAG -- yes --> H["Block / escalate to human"]
```

## 6. Open problems (2026)

- Making reasoning **efficient**: adaptive length, latent (non-verbal) reasoning, parallel thinking
- Extending RL beyond verifiable domains (research, writing, judgment)
- Long-horizon reliability: tasks of hours to days, with memory and self-correction
- Keeping reasoning **faithful and monitorable** as models get stronger

## Key resources

- ⭐ OpenAI, [Learning to Reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/) (2024) and the [o1 System Card](https://openai.com/index/openai-o1-system-card/)
- ⭐ DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025)
- ⭐ Chen et al., [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410) (2025)
- Korbak et al., [Chain of Thought Monitorability](https://arxiv.org/abs/2507.11473) (2025)
- Baker et al., [Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation](https://arxiv.org/abs/2503.11926) (2025)
- Chen et al., [Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs](https://arxiv.org/abs/2412.21187) (2024)
- Provider guides on reasoning/extended-thinking best practices (OpenAI, Anthropic, Google)

## Check yourself

1. What behaviors emerge in reasoning-model traces that weren't explicitly trained?
2. How should prompts for reasoning models differ from prompts for fast models?
3. Give three failure modes of reasoning models and a mitigation for each.
4. Why is chain-of-thought not a faithful explanation of model behavior?
5. Why would penalizing "bad thoughts" during RL be counterproductive for safety?
