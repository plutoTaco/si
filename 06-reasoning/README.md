# 06 · Reasoning: From System 1 to System 2

> A standard LLM answers like a person blurting out the first thing that comes to mind: fast, fluent, intuitive. That is **System 1**. Reasoning models are trained to think before answering: to plan, try, check and backtrack in a long internal chain of thought. That is **System 2**. Learning when and how to buy "thinking" with test-time compute is one of the central skills of modern AI engineering.

## 1. The framing

Psychologist Daniel Kahneman (*Thinking, Fast and Slow*, 2011) described two modes of human cognition:

| | System 1 | System 2 |
|---|----------|----------|
| Speed | Fast, automatic | Slow, effortful |
| Process | Pattern matching, intuition, association | Deliberate, sequential, rule-following |
| Example | 2 + 2 = ?, reading a word, recognizing a face | 17 × 24 = ?, checking a proof, planning a trip |
| Failure mode | Confident errors, biases | Fatigue; too slow for everything |

Yoshua Bengio's NeurIPS 2019 keynote ["From System 1 Deep Learning to System 2 Deep Learning"](https://www.youtube.com/watch?v=T3sxeTgT4qc) argued that deep learning had mastered System 1 and that the next frontier was System 2. The survey [From System 1 to System 2: A Survey of Reasoning LLMs](https://arxiv.org/abs/2502.17419) (Li et al., 2025) frames the 2024–25 reasoning-model shift exactly this way: **foundational LLMs operate like System 1; reasoning LLMs (o1/o3, DeepSeek-R1 and successors) emulate System 2.**

## 2. Why a plain LLM is "System 1": the computational argument

A transformer does a **fixed amount of computation per generated token**: one pass through $L$ layers. It cannot "think harder" about a difficult token. The only way it gets more computation is by **generating more tokens**, each of which feeds back as input.

```mermaid
flowchart LR
    subgraph S1["System 1: answer directly"]
        direction LR
        q1["Question"] --> f1["1 forward pass<br/>(L layers, fixed compute)"] --> a1["Answer token(s)"]
    end
    subgraph S2["System 2: think, then answer"]
        direction LR
        q2["Question"] --> t1["thought 1"] --> t2["thought 2"] --> t3["… check … backtrack …"] --> t4["thought N"] --> a2["Answer"]
    end
```

Theory backs this up. Constant-depth transformers answering in one step are limited to a weak complexity class (roughly TC⁰), so they provably cannot solve some inherently serial problems (e.g., composing many permutations, evaluating deep formulas) at arbitrary sizes. **With a chain of thought of polynomial length, they become far more expressive** ([Merrill & Sabharwal, 2023](https://arxiv.org/abs/2310.07923); [Feng et al., 2023](https://arxiv.org/abs/2305.15408); [Li et al., 2024](https://arxiv.org/abs/2402.12875)). The chain of thought acts as **external working memory and serial computation**.

## 3. The path from System 1 to System 2 in LLMs

```mermaid
flowchart TB
    A["2020 · GPT-3<br/>few-shot System 1"] --> B["2022 · Chain-of-thought prompting<br/>'Let's think step by step'<br/>System 2 by prompting"]
    B --> C["2022–23 · Self-consistency, Tree of Thoughts,<br/>verifiers, process supervision<br/>System 2 by scaffolding/search"]
    C --> D["2024 · OpenAI o1<br/>RL-trained long thinking<br/>System 2 by training"]
    D --> E["2025 · DeepSeek-R1 (open recipe),<br/>hybrid thinking modes, thinking budgets"]
    E --> F["2025–26 · Agentic reasoning<br/>thinking interleaved with tool calls,<br/>long-horizon tasks"]
```

## 4. Dual-system architectures

"System 1 / System 2" is also an explicit **architecture pattern**, not just a metaphor:

- **Robotics foundation models**: Figure's Helix and NVIDIA's [GR00T N1](https://arxiv.org/abs/2503.14734) (2025) pair a slower vision-language model ("System 2": understands the scene and instruction, plans at a few Hz) with a fast visuomotor policy ("System 1": outputs continuous motor actions at high frequency, conditioned on System 2's latent plan).
- **Agents and products**: a fast, cheap model handles routine turns, and a slow reasoning model is invoked for hard steps (routing, cascades; see [04-foundation-models/01](../04-foundation-models/01-model-landscape.md)).
- **Hybrid reasoning models**: one model with a fast mode and a thinking mode, sometimes with a controllable thinking budget, so the caller chooses System 1 or System 2 per request.

```mermaid
flowchart LR
    IN["Observation / request"] --> S2["System 2<br/>slow, deliberate<br/>(VLM / reasoning LLM)<br/>plans, decides"]
    S2 -->|"plan / latent goal<br/>(low frequency)"| S1["System 1<br/>fast, reactive<br/>(policy / small model)"]
    IN --> S1
    S1 -->|"actions (high frequency)"| OUT["World / user"]
```

## Reading order

1. [Prompting for Reasoning](01-prompting-for-reasoning.md): chain-of-thought, self-consistency, decomposition, tree search, program-aided reasoning
2. [Test-Time Compute](02-test-time-compute.md): parallel vs sequential scaling, verifiers (ORM/PRM), search, compute-optimal inference, budget forcing
3. [Reasoning Models](03-reasoning-models.md): how they're built, how to use them, failure modes (overthinking, unfaithful CoT), monitoring

Training details live in [05-training/06: RL for Reasoning](../05-training/06-rl-for-reasoning.md).

## Must-read papers

- ⭐ Wei et al., [Chain-of-Thought Prompting Elicits Reasoning in LLMs](https://arxiv.org/abs/2201.11903) (2022)
- ⭐ Wang et al., [Self-Consistency Improves Chain of Thought Reasoning](https://arxiv.org/abs/2203.11171) (2022)
- ⭐ Lightman et al., [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) (2023)
- ⭐ Snell et al., [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314) (2024)
- ⭐ OpenAI, [Learning to Reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/) (2024)
- ⭐ DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025)
- ⭐ Li et al., [From System 1 to System 2: A Survey of Reasoning LLMs](https://arxiv.org/abs/2502.17419) (2025)
- Yao et al., [Tree of Thoughts](https://arxiv.org/abs/2305.10601) (2023)
- Muennighoff et al., [s1: Simple Test-Time Scaling](https://arxiv.org/abs/2501.19393) (2025)
- Korbak et al., [Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety](https://arxiv.org/abs/2507.11473) (2025)
