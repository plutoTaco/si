# Prompting for Reasoning

Before reasoning was trained into models, it was coaxed out of them with prompts. These techniques still matter: for non-reasoning models, for understanding what reasoning models learned, and as building blocks for agents.

## 1. Chain-of-thought (CoT)

[Wei et al. (2022)](https://arxiv.org/abs/2201.11903): include worked examples that show intermediate steps, and the model imitates the pattern.

```
Q: Roger has 5 tennis balls. He buys 2 cans of 3 balls each. How many does he have?
A: Roger started with 5. 2 cans × 3 balls = 6. 5 + 6 = 11. The answer is 11.

Q: The cafeteria had 23 apples. They used 20 and bought 6 more. How many now?
A:                                   ← model now reasons step by step
```

**Zero-shot CoT** ([Kojima et al., 2022](https://arxiv.org/abs/2205.11916)): simply appending *"Let's think step by step"* produced large gains on arithmetic and logic benchmarks.

Key findings:
- CoT helped mainly **large** models; small models produced fluent but wrong chains.
- CoT helps most on multi-step math, logic and symbolic tasks; little on simple factual recall ([Sprague et al., 2024, "To CoT or not to CoT?"](https://arxiv.org/abs/2409.12183)).
- Why it works: intermediate tokens give the model **serial computation and working memory** it lacks in a single forward pass (see the [module README](README.md)).

## 2. Self-consistency

[Wang et al. (2022)](https://arxiv.org/abs/2203.11171): sample many reasoning chains at temperature > 0 and take a **majority vote** over final answers.

```mermaid
flowchart LR
    Q["Question"] --> c1["chain 1 → 11"]
    Q --> c2["chain 2 → 11"]
    Q --> c3["chain 3 → 9"]
    Q --> c4["chain 4 → 11"]
    Q --> c5["chain 5 → 13"]
    c1 & c2 & c3 & c4 & c5 --> V["Majority vote → 11"]
```

Intuition: there are many paths to the right answer and fewer consistent paths to any particular wrong one. It is the simplest form of **parallel test-time compute**, and the vote margin is a useful confidence signal.

## 3. Decomposition

- **Least-to-most prompting** ([Zhou et al., 2022](https://arxiv.org/abs/2205.10625)): first ask the model to break the problem into subproblems, then solve them in order, feeding earlier answers forward.
- **Plan-and-solve** ([Wang et al., 2023](https://arxiv.org/abs/2305.04091)): "First devise a plan, then carry it out."
- **Prompt chaining** (an engineering pattern): split a task into separate LLM calls with checks between them. See [10-agents/01](../10-agents/01-agent-patterns.md).

## 4. Search over thoughts

**Tree of Thoughts** ([Yao et al., 2023](https://arxiv.org/abs/2305.10601)): treat intermediate thoughts as nodes, have the model propose several next steps and evaluate them, then search (BFS/DFS with backtracking).

```mermaid
flowchart TD
    R["Problem"] --> A1["thought A (score 0.8)"]
    R --> A2["thought B (score 0.3) ✗ pruned"]
    R --> A3["thought C (score 0.6)"]
    A1 --> B1["A→1 (0.9)"]
    A1 --> B2["A→2 (0.2) ✗"]
    A3 --> B3["C→1 (0.5)"]
    B1 --> S["Solution"]
```

Variants: Graph of Thoughts ([Besta et al., 2023](https://arxiv.org/abs/2308.09687)), LATS (tree search with environment feedback, [Zhou et al., 2023](https://arxiv.org/abs/2310.04406)). Powerful on puzzles, but expensive and brittle to engineer. RL-trained reasoning models largely internalized backtracking and self-evaluation into a single long chain.

## 5. Offloading to code: program-aided reasoning

Let the model write code and let an interpreter do the exact computation ([PAL, Gao et al., 2022](https://arxiv.org/abs/2211.10435); [Program of Thoughts, Chen et al., 2022](https://arxiv.org/abs/2211.12588)).

```python
# Model writes:
apples = 23
apples -= 20
apples += 6
answer = apples   # interpreter returns 9, exactly
```

This is the general principle behind tool use: **let the model reason, let deterministic tools compute.** Reasoning models with a code tool are much stronger at math and data analysis than without.

## 6. Self-critique and refinement

- **Self-Refine** ([Madaan et al., 2023](https://arxiv.org/abs/2303.17651)): generate → critique → revise.
- **Reflexion** ([Shinn et al., 2023](https://arxiv.org/abs/2303.11366)): after a failed attempt (e.g., failing tests), write a verbal reflection into memory and retry.
- Caveat: without external feedback, LLMs often **cannot reliably self-correct reasoning**, and may talk themselves out of correct answers ([Huang et al., 2023](https://arxiv.org/abs/2310.01798)). Self-correction works best with **external signals**: tests, tool outputs, retrieved evidence, a separate verifier.

## 7. Prompting non-reasoning vs. reasoning models

| | Non-reasoning (System 1) model | Reasoning (System 2) model |
|---|---|---|
| Ask for step-by-step? | Yes, it helps | Usually unnecessary; it already thinks. Over-prescribing steps can hurt |
| Few-shot CoT examples | Helpful | Often unnecessary or harmful; describe the goal and constraints instead |
| Where to put effort | Structure of the reasoning | Clear goals, success criteria, complete context |
| Self-consistency | Big gains | Smaller gains, high cost |

## Key resources

- ⭐ Wei et al., [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903) (2022)
- ⭐ Kojima et al., [Large Language Models are Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916) (2022)
- ⭐ Wang et al., [Self-Consistency](https://arxiv.org/abs/2203.11171) (2022)
- Yao et al., [Tree of Thoughts](https://arxiv.org/abs/2305.10601) (2023)
- Gao et al., [PAL: Program-aided Language Models](https://arxiv.org/abs/2211.10435) (2022)
- Huang et al., [Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798) (2023)
- Lilian Weng, [Prompt Engineering](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/)

## Check yourself

1. Why does chain-of-thought help more on math than on factual recall?
2. How does self-consistency turn sampling randomness into accuracy?
3. When does self-critique help, and when does it hurt?
4. Why is program-aided reasoning more reliable for arithmetic than CoT alone?
5. How should you change your prompts when switching from a non-reasoning model to a reasoning model?
