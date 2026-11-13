# In-Context Learning & Emergent Abilities

## 1. In-context learning (ICL)

GPT-3's headline result ([Brown et al., 2020](https://arxiv.org/abs/2005.14165)): a sufficiently large LM can perform new tasks **from instructions or a few examples in the prompt**, with no weight updates.

```
Translate English to French:
sea otter => loutre de mer
peppermint => menthe poivrée
cheese =>                         ← model outputs "fromage"
```

| Setting | Prompt contains |
|---------|-----------------|
| Zero-shot | Instruction only |
| One-shot | Instruction + 1 example |
| Few-shot | Instruction + k examples |
| Many-shot | Hundreds to thousands of examples (long context) ([Agarwal et al., 2024](https://arxiv.org/abs/2404.11018)) |

This is why "prompting" became a way to program models: the context window is a temporary, task-specific learning mechanism.

## 2. How does ICL work?

Several complementary explanations, each with evidence:

1. **Induction heads** ([Olsson et al., 2022](https://arxiv.org/abs/2209.11895)): a two-layer circuit that finds the previous occurrence of the current token and copies what came after it (`[A][B] ... [A] → [B]`). It forms abruptly during training, coinciding with a jump in ICL ability. Generalized versions do fuzzy pattern completion.

```mermaid
flowchart LR
    CTX["Context: ... Harry Potter ... Harry ___"] --> P
    P["Previous-token head<br/>(layer i): each token stores<br/>'what came before me'"] --> I["Induction head (layer j>i):<br/>query = current token 'Harry'<br/>finds earlier token whose<br/>previous token was 'Harry'"]
    I --> C["Copy its value: 'Potter'"]
```

2. **Implicit Bayesian inference** ([Xie et al., 2021](https://arxiv.org/abs/2111.02080)): examples help the model infer which latent "task" or "document type" it is in.
3. **Implicit gradient descent** ([von Oswald et al., 2022](https://arxiv.org/abs/2212.07677)): attention layers can implement steps of gradient descent on an in-context regression objective.
4. **Task location, not learning** ([Min et al., 2022](https://arxiv.org/abs/2202.12837)): demonstrations mostly convey format, label space and input distribution. Randomizing the labels in examples hurts surprisingly little for many tasks, though large models *can* override priors with flipped labels ([Wei et al., 2023](https://arxiv.org/abs/2303.03846)).

Practical implications:
- Examples teach **format and distribution** more than facts. Choose diverse, representative examples.
- Order and recency matter; the model weighs late context heavily.
- Instruction-tuned models need fewer examples; reasoning models sometimes do *worse* with few-shot examples than with clear instructions.

## 3. Emergent abilities

[Wei et al. (2022)](https://arxiv.org/abs/2206.07682) catalogued abilities that appear to be near-random below a scale threshold and well above chance after it: multi-step arithmetic, chain-of-thought benefit, word unscrambling and more.

[Schaeffer et al. (2023)](https://arxiv.org/abs/2304.15004) showed much of this "sharpness" is a **metric artifact**: with exact-match scoring, a model that gets 9 of 10 digits right scores 0. With continuous metrics (per-token log-likelihood, edit distance), improvement is smooth and predictable.

**Balanced view:** underlying competence usually improves smoothly; *usefulness* can still cross thresholds abruptly (a task that needs 20 correct steps becomes possible once per-step accuracy passes ~95%: $0.95^{20} = 0.36$ vs $0.99^{20} = 0.82$). This compounding is critical for agents, which chain many steps.

## 4. What LLMs are good and bad at

| Strong | Weak / unreliable |
|--------|-------------------|
| Language understanding and generation, translation, summarization | Precise arithmetic without tools (improving with reasoning models) |
| Code generation and explanation | Facts that are rare, recent (after cutoff), or private |
| Following complex instructions | Knowing what they don't know (calibration of free-form answers) |
| Pattern completion, format transformation | Long chains of exact state tracking without external memory |
| Broad world knowledge | Counting characters, tokenization-sensitive tasks |
| Reasoning with test-time compute (math, code, science) | Robustness to adversarial or injected instructions |

The right engineering response to every row on the right is usually **"give it a tool, retrieval, or verification"**, not "prompt harder."

## 5. The "jagged frontier"

Model capability is uneven: superhuman on some tasks, embarrassing on adjacent ones. Field studies of knowledge workers found large gains inside the frontier and *worse* performance on tasks just outside it, where people over-trusted the model ([Dell'Acqua et al., 2023](https://www.hbs.edu/faculty/Pages/item.aspx?num=64700)). Engineering implication: **evaluate on your actual task**, not on a leaderboard.

## Key resources

- ⭐ Brown et al., [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (2020)
- ⭐ Olsson et al., [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895) (2022)
- Wei et al., [Emergent Abilities of LLMs](https://arxiv.org/abs/2206.07682) (2022)
- Schaeffer et al., [Are Emergent Abilities of LLMs a Mirage?](https://arxiv.org/abs/2304.15004) (2023)
- Min et al., [Rethinking the Role of Demonstrations](https://arxiv.org/abs/2202.12837) (2022)
- Agarwal et al., [Many-Shot In-Context Learning](https://arxiv.org/abs/2404.11018) (2024)

## Check yourself

1. What is an induction head and why is it linked to in-context learning?
2. Give two competing explanations of ICL and the evidence for each.
3. Why can "emergence" be a metric artifact? Why can it still matter for agents?
4. Why might few-shot examples hurt a reasoning model?
5. A model fails at multiplying 7-digit numbers. What's the engineering fix?
