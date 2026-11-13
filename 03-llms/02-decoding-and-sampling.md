# Decoding & Sampling

The model outputs logits $\mathbf{z} \in \mathbb{R}^V$. **Decoding** is the algorithm that turns those into an actual token. The same model can feel brilliant or broken depending on this step.

```mermaid
flowchart LR
    Z["logits z (V)"] --> PEN["Penalties<br/>(repetition, presence, frequency)"]
    PEN --> MASK["Constraints / grammar mask<br/>(structured output)"]
    MASK --> T["÷ temperature τ"]
    T --> F["Filter<br/>top-k / top-p / min-p"]
    F --> SM["softmax → renormalize"]
    SM --> S["sample (or argmax)"]
    S --> TOK["next token"]
```

## 1. Deterministic methods

**Greedy:** pick $\arg\max_i z_i$ each step. Fast and reproducible, but locally optimal choices produce globally bland text and **repetition loops** ("I think that I think that I think...").

**Beam search:** keep the $b$ highest-probability partial sequences. Good for tasks with one right answer (translation, ASR). Bad for open-ended generation: maximizing likelihood produces generic, repetitive text. Human text is *not* the highest-probability text ([Holtzman et al., 2019](https://arxiv.org/abs/1904.09751)).

## 2. Temperature

```math
p_i = \frac{\exp(z_i/\tau)}{\sum_j \exp(z_j/\tau)}
```

| $\tau$ | Effect | Use |
|--------|--------|-----|
| 0 | Greedy | Extraction, classification, deterministic tests |
| 0.2–0.7 | Focused | Code, factual Q&A, tool calls |
| 0.7–1.0 | Balanced (1.0 = the model's true distribution) | Chat, reasoning models (often recommended at ~0.6–1.0) |
| > 1 | Diverse, increasingly incoherent | Brainstorming, data generation |

## 3. Truncation samplers

Temperature alone leaves the long tail of thousands of unlikely tokens, and sampling from it occasionally derails a generation. Truncation removes the tail:

- **Top-k**: keep the $k$ most likely tokens. A fixed $k$ is wrong for both peaked and flat distributions.
- **Top-p / nucleus** ([Holtzman et al., 2019](https://arxiv.org/abs/1904.09751)): keep the smallest set of tokens whose cumulative probability ≥ $p$ (e.g., 0.9). Adapts to the distribution's shape.
- **Min-p** ([Nguyen et al., 2024](https://arxiv.org/abs/2407.01082)): keep tokens with $p_i \ge p_{\min}\cdot p_{\max}$. Scales the cutoff with model confidence; robust at high temperatures.

```
probs (sorted):   0.50  0.20  0.12  0.08  0.05  0.03  0.02 ...
top-k (k=3):      ✓     ✓     ✓     ✗     ✗     ✗     ✗
top-p (p=0.9):    ✓     ✓     ✓     ✓     ✗ ...          (0.50+0.20+0.12+0.08 = 0.90)
min-p (0.1):      ✓     ✓     ✓     ✓     ✓     ✗     ✗   (threshold = 0.1 × 0.50 = 0.05)
```

> Try it: [`code/05_sampling.py`](../code/05_sampling.py)

## 4. Penalties

- **Repetition penalty**: divide logits of previously seen tokens by a factor (>1)
- **Frequency penalty**: subtract $\alpha \times$ (count of token so far)
- **Presence penalty**: subtract $\beta$ if the token has appeared at all

Use sparingly; they can damage code (where repetition is correct) and structured output.

## 5. Constrained (structured) decoding

To guarantee output matches a JSON schema, regex or grammar, **mask out** every token that would make the output invalid at each step, before sampling.

```mermaid
flowchart LR
    G["JSON schema / CFG"] --> FSM["Compile to automaton<br/>over tokens"]
    FSM --> M["At each step:<br/>allowed-token mask"]
    M --> L["logits + (−∞ on disallowed)"]
```

Libraries: [Outlines](https://github.com/dottxt-ai/outlines) ([Willard & Louf, 2023](https://arxiv.org/abs/2307.09702)), [XGrammar](https://github.com/mlc-ai/xgrammar), llguidance, and the structured-output modes in provider APIs and serving engines. Caveat: forcing a format can hurt reasoning quality if the model must answer before it has "thought," so let it reason first or include a reasoning field ([08-context-engineering/03](../08-context-engineering/03-structured-outputs-and-tool-calling.md)).

## 6. Stopping

Generation ends at an end-of-sequence token, a user-defined stop sequence, or a max-token limit. Hitting `max_tokens` mid-answer (truncation) is one of the most common production bugs; always check the API's stop reason.

## 7. Determinism in practice

Even at $\tau = 0$, outputs can vary between runs because of non-associative floating-point reductions under different batch compositions on GPU servers. Batch-invariant kernels can fix this at some performance cost ([Thinking Machines, "Defeating Nondeterminism in LLM Inference", 2025](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)). Design tests and evals to tolerate variation, or sample several times and measure the distribution.

## 8. Sampling as a lever for quality

Sampling multiple candidates and choosing among them is a form of **test-time compute**:
- **Best-of-N** with a verifier or reward model
- **Self-consistency**: sample $N$ reasoning chains, take the majority answer ([Wang et al., 2022](https://arxiv.org/abs/2203.11171))
- **Speculative decoding** changes *speed* without changing the output distribution ([07-inference/03](../07-inference/03-speculative-decoding.md))

See [06-reasoning/02](../06-reasoning/02-test-time-compute.md).

## Key resources

- ⭐ Holtzman et al., [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) (2019)
- Nguyen et al., [Min-p Sampling](https://arxiv.org/abs/2407.01082) (2024)
- Willard & Louf, [Efficient Guided Generation for LLMs](https://arxiv.org/abs/2307.09702) (2023)
- Hugging Face, [How to generate text](https://huggingface.co/blog/how-to-generate)

## Check yourself

1. Why does beam search work for translation but produce dull text for stories?
2. Compare top-k, top-p and min-p on a very peaked vs. a very flat distribution.
3. What happens to the distribution as $\tau \to 0$ and $\tau \to \infty$?
4. How does grammar-constrained decoding guarantee valid JSON?
5. Why might outputs differ between two calls at temperature 0?
