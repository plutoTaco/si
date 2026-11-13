# The Language-Modeling Objective

## 1. Next-token prediction

Given a token sequence $x_1, \dots, x_T$, an autoregressive LM factorizes its probability exactly (chain rule of probability):

```math
P_\theta(x_1,\dots,x_T) = \prod_{t=1}^{T} P_\theta(x_t \mid x_{<t})
```

and is trained to minimize the average negative log-likelihood (cross-entropy):

```math
\mathcal{L}(\theta) = -\frac{1}{T}\sum_{t=1}^{T}\log P_\theta(x_t \mid x_{<t})
```

## 2. Teacher forcing: training on every position at once

During training the model always conditions on the **true** previous tokens, not its own predictions. With the causal mask ([02-transformers/03](../02-transformers/03-attention.md)), one forward pass over a sequence of length $T$ yields $T$ predictions and $T$ loss terms:

```
input :  [The] [cat] [sat] [on]  [the]
target:  [cat] [sat] [on]  [the] [mat]
           ↑     ↑     ↑     ↑     ↑
        each position predicts the next token, all in parallel
```

```python
logits = model(tokens[:, :-1])                       # (B, T-1, V)
loss = cross_entropy(logits.reshape(-1, V),
                     tokens[:, 1:].reshape(-1))      # shift targets by one
```

**Exposure bias:** at inference the model conditions on its *own* samples, which can drift away from the training distribution. Errors can compound. This is one reason post-training with on-policy methods (RL on the model's own outputs) helps.

## 3. Reading the loss

- Initial loss ≈ $\ln V$ (uniform guess): ≈ 11.8 nats for a 128K vocab.
- Good large models reach ~1.5–2.0 nats/token on web text. The remaining loss is mostly **irreducible entropy** of language (you can't predict a coin flip described in the text) plus capacity limits.
- **Perplexity** = $e^{\mathcal{L}}$. Use **bits-per-byte** to compare across tokenizers ([00-math/04](../00-math/04-information-theory.md)).
- Small loss differences matter enormously: going from 2.0 to 1.9 nats can correspond to large capability jumps on downstream tasks.

## 4. Why next-token prediction produces "understanding"

Predicting the next token well on diverse text *requires* modeling whatever generated the text:

| To predict... | The model must learn... |
|---------------|------------------------|
| `The capital of France is ___` | Facts |
| `She picked up the ball and threw ___` | Grammar, coreference |
| `def fib(n): ... return ___` | Program semantics |
| `Therefore, x = ___` (in a proof) | Mathematical reasoning |
| `"I'm fine," she said, wiping her tears. She was ___` | Theory of mind, subtext |

Ilya Sutskever's framing: compressing the data well forces the model to learn the underlying generative process. Empirically, linear probes find world-model-like representations: board states in Othello-playing models ([Li et al., 2022](https://arxiv.org/abs/2210.13382)), and space and time in LLMs ([Gurnee & Tegmark, 2023](https://arxiv.org/abs/2310.02207)).

**Limits of the objective:**
- It rewards *plausible* continuations, not *true* ones. This is the root of **hallucination**: when the model doesn't know, a confident-sounding guess is often the most likely continuation. Training and evaluation that reward guessing over abstaining reinforce this ([Kalai et al., 2025, "Why Language Models Hallucinate"](https://arxiv.org/abs/2509.04664)).
- It imitates the data, including its errors and biases.
- The model only learns what is (statistically) in the data; rare facts are learned poorly ("long-tail knowledge"; [Kandpal et al., 2022](https://arxiv.org/abs/2211.08411)).
- **The reversal curse**: training on "A is B" doesn't automatically teach "B is A" ([Berglund et al., 2023](https://arxiv.org/abs/2309.12288)).

## 5. Other pretraining objectives

| Objective | How | Used by |
|-----------|-----|---------|
| Causal LM (next token) | Predict $x_t$ from $x_{<t}$ | GPT family, all modern chat LLMs |
| Masked LM | Mask 15% of tokens, predict them from both sides | BERT, embedding/encoder models |
| Span corruption | Replace spans with sentinels, generate them | T5 |
| Fill-in-the-middle (FIM) | Move a middle span to the end: `prefix + suffix → middle` | Code models (code completion in editors) ([Bavarian et al., 2022](https://arxiv.org/abs/2207.14255)) |
| Multi-token prediction | Also predict $x_{t+2}, x_{t+3}, \dots$ | DeepSeek-V3, others |
| Diffusion / masked denoising | Iteratively unmask a whole sequence | Diffusion LMs (research/early products) |

## 6. Where knowledge lives

- **Parametric memory** (weights): broad, compressed, lossy, frozen at the training cutoff, hard to update or attribute.
- **Contextual memory** (prompt): precise, current, attributable, but limited by context length and cost.

This split is the reason RAG ([09-rag](../09-rag/)), tools and agents exist: they move information from "hope the weights remember" to "put it in the context."

## Key resources

- ⭐ Karpathy, [Let's build GPT: from scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- Bengio et al., [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) (2003)
- Radford et al., [Improving Language Understanding by Generative Pre-Training (GPT-1)](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) (2018)
- Kalai et al., [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664) (2025)
- Berglund et al., [The Reversal Curse](https://arxiv.org/abs/2309.12288) (2023)

## Check yourself

1. Why can a transformer compute the loss for all $T$ positions in a single forward pass?
2. What is the loss of a randomly initialized model with vocab size 100K?
3. Explain hallucination in terms of the training objective.
4. What is fill-in-the-middle and why do code models use it?
5. What is the difference between parametric and contextual knowledge, and what engineering patterns follow from it?
