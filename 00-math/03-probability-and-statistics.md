# Probability & Statistics

## 1. Intuition

A language model **is** a probability distribution over text. Training is fitting that distribution to data by maximum likelihood. Generating is sampling from it. Evaluating is asking whether a measured difference is real or noise. All three are probability.

## 2. Core objects

| Concept | Definition | In AI |
|---------|-----------|-------|
| Random variable $X$ | A quantity with uncertain value | The next token |
| Categorical distribution | $P(X = i) = p_i$, $\sum_i p_i = 1$ | Softmax output over a vocabulary of $V$ tokens |
| Bernoulli | $P(X=1)=p$ | Binary classifiers, guardrail "safe/unsafe" |
| Gaussian $\mathcal{N}(\mu,\sigma^2)$ | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/2\sigma^2}$ | Weight initialization, diffusion noise, VAEs |
| Expectation $\mathbb{E}[X]$ | $\sum_x x\,p(x)$ | Expected loss, expected reward in RL |
| Variance $\text{Var}[X]$ | $\mathbb{E}[(X-\mathbb{E}X)^2]$ | Gradient noise, initialization scale, eval error bars |

## 3. Conditional probability and the chain rule

```math
P(A \mid B) = \frac{P(A, B)}{P(B)}
```

The **chain rule of probability** factors any joint distribution into a product of conditionals:

```math
P(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1})
```

This is *exactly* what an autoregressive language model computes. No approximation is involved in the factorization; the only modeling choice is how to parameterize $P(x_t \mid x_{<t})$, which the transformer does.

```mermaid
flowchart LR
    A["P(The)"] --> B["P(cat | The)"] --> C["P(sat | The cat)"] --> D["P(on | The cat sat)"] --> E["..."]
```

## 4. Bayes' rule

```math
P(\theta \mid D) = \frac{P(D \mid \theta)\,P(\theta)}{P(D)} \qquad \text{posterior} \propto \text{likelihood} \times \text{prior}
```

Where it appears:
- **MAP estimation:** maximizing $\log P(D\mid\theta) + \log P(\theta)$ with a Gaussian prior $P(\theta) \propto e^{-\lambda\|\theta\|^2}$ gives L2 regularization (**weight decay**).
- **In-context learning** has been analyzed as implicit Bayesian inference over latent "tasks" ([Xie et al., 2021](https://arxiv.org/abs/2111.02080)).
- The **DPO** derivation inverts the optimal RLHF policy into a Bayes-like form ([05-training/05](../05-training/05-alignment-rlhf-dpo.md)).

## 5. Maximum likelihood → cross-entropy loss

Given data $D = \{x^{(1)}, \dots, x^{(N)}\}$ and a model $p_\theta$, maximum likelihood estimation (MLE) picks:

```math
\theta^* = \arg\max_\theta \prod_i p_\theta(x^{(i)}) = \arg\min_\theta \; -\frac{1}{N}\sum_i \log p_\theta(x^{(i)})
```

For a language model, plug in the chain rule:

```math
\mathcal{L}(\theta) = -\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})
```

This is the **negative log-likelihood**, which equals the **cross-entropy** between the data distribution and the model (see [04-information-theory](04-information-theory.md)). Every pretraining run in existence minimizes this.

## 6. Softmax, logits and temperature

The model outputs unnormalized scores (**logits**) $z_i$. Softmax converts them to a categorical distribution:

```math
p_i = \frac{\exp(z_i / \tau)}{\sum_j \exp(z_j / \tau)}
```

- $\tau \to 0$: distribution collapses onto the argmax (greedy decoding)
- $\tau = 1$: the model's actual learned distribution
- $\tau > 1$: flatter, more random

Sampling strategies (top-k, top-p, min-p) are covered in [03-llms/02](../03-llms/02-decoding-and-sampling.md).

## 7. Sampling and estimation

- **Law of large numbers:** sample averages converge to expectations. Mini-batch gradients are unbiased estimates of the full gradient, with variance ∝ 1/batch size.
- **Monte Carlo estimation:** estimate $\mathbb{E}_{x\sim p}[f(x)]$ by averaging $f$ over samples. RL for LLMs (PPO, GRPO) estimates expected reward from sampled completions.
- **Pass@k** (code/math evals): probability at least one of $k$ samples is correct. Unbiased estimator from $n \ge k$ samples with $c$ correct: $1 - \binom{n-c}{k}/\binom{n}{k}$ ([Chen et al., 2021](https://arxiv.org/abs/2107.03374)).

## 8. Statistics for evaluation (the part engineers skip, and shouldn't)

An eval score is a **sample mean** with noise. On a benchmark of $n$ questions with accuracy $\hat p$:

```math
\text{SE}(\hat p) = \sqrt{\frac{\hat p(1-\hat p)}{n}} \qquad \text{95\% CI} \approx \hat p \pm 1.96\,\text{SE}
```

Example: 500 questions, 80% accuracy → SE ≈ 1.8%, CI ≈ ±3.5%. **A 2-point improvement on a 500-question eval is not evidence of anything.**

Tools:
- **Paired comparisons:** when two models answer the *same* questions, analyze per-question differences. This cuts variance dramatically.
- **Bootstrap:** resample questions with replacement 1,000+ times, recompute the metric, and read off percentiles. This works for any metric.
- **Clustered standard errors:** when questions come in groups (several questions per document), treat the group as the unit.
- **Multiple comparisons:** testing 20 prompt variants guarantees one looks significant by chance.

See Anthropic, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (Miller, 2024), and [13-evaluation](../13-evaluation/).

## 9. Distributions you will meet later

- **Bradley–Terry model** for pairwise preferences: $P(a \succ b) = \sigma(r_a - r_b)$. This is the basis of reward models, DPO, and Elo-style leaderboards like Chatbot Arena.
- **Gaussian noise processes** for diffusion models ([04-foundation-models/02](../04-foundation-models/02-multimodal-models.md)).
- **Zipf's law**: token frequencies follow a power law, which matters for tokenizer design and long-tail knowledge.

## Key resources

- ⭐ [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 6
- Blitzstein & Hwang, [Introduction to Probability](https://projects.iq.harvard.edu/stat110) (Harvard Stat 110, free)
- ⭐ Miller, [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640) (2024)
- Chen et al., [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) (2021): pass@k estimator

## Check yourself

1. Write the chain-rule factorization of $P(x_1,\dots,x_T)$ and explain why it means autoregressive models make no independence assumption.
2. Show that minimizing negative log-likelihood is MLE.
3. What does temperature do to the softmax distribution mathematically?
4. Model A scores 71% and model B scores 73% on a 300-question eval. Is B better? What would you do to find out?
5. What is the Bradley–Terry model and where is it used in LLM training?
