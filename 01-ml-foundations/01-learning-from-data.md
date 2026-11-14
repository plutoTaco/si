# Learning from Data

## 1. What "learning" means

Machine learning replaces hand-written rules with a **parameterized function** $f_\theta$ whose parameters are fit to examples. Learning is optimization of an objective over data, *with the goal of doing well on data you have not seen*.

## 2. The three learning paradigms (and how LLMs use all three)

| Paradigm | Signal | Example | In LLMs |
|----------|--------|---------|---------|
| **Supervised** | Labeled pairs $(x, y)$ | Image → "cat" | Supervised fine-tuning (SFT) on (prompt, ideal response) |
| **Self-supervised** | Labels derived from the data itself | Predict a masked/next word | **Pretraining**: predict token $t$ from tokens $<t$ on trillions of tokens |
| **Reinforcement learning** ([deep dive](08-reinforcement-learning.md)) | Scalar reward for actions | Win/lose a game | RLHF, RL from verifiable rewards (reasoning models) |

```mermaid
flowchart LR
    SS["Self-supervised<br/>(pretraining)<br/>learn the world"] --> SL["Supervised<br/>(SFT)<br/>learn the format"] --> RL["Reinforcement<br/>(RLHF / RLVR)<br/>learn what works"]
```

Self-supervision is the breakthrough that made foundation models possible: the internet is an effectively unlimited supply of "free labels" because every next token is a label.

## 3. Loss functions

The loss turns "how wrong" into a number we can differentiate.

| Task | Loss | Formula |
|------|------|---------|
| Regression | Mean squared error | $\frac{1}{N}\sum (y - \hat y)^2$ |
| Classification / next-token | Cross-entropy | $-\log p_\theta(y \mid x)$ |
| Binary | Binary cross-entropy | $-[y\log p + (1-y)\log(1-p)]$ |
| Ranking / preference | Bradley–Terry / pairwise logistic | $-\log\sigma(r_\theta(x, y_w) - r_\theta(x, y_l))$ |
| Representation learning | Contrastive (InfoNCE) | see [00-math/04](../00-math/04-information-theory.md) |

Choosing a loss = choosing what "good" means. Many failures in AI systems (reward hacking, sycophancy) are cases of optimizing a loss that only approximates what you want. This is **Goodhart's law**: when a measure becomes a target, it ceases to be a good measure.

## 4. Generalization

What we actually want is low **expected** loss on new data from the same distribution:

```math
R(\theta) = \mathbb{E}_{(x,y)\sim \mathcal{D}}\big[\ell(f_\theta(x), y)\big]
```

We can only measure the **empirical** loss on a finite sample. The gap between the two is the **generalization gap**.

### Bias–variance (classical view)

- **Underfitting (high bias):** model too simple; both training and test loss are high.
- **Overfitting (high variance):** model memorizes noise; training loss low, test loss high.

### The modern view

Large neural networks break the classical U-curve: they can perfectly fit (even random) training data yet still generalize ([Zhang et al., 2016](https://arxiv.org/abs/1611.03530)). Test error can show **double descent** as model size grows ([Nakkiran et al., 2019](https://arxiv.org/abs/1912.02292)). LLM pretraining typically sees each token only ~once, so it operates in an *underfitting* regime where bigger models and more data help predictably (the **scaling laws** of [03-llms/03](../03-llms/03-scaling-laws.md)). Overfitting comes back in fine-tuning, where datasets are small and epochs are many.

**Grokking:** on small algorithmic tasks, networks can suddenly generalize long after they've memorized the training set ([Power et al., 2022](https://arxiv.org/abs/2201.02177)). This is a reminder that training dynamics matter, not just final loss.

## 5. Data splits and leakage

```mermaid
flowchart LR
    ALL["All data"] --> TR["Train<br/>fit parameters"]
    ALL --> VA["Validation / dev<br/>choose hyperparameters,<br/>early stopping"]
    ALL --> TE["Test<br/>touch once,<br/>report honestly"]
```

- **Leakage** (test data influencing training) is the most common way to fool yourself. For LLMs this is **benchmark contamination**: test questions present in web-scraped pretraining data. See [13-evaluation/01](../13-evaluation/01-benchmarks.md).
- **Distribution shift**: production inputs differ from training/eval data. Your eval set should be sampled from real usage whenever possible.

## 6. Regularization

Techniques that reduce overfitting:
- **Weight decay** (L2 penalty / AdamW decay): prefer small weights
- **Dropout**: randomly zero activations during training ([Srivastava et al., 2014](https://jmlr.org/papers/v15/srivastava14a.html)). It is largely *not* used in modern LLM pretraining (single epoch, huge data) but is still used in fine-tuning and smaller models.
- **Early stopping**: stop when validation loss stops improving
- **Data augmentation / more data**: usually the best regularizer of all

## 7. Features → representations

Classical ML relied on **hand-engineered features**. Deep learning learns **representations**: each layer transforms its input into a space where the task is easier. The final hidden state of an LLM is a representation of "everything relevant about the context for predicting what comes next." It is useful far beyond next-token prediction, which is why we can extract embeddings, probe for concepts, and fine-tune for new tasks.

## 8. In practice

- Start by **looking at your data**. Most model problems are data problems.
- Establish a **dumb baseline** first (majority class, keyword match, a prompted off-the-shelf model). Many "ML problems" are solved by the baseline.
- Plot **training and validation loss together**. The shape of the two curves tells you whether you are under- or overfitting.
- For LLM applications, "training data" is often your **prompt and retrieved context**, and "overfitting" looks like a prompt tuned to five examples that breaks on the sixth. The same discipline applies; see [13-evaluation](../13-evaluation/).

## Key resources

- ⭐ Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), ch. 1–2, 8
- Zhang et al., [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530) (2016)
- Nakkiran et al., [Deep Double Descent](https://arxiv.org/abs/1912.02292) (2019)
- Power et al., [Grokking](https://arxiv.org/abs/2201.02177) (2022)
- Domingos, [A Few Useful Things to Know About Machine Learning](https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf) (2012)

## Check yourself

1. Why is next-token prediction "self-supervised" and why was that crucial for scaling?
2. Your training loss keeps falling while validation loss rises. What is happening, and what are three things you can do?
3. Why does LLM pretraining rarely overfit, while fine-tuning often does?
4. Give an example of Goodhart's law in an LLM product.
5. What is benchmark contamination and how would you detect it?
