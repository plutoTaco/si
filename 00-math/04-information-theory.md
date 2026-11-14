# Information Theory

## 1. Intuition

Information theory measures **surprise**. A good language model is one that is rarely surprised by real text. Prediction and compression are the same problem: a model that predicts text well can compress it well, and vice versa. This is the deepest single idea behind why next-token prediction produces capable models.

## 2. Information content (surprisal)

The information in an event with probability $p$:

```math
I(x) = -\log_2 p(x) \;\text{bits}
```

A certain event ($p=1$) carries 0 bits. A 1-in-1024 event carries 10 bits. Natural log gives **nats**; deep learning frameworks use nats.

## 3. Entropy

The **expected** surprisal of a distribution:

```math
H(p) = -\sum_x p(x)\log p(x)
```

- Maximal for the uniform distribution: $H = \log V$ for $V$ outcomes
- Zero for a deterministic distribution
- Lower bound on the average code length for lossless compression (Shannon's source coding theorem)

In LLMs, the entropy of the next-token distribution measures **how uncertain the model is** at that position. Low-entropy positions are "forced" tokens (closing brackets); high-entropy positions are "decision" tokens. Recent RL-for-reasoning work finds that learning concentrates on a small fraction of high-entropy "forking" tokens ([Wang et al., 2025](https://arxiv.org/abs/2506.01939)).

## 4. Cross-entropy

The average surprisal when reality follows $p$ but you predict with $q$:

```math
H(p, q) = -\sum_x p(x)\log q(x)
```

For a training set, $p$ is the empirical one-hot distribution of the actual next token, so cross-entropy reduces to $-\log q(x_{\text{true}})$: **exactly the LM loss** from [03-probability](03-probability-and-statistics.md).

## 5. KL divergence

How many *extra* nats you pay for using $q$ instead of the true $p$:

```math
D_{\mathrm{KL}}(p \,\|\, q) = \sum_x p(x)\log\frac{p(x)}{q(x)} = H(p,q) - H(p) \;\ge 0
```

Because $H(p)$ of the data is a constant, **minimizing cross-entropy = minimizing KL from data to model.**

KL is **not symmetric**, and the direction matters:

| | Forward KL $D_{\mathrm{KL}}(p\|q)$ | Reverse KL $D_{\mathrm{KL}}(q\|p)$ |
|---|---|---|
| Penalizes | $q$ being small where $p$ is large | $q$ putting mass where $p$ is small |
| Behavior | **Mode-covering** (spread out to cover all of $p$) | **Mode-seeking** (lock onto one mode of $p$) |
| Where | MLE pretraining, standard distillation | RL fine-tuning objectives, variational inference, some on-policy distillation |

### KL in RLHF

Post-training maximizes reward while staying close to a reference model:

```math
\max_{\pi_\theta}\; \mathbb{E}_{x, y\sim\pi_\theta}\big[r(x,y)\big] - \beta\, D_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)
```

The KL term prevents **reward hacking** (drifting into weird text that fools the reward model) and preserves the base model's knowledge. The closed-form solution of this objective is what DPO exploits ([05-training/05](../05-training/05-alignment-rlhf-dpo.md)).

## 6. Perplexity

```math
\text{PPL} = \exp\!\Big(-\frac{1}{T}\sum_t \log p(x_t\mid x_{<t})\Big) = e^{\text{cross-entropy}}
```

Interpretation: the model is as uncertain as if it were choosing uniformly among PPL tokens at each step. A loss of 2.0 nats ≈ PPL 7.4.

**Caveat:** perplexity depends on the tokenizer. Compare models with different tokenizers using **bits per byte** (BPB): total nats of the text ÷ (number of UTF-8 bytes × ln 2).

## 7. Prediction = compression

An arithmetic coder driven by a model's next-token probabilities compresses text to about $-\log_2 p(\text{text})$ bits. Therefore:

- Lower LM loss ⇔ better compression of the training distribution
- DeepMind showed LLMs are strong general-purpose compressors, even for images and audio ([Delétang et al., 2023, "Language Modeling Is Compression"](https://arxiv.org/abs/2309.10668))
- The intuition many researchers hold: to compress the internet well, a model must model the *processes that generated it*: grammar, facts, reasoning, people.

## 8. Mutual information and contrastive learning

```math
I(X;Y) = D_{\mathrm{KL}}\big(p(x,y)\,\|\,p(x)p(y)\big)
```

How much knowing $Y$ tells you about $X$. **Contrastive losses** like InfoNCE (used by CLIP and most embedding models) maximize a lower bound on mutual information between paired views:

```math
\mathcal{L}_{\text{InfoNCE}} = -\log\frac{\exp(\text{sim}(x, y^+)/\tau)}{\sum_{j}\exp(\text{sim}(x, y_j)/\tau)}
```

This is cross-entropy where the "classes" are the other items in the batch. See [04-foundation-models/03](../04-foundation-models/03-embedding-models.md).

## 9. Distillation

Train a student $q$ to match a teacher's full distribution $p$ (soft labels), not just the argmax:

```math
\mathcal{L}_{\text{KD}} = \tau^2\, D_{\mathrm{KL}}\big(p_{\text{teacher}}^{(\tau)} \,\|\, q_{\text{student}}^{(\tau)}\big)
```

Soft labels carry "dark knowledge" about which wrong answers are *almost* right ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)). See [05-training/08](../05-training/08-knowledge-distillation.md), which also explains why the direction of the KL matters for small students.

## Key resources

- ⭐ Shannon, [A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) (1948)
- ⭐ Delétang et al., [Language Modeling Is Compression](https://arxiv.org/abs/2309.10668) (2023)
- Cover & Thomas, *Elements of Information Theory*, ch. 2
- Colah, [Visual Information Theory](https://colah.github.io/posts/2015-09-Visual-Information/): best visual intro
- Hinton, Vinyals & Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) (2015)

## Check yourself

1. Why is minimizing cross-entropy equivalent to minimizing KL divergence from the data distribution?
2. A model has loss 1.5 nats/token. What is its perplexity?
3. Why can't you compare perplexities across models with different tokenizers, and what do you use instead?
4. In RLHF, what goes wrong if $\beta$ (the KL coefficient) is set to 0? To a very large value?
5. Explain mode-covering vs mode-seeking behavior of forward vs reverse KL.
