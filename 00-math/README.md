# 00 · Math Foundations

> You do not need a math degree to be a great AI engineer. You need a small, specific set of tools, understood deeply enough that equations in papers read like code.

## Why this module exists

Every concept later in this repo reduces to five kinds of math, plus one tool that ties linear algebra to dynamics (eigenvectors):

```mermaid
flowchart LR
    LA["Linear algebra<br/>vectors, matrices, projections"] --> E["Embeddings, attention,<br/>every layer of a transformer"]
    CA["Calculus & autodiff<br/>gradients, chain rule"] --> B["Backpropagation,<br/>training"]
    PR["Probability & statistics<br/>distributions, likelihood"] --> L["Language modeling objective,<br/>sampling, eval confidence"]
    IT["Information theory<br/>entropy, cross-entropy, KL"] --> X["Loss functions, perplexity,<br/>RLHF KL penalty, distillation"]
    OP["Optimization<br/>SGD, Adam, schedules"] --> T["How weights actually<br/>get updated"]
    EV["Eigenvectors & SVD<br/>spectra, PCA, low rank"] --> S["Training stability, LoRA,<br/>PCA of embeddings, RoPE"]
```

| Math | Where it shows up later |
|------|------------------------|
| Dot products & cosine similarity | Attention scores, embedding search in RAG |
| Matrix multiplication & shapes | Every layer; FLOP counting; GPU efficiency |
| Low-rank factorization (SVD) | LoRA, MLA, KV-cache compression |
| Eigenvalues & spectral radius | Maximum stable learning rate, vanishing/exploding gradients, SSM stability, PageRank, graph Laplacians |
| PCA | Visualizing and cleaning embeddings, finding concept directions in activations |
| Rotations / orthogonal matrices | RoPE positional encoding, Muon optimizer |
| Chain rule, Jacobians | Backprop, vanishing/exploding gradients |
| Chain rule of probability | Autoregressive generation: $p(x) = \prod_t p(x_t \mid x_{<t})$ |
| Maximum likelihood | Why cross-entropy is *the* LM loss |
| Softmax & temperature | Attention weights, sampling |
| Entropy, cross-entropy, perplexity | Training loss, model quality metric |
| KL divergence | RLHF/PPO/GRPO penalty, DPO derivation, distillation |
| Adam & learning-rate schedules | Every training run |
| Confidence intervals, bootstrap | Knowing whether an eval improvement is real |

## Reading order

1. [Linear Algebra](01-linear-algebra.md)
2. [Calculus & Automatic Differentiation](02-calculus-and-autodiff.md)
3. [Probability & Statistics](03-probability-and-statistics.md)
4. [Information Theory](04-information-theory.md)
5. [Optimization](05-optimization.md)
6. [Eigenvectors, Eigenvalues & the SVD](06-eigenvectors-and-the-svd.md): what eigenvectors are and how to compute them, the spectral theorem, the SVD and low-rank approximation, PCA, and where they show up in AI (learning-rate stability, vanishing gradients, LoRA, RoPE, graph Laplacians, PageRank, attention rank collapse)

## Hands-on

- [`code/01_micrograd.py`](../code/01_micrograd.py): builds reverse-mode autodiff from scratch. Read it alongside file 02.
- [`code/21_eigenvectors.py`](../code/21_eigenvectors.py): every example from file 06, from power iteration and PCA to the 2/λmax learning-rate limit and over-smoothing. Read it alongside file 06.

## Best external resources

- ⭐ [3Blue1Brown: Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra) and [Essence of Calculus](https://www.3blue1brown.com/topics/calculus): geometric intuition first.
- ⭐ [Mathematics for Machine Learning](https://mml-book.github.io/) (Deisenroth, Faisal, Ong): free; chapters 2–7 cover everything here.
- [The Matrix Calculus You Need for Deep Learning](https://arxiv.org/abs/1802.01528) (Parr & Howard, 2018)
- [Elements of Information Theory](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X) (Cover & Thomas): the reference text.
- Shannon, [A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) (1948): the paper that started information theory; still readable.
