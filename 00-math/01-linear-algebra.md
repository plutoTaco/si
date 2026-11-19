# Linear Algebra for Deep Learning

## 1. Intuition

A neural network is mostly a long chain of **matrix multiplications** with simple nonlinear functions in between. Words become **vectors**, layers are **linear maps** between vector spaces, and "similarity" is a **dot product**. If you can track tensor *shapes*, you can read almost any model.

## 2. Vectors and the dot product

A vector $\mathbf{x} \in \mathbb{R}^d$ is a list of $d$ numbers. In AI it is usually a point in a learned "meaning space" (an *embedding*).

```math
\mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^{d} a_i b_i = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta
```

- Large positive → vectors point the same way (similar)
- ≈ 0 → orthogonal (unrelated)
- Negative → opposite

**Cosine similarity** normalizes out length: $\cos\theta = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\|\mathbf{b}\|}$. This is the standard metric for embedding search in RAG ([09-rag](../09-rag/)).

**Norms:** $\|\mathbf{x}\|_2 = \sqrt{\sum x_i^2}$ (length), $\|\mathbf{x}\|_1 = \sum |x_i|$. RMSNorm divides by the root-mean-square $\sqrt{\tfrac{1}{d}\sum x_i^2}$.

> **Where it matters:** attention computes $\mathbf{q}\cdot\mathbf{k}$ for every query–key pair. That is the literal meaning of "how much should token *i* attend to token *j*".

## 3. Matrices as linear maps

A matrix $W \in \mathbb{R}^{m \times n}$ maps vectors from $\mathbb{R}^n$ to $\mathbb{R}^m$: $\mathbf{y} = W\mathbf{x}$. Geometrically it rotates, scales, shears and projects space.

A **linear layer** is $\mathbf{y} = W\mathbf{x} + \mathbf{b}$. In code (row-vector convention used by PyTorch): `y = x @ W.T + b`.

### Matrix multiplication and shapes

```math
(A B)_{ij} = \sum_k A_{ik} B_{kj}, \qquad A \in \mathbb{R}^{m\times k},\; B \in \mathbb{R}^{k\times n} \Rightarrow AB \in \mathbb{R}^{m\times n}
```

The inner dimensions must match; the outer dimensions survive. **Cost:** $m \cdot n \cdot k$ multiply-adds ≈ $2mnk$ FLOPs. This one formula is the basis of all compute estimates in [02-transformers/05](../02-transformers/05-transformer-arithmetic.md).

### Batched tensors

Deep learning uses higher-rank tensors. The canonical transformer activation is:

```
x : (B, T, C)      B = batch size, T = sequence length (tokens), C = model width (d_model)
```

A linear layer `W : (C, 4C)` applied to `x` acts on the last dimension only:

```
(B, T, C) @ (C, 4C) → (B, T, 4C)
```

Attention scores for multi-head attention:

```
Q : (B, H, T, d_head)
K : (B, H, T, d_head)
Q @ K.transpose(-2, -1) : (B, H, T, T)     ← one score per (query token, key token) pair, per head
```

**Broadcasting:** when shapes differ, dimensions of size 1 are stretched. Adding a bias `(C,)` to `(B, T, C)` adds it to every token. Adding a causal mask `(T, T)` to scores `(B, H, T, T)` applies it to every batch and head.

## 4. Transpose, inverse, orthogonality

- **Transpose** $A^\top$ swaps rows and columns. $(AB)^\top = B^\top A^\top$. Backprop through $Y = XW$ gives $\partial L/\partial W = X^\top (\partial L / \partial Y)$; see [02](02-calculus-and-autodiff.md).
- **Orthogonal matrix** $Q^\top Q = I$: preserves lengths and angles (a pure rotation/reflection).
  - **RoPE** encodes position by *rotating* query/key vectors by a position-dependent angle, so $\mathbf{q}_m \cdot \mathbf{k}_n$ depends only on $m-n$. See [02-transformers/02](../02-transformers/02-embeddings-and-positions.md).
  - The **Muon** optimizer orthogonalizes the update matrix. See [05-optimization](05-optimization.md).
- **Inverse** $A^{-1}$ rarely appears explicitly in deep learning (too expensive and unstable), but appears in theory (e.g., closed-form linear regression $W = (X^\top X)^{-1} X^\top Y$).

## 5. Rank and low-rank structure

The **rank** of a matrix is the number of linearly independent directions it uses. A $d\times d$ matrix of rank $r \ll d$ can be written as a product of two thin matrices:

```math
W \approx B A, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times d}
```

Parameters drop from $d^2$ to $2dr$. For $d = 4096, r = 16$: 16.8M → 131K (a 128× reduction).

```mermaid
flowchart LR
    X["x (d)"] --> A["A: d → r<br/>(down-projection)"] --> Z["z (r)"] --> B["B: r → d<br/>(up-projection)"] --> Y["Δy (d)"]
```

This single idea powers:
- **LoRA**: learn a low-rank *update* $\Delta W = BA$ instead of the full $W$ ([05-training/04](../05-training/04-fine-tuning-and-peft.md))
- **Multi-head Latent Attention (MLA)**: compress keys/values into a low-rank latent to shrink the KV cache ([02-transformers/06](../02-transformers/06-architecture-variants.md))
- **Bottleneck layers, adapters, embedding factorization**

### Singular Value Decomposition (SVD)

Every matrix factors as $W = U \Sigma V^\top$ (orthogonal $U, V$; diagonal $\Sigma$ of non-negative singular values $\sigma_1 \ge \sigma_2 \ge \dots$). Keeping the top-$r$ singular values gives the **best rank-$r$ approximation** (Eckart–Young theorem). If a weight matrix's singular values decay fast, it is "effectively low-rank" and compressible. Geometry, PCA and worked numbers: [06, section 7](06-eigenvectors-and-the-svd.md#7-the-svd-eigenvectors-for-every-matrix).

## 6. Eigenvalues (just enough)

$A\mathbf{v} = \lambda \mathbf{v}$: $\mathbf{v}$ is a direction that $A$ only stretches. Why care:
- **Repeated multiplication** by a matrix (as in an RNN unrolled over time, or a deep network without residuals) blows up if the largest $|\lambda| > 1$ and vanishes if $< 1$. This is the linear-algebra root of **exploding/vanishing gradients** ([01-ml-foundations/04](../01-ml-foundations/04-sequence-models.md)).
- The **Hessian**'s eigenvalues describe the curvature of the loss surface; the largest one bounds the stable learning rate for gradient descent ($\eta < 2/\lambda_{\max}$).

For the full treatment (geometry, computing them, the spectral theorem, the SVD, PCA, and seven places eigenvectors show up in AI, from learning-rate stability and RoPE to graph Laplacians and attention rank collapse), see [06 · Eigenvectors, Eigenvalues & the SVD](06-eigenvectors-and-the-svd.md).

## 7. Projections: the heart of attention

Attention projects the same input $X \in \mathbb{R}^{T \times C}$ into three different spaces:

```math
Q = X W_Q,\quad K = X W_K,\quad V = X W_V
```

Each projection is a learned "view" of the token: *what am I looking for* (Q), *what do I contain* (K), *what do I hand over if selected* (V). Then:

```math
\text{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
```

Everything in that formula is linear algebra except the softmax. Details in [02-transformers/03](../02-transformers/03-attention.md).

## 8. In practice

- **Think in shapes.** Write the shape next to every tensor in comments. Most bugs are shape bugs.
- **GPU efficiency = big matmuls.** Accelerators are fastest on large, dense matrix multiplies with dimensions that are multiples of 64/128. That is why model widths are numbers like 4096 and why vocab sizes get padded.
- **`einsum`** notation makes contractions explicit: `torch.einsum("bhtd,bhsd->bhts", q, k)` is the attention-score matmul.

## Key resources

- ⭐ [3Blue1Brown: Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra)
- ⭐ [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 2–4
- Gilbert Strang, [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/)
- Strang, [Linear Algebra and Learning from Data](https://math.mit.edu/~gs/learningfromdata/) (2019): written for ML

## Check yourself

1. What is the shape of `(B, T, C) @ (C, V)` and what does it represent in an LLM? *(Logits over the vocabulary for every position.)*
2. How many FLOPs does multiplying a `(T, C)` matrix by a `(C, C)` matrix cost?
3. Why does a rank-16 update to a 4096×4096 matrix need only ~131K parameters?
4. Why is cosine similarity preferred over raw dot product for comparing document embeddings?
5. Why would repeated multiplication by the same matrix cause gradients to explode or vanish?
