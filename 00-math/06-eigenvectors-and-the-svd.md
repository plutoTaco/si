# Eigenvectors, Eigenvalues & the SVD

> Most vectors change direction when you multiply them by a matrix. A few special directions don't: the matrix only stretches them. Those are the **eigenvectors**, and the stretch factors are the **eigenvalues**. They tell you what a matrix *does* when applied over and over, which is exactly what training (repeated gradient steps), deep networks (repeated layers) and recurrent models (repeated time steps) do. The **singular value decomposition** extends the same idea to every matrix and underlies PCA, LoRA and model compression.

Run alongside: [`code/21_eigenvectors.py`](../code/21_eigenvectors.py). It runs every example in this chapter in under a second.

## 1. The idea: directions a matrix only stretches

A nonzero vector $\mathbf{v}$ is an **eigenvector** of a square matrix $A$, with **eigenvalue** $\lambda$, if

```math
A\mathbf{v} = \lambda\,\mathbf{v}
```

Multiplying by $A$ leaves $\mathbf{v}$ on its own line through the origin and scales it by $\lambda$. A negative $\lambda$ flips it; $\lambda = 0$ crushes it; $\lvert\lambda\rvert < 1$ shrinks it.

![A 2×2 matrix acting on unit vectors: eigenvectors keep their direction](images/eigenvectors.svg)

For $A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$:

- $\mathbf{v}_1 = \tfrac{1}{\sqrt2}(1, 1)$ is stretched by $\lambda_1 = 3$.
- $\mathbf{v}_2 = \tfrac{1}{\sqrt2}(-1, 1)$ is left alone ($\lambda_2 = 1$).
- An ordinary vector such as $(1, 0)$ becomes $(2, 1)$, turned by 26.6°.

The unit circle becomes an ellipse whose axes are the eigenvectors.

**Why this is useful:** write any vector as a mix of eigenvectors, $\mathbf{x} = c_1\mathbf{v}_1 + c_2\mathbf{v}_2$. Then $A$ acts on each part independently, $A\mathbf{x} = 3c_1\mathbf{v}_1 + 1\cdot c_2\mathbf{v}_2$. In the eigenvector basis, a matrix is just a list of numbers to multiply by.

## 2. Finding them by hand

$A\mathbf{v} = \lambda\mathbf{v}$ means $(A - \lambda I)\mathbf{v} = \mathbf{0}$ has a nonzero solution, which happens exactly when the matrix is singular:

```math
\det(A - \lambda I) = 0 \qquad\text{(the characteristic polynomial)}
```

For a 2×2 matrix this is the quadratic $\lambda^2 - \operatorname{tr}(A)\,\lambda + \det(A) = 0$, which gives a shortcut ([3Blue1Brown, ch. 15](https://www.youtube.com/watch?v=e50Bj7jn9IQ)):

```math
\lambda = m \pm \sqrt{m^2 - p}, \qquad m = \tfrac12\operatorname{tr}(A) \;(\text{mean of the diagonal}), \quad p = \det(A)
```

For the matrix above: $m = 2$, $p = 3$, so $\lambda = 2 \pm 1 = 3$ and $1$. Two facts hold for every square matrix and make good sanity checks:

```math
\sum_i \lambda_i = \operatorname{tr}(A), \qquad \prod_i \lambda_i = \det(A)
```

Then each eigenvector comes from solving $(A - \lambda I)\mathbf{v} = \mathbf{0}$. By hand this only works for tiny matrices; [section 6](#6-computing-eigenvectors-in-practice) covers how computers do it.

## 3. A gallery of special matrices

| Matrix | What it does | Eigenvalues | Eigenvectors |
|--------|--------------|-------------|--------------|
| $\operatorname{diag}(2, 0.5)$ | Stretches $x$, shrinks $y$ | $2,\ 0.5$ | The axes |
| Rotation by 90° | Turns every vector | $\pm i$ (complex) | No real direction survives |
| Shear $\begin{bmatrix}1&1\\0&1\end{bmatrix}$ | Slides rows sideways | $1, 1$ (repeated) | Only one: not diagonalizable |
| Projection onto the $x$-axis | Keeps $x$, deletes $y$ | $1,\ 0$ | Kept direction, crushed direction |
| Reflection across $y = x$ | Mirrors | $+1,\ -1$ | The mirror line and its perpendicular |
| Rotation by $\theta$ | Turns by $\theta$ | $e^{\pm i\theta}$, $\lvert\lambda\rvert = 1$ | Complex; lengths are preserved |

Complex eigenvalues mean rotation: their angle is the rotation angle and their magnitude is the stretch. That is the key to RoPE ([section 9.4](#94-rotations-and-rope)).

## 4. Eigendecomposition: matrix powers become number powers

If an $n\times n$ matrix has $n$ independent eigenvectors (columns of $V$), it factors as

```math
A = V\,\Lambda\,V^{-1}, \qquad \Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_n)
```

and then powers only touch the eigenvalues:

```math
A^k = V\,\Lambda^k\,V^{-1}, \qquad e^{At} = V\,e^{\Lambda t}\,V^{-1}
```

**Example: Fibonacci.** $\begin{bmatrix} F_{n+1} \\ F_n \end{bmatrix} = \begin{bmatrix} 1 & 1 \\ 1 & 0 \end{bmatrix}^n \begin{bmatrix} 1 \\ 0 \end{bmatrix}$. The eigenvalues are the golden ratio $\varphi \approx 1.618$ and $1 - \varphi \approx -0.618$, so $F_n = (\varphi^n - (1-\varphi)^n)/\sqrt5$. `code/21` gets $F_{50} = 12{,}586{,}269{,}025$ exactly from the eigendecomposition.

**The lesson that runs through all of deep learning:** applying a matrix many times amplifies the direction with the largest $\lvert\lambda\rvert$ and erases the rest. If that largest $\lvert\lambda\rvert$ is above 1, things explode; below 1, they vanish ([section 9.2](#92-depth-and-time-the-spectral-radius)).

## 5. Symmetric matrices: the spectral theorem

Most matrices in ML are **symmetric** ($S = S^\top$): covariance matrices, Hessians, Gram matrices $X^\top X$, kernel matrices, graph Laplacians. For these, the **spectral theorem** guarantees the best possible case:

```math
S = Q\,\Lambda\,Q^\top, \qquad Q^\top Q = I, \qquad \lambda_i \in \mathbb{R}
```

All eigenvalues are real, and the eigenvectors can be chosen orthonormal, so $Q^{-1} = Q^\top$. Geometrically, a symmetric matrix is a rotation into the eigenvector axes, a stretch along each axis, and a rotation back.

**Quadratic forms and definiteness.** $\mathbf{x}^\top S\mathbf{x}$ is a bowl, a dome or a saddle depending on the signs of the eigenvalues. On unit vectors it is bounded by the extreme eigenvalues (the **Rayleigh quotient**):

```math
\lambda_{\min} \le \frac{\mathbf{x}^\top S\,\mathbf{x}}{\mathbf{x}^\top\mathbf{x}} \le \lambda_{\max}
```

```mermaid
flowchart LR
    H["Hessian eigenvalues<br/>at a critical point"] --> P["all > 0<br/>positive definite"] --> MIN["local minimum<br/>(a bowl)"]
    H --> N["all < 0<br/>negative definite"] --> MAX["local maximum"]
    H --> MIX["mixed signs<br/>indefinite"] --> SAD["saddle point<br/>(most critical points in deep nets)"]
    H --> Z["some ≈ 0<br/>semidefinite"] --> FLAT["flat directions<br/>(very common in deep nets)"]
```

A covariance matrix is always **positive semidefinite** (all $\lambda \ge 0$), since $\mathbf{x}^\top C\mathbf{x}$ is the variance of the data along $\mathbf{x}$.

## 6. Computing eigenvectors in practice

**Power iteration** is the simplest method and the idea behind the others: start with a random vector, multiply by $A$, normalize, repeat. The component along the top eigenvector grows $\lvert\lambda_1/\lambda_2\rvert$ times faster than the next one, so the vector swings onto $\mathbf{v}_1$.

![Power iteration converging to the top eigenvector](images/power-iteration.svg)

```math
\mathbf{x}_{k+1} = \frac{A\mathbf{x}_k}{\lVert A\mathbf{x}_k\rVert}, \qquad \text{error} \propto \left\lvert\frac{\lambda_2}{\lambda_1}\right\rvert^k, \qquad \lambda_1 \approx \mathbf{x}_k^\top A\,\mathbf{x}_k
```

In `code/21`, with eigenvalues 5, 3, 1 and 0.5, the angle error falls by 0.6 per step (51° → 0.26° after 10 steps → 0.00001° after 30), and the Rayleigh-quotient estimate of $\lambda_1$ converges twice as fast. Power iteration needs only matrix–vector products, so it works even when the matrix is never formed, such as a neural network's Hessian ([section 9.1](#91-training-stability-the-hessian)) or Google's web graph ([section 9.6](#96-markov-chains-pagerank-and-attention)).

| Method | Finds | Cost | Used for |
|--------|-------|------|----------|
| Power iteration | The top eigenpair | One mat-vec per step | PageRank, Hessian $\lambda_{\max}$, spectral norm |
| Inverse / shifted iteration | The eigenvalue nearest a chosen shift | One linear solve per step | Refining one eigenpair |
| QR algorithm | All eigenpairs | $O(n^3)$ | What `numpy`/LAPACK do for dense matrices |
| Lanczos / Arnoldi | A few extreme eigenpairs | Mat-vecs only | Large sparse matrices; Hessian spectra (`scipy.sparse.linalg.eigsh`) |
| Randomized SVD | The top singular triplets | A few passes over the matrix | Fast low-rank approximation (`torch.svd_lowrank`) |

**API cheat sheet** (NumPy and PyTorch have matching names under `linalg`):

| Call | Use when | Returns |
|------|----------|---------|
| `np.linalg.eigh(S)` / `torch.linalg.eigh` | $S$ is symmetric (or Hermitian) | Real eigenvalues **ascending**, orthonormal eigenvectors |
| `np.linalg.eigvalsh(S)` | You only need eigenvalues of a symmetric matrix | Faster than `eigh` |
| `np.linalg.eig(A)` / `torch.linalg.eig` | General square matrix | Possibly **complex** values and vectors, unordered |
| `np.linalg.svd(M)` / `torch.linalg.svd` | Any matrix | $U$, singular values **descending**, $V^\top$ |
| `torch.linalg.matrix_norm(W, ord=2)` | Spectral norm only | $\sigma_1$ |

Pitfalls: an eigenvector's sign (or, for repeated eigenvalues, its whole basis) is arbitrary, so don't compare eigenvectors across runs without aligning them. Gradients through `eigh` and `svd` blow up when eigenvalues or singular values nearly coincide. And use `eigh` whenever the matrix is symmetric, because it is faster and always returns real numbers.

## 7. The SVD: eigenvectors for every matrix

Eigenvectors only exist for square matrices and can be complex or non-orthogonal. The **singular value decomposition** works for *any* $m \times n$ matrix and is always real and orthogonal:

```math
M = U\,\Sigma\,V^\top = \sum_i \sigma_i\,\mathbf{u}_i\mathbf{v}_i^\top, \qquad \sigma_1 \ge \sigma_2 \ge \dots \ge 0
```

Every matrix is a rotation ($V^\top$), then a stretch along the axes ($\Sigma$), then another rotation ($U$):

![The SVD as rotate, stretch, rotate](images/svd-geometry.svg)

The SVD *is* an eigendecomposition in disguise: $M^\top M = V\Sigma^2V^\top$ and $MM^\top = U\Sigma^2U^\top$. So the singular values are the square roots of the eigenvalues of $M^\top M$ (checked in `code/21`).

| | Eigendecomposition $A = V\Lambda V^{-1}$ | SVD $M = U\Sigma V^\top$ |
|---|---|---|
| Works for | Square matrices with enough eigenvectors | Every matrix |
| Values | Can be negative or complex | Always real and $\ge 0$ |
| Vectors | Generally not orthogonal | Always orthonormal |
| Answers | What happens when you apply $A$ **repeatedly** | How much $M$ stretches **once**, in each direction |
| Same thing when | $A$ is symmetric positive semidefinite | |

Quantities that come straight from the singular values:

- **Rank** = the number of nonzero $\sigma_i$.
- **Spectral norm** $\lVert M\rVert_2 = \sigma_1$: the most $M$ can stretch any vector. This is the layer's Lipschitz constant.
- **Condition number** $\kappa = \sigma_1/\sigma_n$: how much $M$ distorts shapes. Large $\kappa$ means numerical trouble and slow optimization.
- **Pseudo-inverse** $M^+ = V\Sigma^{+}U^\top$: least-squares solutions.

### Low-rank approximation (Eckart–Young)

Keeping only the top $r$ terms, $M_r = \sum_{i\le r}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$, gives the **best possible** rank-$r$ approximation, with error exactly $\sqrt{\sum_{i>r}\sigma_i^2}$ (Frobenius norm). On a 256×256 matrix with a decaying spectrum, `code/21` finds:

| Rank $r$ | Parameters $r(m+n)$ | Share of $m\cdot n$ | Truncated-SVD error | A random rank-$r$ basis |
|---------:|--------------------:|--------------------:|--------------------:|------------------------:|
| 1 | 512 | 0.8% | 0.840 | 1.305 |
| 4 | 2,048 | 3.1% | 0.530 | 1.290 |
| 16 | 8,192 | 12.5% | 0.338 | 1.277 |
| 64 | 32,768 | 50.0% | 0.205 | 1.137 |

The SVD error matches the Eckart–Young bound to machine precision. This is the math behind LoRA, SVD-based compression and Multi-head Latent Attention ([01-linear-algebra, section 5](01-linear-algebra.md#5-rank-and-low-rank-structure)).

## 8. PCA: eigenvectors of the covariance matrix

**Principal component analysis** finds the directions along which data varies most. They are the eigenvectors of the covariance matrix $C = \tfrac{1}{n-1}X_c^\top X_c$ (with $X_c$ the mean-centered data), and each eigenvalue is the variance along its direction.

![PCA: principal axes of a 2-D point cloud](images/pca.svg)

1. Center the data: $X_c = X - \bar{\mathbf{x}}$.
2. Eigendecompose $C = W\Lambda W^\top$, or equivalently take the SVD $X_c = U\Sigma V^\top$, so $W = V$ and $\lambda_i = \sigma_i^2/(n-1)$. The SVD route is more accurate and is what libraries use.
3. Keep the top $k$ components: $Z = X_c W_k$. The **explained variance ratio** of component $i$ is $\lambda_i / \sum_j \lambda_j$.

In `code/21`, 3-D data with true variances 9, 1 and 0.04 gives covariance eigenvalues 9.12, 1.00 and 0.04, i.e. 90%, 10% and 0.4% of the variance. Dropping the third component costs a reconstruction error of exactly the dropped eigenvalue.

PCA in AI work: visualizing embeddings and activations; compressing features; **whitening** (rotating to the eigenbasis and dividing by $\sqrt{\lambda}$); cleaning embeddings by removing dominant directions ([section 9.7](#97-embeddings-and-interpretability)); and finding concept directions in activations for interpretability and steering ([12/05](../12-guardrails-and-safety/05-abliteration.md)).

## 9. Where eigenvectors show up in AI

```mermaid
flowchart LR
    E["Eigenvalues and<br/>singular values"] --> T["Training stability<br/>Hessian λmax sets max learning rate,<br/>condition number sets speed"]
    E --> D["Depth and time<br/>spectral radius: vanish or explode<br/>(RNNs, SSMs, initialization)"]
    E --> R["Low rank<br/>LoRA, compression, MLA,<br/>spectral normalization, Muon"]
    E --> ROT["Rotations<br/>RoPE: eigenvalues on the unit circle"]
    E --> G["Graphs<br/>Laplacian: communities, GCNs,<br/>over-smoothing"]
    E --> M["Markov chains<br/>PageRank, attention rank collapse"]
    E --> I["Representations<br/>PCA of embeddings and activations,<br/>interpretability"]
```

### 9.1 Training stability: the Hessian

Near a point, the loss looks like a quadratic bowl $\tfrac12\mathbf{x}^\top H\mathbf{x}$, where $H$ is the **Hessian** (the matrix of second derivatives). Along an eigenvector of $H$ with eigenvalue $\lambda$, one gradient-descent step with learning rate $\eta$ multiplies the error by $(1 - \eta\lambda)$:

```math
e_{k+1} = (1 - \eta\lambda)\,e_k \quad\Longrightarrow\quad \text{stable iff } \lvert 1 - \eta\lambda\rvert < 1 \iff \eta < \frac{2}{\lambda_{\max}}
```

![Spectral radius, the stable learning-rate range and error trajectories](images/eigen-dynamics.svg)

- **The largest eigenvalue sets the largest learning rate.** In `code/21`, on a least-squares problem, $\lambda_{\max} = 9.505$ is found by power iteration using only Hessian–vector products. Training at $1.9/\lambda_{\max}$ converges; at $2.1/\lambda_{\max}$ the loss reaches $2.8 \times 10^{25}$ after 300 steps.
- **The smallest eigenvalues set how long it takes.** With step $1/\lambda_{\max}$, the flattest direction shrinks by only $1 - \lambda_{\min}/\lambda_{\max}$ per step, so the **condition number** $\kappa = \lambda_{\max}/\lambda_{\min}$ (250 in that example) controls convergence speed. Normalization layers, good initialization and adaptive optimizers like Adam all effectively improve conditioning.
- **Deep networks:** Hessian spectra have a large bulk of near-zero eigenvalues and a few large outliers ([Sagun et al., 2016](https://arxiv.org/abs/1611.07476); [Ghorbani et al., 2019](https://arxiv.org/abs/1901.10159)). Training mostly happens in the small subspace spanned by the top eigenvectors ([Gur-Ari et al., 2018](https://arxiv.org/abs/1812.04754)). With full-batch gradient descent, the top eigenvalue (the "sharpness") rises until it hovers right at $2/\eta$, the **edge of stability** ([Cohen et al., 2021](https://arxiv.org/abs/2103.00065)).

### 9.2 Depth and time: the spectral radius

The **spectral radius** $\rho(W) = \max_i\lvert\lambda_i\rvert$ decides what repeated multiplication does. For $\mathbf{h}_t = W\mathbf{h}_{t-1}$, `code/21` measures after 50 steps:

| $\rho(W)$ | $\lVert\mathbf{h}_{50}\rVert$ | Gradient after 50 steps back |
|---:|---:|---:|
| 0.9 | 0.0052 | 0.0052 |
| 1.0 | 1.0000 | 1.0000 |
| 1.1 | 117.39 | 117.39 |

Backpropagation through time multiplies by $W^\top$ at each step, so the same eigenvalues decide whether gradients vanish or explode ([Pascanu et al., 2013](https://arxiv.org/abs/1211.5063)). The same logic applies to depth: a deep network is a product of layer Jacobians.

The fixes are all about eigenvalues and singular values:

- **Orthogonal initialization** sets every singular value to exactly 1 ([Saxe et al., 2013](https://arxiv.org/abs/1312.6120)). The goal of keeping the input–output Jacobian's singular values near 1 is called **dynamical isometry** ([Pennington et al., 2017](https://arxiv.org/abs/1711.04735)).
- **Residual connections** make each layer's Jacobian $I + (\text{small})$, which keeps eigenvalues near 1.
- **State-space models** parameterize the eigenvalues directly so they stay inside the unit circle. The LRU uses $\lambda = e^{-e^{\nu} + i\theta}$, which always has $\lvert\lambda\rvert < 1$ ([Orvieto et al., 2023](https://arxiv.org/abs/2303.06349)), and S4 and Mamba use structured or diagonal state matrices for the same reason ([S4](https://arxiv.org/abs/2111.00396), [Mamba](https://arxiv.org/abs/2312.00752)).

### 9.3 Low rank: LoRA, compression and spectral control

- **LoRA** learns a rank-$r$ update $\Delta W = BA$ ([Hu et al., 2021](https://arxiv.org/abs/2106.09685)). It works because fine-tuning updates have low **intrinsic dimension** ([Aghajanyan et al., 2020](https://arxiv.org/abs/2012.13255)).
- **Trained weight matrices** have heavy-tailed singular-value spectra, and their shape tracks training quality ([Martin & Mahoney, 2018](https://arxiv.org/abs/1810.01075)). Fast-decaying spectra are what make SVD compression work.
- **Spectral normalization** divides a layer's weights by $\sigma_1$ (estimated by one power-iteration step per training step) to bound its Lipschitz constant. It is standard in GAN discriminators ([Miyato et al., 2018](https://arxiv.org/abs/1802.05957)).
- **The Muon optimizer** replaces each update matrix $U\Sigma V^\top$ with $UV^\top$, setting all its singular values to 1 ([05-optimization](05-optimization.md)).

### 9.4 Rotations and RoPE

A 2-D rotation by $\theta$ has eigenvalues $e^{\pm i\theta}$: magnitude 1, so lengths never change, and angle $\theta$. **RoPE** splits each query and key into 2-D pairs and rotates pair $i$ by $p\cdot\theta_i$ at position $p$, with $\theta_i = 10000^{-2i/d}$ ([02-transformers/02](../02-transformers/02-embeddings-and-positions.md)). Because rotations compose by adding angles, $(R_m\mathbf{q})^\top(R_n\mathbf{k}) = \mathbf{q}^\top R_{n-m}\mathbf{k}$: the score depends only on the offset $n - m$. `code/21` checks that a query at 7 with a key at 4 scores exactly the same as a query at 10 with a key at 7.

### 9.5 Graphs: the Laplacian

For a graph with adjacency matrix $A$ and degree matrix $D$, the **Laplacian** $L = D - A$ is symmetric positive semidefinite, and its spectrum describes the graph's shape:

- The number of zero eigenvalues equals the number of **connected components**.
- The eigenvector of the second-smallest eigenvalue, the **Fiedler vector**, splits the graph into two well-separated halves by sign. This is **spectral clustering** ([von Luxburg, 2007](https://arxiv.org/abs/0711.0189)). In `code/21` it separates two communities joined by one edge with 100% accuracy; cutting that edge makes a second eigenvalue exactly zero.
- **GCNs** were derived as a first-order approximation of filtering in the Laplacian's eigenbasis ([Kipf & Welling, 2016](https://arxiv.org/abs/1609.02907); [01-ml-foundations/07](../01-ml-foundations/07-graph-neural-networks.md)). Each propagation step multiplies every eigen-component by its eigenvalue (all in $(-1, 1]$), so stacking many layers leaves only the top eigenvector. That is **over-smoothing**. In `code/21`, the community direction (eigenvalue 0.976) outlasts everything else, which is why a few GCN layers help and many hurt.

### 9.6 Markov chains, PageRank and attention

A **stochastic matrix** (every column, or every row, sums to 1) always has eigenvalue 1, and its eigenvector is the **stationary distribution**: where a random walker ends up.

- **PageRank** is that eigenvector for a random surfer who follows links with probability 0.85 and jumps to a random page otherwise ([Brin & Page, 1998](https://snap.stanford.edu/class/cs224w-readings/Brin98Anatomy.pdf)). Power iteration finds it, and the second eigenvalue (at most 0.85) sets the speed. In `code/21` it converges in 52 steps on a 6-page web.
- **Attention matrices are row-stochastic** (softmax rows sum to 1), so each layer averages tokens. Stacking pure attention without residuals multiplies these averaging matrices together and collapses all tokens toward one vector: the token matrix's $\sigma_2/\sigma_1$ falls from 0.81 after 1 layer to $10^{-7}$ after 12 in `code/21`. [Dong et al. (2021)](https://arxiv.org/abs/2103.03404) prove the collapse is doubly exponential, and that residual connections and MLPs prevent it.

### 9.7 Embeddings and interpretability

- **Anisotropy:** embedding spaces often have a few dominant principal directions shared by all vectors, which inflates cosine similarities. Removing the mean and the top principal components improves word-similarity results ([Mu & Viswanath, 2017](https://arxiv.org/abs/1702.01417)).
- **Concept directions:** PCA of activations on contrasting prompts often reveals a single direction for a concept such as sentiment, truthfulness or refusal ([12/05](../12-guardrails-and-safety/05-abliteration.md)).
- **Reading weights:** the SVD of attention's combined matrices ($W_QW_K^\top$ and $W_VW_O$) shows what a head reads and writes, a core tool in mechanistic interpretability ([A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)).

## 10. In practice

- **Symmetric? Use `eigh`.** It is faster, always real, and returns orthonormal vectors in ascending order.
- **Only need the top one?** Use power iteration or `torch.linalg.matrix_norm(W, ord=2)`. Never form a Hessian; use Hessian–vector products (`torch.autograd.functional.hvp`, or `torch.func.jvp` applied to `torch.func.grad`).
- **Rank or compression questions:** compute the singular values (`torch.linalg.svdvals`) and look at how fast they decay.
- **Learning rate keeps diverging?** The sharpness may exceed $2/\eta$. Warmup, normalization and gradient clipping all reduce it.
- **Recurrent or very deep model unstable?** Check the spectral radius of the recurrent matrix or the layer Jacobians.
- **Comparing eigenvectors?** Align signs first; for repeated eigenvalues, compare subspaces rather than vectors.

## Videos

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Eigenvectors and eigenvalues (Essence of linear algebra, ch. 14)](https://www.youtube.com/watch?v=PFDu9oVAE-g) | 3Blue1Brown | 17:15 | The geometric picture in this chapter's figure |
| [A quick trick for computing eigenvalues (ch. 15)](https://www.youtube.com/watch?v=e50Bj7jn9IQ) | 3Blue1Brown | 13:12 | The mean ± √(mean² − det) trick |
| [Change of basis (ch. 13)](https://www.youtube.com/watch?v=P2LTAUO1TdA) | 3Blue1Brown | 12:50 | Why the eigenbasis simplifies a matrix |
| [Linear transformations and matrices (ch. 3)](https://www.youtube.com/watch?v=kYB8IZa5AuE) | 3Blue1Brown | 10:58 | The prerequisite: matrices as transformations |
| ⭐ [21. Eigenvalues and Eigenvectors](https://www.youtube.com/watch?v=cdZnhQjJu4I) | MIT OpenCourseWare | 51:22 | Gilbert Strang's lecture |
| [22. Diagonalization and Powers of A](https://www.youtube.com/watch?v=13r9QY6cmjc) | MIT OpenCourseWare | 51:50 | $A^k = V\Lambda^kV^{-1}$, Fibonacci |
| [24. Markov Matrices; Fourier Series](https://www.youtube.com/watch?v=lGGDIGizcQ0) | MIT OpenCourseWare | 51:11 | Eigenvalue 1 and stationary distributions |
| [25. Symmetric Matrices and Positive Definiteness](https://www.youtube.com/watch?v=UCc9q_cAhho) | MIT OpenCourseWare | 43:52 | The spectral theorem |
| [27. Positive Definite Matrices and Minima](https://www.youtube.com/watch?v=vF7eyJ2g3kU) | MIT OpenCourseWare | 50:40 | Hessians, bowls and saddles |
| [29. Singular Value Decomposition](https://www.youtube.com/watch?v=TX_vooSnhm8) | MIT OpenCourseWare | 40:28 | The SVD, from Strang |
| ⭐ [SVD Visualized, Singular Value Decomposition explained](https://www.youtube.com/watch?v=vSczTbgc8Rc) | Visual Kernel | 16:27 | Rotate, stretch, rotate, animated |
| [Singular Value Decomposition (SVD): Overview](https://www.youtube.com/watch?v=gXbThCXjZFM) | Steve Brunton | 6:44 | Start of Brunton's [43-video SVD series](https://www.youtube.com/playlist?list=PLMrJAkhIeNNSVjnsviglFoY2nXildDCcv) |
| [Singular Value Decomposition (SVD): Mathematical Overview](https://www.youtube.com/watch?v=nbBvuuNVfco) | Steve Brunton | 12:50 | The math, carefully |
| [Principal Component Analysis (PCA)](https://www.youtube.com/watch?v=fkf4IBRSeEc) | Steve Brunton | 13:45 | PCA via the SVD |
| [StatQuest: Principal Component Analysis (PCA), Step-by-Step](https://www.youtube.com/watch?v=FgakZw6K1QQ) | StatQuest with Josh Starmer | 21:57 | PCA from scratch, slowly |
| [PageRank: A Trillion Dollar Algorithm](https://www.youtube.com/watch?v=JGQe4kiPnrU) | Reducible | 25:26 | Markov chains and the dominant eigenvector |
| [MIT 18.065: Matrix Methods in Data Analysis, Signal Processing, and Machine Learning](https://www.youtube.com/playlist?list=PLUl4u3cNGP63oMNUHXqIUcrkS2PivhN3k) | MIT OpenCourseWare | 36 videos | Strang's course on exactly this chapter's applications |

More in [VIDEOS.md](../VIDEOS.md#00--math).

## Key resources

- ⭐ Strang, [Linear Algebra and Learning from Data](https://math.mit.edu/~gs/learningfromdata/) (2019): eigenvalues, SVD and PCA, written for ML
- ⭐ [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 4 (matrix decompositions) and ch. 10 (PCA)
- Axler, [Linear Algebra Done Right](https://linear.axler.net/) (free): the theory, done cleanly
- Trefethen & Bau, *Numerical Linear Algebra* (SIAM, 1997): how eigenvalue algorithms actually work
- Papers cited above: Cohen et al. on the [edge of stability](https://arxiv.org/abs/2103.00065); Saxe et al. on [orthogonal initialization](https://arxiv.org/abs/1312.6120); Dong et al. on [attention rank collapse](https://arxiv.org/abs/2103.03404); von Luxburg's [spectral clustering tutorial](https://arxiv.org/abs/0711.0189)

## Check yourself

1. Find the eigenvalues of $\begin{bmatrix}4 & 1\\2 & 3\end{bmatrix}$ with the mean–determinant trick, and check them against the trace. *(Mean 3.5, det 10, so $3.5 \pm 1.5 = 5$ and $2$; sum 7 = trace.)*
2. Why does a rotation matrix have no real eigenvectors, and what do its complex eigenvalues tell you?
3. Power iteration on a matrix with eigenvalues 10, 9 and 1 converges slowly. Why, and by roughly what factor per step?
4. What is the difference between eigenvalues and singular values? When are they the same?
5. Why is the largest stable gradient-descent learning rate $2/\lambda_{\max}$ of the Hessian? What does the condition number control?
6. An RNN's recurrent matrix has spectral radius 1.2. What happens to gradients over 100 time steps, and name two fixes.
7. Why does truncated SVD give the best rank-$r$ approximation, and how does that relate to LoRA?
8. What does the number of zero eigenvalues of a graph Laplacian tell you? Why does stacking many GCN layers over-smooth?
9. Why do softmax attention matrices have an eigenvalue of 1, and what does that imply for very deep attention-only stacks?
