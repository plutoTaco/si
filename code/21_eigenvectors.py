"""
Eigenvectors, eigenvalues and the SVD, and where they show up in AI.

Pairs with 00-math/06-eigenvectors-and-the-svd.md.

 1. Geometry: eigenvectors keep their direction; the 2x2 trace/determinant trick
 2. Special matrices: rotation, shear, projection, reflection
 3. Power iteration: how eigenvectors are actually computed, and how fast
 4. Diagonalization: matrix powers and Fibonacci
 5. Symmetric matrices: real eigenvalues, orthogonal eigenvectors, Rayleigh quotient
 6. Rotations and RoPE: eigenvalues on the unit circle
 7. PageRank: the dominant eigenvector of a Markov chain
 8. PCA: eigenvectors of the covariance = right singular vectors of the data
 9. SVD and low rank: Eckart-Young, compression, LoRA-style parameter counts
10. Recurrences: spectral radius decides vanishing vs exploding
11. Optimization: the largest Hessian eigenvalue sets the maximum learning rate
12. Graphs: the Laplacian's eigenvectors find communities (and explain over-smoothing)
13. Attention: stacked softmax attention collapses to rank 1 without residuals

Run:  python 21_eigenvectors.py      (NumPy only, a few seconds)
"""
import math

import numpy as np

rng = np.random.default_rng(0)
np.set_printoptions(precision=4, suppress=True)


def header(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def angle_deg(u, v):
    c = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def part1_geometry():
    header("1. Geometry: an eigenvector is a direction the matrix only stretches")
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    lam, V = np.linalg.eigh(A)
    for i in range(2):
        v = V[:, i]
        assert np.allclose(A @ v, lam[i] * v)
        print(f"eigenvector {v} -> A v = {A @ v}  = {lam[i]:.0f} * v   (direction change {angle_deg(v, A @ v):.1f} deg)")
    x = np.array([1.0, 0.0])
    print(f"ordinary vector {x} -> A x = {A @ x}   (direction change {angle_deg(x, A @ x):.1f} deg)")
    # 2x2 trick (3Blue1Brown ch. 15): eigenvalues = mean +- sqrt(mean^2 - det)
    m, p = np.trace(A) / 2, np.linalg.det(A)
    trick = sorted([m - math.sqrt(m * m - p), m + math.sqrt(m * m - p)])
    assert np.allclose(trick, lam)
    print(f"2x2 trick: m = trace/2 = {m:.0f}, p = det = {p:.0f}, lambda = m +- sqrt(m^2 - p) = "
          f"{trick[0]:.0f} and {trick[1]:.0f}")
    B = rng.standard_normal((5, 5))
    ev = np.linalg.eigvals(B)
    assert np.isclose(ev.sum().real, np.trace(B)) and np.isclose(np.prod(ev).real, np.linalg.det(B))
    print("for any square matrix: sum of eigenvalues = trace, product = determinant (checked on a random 5x5)")


def part2_special():
    header("2. Special matrices and their eigenvalues")
    th = math.pi / 2
    cases = {
        "scale diag(2, 0.5)": np.diag([2.0, 0.5]),
        "rotate 90 deg": np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]),
        "shear [[1,1],[0,1]]": np.array([[1.0, 1.0], [0.0, 1.0]]),
        "project onto x-axis": np.array([[1.0, 0.0], [0.0, 0.0]]),
        "reflect across y=x": np.array([[0.0, 1.0], [1.0, 0.0]]),
    }
    print(f"{'matrix':22} {'eigenvalues':>26} {'independent eigenvectors':>26}")
    for name, M in cases.items():
        ev, V = np.linalg.eig(M)
        rank_v = np.linalg.matrix_rank(V, tol=1e-8)
        print(f"{name:22} {np.array2string(np.round(ev, 4)):>26} {rank_v:>26}")
    print("rotation: complex eigenvalues (no real direction survives); shear: a repeated eigenvalue with only")
    print("one eigenvector (not diagonalizable); projection: 1 (kept) and 0 (crushed); reflection: +1 and -1.")


def part3_power_iteration():
    header("3. Power iteration: multiply, normalize, repeat")
    Q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    lams = np.array([5.0, 3.0, 1.0, 0.5])
    A = Q @ np.diag(lams) @ Q.T                     # symmetric, known spectrum
    v_true = Q[:, 0]
    x = rng.standard_normal(4)
    print(f"{'iter':>5} {'angle to top eigenvector':>26} {'theory (3/5)^k':>15} {'Rayleigh quotient':>18}")
    for k in range(31):
        if k in (0, 1, 2, 5, 10, 20, 30):
            err = angle_deg(x, v_true) if x @ v_true > 0 else angle_deg(-x, v_true)
            print(f"{k:5d} {err:26.6f} {(3 / 5) ** k:15.2e} {x @ A @ x / (x @ x):18.10f}")
        x = A @ x
        x /= np.linalg.norm(x)
    assert abs(x @ A @ x - 5.0) < 1e-10
    print("error shrinks by |lambda2/lambda1| = 0.6 per step; the Rayleigh quotient converges twice as fast (0.36).")
    print("Libraries use the QR algorithm (all eigenvalues, O(n^3)); huge sparse problems use Lanczos/Arnoldi.")


def part4_diagonalization():
    header("4. Diagonalization: A^k = V diag(lambda^k) V^-1")
    F = np.array([[1.0, 1.0], [1.0, 0.0]])
    lam, V = np.linalg.eig(F)
    k = 50
    Fk = V @ np.diag(lam ** k) @ np.linalg.inv(V)
    fib50 = round(Fk[0, 1])
    assert fib50 == 12586269025
    phi = (1 + math.sqrt(5)) / 2
    print(f"Fibonacci matrix eigenvalues {lam} = golden ratio {phi:.6f} and {1 - phi:.6f}")
    print(f"F_50 from the eigendecomposition = {fib50} (exact)")
    print("powers only touch the eigenvalues: the biggest |lambda| dominates, so F_(n+1)/F_n -> golden ratio")


def part5_symmetric():
    header("5. Symmetric matrices: the spectral theorem")
    M = rng.standard_normal((6, 6))
    S = (M + M.T) / 2
    lam, Q = np.linalg.eigh(S)
    assert np.allclose(Q.T @ Q, np.eye(6)) and np.allclose(Q @ np.diag(lam) @ Q.T, S)
    print(f"eigenvalues (all real): {lam}")
    print("eigenvectors are orthonormal (Q^T Q = I) and S = Q diag(lambda) Q^T: checked")
    xs = rng.standard_normal((10000, 6)); xs /= np.linalg.norm(xs, axis=1, keepdims=True)
    rq = np.einsum("ni,ij,nj->n", xs, S, xs)
    assert lam[0] - 1e-9 <= rq.min() and rq.max() <= lam[-1] + 1e-9
    print(f"Rayleigh quotient x^T S x over 10,000 random unit vectors stays in [{rq.min():.3f}, {rq.max():.3f}]"
          f" inside [lambda_min, lambda_max] = [{lam[0]:.3f}, {lam[-1]:.3f}]")
    X = rng.standard_normal((50, 6))
    cov = X.T @ X / 50
    assert np.linalg.eigvalsh(cov).min() >= -1e-12
    print(f"a covariance matrix is positive semidefinite: smallest eigenvalue {np.linalg.eigvalsh(cov).min():.4f} >= 0")
    ev = np.linalg.eigvals(M)
    print(f"a random NON-symmetric matrix can have complex eigenvalues: {np.sum(np.abs(ev.imag) > 1e-9)} of 6 are complex here")
    print("rule: use eigh (symmetric/Hermitian) whenever you can; it is faster, real and numerically stable.")


def part6_rotations():
    header("6. Rotations and RoPE: eigenvalues on the unit circle")
    th = 0.3
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    ev = np.linalg.eigvals(R)
    assert np.allclose(np.abs(ev), 1) and np.allclose(sorted(np.angle(ev)), [-th, th])
    print(f"rotation by {th} rad: eigenvalues {ev} = e^(+-i*{th}), |lambda| = 1, so lengths are preserved")
    d, pos = 8, 5
    freqs = 10000.0 ** (-np.arange(0, d, 2) / d)
    print(f"RoPE (d={d}) rotates each 2-D pair i by pos*theta_i, theta_i = 10000^(-2i/d) = {freqs}")
    print(f"at position {pos} the eigenvalues are e^(+-i*{pos}*theta_i): angles {np.round(pos * freqs, 4)}")
    q, k = rng.standard_normal(2), rng.standard_normal(2)
    rot = lambda a: np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    s1 = (rot(7 * th) @ q) @ (rot(4 * th) @ k)
    s2 = (rot(10 * th) @ q) @ (rot(7 * th) @ k)
    assert np.isclose(s1, s2)
    print(f"score(q at 7, k at 4) = {s1:.6f} = score(q at 10, k at 7) = {s2:.6f}: only the offset matters")


def part7_pagerank():
    header("7. PageRank: the dominant eigenvector of a random surfer")
    links = {0: [1, 2], 1: [2], 2: [0], 3: [2], 4: [2, 3], 5: [4]}
    n = 6
    P = np.zeros((n, n))
    for src, dsts in links.items():
        for d in dsts:
            P[d, src] = 1 / len(dsts)                  # column-stochastic
    damping = 0.85
    G = damping * P + (1 - damping) / n * np.ones((n, n))
    r = np.ones(n) / n
    for it in range(100):
        new = G @ r
        if np.abs(new - r).sum() < 1e-12:
            break
        r = new
    lam, V = np.linalg.eig(G)
    top = np.real(V[:, np.argmax(np.real(lam))]); top /= top.sum()
    assert np.allclose(r, top, atol=1e-9)
    print(f"ranks after {it} power-iteration steps: {np.round(r, 4)}  (page 2 gets the most links)")
    second = sorted(np.abs(lam))[-2]
    print(f"eigenvalue 1 is the largest; the second has |lambda| = {second:.3f} <= damping 0.85, which sets the speed")


def part8_pca():
    header("8. PCA: eigenvectors of the covariance matrix")
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    true_var = np.array([9.0, 1.0, 0.04])
    X = rng.standard_normal((5000, 3)) * np.sqrt(true_var) @ Q.T
    Xc = X - X.mean(0)
    C = Xc.T @ Xc / (len(X) - 1)
    lam, W = np.linalg.eigh(C)
    lam, W = lam[::-1], W[:, ::-1]
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    assert np.allclose(s ** 2 / (len(X) - 1), lam)
    assert np.allclose(np.abs(Vt), np.abs(W.T), atol=1e-8)
    print(f"covariance eigenvalues {lam} (true variances {true_var})")
    print(f"explained variance ratio {lam / lam.sum()}")
    print("SVD of the centered data gives the same axes: s^2/(n-1) = eigenvalues, V = eigenvectors (checked)")
    Z = Xc @ W[:, :2]
    err = np.mean(np.sum((Xc - Z @ W[:, :2].T) ** 2, axis=1))
    assert np.isclose(err, lam[2] * (len(X) - 1) / len(X))
    print(f"keeping 2 of 3 components: mean squared reconstruction error {err:.4f} = the dropped eigenvalue")


def part9_svd():
    header("9. SVD and low rank: the best rank-r approximation (Eckart-Young)")
    m = n = 256
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    sig = 1.0 / np.arange(1, n + 1) ** 1.0           # decaying spectrum, like trained weights
    W = U @ np.diag(sig) @ V.T + 0.001 * rng.standard_normal((m, n))
    Uw, s, Vtw = np.linalg.svd(W)
    assert np.allclose(np.sort(np.linalg.eigvalsh(W.T @ W))[::-1], s ** 2, atol=1e-10)
    print(f"eigenvalues of W^T W = squared singular values (checked); spectral norm = sigma_1 = {s[0]:.4f}, "
          f"condition number = {s[0] / s[-1]:.0f}")
    print(f"{'rank r':>7} {'params r(m+n)':>14} {'of m*n':>8} {'SVD error':>10} {'Eckart-Young bound':>19} {'random rank-r':>14}")
    for r in [1, 4, 16, 64]:
        Wr = Uw[:, :r] * s[:r] @ Vtw[:r]
        err = np.linalg.norm(W - Wr)
        bound = math.sqrt(np.sum(s[r:] ** 2))
        assert np.isclose(err, bound)
        B = rng.standard_normal((m, r)); A = np.linalg.lstsq(B, W, rcond=None)[0]    # best fit given random B
        rand_err = np.linalg.norm(W - B @ A)
        print(f"{r:7d} {r * (m + n):14d} {r * (m + n) / (m * n):8.1%} {err:10.4f} {bound:19.4f} {rand_err:14.4f}")
    print("truncated SVD hits the theoretical minimum; a random low-rank basis does much worse.")
    print("This is why LoRA (a learned rank-r update) and SVD-based compression work on weight matrices.")


def part10_recurrence():
    header("10. Recurrences: the spectral radius decides vanish vs explode")
    n, T = 64, 50
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    h0 = rng.standard_normal(n); h0 /= np.linalg.norm(h0)
    print(f"{'spectral radius':>16} {'|h_50| (forward)':>18} {'|grad| after 50 steps back':>28}")
    for rho in [0.9, 1.0, 1.1]:
        W = rho * Q                                   # all eigenvalues have |lambda| = rho
        h = h0.copy(); g = h0.copy()
        for _ in range(T):
            h = W @ h; g = W.T @ g
        print(f"{rho:16.1f} {np.linalg.norm(h):18.4f} {np.linalg.norm(g):28.4f}")
        assert np.isclose(np.linalg.norm(h), rho ** T)
    G = rng.standard_normal((n, n)) / math.sqrt(n)
    print(f"a random Gaussian matrix scaled by 1/sqrt(n) has spectral radius ~1: {np.max(np.abs(np.linalg.eigvals(G))):.3f}")
    nu, theta = rng.standard_normal(8), rng.uniform(0, 2 * math.pi, 8)
    lam = np.exp(-np.exp(nu) + 1j * theta)            # LRU-style parameterization
    assert np.all(np.abs(lam) < 1)
    print(f"LRU/SSM-style eigenvalues exp(-exp(nu) + i*theta) always satisfy |lambda| < 1: max {np.abs(lam).max():.3f}")


def part11_hessian():
    header("11. Optimization: the top Hessian eigenvalue sets the largest stable learning rate")
    n, d = 500, 20
    X = rng.standard_normal((n, d)) * np.linspace(0.2, 3.0, d)     # badly scaled features
    w_true = rng.standard_normal(d)
    y = X @ w_true + 0.1 * rng.standard_normal(n)
    hvp = lambda v: X.T @ (X @ v) / n                 # Hessian-vector product, never forming H
    v = rng.standard_normal(d)
    for _ in range(200):
        v = hvp(v); v /= np.linalg.norm(v)
    lam_max = v @ hvp(v)
    H = X.T @ X / n
    eig = np.linalg.eigvalsh(H)
    assert np.isclose(lam_max, eig[-1])
    print(f"lambda_max by power iteration on Hessian-vector products: {lam_max:.4f} (exact {eig[-1]:.4f})")
    print(f"condition number lambda_max/lambda_min = {eig[-1] / eig[0]:.0f}")
    loss = lambda w: 0.5 * np.mean((X @ w - y) ** 2)
    for mult in [0.5, 1.0, 1.9, 2.1]:
        w = np.zeros(d); lr = mult / lam_max
        for _ in range(300):
            w -= lr * X.T @ (X @ w - y) / n
        print(f"lr = {mult:3.1f}/lambda_max: loss after 300 steps = {loss(w):.4g}")
    w_ok = np.zeros(d); w_bad = np.zeros(d)
    for _ in range(300):
        w_ok -= 1.9 / lam_max * X.T @ (X @ w_ok - y) / n
        w_bad -= 2.1 / lam_max * X.T @ (X @ w_bad - y) / n
    assert loss(w_ok) < 1 and loss(w_bad) > 1e6
    print("along an eigenvector, gradient descent multiplies the error by (1 - lr*lambda) each step:")
    print("|1 - lr*lambda| < 1 requires lr < 2/lambda_max. The small eigenvalues decide how long it takes.")


def part12_graphs():
    header("12. Graphs: Laplacian eigenvectors find communities")
    n = 20
    A = np.zeros((n, n))
    for block in [range(0, 10), range(10, 20)]:
        for i in block:
            for j in block:
                if i < j and rng.random() < 0.6:
                    A[i, j] = A[j, i] = 1
    A[4, 15] = A[15, 4] = 1                           # one bridge between the communities
    L = np.diag(A.sum(1)) - A
    lam, V = np.linalg.eigh(L)
    fiedler = V[:, 1]
    groups = (fiedler > 0).astype(int)
    truth = np.r_[np.zeros(10), np.ones(10)].astype(int)
    acc = max(np.mean(groups == truth), np.mean(groups != truth))
    assert acc == 1.0
    print(f"smallest Laplacian eigenvalues: {lam[:3]} -> one zero = one connected component")
    print(f"the sign of the second eigenvector (Fiedler vector) splits the two communities: {acc:.0%} correct")
    A2 = A.copy(); A2[4, 15] = A2[15, 4] = 0
    lam2 = np.linalg.eigvalsh(np.diag(A2.sum(1)) - A2)
    assert np.sum(lam2 < 1e-9) == 2
    print(f"cut the bridge and two eigenvalues are zero ({lam2[:3]}): zeros count connected components")
    At = A + np.eye(n); Dm = np.diag(1 / np.sqrt(At.sum(1)))
    S = Dm @ At @ Dm                                  # GCN propagation matrix
    s_ev = np.linalg.eigvalsh(S)
    Xf = rng.standard_normal((n, 4))
    for k in [1, 4, 16, 64]:
        Z = np.linalg.matrix_power(S, k) @ Xf
        sv = np.linalg.svd(Z, compute_uv=False)
        print(f"after {k:2d} GCN propagations: feature matrix singular values {np.round(sv / sv[0], 4)}")
    print(f"GCN's matrix has eigenvalues in ({s_ev.min():.2f}, {s_ev.max():.2f}]; the top two are {s_ev[-1]:.3f} and {s_ev[-2]:.3f}.")
    print("Each propagation multiplies every eigen-component by its eigenvalue, so all but the top one fade:")
    print("node features collapse together (over-smoothing, 01-ml-foundations/07). The community direction")
    print("(second eigenvector, eigenvalue near 1) fades slowest, which is why a few GCN layers help and many hurt.")


def part13_attention():
    header("13. Attention: stacked softmax attention collapses toward rank 1")
    T, d = 16, 32
    X = rng.standard_normal((T, d))
    P = np.eye(T)
    for layer in range(1, 13):
        Wq, Wk = rng.standard_normal((d, d)) / math.sqrt(d), rng.standard_normal((d, d)) / math.sqrt(d)
        s = (X @ Wq) @ (X @ Wk).T / math.sqrt(d)
        Aw = np.exp(s - s.max(1, keepdims=True)); Aw /= Aw.sum(1, keepdims=True)
        assert np.allclose(Aw.sum(1), 1)              # row-stochastic: eigenvalue 1, eigenvector all-ones
        P = Aw @ P
        if layer in (1, 2, 4, 8, 12):
            sv = np.linalg.svd(P @ X, compute_uv=False)
            print(f"{layer:2d} pure attention layers: sigma_2/sigma_1 of the token matrix = {sv[1] / sv[0]:.2e}")
    assert sv[1] / sv[0] < 1e-2
    print("each attention matrix is a Markov matrix (rows sum to 1), so products of them average all tokens")
    print("together; residual connections and MLPs are what stop this rank collapse (Dong et al., 2021).")


if __name__ == "__main__":
    part1_geometry()
    part2_special()
    part3_power_iteration()
    part4_diagonalization()
    part5_symmetric()
    part6_rotations()
    part7_pagerank()
    part8_pca()
    part9_svd()
    part10_recurrence()
    part11_hessian()
    part12_graphs()
    part13_attention()
    print("\ndone.")
