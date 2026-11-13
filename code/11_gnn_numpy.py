"""
11_gnn_numpy.py: a graph convolutional network (GCN) from scratch in NumPy.

    build a graph with community structure · normalized adjacency D^-1/2 (A+I) D^-1/2
    2-layer GCN, forward and hand-written backward (checked against finite differences)
    semi-supervised node classification with only 5% of nodes labeled, vs an MLP that ignores the edges
    permutation equivariance check · over-smoothing as propagation depth grows

Read alongside: 01-ml-foundations/07-graph-neural-networks.md

Run:  python 11_gnn_numpy.py      (needs numpy)
"""

from __future__ import annotations

import numpy as np

rng = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# Data: a stochastic block model (dense inside communities, sparse between) with weak, noisy features
# ---------------------------------------------------------------------------


def make_graph(n_per=60, k=3, p_in=0.12, p_out=0.01, d=16, signal=0.35):
    n = n_per * k
    labels = np.repeat(np.arange(k), n_per)
    same = labels[:, None] == labels[None, :]
    probs = np.where(same, p_in, p_out)
    upper = np.triu(rng.random((n, n)) < probs, 1)
    A = (upper | upper.T).astype(float)                       # undirected, no self-loops
    means = rng.normal(0, 1, (k, d))
    X = signal * means[labels] + rng.normal(0, 1, (n, d))     # each node's own features are mostly noise
    return A, X, labels


def normalize_adjacency(A):
    A_tilde = A + np.eye(len(A))                              # self-loops: a node keeps its own features
    d_inv_sqrt = 1.0 / np.sqrt(A_tilde.sum(1))
    return A_tilde * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ---------------------------------------------------------------------------
# Model: Z = A_hat · relu(A_hat X W1) · W2   (set A_hat = I to get a plain MLP)
# ---------------------------------------------------------------------------


class GCN:
    def __init__(self, d_in, d_hidden, d_out):
        self.W1 = rng.normal(0, np.sqrt(2 / d_in), (d_in, d_hidden))
        self.W2 = rng.normal(0, np.sqrt(2 / d_hidden), (d_hidden, d_out))

    def forward(self, A_hat, X):
        self.AX = A_hat @ X                       # aggregate neighbors' features
        self.pre1 = self.AX @ self.W1             # transform
        self.H1 = np.maximum(0, self.pre1)
        self.AH1 = A_hat @ self.H1                # aggregate again (2 hops total)
        return self.AH1 @ self.W2                 # logits per node

    def loss_and_grads(self, A_hat, X, Y_onehot, mask):
        P = softmax(self.forward(A_hat, X))
        m = mask.sum()
        loss = -np.sum(Y_onehot[mask] * np.log(P[mask] + 1e-12)) / m
        dZ = np.zeros_like(P)
        dZ[mask] = (P[mask] - Y_onehot[mask]) / m             # softmax + cross-entropy gradient: p - y
        dW2 = self.AH1.T @ dZ
        dH1 = A_hat.T @ (dZ @ self.W2.T)                      # back through the second aggregation
        dpre1 = dH1 * (self.pre1 > 0)
        dW1 = self.AX.T @ dpre1
        return loss, dW1, dW2


def train(A_hat, X, labels, mask, epochs=300, lr=0.05, wd=5e-4):
    k = labels.max() + 1
    Y = np.eye(k)[labels]
    model = GCN(X.shape[1], 32, k)
    for _ in range(epochs):
        loss, dW1, dW2 = model.loss_and_grads(A_hat, X, Y, mask)
        model.W1 -= lr * (dW1 + wd * model.W1)
        model.W2 -= lr * (dW2 + wd * model.W2)
    pred = model.forward(A_hat, X).argmax(1)
    return model, (pred[~mask] == labels[~mask]).mean()


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_gradients(A_hat, X, labels, mask):
    model = GCN(X.shape[1], 8, labels.max() + 1)
    Y = np.eye(labels.max() + 1)[labels]
    _, dW1, dW2 = model.loss_and_grads(A_hat, X, Y, mask)
    h = 1e-6
    for W, dW, name in [(model.W1, dW1, "W1"), (model.W2, dW2, "W2")]:
        i, j = rng.integers(0, W.shape[0]), rng.integers(0, W.shape[1])
        orig = W[i, j]
        W[i, j] = orig + h
        up = model.loss_and_grads(A_hat, X, Y, mask)[0]
        W[i, j] = orig - h
        down = model.loss_and_grads(A_hat, X, Y, mask)[0]
        W[i, j] = orig
        assert abs((up - down) / (2 * h) - dW[i, j]) < 1e-6, name
    print("  hand-written backward pass matches finite differences  OK")


def check_permutation_equivariance(A, X):
    model = GCN(X.shape[1], 8, 3)
    perm = rng.permutation(len(A))
    P = np.eye(len(A))[perm]                                   # permutation matrix
    out = model.forward(normalize_adjacency(A), X)
    out_perm = model.forward(normalize_adjacency(P @ A @ P.T), P @ X)
    assert np.allclose(P @ out, out_perm)
    print("  relabeling the nodes just relabels the outputs (permutation equivariance)  OK")


def over_smoothing(A_hat, X):
    print("  propagation depth -> spread of node representations (mean distance to the average node):")
    for depth in [0, 1, 2, 4, 8, 16, 32, 64]:
        Hd = np.linalg.matrix_power(A_hat, depth) @ X
        Hn = Hd / (np.linalg.norm(Hd, axis=1, keepdims=True) + 1e-12)
        spread = np.linalg.norm(Hn - Hn.mean(0), axis=1).mean()
        print(f"    {depth:3d} layers of averaging: {spread:.3f}")
    return spread


if __name__ == "__main__":
    A, X, labels = make_graph()
    n, n_edges = len(A), int(A.sum() // 2)
    A_hat = normalize_adjacency(A)
    mask = np.zeros(n, bool)
    for c in range(labels.max() + 1):                          # label 3 nodes per class (5% of the graph)
        mask[rng.choice(np.where(labels == c)[0], 3, replace=False)] = True
    print(f"graph: {n} nodes, {n_edges} edges, {labels.max() + 1} communities, {mask.sum()} labeled nodes\n")

    print("1) correctness checks")
    check_gradients(A_hat, X, labels, mask)
    check_permutation_equivariance(A, X)

    print("2) semi-supervised node classification (accuracy on the unlabeled 95%)")
    _, acc_mlp = train(np.eye(n), X, labels, mask)             # A_hat = I: each node sees only itself
    _, acc_gcn = train(A_hat, X, labels, mask)
    print(f"  MLP on node features only: {acc_mlp:.0%}")
    print(f"  2-layer GCN (features + graph): {acc_gcn:.0%}")
    assert acc_gcn > acc_mlp + 0.15, "message passing should help a lot on a homophilous graph"

    print("3) over-smoothing")
    final_spread = over_smoothing(A_hat, X)
    assert final_spread < 0.3
    print("\nNeighbor averaging denoises features (neighbors share a label), which is why a GCN beats the MLP"
          "\nwith 9 labels. But averaging too many times collapses every node toward the same vector.")
