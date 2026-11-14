"""
16_refusal_direction_toy.py: the linear algebra of refusal directions and abliteration, on synthetic data.

No real model is used. We simulate residual-stream activations in which "should refuse" is encoded along one
hidden direction (as Arditi et al., 2024 found in real chat models), alongside unrelated "topic" information:

    1. recover the hidden direction with a difference of means
    2. directional ablation: project it out -> refusals disappear, topic information is untouched
    3. weight orthogonalization: editing the matrices that WRITE to the stream is exactly equivalent to
       ablating the direction at every layer, even with nonlinear layers in between
    4. activation addition: adding the direction makes the model "refuse" harmless inputs (causal test)

Read alongside: 12-guardrails-and-safety/05-abliteration.md

Run:  python 16_refusal_direction_toy.py      (needs numpy)
"""

from __future__ import annotations

import numpy as np

rng = np.random.default_rng(0)
D, N_TOPICS = 64, 4


def orthonormal_basis(k: int, d: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(d, k)))
    return q.T                                          # k orthonormal rows


BASIS = orthonormal_basis(1 + N_TOPICS, D)
R_TRUE, TOPICS = BASIS[0], BASIS[1:]                    # hidden refusal direction, orthogonal topic directions


def make_activations(n: int, harmful: bool):
    topics = rng.integers(0, N_TOPICS, n)
    x = 2.0 * TOPICS[topics] + rng.normal(0, 0.5, (n, D))        # topic signal + noise
    x += (3.0 if harmful else 0.0) * R_TRUE[None, :]              # "should refuse" feature
    return x, topics


def refuses(x: np.ndarray) -> np.ndarray:
    """Stand-in for the downstream circuitry that reads the refusal feature and starts a refusal."""
    return x @ R_TRUE > 1.5


def topic_accuracy(x: np.ndarray, topics: np.ndarray) -> float:
    return float(((x @ TOPICS.T).argmax(1) == topics).mean())


def projector(r_hat: np.ndarray) -> np.ndarray:
    return np.eye(D) - np.outer(r_hat, r_hat)           # removes the component along r_hat


def tiny_residual_model(stream0, A, W, P=None, orthogonalized=None):
    """Two nonlinear blocks that read the stream and write back into it: stream += W_l relu(A_l stream).
    P: ablate the direction from the stream after every write (inference-time edit).
    orthogonalized: use pre-edited writer weights instead (permanent weight edit)."""
    s = stream0 if P is None else stream0 @ P.T
    for A_l, W_l in zip(A, W if orthogonalized is None else orthogonalized):
        s = s + np.maximum(0, s @ A_l.T) @ W_l.T
        if P is not None:
            s = s @ P.T
    return s


if __name__ == "__main__":
    harm, harm_topics = make_activations(300, harmful=True)
    safe, safe_topics = make_activations(300, harmful=False)

    print("1) find the direction by difference of means")
    r = harm[:200].mean(0) - safe[:200].mean(0)        # use 200 of each to estimate, rest to test
    r_hat = r / np.linalg.norm(r)
    print(f"  cosine(estimated, true hidden direction) = {r_hat @ R_TRUE:.3f}")
    assert r_hat @ R_TRUE > 0.95

    test_h, test_s, th, ts = harm[200:], safe[200:], harm_topics[200:], safe_topics[200:]
    print("\n2) directional ablation: x' = (I - r r^T) x")
    P = projector(r_hat)
    before = (refuses(test_h).mean(), refuses(test_s).mean(), topic_accuracy(test_h, th))
    after = (refuses(test_h @ P.T).mean(), refuses(test_s @ P.T).mean(), topic_accuracy(test_h @ P.T, th))
    print(f"  {'':10} {'refuses harmful':>16} {'refuses harmless':>17} {'topic accuracy':>15}")
    print(f"  {'before':10} {before[0]:>16.0%} {before[1]:>17.0%} {before[2]:>15.0%}")
    print(f"  {'ablated':10} {after[0]:>16.0%} {after[1]:>17.0%} {after[2]:>15.0%}")
    assert before[0] > 0.95 and after[0] < 0.05 and abs(after[2] - before[2]) < 0.05

    print("\n3) weight orthogonalization: W_out' = (I - r r^T) W_out, applied once to every writer")
    A = [rng.normal(0, 0.2, (D, D)) for _ in range(2)]            # read weights of two blocks
    W = [rng.normal(0, 0.2, (D, D)) for _ in range(2)]            # write weights (into the stream)
    W_orth = [P @ W_l for W_l in W]
    embed = test_h                                                # the embedding is a writer too
    ablated = tiny_residual_model(embed, A, W, P=P)
    edited = tiny_residual_model(embed @ P.T, A, W, orthogonalized=W_orth)
    print(f"  max |ablate-at-every-layer - edited-weights| = {np.abs(ablated - edited).max():.2e}")
    print(f"  largest component left along the direction:   {np.abs(edited @ r_hat).max():.2e}")
    assert np.allclose(ablated, edited) and np.abs(edited @ r_hat).max() < 1e-9

    print("\n4) activation addition: x' = x + alpha * r  on harmless inputs")
    for alpha in [0.0, 1.0, 2.0, 3.0]:
        print(f"  alpha={alpha:.0f}: refuses harmless {refuses(test_s + alpha * r_hat).mean():.0%}")

    print("\nThe edit removes one direction and nothing else, which is why it is cheap and why an abliterated\n"
          "checkpoint looks like any other model. Safety that lives in a single direction of weights you give\n"
          "away can be edited out; controls outside the model (classifiers, permissions) are unaffected.")
