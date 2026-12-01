"""
Embedding models from scratch: geometry, contrastive training, compression, multi-vector,
sparse and multimodal embeddings, evaluation and cost. NumPy only, every gradient by hand.

Pairs with 04-foundation-models/03-embedding-models.md and the series in 04-foundation-models/embeddings/.

The toy world: 8 topics x 32 concepts. Every concept has two surface forms, a "document" word and a
"query" synonym (think "automobile" vs "car"). Documents mostly use the first, queries mostly the
second, so keyword search struggles and a trained encoder has to learn that synonyms mean the same.

 1. Similarity: cosine, dot product and L2 agree on unit vectors; dot product rewards length
 2. Anisotropy: a shared offset and rogue dimensions squeeze cosines into a cone; centering and whitening
 3. A bi-encoder trained with InfoNCE: gradient check, in-batch negatives, against BM25
 4. Temperature and the number of negatives
 5. Hard negatives, false negatives and positive-aware filtering
 6. Matryoshka: one model, many dimensions
 7. Quantization: int8, binary with Hamming distance, rescoring, storage
 8. Late interaction (ColBERT MaxSim) vs one vector, on long multi-topic documents
 9. Learned sparse vectors (SPLADE-shaped): expansion terms and an inverted index
10. A tiny CLIP: two encoders, a symmetric loss, cross-modal retrieval, zero-shot classification
11. Metrics and a benchmark pitfall: recall@k, MRR, nDCG@k and the winner's curse
12. The dimension limit: free embeddings cannot return every pair of documents in low dimensions
13. Cost: storage, embedding and re-indexing at scale

Run:  python 26_embeddings_from_scratch.py      (NumPy only, about 40 seconds)
"""
import math
import time
from itertools import combinations

import numpy as np

np.set_printoptions(precision=3, suppress=True)

# ----------------------------------------------------------------------------- the toy world
T, K = 8, 32                     # topics, concepts per topic
N_CONCEPT = T * K
N_STOP = 40
STOP0 = 2 * N_CONCEPT            # token ids: concept c -> 2c (document form), 2c+1 (query synonym)
TOPIC0 = STOP0 + N_STOP          # one "topic name" word per topic (used by the CLIP part)
V = TOPIC0 + T                   # vocabulary size


def word(c, synonym):
    return 2 * c + int(synonym)


def make_doc(rng, n_concepts=6, concepts=None):
    """A document: 6 concepts from one topic (mostly document forms), 1 off-topic concept, 3 stopwords."""
    if concepts is None:
        t = int(rng.integers(T))
        concepts = t * K + rng.choice(K, n_concepts, replace=False)
    t = int(concepts[0]) // K
    toks = [word(c, rng.random() < 0.15) for c in concepts]
    other = int(rng.choice([x for x in range(T) if x != t]))
    toks.append(word(other * K + int(rng.integers(K)), False))
    toks += [STOP0 + int(s) for s in rng.choice(N_STOP, 3)]
    return {"topic": t, "concepts": np.array(concepts), "tokens": toks}


def make_query(rng, concepts, n=4):
    """A query: 4 of the document's 6 concepts, mostly as synonyms, plus a stopword."""
    pick = rng.choice(concepts, n, replace=False)
    return [word(c, rng.random() < 0.8) for c in pick] + [STOP0 + int(rng.integers(N_STOP))]


def pool_matrix(token_lists):
    """Mean pooling as a matrix: (M @ E)[i] is the average of text i's token embeddings."""
    M = np.zeros((len(token_lists), V))
    for i, toks in enumerate(token_lists):
        for tok in toks:
            M[i, tok] += 1.0 / len(toks)
    return M


def count_matrix(token_lists):
    C = np.zeros((len(token_lists), V))
    for i, toks in enumerate(token_lists):
        for tok in toks:
            C[i, tok] += 1
    return C


WORLD = np.random.default_rng(0)
TRAIN_DOCS = [make_doc(WORLD) for _ in range(4000)]
TRAIN_Q = [make_query(WORLD, d["concepts"]) for d in TRAIN_DOCS]
# 600 near-duplicates: same concepts, different wording. Relevant to the same queries, so mining
# them as "hard negatives" creates false negatives (part 5).
DUP_OF = WORLD.choice(len(TRAIN_DOCS), 600, replace=False)
DUPS = [make_doc(WORLD, concepts=TRAIN_DOCS[i]["concepts"]) for i in DUP_OF]
TRD = pool_matrix([d["tokens"] for d in TRAIN_DOCS] + [d["tokens"] for d in DUPS])
TRQ = pool_matrix(TRAIN_Q)
N_TRAIN = len(TRAIN_DOCS)

TEST_DOCS = [make_doc(WORLD) for _ in range(1000)]
TEST_Q = [make_query(WORLD, TEST_DOCS[i]["concepts"]) for i in range(500)]
TED, TEQ = pool_matrix([d["tokens"] for d in TEST_DOCS]), pool_matrix(TEST_Q)
GOLD = np.arange(500)


def header(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def normalize(X):
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.maximum(n, 1e-12), n


# ----------------------------------------------------------------------------- metrics
def rank_stats(scores, gold):
    """Per query: how many documents score strictly higher than the gold one, and how many tie with it."""
    g = scores[np.arange(len(gold)), gold][:, None]
    return (scores > g).sum(1), (scores == g).sum(1)          # ties include the gold document


def recall_at(scores, gold, k):
    """Recall@k with ties broken at random (expected value), so a constant scorer gets no free hits."""
    above, tied = rank_stats(scores, gold)
    return float(np.mean(np.clip((k - above) / tied, 0, 1)))


def mrr(scores, gold):
    above, tied = rank_stats(scores, gold)
    return float(np.mean(1.0 / (above + (tied + 1) / 2)))


def ndcg_at(ranking, rel, k):
    """nDCG@k for one ranked list of doc ids and a dict of graded relevances."""
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranking[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def report(name, scores, gold=GOLD):
    r1, r10, m = recall_at(scores, gold, 1), recall_at(scores, gold, 10), mrr(scores, gold)
    print(f"  {name:<42} recall@1 {r1:5.1%}   recall@10 {r10:5.1%}   MRR {m:.3f}")
    return r1, r10, m


def bm25(Cq, Cd, k1=1.2, b=0.75):
    n = Cd.shape[0]
    df = (Cd > 0).sum(0)
    idf = np.log((n - df + 0.5) / (df + 0.5) + 1)
    dl = Cd.sum(1)
    W = idf * Cd * (k1 + 1) / (Cd + k1 * (1 - b + b * dl / dl.mean())[:, None])
    return (Cq > 0) @ W.T


# ----------------------------------------------------------------------------- the contrastive loss
def info_nce(Q, D, tau):
    """InfoNCE with in-batch negatives. Q: (B, d) raw query vectors. D: (B + H, d) raw document
    vectors whose first B rows are the positives, aligned with Q; any extra rows are extra negatives.
    Returns the loss and its gradients with respect to the raw (un-normalized) Q and D."""
    B = Q.shape[0]
    qn, qlen = normalize(Q)
    dn, dlen = normalize(D)
    S = qn @ dn.T / tau
    S -= S.max(1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(1, keepdims=True)
    loss = -np.mean(np.log(P[np.arange(B), np.arange(B)] + 1e-300))
    G = P.copy()                       # dL/dS = (softmax - one_hot) / B
    G[np.arange(B), np.arange(B)] -= 1
    G /= B
    dqn, ddn = G @ dn / tau, G.T @ qn / tau
    dQ = (dqn - qn * np.sum(qn * dqn, 1, keepdims=True)) / qlen   # back through x / ||x||
    dD = (ddn - dn * np.sum(dn * ddn, 1, keepdims=True)) / dlen
    return loss, dQ, dD


def matryoshka_loss(Q, D, tau, dims):
    """Sum of InfoNCE losses on nested prefixes Q[:, :m]. dims=None means plain InfoNCE."""
    if dims is None:
        return info_nce(Q, D, tau)
    loss, dQ, dD = 0.0, np.zeros_like(Q), np.zeros_like(D)
    for m in dims:
        l, gq, gd = info_nce(Q[:, :m], D[:, :m], tau)
        loss += l / len(dims)
        dQ[:, :m] += gq / len(dims)
        dD[:, :m] += gd / len(dims)
    return loss, dQ, dD


class Adam:
    def __init__(self, shape, lr):
        self.m, self.v, self.t, self.lr = np.zeros(shape), np.zeros(shape), 0, lr

    def step(self, p, g):
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        mh, vh = self.m / (1 - 0.9 ** self.t), self.v / (1 - 0.999 ** self.t)
        p -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def train_encoder(steps=800, batch=128, tau=0.05, d=64, dims=None, hard=None, extra_neg=0, seed=1, lr=0.05):
    """A bi-encoder: one embedding table shared by queries and documents, mean pooling, cosine."""
    r = np.random.default_rng(seed)
    E = r.standard_normal((V, d)) / math.sqrt(d)
    opt = Adam(E.shape, lr)
    for _ in range(steps):
        idx = r.choice(N_TRAIN, batch, replace=False)
        Mq, Md = TRQ[idx], TRD[idx]
        if hard is not None:                       # one mined hard negative per query
            Md = np.vstack([Md, TRD[hard[idx]]])
        if extra_neg:                              # extra random negatives
            Md = np.vstack([Md, TRD[r.choice(N_TRAIN, extra_neg, replace=False)]])
        _, dQ, dD = matryoshka_loss(Mq @ E, Md @ E, tau, dims)
        opt.step(E, Mq.T @ dQ + Md.T @ dD)
    return E


def encode(M, E, m=None):
    X = M @ E
    return normalize(X[:, :m] if m else X)[0]


def dense_scores(E, m=None):
    return encode(TEQ, E, m) @ encode(TED, E, m).T


# ============================================================================= 1
def part1_similarity():
    header("1. Similarity: cosine, dot product and L2 distance")
    r = np.random.default_rng(1)
    a, b = normalize(r.standard_normal((2, 384)))[0]
    cos = a @ b
    assert np.isclose(np.sum((a - b) ** 2), 2 - 2 * cos)
    print(f"unit vectors: ||a - b||^2 = {np.sum((a - b) ** 2):.4f} = 2 - 2cos = {2 - 2 * cos:.4f}")
    q = normalize(r.standard_normal(384))[0]
    docs = normalize(r.standard_normal((100, 384)))[0]
    by_cos = np.argsort(-(docs @ q))
    by_l2 = np.argsort(np.linalg.norm(docs - q, axis=1))
    by_dot = np.argsort(-(docs @ q))
    assert (by_cos == by_l2).all() and (by_cos == by_dot).all()
    print("after normalization, ranking by cosine, by dot product and by L2 distance are identical")

    print("\nrandom directions in high dimensions are nearly orthogonal (std of cosine ~ 1/sqrt(d)):")
    for d in (8, 64, 1024):
        X = normalize(r.standard_normal((2000, d)))[0]
        c = np.sum(X[:1000] * X[1000:], 1)
        print(f"  d = {d:4d}: mean cos {c.mean():+.3f}, std {c.std():.3f}  (1/sqrt(d) = {1 / math.sqrt(d):.3f})")
        assert abs(c.std() - 1 / math.sqrt(d)) < 0.15 / math.sqrt(d)

    # Dot product without normalization rewards length: a long, generic vector becomes a "hub".
    topics = normalize(r.standard_normal((10, 64)))[0]
    docs = normalize(np.repeat(topics, 20, 0) + 0.1 * r.standard_normal((200, 64)))[0]
    hub = 3.0 * normalize(topics.mean(0))[0]        # long and pointing at "everything a bit"
    corpus = np.vstack([docs, hub])
    queries = normalize(np.repeat(topics, 10, 0) + 0.1 * r.standard_normal((100, 64)))[0]
    top_dot = np.argmax(queries @ corpus.T, 1)
    top_cos = np.argmax(queries @ normalize(corpus)[0].T, 1)
    n_dot, n_cos = int((top_dot == 200).sum()), int((top_cos == 200).sum())
    print(f"\na generic document with 3x the norm is the top hit for {n_dot}/100 queries under raw dot product,"
          f" {n_cos}/100 under cosine")
    assert n_dot > 50 and n_cos == 0


# ============================================================================= 2
def part2_anisotropy():
    header("2. Anisotropy: when every cosine is high, nothing stands out")
    r = np.random.default_rng(2)
    n, d = 600, 48
    meaning = r.standard_normal((n, d - 2))
    q_sem = meaning + 0.7 * r.standard_normal((n, d - 2))
    d_sem = meaning + 0.7 * r.standard_normal((n, d - 2))
    offset = 20.0 * normalize(r.standard_normal(d))[0]               # a direction every vector shares
    rogue_q, rogue_d = 9.0 * r.standard_normal((n, 2)), 9.0 * r.standard_normal((n, 2))  # high variance, no meaning
    Q = np.hstack([q_sem, rogue_q]) + offset
    D = np.hstack([d_sem, rogue_d]) + offset
    gold = np.arange(n)

    def avg_cos(X):
        Xn = normalize(X)[0]
        S = Xn @ Xn.T
        return (S.sum() - n) / (n * n - n)

    def recall1(Qx, Dx):
        return recall_at(normalize(Qx)[0] @ normalize(Dx)[0].T, gold, 1)

    raw = (avg_cos(D), recall1(Q, D))
    mu = D.mean(0)                                                    # statistics from the corpus only
    cen = (avg_cos(D - mu), recall1(Q - mu, D - mu))
    lam, U = np.linalg.eigh(np.cov((D - mu).T))
    W = U @ np.diag(1 / np.sqrt(lam + 1e-6)) @ U.T                    # ZCA whitening
    wht = (avg_cos((D - mu) @ W), recall1((Q - mu) @ W, (D - mu) @ W))
    share = (np.var(D[:, -2:], 0).sum()) / np.var(D, 0).sum()
    print(f"two rogue dimensions hold {share:.0%} of the variance and carry no meaning")
    print(f"  {'':<26}{'mean cosine of random pairs':>30}{'recall@1':>12}")
    for name, (c, rec) in [("raw", raw), ("mean-centered", cen), ("centered + whitened", wht)]:
        print(f"  {name:<26}{c:>30.3f}{rec:>12.1%}")
    assert raw[0] > 0.5 and abs(cen[0]) < 0.01 and abs(wht[0]) < 0.01
    assert wht[1] > raw[1] + 0.2
    print("centering removes the shared offset (cosines spread around 0); whitening also tames the rogue"
          " dimensions, which is what restores retrieval")


# ============================================================================= 3
def part3_infonce():
    header("3. A bi-encoder trained with InfoNCE")
    r = np.random.default_rng(3)
    Q, D = r.standard_normal((5, 8)), r.standard_normal((7, 8))       # 5 queries, 5 positives + 2 extra negatives
    loss, dQ, dD = info_nce(Q, D, 0.1)
    num = np.zeros_like(Q)
    for i in range(Q.shape[0]):
        for j in range(Q.shape[1]):
            e = np.zeros_like(Q)
            e[i, j] = 1e-6
            num[i, j] = (info_nce(Q + e, D, 0.1)[0] - info_nce(Q - e, D, 0.1)[0]) / 2e-6
    err = np.abs(num - dQ).max()
    assert err < 1e-6
    print(f"hand-derived InfoNCE gradient matches finite differences (max error {err:.1e})")
    B = 64
    print(f"a random encoder with a batch of {B} has loss ~ ln({B}) = {math.log(B):.2f}:"
          f" {info_nce(r.standard_normal((B, 64)), r.standard_normal((B, 64)), 1.0)[0]:.2f}"
          f" at tau = 1 (no signal, so the positive is 1 of {B})")

    print("\nretrieval over 1,000 test documents (500 queries, queries use synonyms 80% of the time):")
    Cq, Cd = count_matrix(TEST_Q), count_matrix([d["tokens"] for d in TEST_DOCS])
    oracle = np.array([[len(set(np.array(q)[:-1] // 2) & set(d["concepts"])) for d in TEST_DOCS] for q in TEST_Q])
    report("oracle (counts shared concepts)", oracle)
    lex = report("BM25 (exact words only)", bm25(Cq, Cd))
    rand = report("random, untrained encoder", dense_scores(np.random.default_rng(9).standard_normal((V, 64))))
    t0 = time.time()
    E = train_encoder()
    dense = report(f"trained bi-encoder ({time.time() - t0:.1f}s of training)", dense_scores(E))
    assert dense[0] > lex[0] + 0.35 and dense[0] > rand[0] + 0.4 and dense[1] > 0.9
    s = normalize(E)[0]
    syn = np.mean([s[word(c, 0)] @ s[word(c, 1)] for c in range(N_CONCEPT)])
    other = np.mean([s[word(c, 0)] @ s[word((c + 1) % N_CONCEPT, 0)] for c in range(N_CONCEPT)])
    print(f"\nwhat the encoder learned: cos(word, its synonym) = {syn:.2f}, cos(word, an unrelated word) ="
          f" {other:+.2f}. It was never told which words are synonyms; the contrastive loss found them")
    assert syn > 0.6 and abs(other) < 0.1
    return E


# ============================================================================= 4
def part4_temperature_and_negatives():
    header("4. Temperature and the number of negatives")
    print("temperature divides the cosines before the softmax (same 800 steps, batch 128):")
    res = {}
    for tau in (0.01, 0.05, 0.2, 1.0):
        res[tau] = recall_at(dense_scores(train_encoder(tau=tau)), GOLD, 1)
        print(f"  tau = {tau:<5} recall@1 {res[tau]:5.1%}")
    assert res[0.05] > res[1.0] + 0.1
    print("too high: every negative looks alike and gradients are weak; too low: training chases a few"
          " negatives and gets noisy")
    print("\nmore negatives per query (16 positives per batch, plus random extra negatives):")
    out = []
    for extra in (0, 48, 240):
        out.append(recall_at(dense_scores(train_encoder(batch=16, extra_neg=extra)), GOLD, 1))
        print(f"  {16 + extra - 1:>3} negatives per query: recall@1 {out[-1]:5.1%}")
    assert out[-1] > out[0]
    print("this is why embedding models train with huge batches (and tricks like GradCache to fit them)")


# ============================================================================= 5
def part5_hard_negatives(E_base):
    header("5. Hard negatives, false negatives and positive-aware filtering")
    # Mine with the part-3 model: for each training query, rank all training docs (including duplicates).
    S = encode(TRQ, E_base) @ encode(TRD, E_base).T
    pos = S[np.arange(N_TRAIN), np.arange(N_TRAIN)]
    S[np.arange(N_TRAIN), np.arange(N_TRAIN)] = -np.inf
    dup_of_doc = {int(i): N_TRAIN + j for j, i in enumerate(DUP_OF)}
    all_concepts = [set(d["concepts"]) for d in TRAIN_DOCS] + [set(d["concepts"]) for d in DUPS]
    q_concepts = [set(np.array(q)[:-1] // 2) for q in TRAIN_Q]

    order = np.argsort(-S, 1)

    def perc_pos(ratio):                                # NV-Retriever's "TopK-PercPos"
        Sx = np.where(S > ratio * pos[:, None], -np.inf, S)
        return np.argmax(Sx, 1)

    def false_negatives(hard):
        return np.mean([q_concepts[i] <= all_concepts[h] for i, h in enumerate(hard)])

    strategies = [("naive: top-ranked non-positive", order[:, 0]),
                  ("positive-aware: drop > 95% of positive", perc_pos(0.95)),
                  ("positive-aware: drop > 90% of positive", perc_pos(0.90)),
                  ("skip the top 10, take rank 11", order[:, 10])]
    with_dup = np.array(sorted(dup_of_doc))
    print(f"{len(DUP_OF)} of {N_TRAIN} training documents have a reworded duplicate in the pool; naive mining picks"
          f" that duplicate as the 'negative' {np.mean([order[i, 0] == dup_of_doc[i] for i in with_dup]):.0%}"
          " of the time")
    print(f"\n  {'mining strategy':<42}{'false negatives':>16}   (mined doc contains every query concept)")
    fn = {name: false_negatives(h) for name, h in strategies}
    for name, _ in strategies:
        print(f"  {name:<42}{fn[name]:>16.1%}")
    assert fn["skip the top 10, take rank 11"] < fn["positive-aware: drop > 90% of positive"] \
        < fn["naive: top-ranked non-positive"]

    print("\ntraining a fresh model with one mined hard negative per query, on top of in-batch negatives:")
    res = {"in-batch negatives only": report("in-batch negatives only", dense_scores(train_encoder()))}
    for name, h in strategies:
        res[name] = report(f"+ {name}", dense_scores(train_encoder(hard=h)))
    base, naive, skip = (res[k][0] for k in ("in-batch negatives only", "naive: top-ranked non-positive",
                                              "skip the top 10, take rank 11"))
    assert naive < base - 0.01 and skip > naive + 0.02 and skip >= base - 0.005
    print("a hard negative that is secretly relevant teaches the model to separate texts that mean the same"
          " thing, so naive mining makes it worse; remove the false negatives and hard negatives help")


# ============================================================================= 6
def part6_matryoshka(E_plain):
    header("6. Matryoshka: one model, many sizes")
    dims = (8, 16, 32, 64)
    E_mrl = train_encoder(dims=dims)
    print(f"  {'dims kept':>10}{'plain model':>14}{'Matryoshka':>14}   (recall@1, prefix re-normalized)")
    rows = []
    for m in dims:
        a, b = recall_at(dense_scores(E_plain, m), GOLD, 1), recall_at(dense_scores(E_mrl, m), GOLD, 1)
        rows.append((a, b))
        print(f"  {m:>10}{a:>14.1%}{b:>14.1%}")
    assert rows[0][1] > rows[0][0] + 0.1 and rows[1][1] > rows[1][0] + 0.15 and rows[2][1] > rows[2][0] + 0.08
    assert rows[-1][1] > rows[-1][0] - 0.03
    print("the plain model spreads information over all 64 dimensions; the Matryoshka loss front-loads it,"
          " so a prefix is a usable embedding, at no cost at full size")
    return E_mrl


# ============================================================================= 7
def part7_quantization(E):
    header("7. Quantization: int8, binary, rescoring")
    q, docs = encode(TEQ, E), encode(TED, E)
    d = q.shape[1]
    lo, hi = docs.min(0), docs.max(0)                     # calibrate per dimension on the corpus
    scale = (hi - lo) / 255
    d8 = np.round((docs - lo) / scale).astype(np.uint8)    # what you store
    docs_deq = d8 * scale + lo
    qb, db = q > 0, docs > 0                              # 1 bit per dimension
    hamming = (qb[:, None, :] != db[None, :, :]).sum(2)

    def rescored(cands, ref):
        S = np.full(hamming.shape, -np.inf)
        for i, c in enumerate(cands):
            S[i, c] = q[i] @ ref[c].T
        return S

    k_c = 100                                             # rescore multiplier (10) x top-k (10)
    cands = np.argsort(hamming, 1, kind="stable")[:, :k_c]
    rows = [("float32", 4 * d, q @ docs.T), ("int8 (scalar)", d, q @ docs_deq.T),
            ("binary, Hamming distance", d / 8, -hamming.astype(float)),
            (f"binary top-{k_c}, rescored with float query", d / 8, rescored(cands, np.where(db, 1.0, -1.0))),
            (f"binary top-{k_c}, rescored with int8 docs", d / 8 + d, rescored(cands, docs_deq))]
    print(f"  {'':<44}{'bytes/vector':>12}{'recall@1':>10}{'recall@10':>11}")
    out = {}
    for name, nbytes, S in rows:
        out[name] = (recall_at(S, GOLD, 1), recall_at(S, GOLD, 10))
        print(f"  {name:<44}{nbytes:>12.0f}{out[name][0]:>10.1%}{out[name][1]:>11.1%}")
    f32, i8 = out["float32"][0], out["int8 (scalar)"][0]
    b, bres = out["binary, Hamming distance"][0], out[f"binary top-{k_c}, rescored with int8 docs"][0]
    assert abs(f32 - i8) < 0.02 and b < f32 and bres > b and bres > f32 - 0.03
    x = normalize(np.random.default_rng(7).standard_normal((2, 256)))[0]
    agree = np.mean((x[0] > 0) == (x[1] > 0))
    assert abs(math.cos(math.pi * (1 - agree)) - x[0] @ x[1]) < 0.15
    print("int8 is almost free. Binary is 32x smaller; with only 64 bits it loses much of its top-1 precision"
          " (real models have 768-4096 bits) but keeps the right document in a shortlist, and rescoring that"
          " shortlist wins it back. Why sign bits work at all: the fraction of mismatched bits estimates the"
          " angle (SimHash: cos ~ cos(pi * fraction of mismatches))")


# ============================================================================= 8
def part8_late_interaction(E):
    header("8. Late interaction (ColBERT-style MaxSim) vs one vector per document")
    r = np.random.default_rng(8)
    # Long documents: 4 short documents glued together, topics may repeat.
    parts = [r.choice(len(TEST_DOCS), 4, replace=False) for _ in range(250)]
    long_toks = [sum((TEST_DOCS[i]["tokens"] for i in p), []) for p in parts]
    qs, gold = [], []
    for j, p in enumerate(parts):                  # content words only, as ColBERT skips punctuation
        qs.append(make_query(r, TEST_DOCS[p[int(r.integers(4))]]["concepts"])[:-1])
        gold.append(j)
    gold = np.array(gold)
    single = encode(pool_matrix(qs), E) @ encode(pool_matrix(long_toks), E).T
    tok = normalize(E)[0]
    all_toks = np.concatenate(long_toks)
    starts = np.cumsum([0] + [len(t) for t in long_toks[:-1]])
    maxsim = np.zeros_like(single)
    for i, q in enumerate(qs):
        sims = tok[q] @ tok[all_toks].T                                # (query tokens, all doc tokens)
        maxsim[i] = np.maximum.reduceat(sims, starts, axis=1).sum(0)  # max over each doc, sum over query
    a, b = report("single vector (mean pooled)", single, gold), report("MaxSim over token vectors", maxsim, gold)
    assert b[0] > a[0] + 0.1 and b[1] > a[1] + 0.1
    avg_len = np.mean([len(t) for t in long_toks])
    print(f"the price: {avg_len:.0f} vectors per document instead of 1 (an index ~{avg_len:.0f}x larger before"
          " compression), which is why ColBERTv2 and PLAID compress and prune")


# ============================================================================= 9
def part9_sparse(E):
    header("9. Learned sparse vectors (SPLADE-shaped): expansion and an inverted index")
    s = normalize(E)[0]
    sim = s @ s.T                                                      # stands in for the MLM head's logits

    def sparse_vec(toks, alpha=10.0, beta=7.0):
        """w_j = max over the text's tokens of log(1 + relu(alpha * sim(token, j) - beta))."""
        return np.log1p(np.maximum(alpha * sim[toks] - beta, 0)).max(0)

    c = 17
    w = sparse_vec([word(c, 1)])
    active = [int(t) for t in np.argsort(-w) if w[t] > 0]
    names = [f"{'synonym' if t % 2 else 'document word'} for concept {t // 2} ({w[t]:.2f})" for t in active]
    print(f"the query word for concept {c} activates {len(active)} vocabulary terms: {', '.join(names)}")
    assert word(c, 0) in active and len(active) <= 3
    Cq, Cd = count_matrix(TEST_Q), count_matrix([d["tokens"] for d in TEST_DOCS])
    base = report("BM25", bm25(Cq, Cd))
    Qs = np.array([sparse_vec(q[:-1]) for q in TEST_Q])
    Ds = np.array([sparse_vec(d["tokens"]) for d in TEST_DOCS])
    S = Qs @ Ds.T
    nnz = (Ds > 0).sum(1).mean()
    res = report(f"sparse with expansion ({nnz:.0f} of {V} terms/doc)", S)
    assert res[0] > base[0] + 0.3 and nnz < 0.05 * V
    print("the expansion adds the synonyms BM25 never sees; SPLADE learns this weighting end to end, with a"
          " FLOPS penalty that keeps the vectors sparse")
    # an inverted index gives the same scores while touching only the posting lists of the query's terms
    index = {}
    for j, d in enumerate(Ds):
        for t in np.nonzero(d)[0]:
            index.setdefault(int(t), []).append((j, d[t]))
    q0 = Qs[0]
    acc = np.zeros(len(Ds))
    touched = 0
    for t in np.nonzero(q0)[0]:
        for j, wt in index.get(int(t), []):
            acc[j] += q0[t] * wt
            touched += 1
    assert np.allclose(acc, S[0])
    print(f"inverted index for query 0: same scores as the dense dot product, touching {touched} postings"
          f" instead of {len(Ds) * V:,} cells")


# ============================================================================= 10
def part10_clip():
    header("10. A tiny CLIP: two encoders, one space")
    r = np.random.default_rng(10)
    A = r.standard_normal((48, N_CONCEPT + T))

    def item():
        t = int(r.integers(T))
        cs = t * K + r.choice(K, 4, replace=False)
        z = np.zeros(N_CONCEPT + T)
        z[cs] = 1                                                        # the objects in the scene
        z[N_CONCEPT + t] = 2                                             # and its overall setting
        img = np.tanh(A @ z / 2) + 0.1 * r.standard_normal(48)           # "pixels": a nonlinear view of the scene
        said = r.choice(cs, 2, replace=False)                            # a caption mentions only some objects
        cap = [TOPIC0 + t] + [word(c, r.random() < 0.5) for c in said] + [STOP0 + int(s) for s in r.choice(N_STOP, 2)]
        return t, img, cap

    data = [item() for _ in range(3500)]
    X = np.array([x[1] for x in data])
    Mt = pool_matrix([x[2] for x in data])
    labels = np.array([x[0] for x in data])
    te = slice(3000, 3500)
    d, tau = 64, 0.07
    W = r.standard_normal((48, d)) / math.sqrt(48)                       # image encoder (linear)
    Et = r.standard_normal((V, d)) / math.sqrt(d)                        # text encoder (embedding bag)
    oi, ot = Adam(W.shape, 0.01), Adam(Et.shape, 0.01)
    for _ in range(800):
        idx = r.choice(3000, 128, replace=False)
        I, Tx = X[idx] @ W, Mt[idx] @ Et
        _, dI1, dT1 = info_nce(I, Tx, tau)            # image -> text: which caption is mine?
        _, dT2, dI2 = info_nce(Tx, I, tau)            # text -> image: which image is mine?
        oi.step(W, X[idx].T @ (dI1 + dI2) / 2)
        ot.step(Et, Mt[idx].T @ (dT1 + dT2) / 2)
    zi, zt = normalize(X[te] @ W)[0], normalize(Mt[te] @ Et)[0]
    i2t = recall_at(zi @ zt.T, np.arange(500), 1)
    t2i = recall_at(zt @ zi.T, np.arange(500), 1)
    prompts = pool_matrix([[STOP0, STOP0 + 1, TOPIC0 + t] for t in range(T)])   # "a photo of <topic>"
    acc = np.mean(np.argmax(zi @ normalize(prompts @ Et)[0].T, 1) == labels[te])
    print(f"500 held-out image-caption pairs: image -> caption recall@1 {i2t:.1%}, caption -> image {t2i:.1%}"
          f" (chance {1 / 500:.1%})")
    print(f"zero-shot classification of held-out images from a text prompt per class: {acc:.1%}"
          f" (chance {1 / T:.1%}); no image was ever labeled")
    assert i2t > 0.15 and t2i > 0.15 and acc > 0.9
    print("captions mention only 2 of the 4 objects, so exact caption retrieval is hard, while the class is"
          " easy: CLIP-style models are better at the gist than at fine detail")


# ============================================================================= 11
def part11_metrics():
    header("11. Metrics and a benchmark pitfall")
    scores = np.array([[0.9, 0.8, 0.7, 0.1], [0.2, 0.9, 0.3, 0.4]])
    gold = np.array([2, 0])                                 # ranks 3 and 4
    assert recall_at(scores, gold, 1) == 0 and recall_at(scores, gold, 3) == 0.5
    assert np.isclose(mrr(scores, gold), (1 / 3 + 1 / 4) / 2)
    rel = {"d1": 3, "d2": 1}
    v = ndcg_at(["d3", "d1", "d7", "d2"], rel, 4)
    expect = (3 / math.log2(3) + 1 / math.log2(5)) / (3 / math.log2(2) + 1 / math.log2(3))
    assert np.isclose(v, expect)
    print(f"recall@1 0.0, recall@3 0.5, MRR {(1 / 3 + 1 / 4) / 2:.3f}, nDCG@4 {v:.3f}: all match hand computation")

    r = np.random.default_rng(11)
    n_models, n_queries, trials = 40, 60, 2000
    inflation, fresh_gap = [], []
    for _ in range(trials):
        true = 0.70 + 0.01 * r.standard_normal(n_models)     # 40 models that are essentially equal
        seen = r.binomial(n_queries, true) / n_queries        # their scores on a 60-query benchmark
        best = int(np.argmax(seen))
        inflation.append(seen[best] - true[best])
        fresh_gap.append(r.binomial(n_queries, true[best]) / n_queries - true[best])
    inf, fr = np.mean(inflation), np.mean(fresh_gap)
    print(f"winner's curse: pick the best of {n_models} equal models on {n_queries} queries -> its score is"
          f" inflated by {inf:+.1%} on average; on fresh queries it scores {fr:+.1%} vs its true quality")
    assert inf > 0.08 and abs(fr) < 0.01
    print("leaderboard gaps of a point or two between top models are mostly noise and selection;"
          " test on your own data")


# ============================================================================= 12
def part12_dimension_limit():
    header("12. The dimension limit: can d dimensions return every pair of n documents?")
    r = np.random.default_rng(12)

    def solvable(n, d, restarts=4, steps=2000):
        """Optimize free query and document vectors (no encoder at all) so that every query's top 2 is its pair."""
        pairs = list(combinations(range(n), 2))
        P = len(pairs)
        rel = np.zeros((P, n), bool)
        for i, (a, b) in enumerate(pairs):
            rel[i, [a, b]] = True
        for _ in range(restarts):
            Q, D = r.standard_normal((P, d)), r.standard_normal((n, d))
            oq, od = Adam(Q.shape, 0.05), Adam(D.shape, 0.05)
            for _ in range(steps):
                S = Q @ D.T
                if (np.where(rel, S, np.inf).min(1) > np.where(rel, -np.inf, S).max(1)).all():
                    return True
                G = np.zeros_like(S)           # softplus(s_neg - s_pos + 1) over every (relevant, irrelevant) pair
                for k in range(2):
                    p = np.array([pr[k] for pr in pairs])
                    sig = 1 / (1 + np.exp(-np.clip(S - S[np.arange(P), p][:, None] + 1, -30, 30)))
                    sig[rel] = 0
                    G += sig
                    G[np.arange(P), p] -= sig.sum(1)
                oq.step(Q, G @ D / P)
                od.step(D, G.T @ Q / P)
        return False

    crit = {}
    for d in (2, 3, 4):
        n = 3
        while n < 16 and solvable(n + 1, d):
            n += 1
        crit[d] = n
        print(f"  d = {d}: the largest n our optimizer solves is {n} ({n * (n - 1) // 2} pair-queries);"
              f" with {n + 1} documents it finds no solution")
    assert crit[2] < crit[3] < crit[4]
    print("the vectors were optimized directly on the test set and still ran out of room: the number of"
          " distinct top-k sets a d-dimensional space can produce is bounded (Weller et al., 2025)."
          " Real models have far more dimensions, and also far more documents and queries")


# ============================================================================= 13
def part13_cost():
    header("13. Cost at scale (illustrative prices)")
    n_chunks, tokens_per_chunk = 100_000_000, 300
    print(f"{n_chunks:,} chunks of ~{tokens_per_chunk} tokens:")
    print(f"  {'representation':<28}{'index size':>12}")
    sizes = {}
    for name, dims, bits in [("1024-d float32", 1024, 32), ("1024-d int8", 1024, 8), ("1024-d binary", 1024, 1),
                             ("256-d float32 (Matryoshka)", 256, 32), ("256-d binary", 256, 1)]:
        sizes[name] = n_chunks * dims * bits / 8 / 1e9
        print(f"  {name:<28}{sizes[name]:>9.1f} GB")
    assert np.isclose(sizes["1024-d float32"], 409.6) and np.isclose(sizes["1024-d binary"], 12.8)
    tokens = n_chunks * tokens_per_chunk
    for price in (0.02, 0.15):
        print(f"  embedding {tokens / 1e9:.0f}B tokens at ${price}/M tokens: ${tokens / 1e6 * price:,.0f}")
    assert np.isclose(tokens / 1e6 * 0.02, 600)
    print("re-indexing costs the same again every time you change models, plus running two indexes"
          " during the switch; storage and memory, not embedding calls, usually dominate the bill")


if __name__ == "__main__":
    start = time.time()
    part1_similarity()
    part2_anisotropy()
    E = part3_infonce()
    part4_temperature_and_negatives()
    part5_hard_negatives(E)
    part6_matryoshka(E)
    part7_quantization(E)
    part8_late_interaction(E)
    part9_sparse(E)
    part10_clip()
    part11_metrics()
    part12_dimension_limit()
    part13_cost()
    print(f"\nall checks passed in {time.time() - start:.0f}s")
