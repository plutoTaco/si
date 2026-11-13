"""
06_rag_from_scratch.py: a retrieval pipeline from scratch, evaluated.

    BM25 (lexical) · a vector index · Reciprocal Rank Fusion (hybrid) · query rewriting
    recall@k and MRR on a labeled query set · a grounded, citation-ready prompt

The vector index here is a dependency-free stand-in for an embedding model: TF-IDF over character trigrams,
randomly projected to 256 dims and L2-normalized. Like a real embedding index it uses cosine similarity and is
robust to typos and word variants, but it is NOT semantic: it cannot match "money back" to "refund".
That gap is exactly what real embedding models (pass --st if sentence-transformers is installed) and
LLM query rewriting (simulated below with a tiny synonym table) are for.

Read alongside: 09-rag/01-retrieval-fundamentals.md, 02-building-the-pipeline.md, 04-evaluating-rag.md

Run:  python 06_rag_from_scratch.py                 (needs numpy)
      python 06_rag_from_scratch.py --ask "Can I get a refund after 45 days?"
"""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter

import numpy as np

# A small knowledge base for a fictional company. IDs are what the LLM would cite.
DOCS = {
    "refund-policy": "Refunds: customers can request a full refund within 30 days of purchase. After 30 days, "
                     "purchases are eligible for account credit only. Refunds are issued to the original payment method.",
    "plan-pricing": "Pricing: the Starter plan costs $12 per user per month, the Pro plan costs $29 per user per month, "
                    "and Enterprise pricing is custom. Annual billing gives a 20% discount.",
    "sso-setup": "Single sign-on (SSO) with SAML 2.0 and OIDC is available on the Enterprise plan. Admins configure "
                 "the identity provider under Settings > Security > SSO.",
    "data-retention": "Data retention: deleted projects are kept in a recoverable state for 14 days, then permanently "
                      "erased. Audit logs are retained for 1 year on Enterprise.",
    "rate-limits": "API rate limits: 600 requests per minute per API key on Pro, 3000 on Enterprise. Exceeding the "
                   "limit returns HTTP 429 with a Retry-After header.",
    "error-e1047": "Error code E1047 means the upload exceeded the 2 GB file size limit. Split the file or use the "
                   "multipart upload API.",
    "regions": "Data residency: customer data can be stored in the US, EU (Frankfurt) or APAC (Singapore) regions. "
               "Region is chosen at workspace creation and cannot be changed later.",
    "support-hours": "Support: Starter customers get email support on business days. Pro and Enterprise customers get "
                     "24/7 chat support; Enterprise also gets a named account manager.",
    "password-reset": "To reset a password, click 'Forgot password' on the login page. Reset links expire after "
                      "1 hour. Admins can force a reset for any user.",
    "export": "Exporting data: workspace owners can export all projects as JSON or CSV from Settings > Data > Export. "
              "Exports larger than 5 GB are delivered as a download link by email.",
}

# Labeled evaluation queries: (query, relevant doc ids, type). Three kinds of query stress different retrievers.
EVAL = [
    # exact identifiers and keywords: lexical search shines
    ("what does E1047 mean", {"error-e1047"}, "exact"),
    ("got HTTP 429", {"rate-limits"}, "exact"),
    ("download everything as csv", {"export"}, "exact"),
    ("SAML login", {"sso-setup"}, "exact"),
    # typos and word variants: character-level vectors shine, BM25 misses
    ("pasword resett", {"password-reset"}, "typo"),
    ("refnd", {"refund-policy"}, "typo"),
    ("ratelimits", {"rate-limits"}, "typo"),
    ("exprt to jsn", {"export"}, "typo"),
    # paraphrases with no shared words: needs semantics (real embeddings or query rewriting)
    ("how long do I have to get my money back", {"refund-policy"}, "paraphrase"),
    ("is there round-the-clock help", {"support-hours"}, "paraphrase"),
    ("move our workspace to europe", {"regions"}, "paraphrase"),
    ("how much is the pro tier", {"plan-pricing"}, "paraphrase"),
]

# Stand-in for LLM query rewriting/expansion: in production, ask a small model to rewrite the query into the
# vocabulary of the corpus (or generate several variants and fuse the results).
EXPANSIONS = {"money back": "refund", "round-the-clock": "24/7 support", "europe": "EU region data residency",
              "how much": "pricing cost", "tier": "plan", "weeks": "days"}


def rewrite(query: str) -> str:
    extra = [v for k, v in EXPANSIONS.items() if k in query.lower()]
    return query + (" " + " ".join(extra) if extra else "")

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the is are to of and or for in on at by with can i my we our do does what how it be as".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.ids = list(docs)
        self.toks = [tokenize(docs[i]) for i in self.ids]
        self.k1, self.b = k1, b
        self.avgdl = sum(map(len, self.toks)) / len(self.toks)
        self.df = Counter(t for doc in self.toks for t in set(doc))
        self.N = len(self.toks)

    def idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log((self.N - n + 0.5) / (n + 0.5) + 1)

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        q = tokenize(query)
        scores = []
        for doc_id, doc in zip(self.ids, self.toks):
            tf = Counter(doc)
            s = sum(self.idf(t) * tf[t] * (self.k1 + 1) /
                    (tf[t] + self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl)) for t in q if t in tf)
            if s > 0:                       # like a real inverted index: only documents that match a term
                scores.append((doc_id, s))
        return sorted(scores, key=lambda x: -x[1])[:k]


# ---------------------------------------------------------------------------
# Dense-style retriever (embedding stand-in) + optional real embeddings
# ---------------------------------------------------------------------------


def char_ngrams(text: str, n: int = 3) -> list[str]:
    words = TOKEN.findall(text.lower())
    grams = []
    for w in words:
        w = f"#{w}#"
        grams += [w[i:i + n] for i in range(len(w) - n + 1)]
    return grams


class VectorIndex:
    def __init__(self, docs: dict[str, str], dim: int = 256, use_st: bool = False):
        self.ids = list(docs)
        self.use_st = use_st
        if use_st:
            from sentence_transformers import SentenceTransformer  # optional dependency
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            self.matrix = self.model.encode([docs[i] for i in self.ids], normalize_embeddings=True)
            return
        grams = [char_ngrams(docs[i]) for i in self.ids]
        self.vocab = {g: j for j, g in enumerate(sorted({g for gs in grams for g in gs}))}
        df = Counter(g for gs in grams for g in set(gs))
        self.idf = np.array([math.log(len(grams) / df[g]) + 1 for g in self.vocab])
        self.proj = np.random.default_rng(0).normal(0, 1 / math.sqrt(dim), (len(self.vocab), dim))
        self.matrix = np.stack([self._embed_grams(gs) for gs in grams])

    def _embed_grams(self, grams: list[str]) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        for g, c in Counter(grams).items():
            if g in self.vocab:
                v[self.vocab[g]] = c * self.idf[self.vocab[g]]
        e = v @ self.proj
        return e / (np.linalg.norm(e) + 1e-9)       # unit length: cosine similarity == dot product

    def embed(self, text: str) -> np.ndarray:
        if self.use_st:
            return self.model.encode([text], normalize_embeddings=True)[0]
        return self._embed_grams(char_ngrams(text))

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        sims = self.matrix @ self.embed(query)
        order = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i])) for i in order]


# ---------------------------------------------------------------------------
# Hybrid: Reciprocal Rank Fusion
# ---------------------------------------------------------------------------


def rrf(result_lists: list[list[tuple[str, float]]], k: int = 60, top: int = 5) -> list[tuple[str, float]]:
    scores: Counter = Counter()
    for results in result_lists:
        for rank, (doc_id, _) in enumerate(results, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return scores.most_common(top)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate(name: str, search, k: int = 3) -> float:
    by_type: dict[str, list[int]] = {}
    rr = 0.0
    for query, relevant, kind in EVAL:
        ranked = [d for d, _ in search(query)]
        by_type.setdefault(kind, []).append(int(bool(relevant & set(ranked[:k]))))
        first = next((i for i, d in enumerate(ranked, 1) if d in relevant), None)
        rr += 1 / first if first else 0
    total = sum(sum(v) for v in by_type.values()) / len(EVAL)
    parts = "  ".join(f"{kind}={sum(v)}/{len(v)}" for kind, v in by_type.items())
    print(f"{name:26} recall@{k} = {total:5.0%}   MRR = {rr / len(EVAL):.2f}   [{parts}]")
    return total


def grounded_prompt(question: str, results: list[tuple[str, float]]) -> str:
    sources = "\n".join(f'<source id="{d}">{DOCS[d]}</source>' for d, _ in results)
    return (f"Answer using ONLY the sources below. Cite source ids in brackets after each claim, e.g. [refund-policy].\n"
            f"If the sources do not contain the answer, say you don't know.\n\n<sources>\n{sources}\n</sources>\n\n"
            f"Question: {question}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--st", action="store_true", help="use sentence-transformers embeddings if installed")
    ap.add_argument("--ask", default="Can I get my money back 6 weeks after buying?")
    args = ap.parse_args()

    bm25 = BM25(DOCS)
    vec = VectorIndex(DOCS, use_st=args.st)

    def hybrid(q):
        return rrf([bm25.search(q, k=10), vec.search(q, k=10)])

    def hybrid_rewrite(q):
        return hybrid(rewrite(q))

    print(f"{len(DOCS)} documents, {len(EVAL)} labeled queries\n")
    r_bm25 = evaluate("BM25", bm25.search)
    r_vec = evaluate("vector (char n-grams)", vec.search)
    r_hyb = evaluate("hybrid (RRF)", hybrid)
    r_rw = evaluate("hybrid + query rewriting", hybrid_rewrite)
    assert r_hyb >= max(r_bm25, r_vec) and r_rw >= r_hyb
    print("\nBM25 nails exact identifiers but misses typos; character vectors tolerate typos but have no semantics;"
          "\nfusion keeps the strengths of both; rewriting into the corpus's vocabulary fixes paraphrases."
          "\nNext upgrades: real embeddings (--st) and a cross-encoder reranker. Always measure each change.\n")

    query = rewrite(args.ask)
    results = hybrid(query)[:3]
    print(f"Top results for: {args.ask!r}  (rewritten: {query!r})")
    for d, s in results:
        print(f"  {d:16} rrf={s:.4f}")
    print("\n--- prompt that would be sent to the LLM ---\n" + grounded_prompt(args.ask, results))


if __name__ == "__main__":
    main()
