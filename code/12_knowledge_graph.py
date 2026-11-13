"""
12_knowledge_graph.py: a knowledge graph from scratch.

    entity resolution (many surface names -> one ID) · a triple store with provenance
    pattern-matching queries with variables (what Cypher / SPARQL do) · multi-hop path finding
    serializing a subgraph as grounded context for an LLM · TransE link prediction in NumPy

Read alongside: 09-rag/05-knowledge-graphs.md

Run:  python 12_knowledge_graph.py      (needs numpy)
"""

from __future__ import annotations

import re
from collections import defaultdict, deque

import numpy as np

# ---------------------------------------------------------------------------
# 1. Entity resolution: map messy surface forms to canonical IDs
# ---------------------------------------------------------------------------

SUFFIXES = r"\b(inc|corp|corporation|co|ltd|llc|gmbh|plc)\b\.?"
ALIASES = {"acme": "acme", "acme industries": "acme", "fab co": "fabco", "north region": "north_region",
           "northern region": "north_region", "port strike": "port_strike"}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text.lower())).strip()


def resolve(name: str) -> str:
    key = _clean(name)
    if key in ALIASES:                                    # known alias, e.g. "fab co"
        return ALIASES[key]
    key = _clean(re.sub(SUFFIXES, "", key))               # strip legal suffixes: "fabco ltd" -> "fabco"
    return ALIASES.get(key, key.replace(" ", "_"))


# ---------------------------------------------------------------------------
# 2. A tiny triple store with indexes and provenance
# ---------------------------------------------------------------------------


class TripleStore:
    def __init__(self):
        self.triples: set[tuple[str, str, str]] = set()
        self.source: dict[tuple[str, str, str], str] = {}
        self.by_s, self.by_p, self.by_o = defaultdict(set), defaultdict(set), defaultdict(set)

    def add(self, s: str, p: str, o: str, source: str) -> None:
        t = (resolve(s), p, resolve(o))
        self.triples.add(t)
        self.source[t] = source
        self.by_s[t[0]].add(t)
        self.by_p[t[1]].add(t)
        self.by_o[t[2]].add(t)

    def _candidates(self, s, p, o):
        """Use the most selective index for a pattern whose constants are s/p/o (None = variable)."""
        sets = [idx[k] for idx, k in ((self.by_s, s), (self.by_p, p), (self.by_o, o)) if k is not None]
        return min(sets, key=len) if sets else self.triples

    def match(self, patterns: list[tuple[str, str, str]], binding: dict | None = None):
        """Conjunctive query: every pattern must hold. Terms starting with '?' are variables."""
        binding = binding or {}
        if not patterns:
            yield dict(binding)
            return
        first, rest = patterns[0], patterns[1:]
        bound = [binding.get(x, x) if x.startswith("?") else x for x in first]
        consts = [None if b.startswith("?") else b for b in bound]
        for triple in self._candidates(*consts):
            new = dict(binding)
            ok = True
            for term, value in zip(bound, triple):
                if term.startswith("?"):
                    if new.setdefault(term, value) != value:
                        ok = False
                        break
                elif term != value:
                    ok = False
                    break
            if ok:
                yield from self.match(rest, new)

    def shortest_path(self, start: str, goal: str):
        """Breadth-first search over edges in both directions; returns the chain of triples."""
        start, goal = resolve(start), resolve(goal)
        prev = {start: None}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            if node == goal:
                break
            for t in self.by_s[node] | self.by_o[node]:
                nxt = t[2] if t[0] == node else t[0]
                if nxt not in prev:
                    prev[nxt] = (node, t)
                    queue.append(nxt)
        if goal not in prev:
            return None
        path, node = [], goal
        while prev[node]:
            node, t = prev[node]
            path.append(t)
        return path[::-1]

    def neighborhood_context(self, entity: str, hops: int = 2) -> str:
        """Serialize the k-hop neighborhood as cited facts, ready to paste into an LLM prompt."""
        frontier, seen = {resolve(entity)}, set()
        for _ in range(hops):
            nxt = set()
            for e in frontier:
                for t in self.by_s[e] | self.by_o[e]:
                    if t not in seen:
                        seen.add(t)
                        nxt |= {t[0], t[2]}
            frontier = nxt
        return "\n".join(f"- ({s}) -[{p}]-> ({o})  [source: {self.source[(s, p, o)]}]" for s, p, o in sorted(seen))


def build_supply_chain_kg() -> TripleStore:
    """Facts as an LLM extractor might return them: inconsistent names, each with provenance."""
    kg = TripleStore()
    facts = [
        ("ACME Corp.", "MAKES", "Widget X", "catalog.pdf p3"),
        ("Acme Industries", "MAKES", "Widget Y", "catalog.pdf p4"),
        ("Widget X", "USES_PART", "Chip C7", "bom_widget_x.csv"),
        ("Widget Y", "USES_PART", "Battery B2", "bom_widget_y.csv"),
        ("Chip C7", "SUPPLIED_BY", "FabCo Ltd", "suppliers.xlsx row 12"),
        ("Battery B2", "SUPPLIED_BY", "VoltWorks", "suppliers.xlsx row 31"),
        ("Fab Co", "LOCATED_IN", "Northern Region", "supplier_profiles.md"),
        ("VoltWorks", "LOCATED_IN", "South Region", "supplier_profiles.md"),
        ("Port Strike", "AFFECTS", "North Region", "news_2026_11_02.html"),
        ("Ana Silva", "CEO_OF", "Acme", "about_us.html"),
    ]
    for f in facts:
        kg.add(*f)
    return kg


# ---------------------------------------------------------------------------
# 3. TransE: entities and relations as vectors, h + r ≈ t
# ---------------------------------------------------------------------------


def transe_demo(n=40, dim=32, epochs=500, lr=0.02, margin=1.0, seed=0):
    """Synthetic KG with compositional structure: company_i -HQ_IN-> city_i, supplier_i -LOCATED_IN-> city_i,
    company_i -BUYS_FROM-> supplier_i. 25% of BUYS_FROM triples are held out. TransE can still predict them,
    because BUYS_FROM ≈ HQ_IN - LOCATED_IN in embedding space."""
    rng = np.random.default_rng(seed)
    ents = [f"company_{i}" for i in range(n)] + [f"supplier_{i}" for i in range(n)] + [f"city_{i}" for i in range(n)]
    rels = ["HQ_IN", "LOCATED_IN", "BUYS_FROM"]
    E, R = {e: j for j, e in enumerate(ents)}, {r: j for j, r in enumerate(rels)}
    triples = [(E[f"company_{i}"], R["HQ_IN"], E[f"city_{i}"]) for i in range(n)]
    triples += [(E[f"supplier_{i}"], R["LOCATED_IN"], E[f"city_{i}"]) for i in range(n)]
    buys = [(E[f"company_{i}"], R["BUYS_FROM"], E[f"supplier_{i}"]) for i in range(n)]
    rng.shuffle(buys)
    test, train = buys[: n // 4], triples + buys[n // 4:]
    train = np.array(train)

    ent = rng.normal(0, 1, (len(ents), dim))
    ent /= np.linalg.norm(ent, axis=1, keepdims=True)
    rel = rng.normal(0, 1 / np.sqrt(dim), (len(rels), dim))

    # Loss per triple: max(0, margin + ||h + r - t||^2 - ||h' + r - t'||^2), gradients written out by hand.
    for _ in range(epochs):
        for h, r, t in train[rng.permutation(len(train))]:
            h_neg, t_neg = h, t                                           # negative sample: corrupt head OR tail
            if rng.random() < 0.5:
                h_neg = rng.integers(len(ents))
            else:
                t_neg = rng.integers(len(ents))
            v_pos = ent[h] + rel[r] - ent[t]
            v_neg = ent[h_neg] + rel[r] - ent[t_neg]
            if margin + v_pos @ v_pos - v_neg @ v_neg > 0:               # hinge loss is active
                ent[h] -= lr * 2 * v_pos                                  # pull the true triple together
                ent[t] += lr * 2 * v_pos
                ent[h_neg] += lr * 2 * v_neg                              # push the corrupted triple apart
                ent[t_neg] -= lr * 2 * v_neg
                rel[r] -= lr * 2 * (v_pos - v_neg)
        ent /= np.maximum(np.linalg.norm(ent, axis=1, keepdims=True), 1.0)   # keep entities inside the unit ball

    ranks = []
    for h, r, t in test:
        dists = np.linalg.norm(ent[h] + rel[r] - ent, axis=1)            # score every entity as the tail
        ranks.append(int((dists < dists[t]).sum()) + 1)
    ranks = np.array(ranks)
    composed = rel[R["HQ_IN"]] - rel[R["LOCATED_IN"]]
    cosine = composed @ rel[R["BUYS_FROM"]] / (np.linalg.norm(composed) * np.linalg.norm(rel[R["BUYS_FROM"]]))
    return {"mrr": float((1 / ranks).mean()), "hits@1": float((ranks <= 1).mean()),
            "hits@10": float((ranks <= 10).mean()), "n_test": len(test), "n_entities": len(ents),
            "cosine": float(cosine)}


if __name__ == "__main__":
    print("1) entity resolution")
    for name in ["ACME Corp.", "Acme Industries", "Fab Co", "FabCo Ltd", "Northern Region"]:
        print(f"  {name!r:20} -> {resolve(name)}")
    kg = build_supply_chain_kg()
    print(f"  {len(kg.triples)} triples about {len(set(kg.by_s) | set(kg.by_o))} canonical entities\n")

    print("2) pattern query: which products are at risk from events affecting their suppliers' regions?")
    query = [("?product", "USES_PART", "?part"), ("?part", "SUPPLIED_BY", "?supplier"),
             ("?supplier", "LOCATED_IN", "?region"), ("?event", "AFFECTS", "?region")]
    results = list(kg.match(query))
    for b in results:
        print(f"  {b['?product']} <- {b['?part']} <- {b['?supplier']} in {b['?region']}, affected by {b['?event']}")
    assert [b["?product"] for b in results] == ["widget_x"]

    print("\n3) explain a connection: shortest path from 'Ana Silva' to 'Port Strike'")
    for s, p, o in kg.shortest_path("Ana Silva", "Port Strike"):
        print(f"  ({s}) -[{p}]-> ({o})   source: {kg.source[(s, p, o)]}")

    print("\n4) grounded context for an LLM: 2-hop neighborhood of Widget X")
    print(kg.neighborhood_context("Widget X", hops=2))

    print("\n5) TransE link prediction on held-out triples")
    m = transe_demo()
    print(f"  {m['n_entities']} entities, {m['n_test']} held-out BUYS_FROM triples")
    print(f"  MRR {m['mrr']:.2f}   Hits@1 {m['hits@1']:.0%}   Hits@10 {m['hits@10']:.0%}   "
          f"(random guessing: MRR ~{np.mean([1 / k for k in range(1, m['n_entities'] + 1)]):.2f}, "
          f"Hits@10 {10 / m['n_entities']:.0%})")
    print(f"  cosine(r_BUYS_FROM, r_HQ_IN - r_LOCATED_IN) = {m['cosine']:.2f}"
          "  (near 1 means the model discovered the composition)")
    assert m["hits@10"] > 0.5 and m["mrr"] > 0.3
