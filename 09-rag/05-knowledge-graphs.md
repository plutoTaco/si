# Knowledge Graphs & Graph-Based Retrieval

## 1. Intuition

Vector search finds text that *sounds like* the question. Some questions are about **relationships** instead: *Which suppliers of our top product are in regions affected by the strike? Who reports to someone who approved this budget?* Answering them means following explicit links between things, often across several hops, and getting an exact, explainable answer. That is what a **knowledge graph** (KG) stores.

```mermaid
flowchart LR
    ACME["Acme Corp<br/>(Company)"] -- "MAKES" --> WIDGET["Widget X<br/>(Product)"]
    WIDGET -- "USES_PART" --> CHIP["Chip C7<br/>(Part)"]
    CHIP -- "SUPPLIED_BY" --> FAB["FabCo<br/>(Supplier)"]
    FAB -- "LOCATED_IN" --> REGION["North Region<br/>(Region)"]
    STRIKE["Port strike<br/>(Event)"] -- "AFFECTS" --> REGION
    ANA["Ana Silva<br/>(Person)"] -- "CEO_OF" --> ACME
```

"Is Widget X at risk from the port strike?" is a four-hop path in this graph: Widget X → Chip C7 → FabCo → North Region ← Port strike. A vector search over documents would need all four facts to sit in the retrieved chunks and the model to chain them correctly; a graph query returns the path directly, with each fact traceable to its source.

## 2. What a knowledge graph is

A KG represents knowledge as **entities** (nodes) connected by typed **relations** (edges). The atomic unit is a **triple**:

```math
(\text{head},\; \text{relation},\; \text{tail}) \quad\text{e.g.}\quad (\text{FabCo},\; \texttt{LOCATED\_IN},\; \text{North Region})
```

| Concept | Meaning |
|---------|---------|
| Entity | A thing with a stable identity (an ID, not just a name): person, company, product, gene |
| Relation / predicate | A typed, directed connection between entities |
| Attribute / property | A literal value on an entity or edge (founded: 1999, confidence: 0.92) |
| Schema / **ontology** | The allowed entity types, relation types and constraints (e.g., `SUPPLIED_BY` goes from Part to Supplier) |
| Provenance | Where each fact came from (document, row, timestamp), essential for trust and updates |

Famous KGs: [Wikidata](https://www.wikidata.org/) (100M+ items, open), DBpedia, YAGO, the Google Knowledge Graph (introduced in 2012 to power search panels), ConceptNet (commonsense), UMLS and other biomedical ontologies, and countless enterprise graphs of customers, products, assets and code. See the survey by [Hogan et al. (2020)](https://arxiv.org/abs/2003.02320).

## 3. Two data models and their query languages

| | **RDF** (Resource Description Framework) | **Property graph** |
|---|---|---|
| Unit | Triples of URIs/literals | Nodes and edges, each with labels and key–value properties |
| Schema | Ontologies in RDFS / OWL; formal semantics and reasoning | Usually schema-light, enforced by application or constraints |
| Query language | **SPARQL** (W3C standard) | **Cypher** / openCypher, and the ISO **GQL** standard (2024); Gremlin |
| Typical systems | GraphDB, Apache Jena, Virtuoso, Amazon Neptune, Wikidata Query Service | Neo4j, Memgraph, Amazon Neptune, many embedded graph engines |
| Strengths | Interoperable public data, linked data, inference | Developer-friendly, edge properties, fast traversals |

The same question in both languages:

```cypher
// Cypher: products at risk from events affecting their suppliers' regions
MATCH (p:Product)-[:USES_PART]->(:Part)-[:SUPPLIED_BY]->(s:Supplier)-[:LOCATED_IN]->(r:Region)<-[:AFFECTS]-(e:Event)
RETURN p.name, s.name, r.name, e.name
```

```sparql
# SPARQL
SELECT ?product ?supplier ?region ?event WHERE {
  ?product  :usesPart   ?part .
  ?part     :suppliedBy ?supplier .
  ?supplier :locatedIn  ?region .
  ?event    :affects    ?region .
}
```

Both are **pattern matching**: describe the shape of the subgraph you want, with variables, and the engine finds every match.

## 4. Building a knowledge graph with LLMs

LLMs made KG construction from unstructured text far cheaper than hand-built pipelines of NER and relation-extraction models.

```mermaid
flowchart TD
    DOCS["Documents, tickets, tables, code"] --> SCHEMA["Define a schema<br/>(entity types, relation types,<br/>required properties)"]
    SCHEMA --> EXTRACT["LLM extraction with structured outputs<br/>text chunk → list of (head, relation, tail, evidence)"]
    EXTRACT --> RESOLVE["Entity resolution<br/>'Acme', 'ACME Corp.', 'Acme Corporation' → one ID<br/>(aliases, embeddings + rules, human review)"]
    RESOLVE --> VALIDATE["Validate against schema & constraints<br/>drop type-violating triples, score confidence"]
    VALIDATE --> LOAD["Load into graph store<br/>with provenance (source, date, confidence)"]
    LOAD --> ENRICH["Enrich: link to external IDs (Wikidata),<br/>compute communities, summaries, embeddings"]
    LOAD -. "documents change" .-> EXTRACT
```

Practical rules:
- **Constrain the schema.** Free-form extraction produces thousands of near-duplicate relation types (`works_at`, `employed_by`, `is_employee_of`). Give the model an explicit list of types via structured outputs ([08-context-engineering/03](../08-context-engineering/03-structured-outputs-and-tool-calling.md)).
- **Entity resolution is the hard part.** Duplicate or wrongly merged entities silently corrupt every multi-hop answer. Combine string normalization, embedding similarity and attribute matching, and review high-impact merges.
- **Keep provenance on every edge**, so answers can cite sources and stale facts can be removed when a document changes or is deleted.
- **Measure extraction quality** (precision/recall of triples on a labeled sample) before trusting downstream answers.
- **Budget the cost**: extraction calls the LLM on every chunk. Use a smaller model where quality allows, and extract incrementally.

## 5. Using knowledge graphs with LLMs

[Pan et al. (2023)](https://arxiv.org/abs/2306.08302) frame three directions: KGs that enhance LLMs, LLMs that build and query KGs, and systems where the two work together. The common production patterns:

| Pattern | How it works | Good for |
|---------|-------------|----------|
| **Text-to-query** (text-to-Cypher / SPARQL) | The LLM writes a graph query from the question and the schema; the engine executes it; the LLM phrases the answer | Precise, multi-hop, aggregate questions over a curated graph |
| **Graph-augmented retrieval** | Find entities mentioned in the question, pull their k-hop neighborhood, serialize it as text into the context | Grounding answers in connected facts |
| **Hybrid vector + graph** | Vector search finds relevant chunks; their linked entities expand the context along graph edges | Mixed questions; better recall on related information |
| **GraphRAG** ([Edge et al., 2024](https://arxiv.org/abs/2404.16130)) | Build an entity graph from the corpus, cluster it into communities, summarize each, answer global questions by map-reduce over summaries | "What are the main themes across 10,000 documents?" (see [03-advanced-rag](03-advanced-rag.md)) |
| **Graph exploration by an agent** | The LLM walks the graph with tools (`neighbors(entity)`, `find_path(a, b)`), deciding each hop ([Think-on-Graph, Sun et al., 2023](https://arxiv.org/abs/2307.07697)) | Open-ended reasoning over large graphs |
| **Graph-structured memory** | Agent memories stored as entities and timestamped facts ([10-agents/03](../10-agents/03-memory.md)) | Long-lived assistants with evolving facts |

Related retrieval systems: LightRAG ([Guo et al., 2024](https://arxiv.org/abs/2410.05779)) reduces GraphRAG's indexing cost; HippoRAG ([Gutiérrez et al., 2024](https://arxiv.org/abs/2405.14831)) uses personalized PageRank over an entity graph for multi-hop retrieval. The survey by [Peng et al. (2024)](https://arxiv.org/abs/2408.08921) maps the field.

### A text-to-Cypher flow, safely

```mermaid
sequenceDiagram
    participant U as User
    participant L as LLM
    participant V as Validator
    participant G as Graph DB (read-only role)
    U->>L: question + graph schema (types, relations, examples)
    L-->>V: generated Cypher query
    V->>V: parse, allow only MATCH and RETURN, check labels exist, add LIMIT
    V->>G: run with timeout, read-only credentials
    G-->>L: rows (with source IDs)
    L-->>U: answer with the path and citations
```

Treat generated queries like generated SQL: read-only credentials, an allowlist of clauses, timeouts and row limits, and an eval set of question → expected-result pairs ([12-guardrails-and-safety](../12-guardrails-and-safety/)).

## 6. Knowledge graph embeddings

KGs are always incomplete. **KG embedding** models learn vectors for entities and relations so that true triples score high, which allows **link prediction** (guessing missing edges) and similarity search over entities.

**TransE** ([Bordes et al., 2013](https://papers.nips.cc/paper/2013/hash/1cecc7a77928ca8133fa24c4dd3a2d21-Abstract.html)): a relation is a translation in vector space.

```math
\mathbf{h} + \mathbf{r} \approx \mathbf{t}, \qquad \text{score}(h, r, t) = -\|\mathbf{h} + \mathbf{r} - \mathbf{t}\|, \qquad
\mathcal{L} = \sum \max\big(0,\; \gamma - \text{score}(h,r,t) + \text{score}(h', r, t')\big)
```

The loss pushes true triples to score at least a margin $\gamma$ above **corrupted** triples $(h', r, t')$ in which the head or tail is replaced at random (negative sampling, as in word2vec and contrastive learning).

| Model | Relation as | Handles |
|-------|-------------|---------|
| TransE (2013) | Translation $\mathbf{h} + \mathbf{r} \approx \mathbf{t}$ | One-to-one relations; struggles with one-to-many |
| DistMult ([Yang et al., 2014](https://arxiv.org/abs/1412.6575)) | Diagonal bilinear $\langle \mathbf{h}, \mathbf{r}, \mathbf{t}\rangle$ | Symmetric relations only |
| ComplEx ([Trouillon et al., 2016](https://arxiv.org/abs/1606.06357)) | Complex-valued bilinear | Asymmetric relations |
| RotatE ([Sun et al., 2019](https://arxiv.org/abs/1902.10197)) | Rotation in complex space | Symmetry, inversion, composition |
| R-GCN ([Schlichtkrull et al., 2017](https://arxiv.org/abs/1703.06103)) | GNN with relation-specific weights | Uses neighborhood structure ([01-ml-foundations/07](../01-ml-foundations/07-graph-neural-networks.md)) |

Evaluate with **MRR** and **Hits@k** on held-out triples, the same ranking metrics used for retrieval ([01-retrieval-fundamentals](01-retrieval-fundamentals.md)).

## 7. When to use a knowledge graph

| Use a KG when... | Plain vector RAG is enough when... |
|------------------|-----------------------------------|
| Questions follow relationships across several hops | Answers live inside individual passages |
| You need exact answers, counts, aggregations or paths | Approximate, semantic matching is fine |
| Explainability matters: show the chain of facts | Citing a passage is enough |
| The domain already has structured data (CRM, ERP, catalogs, code dependencies, ontologies) | The knowledge is mostly prose |
| Entities are long-lived and referenced from many documents | Documents are independent |
| You need global, corpus-level summaries (GraphRAG) | Questions are local |

Costs to weigh: schema design, extraction and entity-resolution quality, keeping the graph in sync with sources, and a second datastore to operate. Many teams get most of the value from **metadata filters plus hybrid search**, and add a graph only for the relationship-heavy questions their evals show they're failing ([04-evaluating-rag](04-evaluating-rag.md)).

> Build it: [`code/12_knowledge_graph.py`](../code/12_knowledge_graph.py) builds a small triple store from scratch with pattern-matching queries, multi-hop path finding, entity resolution, context serialization for an LLM, and a TransE model trained for link prediction.

## Key resources

- ⭐ Hogan et al., [Knowledge Graphs](https://arxiv.org/abs/2003.02320) (ACM Computing Surveys, 2021): the comprehensive survey
- ⭐ Pan et al., [Unifying Large Language Models and Knowledge Graphs: A Roadmap](https://arxiv.org/abs/2306.08302) (2023)
- ⭐ Edge et al., [From Local to Global: A GraphRAG Approach](https://arxiv.org/abs/2404.16130) (2024)
- Peng et al., [Graph Retrieval-Augmented Generation: A Survey](https://arxiv.org/abs/2408.08921) (2024)
- Bordes et al., [Translating Embeddings for Modeling Multi-relational Data (TransE)](https://papers.nips.cc/paper/2013/hash/1cecc7a77928ca8133fa24c4dd3a2d21-Abstract.html) (2013)
- Sun et al., [Think-on-Graph](https://arxiv.org/abs/2307.07697) (2023)
- Stanford [CS224W](https://web.stanford.edu/class/cs224w/) lectures on knowledge graphs and reasoning
- [Neo4j Cypher manual](https://neo4j.com/docs/cypher-manual/current/) and the [W3C SPARQL specification](https://www.w3.org/TR/sparql11-query/)

## Check yourself

1. What is a triple, and why must entities have IDs rather than just names?
2. Compare RDF and property graphs. When would you pick each?
3. Write a Cypher query that finds everyone two management levels below a given person.
4. Why is entity resolution the hardest step in building a KG from text, and how would you measure it?
5. Explain TransE's scoring function and why it needs negative sampling.
6. Your RAG system fails on "which customers bought products from suppliers in region X?". Design a fix and explain how you'd evaluate it.
