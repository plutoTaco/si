# 09 · Retrieval-Augmented Generation (RAG)

> RAG gives a model access to knowledge it wasn't trained on (private, recent, or too long-tail to be memorized) by **retrieving relevant information and putting it into the context** before generating. Introduced by [Lewis et al. (2020)](https://arxiv.org/abs/2005.11401), it is the most widely deployed LLM application pattern.

## Why RAG

| Problem with weights-only answers | How retrieval helps |
|-----------------------------------|---------------------|
| Knowledge cutoff | Index current data |
| Private / proprietary data | Index your docs; no retraining |
| Hallucination on long-tail facts | Ground answers in retrieved text |
| No attribution | Cite sources |
| Access control | Filter retrieval by the user's permissions |
| Cost of updating | Re-index a document in seconds vs. re-training |

## Architecture

```mermaid
flowchart TB
    subgraph OFF["Offline: indexing pipeline"]
        direction LR
        SRC["Sources<br/>PDFs, wikis, tickets,<br/>code, databases"] --> PARSE["Parse & clean<br/>(layout, tables, OCR)"]
        PARSE --> CHUNK["Chunk<br/>+ metadata<br/>+ contextualize"]
        CHUNK --> EMB["Embed<br/>(dense) + build<br/>BM25 index (sparse)"]
        EMB --> IDX[("Vector index +<br/>keyword index +<br/>metadata store")]
    end
    subgraph ON["Online: query pipeline"]
        direction LR
        Q["User query"] --> QT["Query understanding<br/>rewrite, expand,<br/>route, filters"]
        QT --> RET["Hybrid retrieval<br/>dense + BM25 → fuse<br/>(top 50–200)"]
        RET --> RR["Rerank<br/>cross-encoder<br/>(top 5–20)"]
        RR --> CTX["Assemble context<br/>dedupe, order,<br/>cite IDs"]
        CTX --> GEN["LLM generates<br/>grounded answer<br/>with citations"]
    end
    IDX --> RET
    ACL["Access control:<br/>user permissions"] -.-> RET
```

## RAG vs. long context vs. fine-tuning vs. agentic search

| Approach | Best when | Weak when |
|----------|-----------|-----------|
| **Long context** (just paste it in) | Corpus < ~100K–200K tokens; per-request docs; prefix caching available | Large corpora; cost/latency sensitive; context rot |
| **Classic RAG** (retrieve top-k once) | Large corpora, factoid and lookup questions, latency-sensitive | Multi-hop questions; vague queries; global "summarize everything" questions |
| **Agentic retrieval / search** (an agent issues many searches, reads, refines) | Complex research questions; codebases (grep/read tools); heterogeneous sources | Latency and cost; needs a good harness |
| **Fine-tuning** | Behavior, format, style, domain language | Facts that change; attribution; access control |

These combine: most strong systems use **hybrid retrieval as a tool inside an agent**, with long context to hold what was retrieved.

## Maturity levels

```mermaid
flowchart LR
    N["Naive RAG<br/>fixed chunks → embed →<br/>top-k → stuff prompt"] --> A["Advanced RAG<br/>hybrid search, reranking,<br/>contextual chunks, query rewriting,<br/>metadata filters, evals"]
    A --> G["Agentic RAG<br/>retrieval as tools; iterative,<br/>multi-hop, self-correcting;<br/>graph / structured sources"]
```

## Reading order

1. [Retrieval Fundamentals](01-retrieval-fundamentals.md): BM25, dense retrieval, hybrid search and RRF, ANN indexes (HNSW, IVF, PQ), metrics
2. [Building the Pipeline](02-building-the-pipeline.md): parsing, chunking, contextual retrieval, reranking, prompting for grounded answers, permissions, freshness
3. [Advanced RAG](03-advanced-rag.md): query transformations, multi-hop, Self-RAG/CRAG, RAPTOR, GraphRAG, agentic search, multimodal RAG
4. [Evaluating RAG](04-evaluating-rag.md): retrieval metrics, faithfulness, answer quality, failure taxonomy, building a golden set
5. [Knowledge Graphs & Graph-Based Retrieval](05-knowledge-graphs.md): triples and ontologies, RDF vs property graphs, SPARQL and Cypher, building KGs with LLMs, entity resolution, text-to-Cypher, GraphRAG and hybrid graph+vector retrieval, KG embeddings (TransE), when a graph is worth it

The embedding models behind dense retrieval have their own nine-chapter deep dive in [04 · Embedding Models](../04-foundation-models/03-embedding-models.md): how they are trained, compressed, benchmarked, chosen and served, ending with [how embeddings fit into a RAG pipeline](../04-foundation-models/embeddings/09-embeddings-in-rag.md).

## Hands-on

- [`code/06_rag_from_scratch.py`](../code/06_rag_from_scratch.py): BM25 + vector search + RRF fusion + a grounded prompt, pure Python/NumPy
- [`code/12_knowledge_graph.py`](../code/12_knowledge_graph.py): a triple store with pattern queries, multi-hop paths, entity resolution, LLM-ready context, and TransE link prediction

## Must-read papers & posts

- ⭐ Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (2020)
- ⭐ Karpukhin et al., [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906) (2020)
- ⭐ Anthropic, [Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (2024)
- ⭐ Gao et al., [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997) (2023)
- Asai et al., [Self-RAG](https://arxiv.org/abs/2310.11511) (2023)
- Edge et al., [From Local to Global: A GraphRAG Approach](https://arxiv.org/abs/2404.16130) (2024)
- Barnett et al., [Seven Failure Points When Engineering a RAG System](https://arxiv.org/abs/2401.05856) (2024)
- Es et al., [RAGAS: Automated Evaluation of RAG](https://arxiv.org/abs/2309.15217) (2023)
- Hogan et al., [Knowledge Graphs](https://arxiv.org/abs/2003.02320) (2021) and Pan et al., [Unifying LLMs and Knowledge Graphs: A Roadmap](https://arxiv.org/abs/2306.08302) (2023)
