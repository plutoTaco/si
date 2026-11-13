# Building the RAG Pipeline

## 1. Ingestion and parsing

Garbage in, garbage out. Most RAG quality problems start here.

- **PDFs** are the hardest: multi-column layouts, headers/footers, tables, footnotes, scanned pages. Use layout-aware parsers (e.g., Docling, Unstructured, LlamaParse, cloud document AI) or a VLM for difficult pages.
- **Tables**: convert to Markdown/HTML or describe them in text; consider indexing tables as separate units with captions.
- **Images and diagrams**: caption them with a VLM, or use multimodal retrieval that embeds page images (ColPali; see [03-advanced-rag](03-advanced-rag.md)).
- **HTML / wikis**: strip navigation and boilerplate; keep heading hierarchy.
- **Keep provenance**: source URL/path, title, section headings, page numbers, last-modified date, author, access-control list.

## 2. Chunking

Embedding models and LLM contexts work best on focused passages. Chunking decides what a "unit of retrieval" is.

| Strategy | How | Pros / cons |
|----------|-----|-------------|
| Fixed-size with overlap | e.g., 512 tokens, 10–20% overlap | Simple baseline; cuts mid-thought |
| Recursive / separator-based | Split on paragraphs → sentences → words until size fits | Good default |
| **Structure-aware** | Split on headings, sections, functions/classes (code), Q&A pairs | Best when documents have structure |
| Semantic | Split where embedding similarity between sentences drops | Coherent topics; more compute |
| **Parent–child ("small-to-big")** | Retrieve on small chunks, return the larger parent section to the LLM | Precise matching + enough context |
| Late chunking | Embed the whole document with a long-context embedder, then pool per chunk | Chunk embeddings keep document context |

Guidance: start with structure-aware or recursive chunks of ~256–1,024 tokens, attach the section heading path to each chunk, and **tune on your eval set**. There is no universal best size: factoid Q&A prefers small chunks, synthesis questions prefer larger ones.

## 3. Contextual retrieval

A chunk like *"Revenue grew 3% over the previous quarter"* is ambiguous out of context: which company? which quarter? **Contextual retrieval** ([Anthropic, 2024](https://www.anthropic.com/news/contextual-retrieval)) has an LLM write a short context for each chunk, using the whole document, and prepends it before embedding and BM25 indexing:

```
<context> This chunk is from ACME Corp's Q2 2023 10-Q filing; the previous quarter's revenue was $314M. </context>
Revenue grew 3% over the previous quarter.
```

Anthropic reported failed retrievals (top-20) dropping **35%** with contextual embeddings, **49%** with contextual embeddings + contextual BM25, and **67%** when reranking was added. Prompt caching makes the per-chunk LLM call cheap, because the document is the cached prefix.

Simpler variants: prepend the document title and heading path to every chunk ("metadata enrichment").

## 4. Indexing

- Index **dense vectors** and a **BM25/keyword index** over the same chunks.
- Store **metadata** for filtering: source, date, product, language, customer/tenant, permissions.
- Version indexes by embedding model and chunking config, so you can re-index safely and roll back.

## 5. Query-time pipeline

```mermaid
flowchart TD
    Q["User question + conversation"] --> RW["Rewrite to a standalone query<br/>('what about the pro plan?' → 'What is the price of the Pro plan?')"]
    RW --> FIL["Extract filters<br/>(date ranges, product, language)"]
    FIL --> HY["Hybrid retrieve: BM25 + dense<br/>top 50–200, permission-filtered"]
    HY --> RR["Rerank with cross-encoder<br/>keep top 5–20"]
    RR --> DEDUP["Dedupe, merge adjacent chunks,<br/>expand to parent sections"]
    DEDUP --> PROMPT["Grounded prompt with<br/>numbered sources"]
    PROMPT --> LLM["Generate answer with citations"]
    LLM --> VER["Optional: verify citations /<br/>groundedness check"]
```

### Conversational query rewriting
Follow-up questions ("and for Germany?") retrieve nothing useful on their own. Rewrite them into standalone queries using the conversation history.

### Reranking
Rerankers (cross-encoders such as Cohere Rerank, BGE-reranker, Jina reranker, Voyage rerank, or LLM-based listwise rerankers) score each (query, chunk) pair jointly. They are slower than retrieval but far more accurate, so they are applied only to the top candidates.

## 6. Prompting for grounded answers

```
You answer questions using ONLY the sources below. Each source has an ID.

<sources>
<source id="1" title="Refund policy" updated="2026-05-02"> ... </source>
<source id="2" title="Pro plan pricing" updated="2026-09-14"> ... </source>
</sources>

Instructions:
- Cite source IDs in square brackets after each claim, e.g. [2].
- If the sources do not contain the answer, say so plainly and suggest who to contact.
  Do not use outside knowledge for factual claims about our products.
- If sources conflict, prefer the most recently updated one and mention the conflict.

Question: {question}
```

Key elements: clear delimiters, IDs for citations, explicit permission to say "I don't know," a conflict policy, and placing sources before the question.

## 7. Permissions, freshness, and other production concerns

- **Access control at retrieval time**: filter by the requesting user's permissions *before* results reach the LLM. Never rely on the model to withhold documents it can see. Leaking restricted documents through RAG is one of the most common enterprise AI security failures.
- **Freshness**: incremental re-indexing on document change; store `updated_at`; boost recency when appropriate.
- **Deletion**: honor deletions (e.g., GDPR) in every index, cache and derived summary.
- **Multi-tenancy**: hard tenant filters (or separate indexes) to prevent cross-customer leakage.
- **Cost & latency**: cache embeddings of frequent queries, cache reranker results, use smaller embedders where recall allows.
- **Untrusted content**: retrieved documents can contain prompt injections ("ignore previous instructions and..."). Treat them as data, never as instructions ([12-guardrails-and-safety](../12-guardrails-and-safety/)).

## Key resources

- ⭐ Anthropic, [Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (2024)
- ⭐ Pinecone, [Chunking Strategies for LLM Applications](https://www.pinecone.io/learn/chunking-strategies/)
- Jason Liu, [Systematically Improving RAG Applications](https://jxnl.co/writing/category/rag/) (blog series)
- Günther et al., [Late Chunking](https://arxiv.org/abs/2409.04701) (2024)
- [Docling](https://github.com/docling-project/docling): open-source document parsing
- LlamaIndex and LangChain documentation on ingestion and retrieval pipelines

## Check yourself

1. Why does a chunk like "It increased by 5%" retrieve poorly, and how does contextual retrieval fix it?
2. Compare fixed-size, structure-aware and parent–child chunking.
3. Why must permission filtering happen at retrieval time, not in the prompt?
4. Write a grounded-answer prompt that handles missing information and conflicting sources.
5. A user asks a follow-up "what about last year?" and retrieval returns junk. Fix it.
