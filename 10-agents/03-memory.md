# Memory

LLMs are stateless: each call starts from nothing but the context you send. **Memory** is whatever the system does to carry information across steps, sessions and users.

## 1. Types of memory

Borrowing from cognitive science (as in [CoALA, Sumers et al., 2023](https://arxiv.org/abs/2309.02427)):

| Type | Human analogy | Agent implementation | Example |
|------|---------------|----------------------|---------|
| **Working** | What you're thinking about now | The context window | Current conversation, recent tool results |
| **Episodic** | Memories of past events | Logs/summaries of past sessions, retrievable | "Last week the user's deploy failed because of a missing env var" |
| **Semantic** | Facts you know | Knowledge base, user profile, vector store | "User prefers TypeScript; company uses Postgres" |
| **Procedural** | Skills, how-to | System prompt, instruction files, skills, fine-tuned weights | "To release, run `make release` then tag" |

```mermaid
flowchart TB
    subgraph CW["Working memory: context window"]
        cur["Current task, recent turns, tool results"]
    end
    subgraph LT["Long-term memory: outside the window"]
        ep[("Episodic<br/>session logs, summaries")]
        se[("Semantic<br/>facts, profiles, KB")]
        pr[("Procedural<br/>instructions, skills")]
    end
    LT -- "retrieve / load (select)" --> CW
    CW -- "write / consolidate" --> LT
```

## 2. Short-term memory: managing the conversation

| Strategy | How | Trade-off |
|----------|-----|-----------|
| Full buffer | Send the whole history | Simple; grows without bound; context rot |
| Sliding window | Last N turns | Forgets early facts and instructions |
| Summary + recent | Rolling summary of old turns + last N verbatim | Good default; summary quality matters |
| **Compaction** | At a threshold, summarize state (goal, decisions, open issues, key references) and restart | Standard in long-running agents |
| Tool-result clearing | Replace consumed tool outputs with stubs | Cheap, large savings |

## 3. Long-term memory: implementations

- **File-based memory**: the agent reads and writes Markdown files (`NOTES.md`, a memory directory, project instruction files). Transparent, human-editable, version-controllable, works with any model. Widely used by coding agents.
- **Vector memory**: embed memories and retrieve by similarity to the current context. Good for large, unstructured memory; retrieval errors are invisible.
- **Structured profiles / key-value**: explicit fields (preferences, settings), easy to inspect and edit.
- **Knowledge graphs**: entities and relations extracted from interactions (e.g., [Zep/Graphiti](https://arxiv.org/abs/2501.13956)), good for evolving facts with timestamps. See [09-rag/05](../09-rag/05-knowledge-graphs.md) for how KGs are built and queried.
- **OS-style virtual context**: MemGPT ([Packer et al., 2023](https://arxiv.org/abs/2310.08560)) treats the context window like RAM and external stores like disk, with the model paging information in and out via tool calls (the basis of Letta).
- **Memory tools in APIs**: several model providers offer built-in memory tools or managed memory features.

## 4. The hard parts

1. **What to write.** Not everything is worth remembering. Good write policies store stable facts, explicit user preferences, decisions with their reasons, and lessons from failures, not transient chatter.
2. **When to retrieve.** Retrieving irrelevant memories pollutes context. Retrieve on relevance, recency and importance (the scoring used by [Generative Agents, Park et al., 2023](https://arxiv.org/abs/2304.03442)).
3. **Updating and forgetting.** Facts change ("moved to Berlin"). Memories need timestamps, supersession and deletion; stale memories cause confident wrong behavior.
4. **Consolidation.** Periodically merge duplicates, resolve contradictions and summarize episodes into semantic facts, much as sleep consolidates human memory.
5. **Privacy and consent.** Users should be able to see, edit and delete what's remembered. Memory must respect tenancy and permissions. Comply with data-protection law.
6. **Memory poisoning.** An attacker who can get text into memory (via a document, email or web page the agent read) gets persistent influence over all future sessions. Treat memory writes from untrusted content as high-risk; this is OWASP Agentic risk "memory and context poisoning" ([12-guardrails-and-safety/01](../12-guardrails-and-safety/01-threat-model.md)).

## 5. A practical default

```mermaid
flowchart LR
    S["Session start"] --> L["Load: system prompt + project instruction file<br/>+ small user profile + index of memories"]
    L --> W["Work: context window<br/>(compaction when ~70% full)"]
    W --> N["Agent writes notes/progress file as it goes"]
    N --> E["Session end: write summary of decisions,<br/>open issues, learned preferences"]
    E --> C["Periodic consolidation job:<br/>dedupe, update, prune"]
```

Start with **files + summaries**. Add vector retrieval when memory grows beyond what an index file can describe. Always make memory **inspectable**.

## Key resources

- ⭐ Sumers et al., [Cognitive Architectures for Language Agents (CoALA)](https://arxiv.org/abs/2309.02427) (2023)
- ⭐ Packer et al., [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560) (2023)
- Park et al., [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442) (2023)
- Rasmussen et al., [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/abs/2501.13956) (2025)
- LangChain, [Memory for agents](https://blog.langchain.com/memory-for-agents/) (2024)
- Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents): structured note-taking

## Check yourself

1. Map working, episodic, semantic and procedural memory to concrete implementations.
2. What should a compaction summary contain for a coding agent?
3. Why is file-based memory popular despite being "low tech"?
4. How would you handle a remembered fact that becomes false?
5. Describe a memory-poisoning attack and two defenses.
