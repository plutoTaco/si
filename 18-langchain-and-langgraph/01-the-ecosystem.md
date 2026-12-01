# The Ecosystem & Mental Model

> "LangChain" means three things depending on who's talking: an open-source Python/TypeScript library for LLM apps, a family of libraries around it (LangGraph, Deep Agents), and a company that also sells a platform (LangSmith). Untangling them is the first step to using any of them well.

## 1. A short history

```mermaid
timeline
    title LangChain and LangGraph
    2022 : LangChain released by Harrison Chase (October) · chains, prompts, model wrappers
    2023 : LangChain becomes a company · LangSmith tracing and evals · LangChain Expression Language (LCEL)
    2024 : LangGraph (January) for stateful, cyclic agent graphs · langchain-core split out · LangGraph Platform and Studio
    2025 : Interrupt agent conference · Deep Agents harness · LangChain 1.0 and LangGraph 1.0 (October 22) with create_agent and middleware
    2026 : LangChain 1.x adds MCP support and more middleware · Managed Deep Agents · LangSmith Engine, Fleet, sandboxes
```

The arc matters because most bad advice about LangChain online is out of date. Early LangChain (2022–23) was a big library of high-level "chains" with many abstractions, and teams building custom agents often found it hard to bend. The project's answer was a split: **LangGraph**, a low-level runtime where you control every step, and a slimmer **LangChain 1.0** whose agent (`create_agent`) runs on LangGraph and is customized through middleware instead of subclassing. The 1.0 releases came with a public commitment to **no breaking changes until 2.0**, and legacy chains moved to a separate `langchain-classic` package.

## 2. The packages

| Package | What it is | Install |
|---------|-----------|---------|
| `langchain-core` | The base interfaces: messages, `Runnable`, chat-model, tool, retriever and vector-store abstractions | Pulled in by everything |
| `langchain` | The application layer: `init_chat_model`, `create_agent`, middleware, structured output, standard content blocks | `pip install langchain` |
| `langchain-<provider>` | Integrations: `langchain-anthropic`, `langchain-openai`, `langchain-google-genai`, vector stores, loaders… | One per provider |
| `langgraph` | The orchestration runtime: `StateGraph`, functional API, checkpoints, interrupts, streaming, stores | `pip install langgraph` |
| `langgraph-checkpoint-*` | Durable checkpointers: SQLite, Postgres (and others) | `pip install langgraph-checkpoint-postgres` |
| `deepagents` | An agent *harness* on top: planning, a virtual filesystem, subagents, summarization, skills | `pip install deepagents` |
| `langchain-classic` | Pre-1.0 chains and retrievers, for old code | Only when migrating |
| `langsmith` | Client SDK for tracing and evaluation | `pip install langsmith` |
| Ecosystem libraries | `langgraph-supervisor`, `langgraph-swarm` (multi-agent), `langmem` (memory), `openevals` and `agentevals` (evaluators), `langchain-mcp-adapters` | As needed |

TypeScript has the same structure under `@langchain/*` packages.

## 3. The mental model: three layers

```mermaid
flowchart TB
    H["Harness layer: Deep Agents<br/>opinionated: planning, files, subagents, prompts"]
    F["Framework layer: LangChain<br/>create_agent + middleware, models, tools, integrations"]
    R["Runtime layer: LangGraph<br/>state, steps, persistence, interrupts, streaming"]
    H -->|"built on"| F -->|"built on"| R
    YOU["Your code"] -.->|"start here for<br/>long, open-ended tasks"| H
    YOU -.->|"start here for<br/>a standard tool agent"| F
    YOU -.->|"start here for<br/>custom control flow"| R
```

The layers are designed to be mixed. A typical production system is a **LangGraph graph** whose nodes include deterministic steps, a few model calls, and one or two **`create_agent` agents** used as subgraphs, all traced in **LangSmith**. Everything at every layer is a LangGraph graph underneath, so persistence, streaming, interrupts and Studio work the same way throughout.

| Situation | Start with |
|-----------|-----------|
| "Answer questions using these 5 tools" | `create_agent` |
| "Run this approval workflow with branches, loops and a human step" | `StateGraph` |
| "Research a topic for an hour, write files, delegate sub-tasks" | `create_deep_agent` |
| "Classify this ticket" (no loop) | A single model call with structured output; no agent at all |

## 4. The commercial platform: LangSmith

The open-source libraries are MIT-licensed and work without any paid product. **LangSmith** is the company's platform, and it works with any framework or none (via its SDK or OpenTelemetry). As of late 2026, its products are:

| Area | Products |
|------|----------|
| **Observability** | Traces, threads, dashboards, alerts, AI-powered search over traces |
| **Evaluation** | Datasets, experiments, LLM-as-judge and code evaluators, online evaluators, annotation queues |
| **Improvement** | Prompt playground and hub; an "Agent Improvement Engine" that proposes fixes |
| **Runtime** | Agent Server (formerly LangGraph Platform/Server) and Studio, sandboxes for agent-generated code, managed Deep Agents, Fleet (agents for a whole company) |
| **Governance** | An LLM gateway to control model calls |

Most teams use the open-source libraries plus LangSmith tracing and evals; fewer use the hosted runtime, since a LangGraph app also deploys fine as an ordinary service ([08](08-deployment-and-production.md)).

## 5. Criticisms, and how the ecosystem answered them

A world-class engineer knows the case against a tool as well as the case for it.

| Criticism (mostly 2023–24) | What changed |
|-----------------------------|--------------|
| **Too many abstractions**: hard to see the actual prompt and control flow (Octomind's widely read [Why we no longer use LangChain for building our AI agents](https://octomind.dev/blog/why-we-no-longer-use-langchain-for-building-our-ai-agents), 2024) | LangGraph exposes the loop as plain Python functions over explicit state; `create_agent` is small and customized with middleware |
| **Breaking changes** across 0.x releases | 1.0 commitment: no breaking changes until 2.0; legacy code isolated in `langchain-classic` |
| **Hard to debug** | LangSmith traces every step; LangGraph state and history are inspectable at every checkpoint |
| **Bloat and dependency weight** | Core split into `langchain-core`, provider packages installed separately |
| **"You don't need a framework"** | Often true for simple apps (see [10](10-how-world-class-engineers-use-it.md#6-when-to-skip-the-framework)). The value is in what you'd otherwise build yourself: persistence, interrupts, streaming, durable execution, provider portability |

## 6. Alternatives you should know

| Tool | Best at | Compared to LangGraph |
|------|---------|-----------------------|
| Vendor SDKs (Anthropic, OpenAI, Google ADK, Microsoft Agent Framework) | Tight integration with one model provider | Simpler; less control over custom flows and persistence ([17/11](../17-agentic-engineering/11-frameworks-protocols-and-platforms.md)) |
| Claude Agent SDK / Managed Agents | A ready coding/filesystem agent, or a hosted one | Higher-level harness; LangGraph is a runtime you build on |
| [LlamaIndex](https://www.llamaindex.ai/) | Data and document-centric RAG and agents | Stronger out-of-the-box retrieval; LangGraph stronger at custom orchestration |
| [Haystack](https://haystack.deepset.ai/) | Production RAG pipelines | Pipeline-oriented |
| Pydantic AI, DSPy, CrewAI, Mastra | Typed agents; prompt optimization; role-based teams; TypeScript apps | See [17/11](../17-agentic-engineering/11-frameworks-protocols-and-platforms.md) |
| Temporal + raw SDK | Durable workflows with arbitrary code | Stronger general durability; you build the agent pieces yourself |
| Plain Python + provider SDK | Small, simple agents | Full control and no dependencies; you rebuild persistence, streaming and HITL as you grow |

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| [LangGraph: Intro](https://www.youtube.com/watch?v=5h-JBkySK34) | LangChain | 2:59 | The original announcement (2024) |
| [How to Build Agents That Improve Over Time: Model, Harness, Context](https://www.youtube.com/watch?v=xy_7SzwsIjM) | LangChain | 20:20 | Harrison Chase's current framing of the stack |
| [Why Own Your Intelligence? Harrison Chase Keynote (Interrupt London)](https://www.youtube.com/watch?v=XOUSuxY074U) | LangChain | 34:33 | Where the company thinks agents are going (late 2026) |
| [LangSmith: Agent observability, evaluation, and deployment](https://www.youtube.com/watch?v=IocRDxaNr3s) | LangChain | 1:14 | The platform in a minute |

## Key resources

- [LangChain and LangGraph 1.0 announcement](https://blog.langchain.com/langchain-langgraph-1dot0) (2025) and [what's new in v1](https://docs.langchain.com/oss/python/releases/langchain-v1)
- [Migration guide to v1](https://docs.langchain.com/oss/python/migrate/langchain-v1)
- [Is LangGraph used in production?](https://www.langchain.com/blog/is-langgraph-used-in-production) (LangChain blog)
- Octomind, [Why we no longer use LangChain for building our AI agents](https://octomind.dev/blog/why-we-no-longer-use-langchain-for-building-our-ai-agents) (2024): the most-cited critique

## Check yourself

1. What lives in `langchain-core`, `langchain`, `langgraph` and `deepagents`, and how do they depend on each other?
2. You need a support agent with 6 tools and an approval step before refunds. Which layer do you start at?
3. What did the 1.0 releases change, and what did they promise?
4. Do you need LangSmith to use LangGraph? Do you need LangGraph to use LangSmith?
5. Give the strongest argument against using LangChain for a new project, and the strongest argument for using LangGraph.
