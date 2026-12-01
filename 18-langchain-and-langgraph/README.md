# 18 · LangChain, LangGraph & the LangChain Ecosystem

> LangChain is one of the most widely used open-source toolkits for building LLM applications, and **LangGraph**, its low-level orchestration runtime, is what many production agents at companies such as Klarna, LinkedIn, Uber, BlackRock, J.P. Morgan and Cisco run on. This module is a complete walkthrough: how the pieces fit, every core API with runnable code, how LangGraph works inside, the patterns teams build with it, observability and evals with LangSmith, deployment, real industry case studies, how strong engineers use (and when they avoid) the framework, and a study plan.

Versions covered: **LangChain 1.5, LangGraph 1.2, langchain-anthropic 1.7** (late 2026). The 1.0 releases (October 2025) stabilized the APIs this module uses; everything in the code is tested against the versions above.

## The ecosystem at a glance

```mermaid
flowchart TB
    subgraph OSS["Open source"]
        direction TB
        DA["Deep Agents<br/>batteries-included harness:<br/>planning, files, subagents"]
        LC["LangChain<br/>models, tools, create_agent,<br/>middleware, integrations"]
        LG["LangGraph<br/>stateful graphs, persistence,<br/>interrupts, streaming"]
        CORE["langchain-core<br/>messages, runnables, tool and model interfaces"]
        DA --> LC --> LG --> CORE
    end
    subgraph LS["LangSmith platform"]
        direction TB
        OBS["Observability<br/>traces, threads, dashboards"]
        EVAL["Evaluation<br/>datasets, experiments, online evals"]
        DEP["Deployment<br/>Agent Server, Studio, sandboxes"]
    end
    OSS -->|"traces"| OBS
    OSS -->|"deploy"| DEP
    EVAL -.-> OSS
```

| You want to… | Reach for |
|--------------|-----------|
| Call any model with one interface, use tools, get structured output | **LangChain** (`init_chat_model`, `@tool`, `with_structured_output`) |
| A standard tool-calling agent, quickly, with guardrails | **LangChain `create_agent`** + middleware |
| Custom control flow: branches, loops, parallel work, human approval, durable state | **LangGraph** `StateGraph` (or the functional API) |
| A long-running agent with planning, a filesystem and subagents out of the box | **Deep Agents** (`create_deep_agent`) |
| Traces, evals, prompt iteration, monitoring | **LangSmith** (works with or without LangChain) |
| Hosting agents with persistence, streaming and cron | **LangSmith Deployment** (Agent Server) or your own service |

## Reading order

1. [The Ecosystem & Mental Model](01-the-ecosystem.md): history, every package and product, how they layer, when to use which, criticisms and alternatives
2. [LangChain Fundamentals](02-langchain-fundamentals.md): chat models, messages and content blocks, prompts, runnables and LCEL, tools, structured output, streaming, retries and fallbacks, RAG building blocks, MCP
3. [Agents & Middleware](03-agents-and-middleware.md): `create_agent`, the agent loop, every hook and built-in middleware, human-in-the-loop, structured output strategies, memory and context
4. [LangGraph Fundamentals](04-langgraph-fundamentals.md): the Pregel/super-step execution model, state and reducers, nodes and edges, `Send`, `Command`, subgraphs, the functional API, streaming, retry/cache/timeout policies
5. [Persistence, Human-in-the-Loop & Memory](05-persistence-hitl-and-memory.md): checkpointers, threads, durability modes, interrupts, time travel, long-term memory stores
6. [Patterns & Architectures](06-patterns-and-architectures.md): workflows, ReAct, plan-and-execute, reflection, agentic RAG, supervisor and swarm multi-agent systems, map-reduce research, Deep Agents, ambient agents
7. [LangSmith: Observability & Evaluation](07-langsmith-observability-and-evals.md): tracing, datasets, evaluators, experiments, trajectory evals, online evals, prompt management
8. [Deployment & Production](08-deployment-and-production.md): Agent Server and LangSmith Deployment, self-hosting, streaming UIs, testing, versioning, cost, security, a production checklist
9. [Industry Case Studies](09-industry-case-studies.md): how fintech, banking, asset management, hiring, developer tools, customer support, healthcare and others use LangGraph, and the patterns they share
10. [How World-Class Engineers Use It](10-how-world-class-engineers-use-it.md): principles, reference architectures, code organization, a design review checklist, when to skip the framework, anti-patterns and interview questions
11. [Study Guide](11-study-guide.md): a six-week plan, courses, docs, repositories, videos, projects and a self-test

## Hands-on

- [`code/24_langgraph_from_scratch.py`](../code/24_langgraph_from_scratch.py): LangGraph's execution model rebuilt in plain Python: super-steps, reducers, conditional edges, `Send` map-reduce, `Command` handoffs, checkpoints, interrupt/resume and time travel. No dependencies
- [`code/25_langchain_langgraph.py`](../code/25_langchain_langgraph.py): the real libraries, offline with scripted fake models: LCEL, tools, structured output, `create_agent` with middleware and human approval, a custom `StateGraph` with fan-out, a review loop, retries and streaming, SQLite checkpoints surviving a restart, a long-term store, and the functional API. `--live` runs the agent on Claude

## Must-read

- ⭐ [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) and [LangChain overview](https://docs.langchain.com/oss/python/langchain/overview) (official docs)
- ⭐ [What's new in LangChain v1](https://docs.langchain.com/oss/python/releases/langchain-v1) and the [1.0 announcement](https://blog.langchain.com/langchain-langgraph-1dot0)
- ⭐ [LangGraph case studies](https://docs.langchain.com/oss/python/langgraph/case-studies): 40+ companies with sources
- [Context engineering in LangChain](https://docs.langchain.com/oss/python/langchain/context-engineering) and [Deep Agents overview](https://docs.langchain.com/oss/python/deepagents/overview)
- HumanLayer, [12-Factor Agents](https://github.com/humanlayer/12-factor-agents): principles that LangGraph makes easy to follow

## Must-watch

| Video | Channel | Length |
|-------|---------|--------|
| ⭐ [How Uber Built AI Agents That Save 21,000 Developer Hours with LangGraph](https://www.youtube.com/watch?v=Bugs0dVcNI8) | LangChain | 16:39 |
| ⭐ [How LinkedIn Built Their First AI Agent for Hiring with LangGraph](https://www.youtube.com/watch?v=NmblVxyBhi8) | LangChain | 15:24 |
| [Implementing deepagents: a technical walkthrough](https://www.youtube.com/watch?v=TTMYJAw5tiA) | LangChain | 23:40 |
| [Andrew Ng: State of AI Agents (Interrupt 2025)](https://www.youtube.com/watch?v=4pYzYmSdSH4) | LangChain | 26:58 |
| [The Agent Development Lifecycle: Build, Test, Deploy, Monitor (Interrupt 26)](https://www.youtube.com/watch?v=jWy39wavbjY) | LangChain | 44:58 |

Free courses: [LangChain Academy](https://academy.langchain.com/) (Introduction to LangChain, Introduction to LangGraph, Introduction to Deep Agents, LangSmith Essentials). More in [11 · Study Guide](11-study-guide.md) and [VIDEOS.md](../VIDEOS.md#18--langchain-and-langgraph).
