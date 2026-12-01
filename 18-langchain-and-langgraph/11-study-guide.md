# Study Guide

> A six-week plan to go from "I've seen a LangChain tutorial" to "I can design, build, evaluate and deploy a production LangGraph system and defend every choice." It mixes this module's chapters, the two code files, free official courses, docs, source code and projects. Budget 6–10 hours a week.

## 0. Before you start

You'll get much more from this module if you've done:

- [17-agentic-engineering](../17-agentic-engineering/) chapters 01–04 (the agent loop, tools, architectures), or at least [10-agents](../10-agents/)
- [08-context-engineering](../08-context-engineering/) (prompts, structured outputs, tool calling)
- [09-rag](../09-rag/) chapters 01–03 if you'll build retrieval

Setup:

```bash
pip install "langchain>=1.5" "langgraph>=1.2" langgraph-checkpoint-sqlite   # offline demos
pip install langchain-anthropic "langgraph-cli[inmem]"                       # real models, local server + Studio
python code/24_langgraph_from_scratch.py
python code/25_langchain_langgraph.py          # offline; add --live to use Claude (needs ANTHROPIC_API_KEY)
```

## 1. Six-week plan

| Week | Read | Build | Watch / course | Checkpoint |
|------|------|-------|----------------|------------|
| **1. Ecosystem and LangChain** | [01](01-the-ecosystem.md), [02](02-langchain-fundamentals.md) | Run `code/25` parts 1–3. Build an LCEL triage chain with structured output and a fallback model | Academy: *Introduction to LangChain* | Explain the three layers (framework, runtime, harness) and when LCEL is the wrong tool |
| **2. Agents and middleware** | [03](03-agents-and-middleware.md) | Run part 4. Build a `create_agent` support agent with three tools, a summarization middleware, a tool-call limit and HITL on one tool | GrabDuck's middleware videos ([03](03-agents-and-middleware.md#watch)) | Write a custom `wrap_tool_call` middleware that blocks cross-tenant access |
| **3. LangGraph core** | [04](04-langgraph-fundamentals.md) | Read and run `code/24`; break it on purpose (remove a reducer, remove the exit condition). Rebuild part 5 of `code/25` from memory | Academy: *Introduction to LangGraph* | Explain a super-step, `Send` and `Command` on a whiteboard |
| **4. Persistence and patterns** | [05](05-persistence-hitl-and-memory.md), [06](06-patterns-and-architectures.md) | Add Postgres (or SQLite) persistence, an approval interrupt, time travel and a user-memory store to your week-2 agent. Then build an agentic RAG graph | Academy: *Introduction to Deep Agents* | Kill your process mid-run and resume it correctly |
| **5. Evals and observability** | [07](07-langsmith-observability-and-evals.md) | Trace everything; create a 30-example dataset from your own runs; write a code evaluator and a trajectory evaluator; add a pytest eval to CI | Academy: *Quickstart: LangSmith Essentials*; the LangSmith Evaluations playlist | Show a regression caught by your eval suite |
| **6. Production and case studies** | [08](08-deployment-and-production.md), [09](09-industry-case-studies.md), [10](10-how-world-class-engineers-use-it.md) | Serve your agent with `langgraph dev` and a `useStream` or Agent Chat UI frontend, or your own FastAPI service. Run the production checklist | Three case-study talks from [09](09-industry-case-studies.md#watch) | Present your system with a design review checklist and defend each choice |

## 2. Free official courses

[LangChain Academy](https://academy.langchain.com) courses are free (the paid offering is the *LangChain Certified Agent Engineer* exam). Start with:

1. **Introduction to LangChain** (Python)
2. **Introduction to LangGraph** (Python)
3. **Introduction to Deep Agents**
4. **Quickstart: LangSmith Essentials**

Academy has also run courses on LangGraph essentials and on ambient agents; their trailers are linked in [04](04-langgraph-fundamentals.md#watch) and [05](05-persistence-hitl-and-memory.md#watch).

## 3. Docs reading list (in order)

1. [LangChain overview](https://docs.langchain.com/oss/python/langchain/overview) → [What's new in v1](https://docs.langchain.com/oss/python/releases/langchain-v1)
2. [Middleware](https://docs.langchain.com/oss/python/langchain/middleware) → [structured output](https://docs.langchain.com/oss/python/langchain/structured-output) → [context engineering](https://docs.langchain.com/oss/python/langchain/context-engineering)
3. [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) → [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) → [workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents)
4. [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence) → [interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) → [durable execution](https://docs.langchain.com/oss/python/langgraph/durable-execution) → [memory](https://docs.langchain.com/oss/python/langgraph/add-memory)
5. [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming) → [subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs) → [functional API](https://docs.langchain.com/oss/python/langgraph/functional-api) → [Pregel runtime](https://docs.langchain.com/oss/python/langgraph/pregel)
6. [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview) → [multi-agent](https://docs.langchain.com/oss/python/langchain/multi-agent)
7. [LangSmith evaluation](https://docs.langchain.com/langsmith/evaluation) → [observability](https://docs.langchain.com/langsmith/observability) → [Agent Server](https://docs.langchain.com/langsmith/agent-server)
8. [Testing](https://docs.langchain.com/oss/python/langchain/test) → [migration guide](https://docs.langchain.com/oss/python/migrate/langchain-v1)

## 4. Source code worth reading

| Repo | Read for |
|------|----------|
| [langgraph](https://github.com/langchain-ai/langgraph) | The Pregel loop, channels and reducers, checkpointer interface. Compare with `code/24` |
| [langchain](https://github.com/langchain-ai/langchain) | `create_agent` and the built-in middleware: short, readable examples of hooks |
| [deepagents](https://github.com/langchain-ai/deepagents) | How a harness is assembled from middleware: planning, filesystem, subagents |
| [open_deep_research](https://github.com/langchain-ai/open_deep_research) | A real map-reduce research agent |
| [langgraph-supervisor-py](https://github.com/langchain-ai/langgraph-supervisor-py), [langgraph-swarm-py](https://github.com/langchain-ai/langgraph-swarm-py) | Multi-agent handoffs with `Command` |
| [agent-chat-ui](https://github.com/langchain-ai/agent-chat-ui) | A frontend for deployments, including interrupts |
| [langmem](https://github.com/langchain-ai/langmem), [openevals](https://github.com/langchain-ai/openevals), [agentevals](https://github.com/langchain-ai/agentevals) | Memory extraction; ready-made evaluators |

## 5. Projects

Build these in order. Each has a "done when" you can check.

| # | Project | Uses | Done when |
|---|---------|------|-----------|
| 1 | **Ticket triager** | LCEL, structured output (`json_schema`), fallbacks | 95%+ correct on a 50-ticket dataset you labeled |
| 2 | **Support agent with approvals** | `create_agent`, 3+ tools, HITL, summarization, limits | Refunds always pause for approval; a 40-turn conversation stays under your token budget |
| 3 | **Durable workflow** | StateGraph, Postgres or SQLite checkpointer, retries, idempotent side effects | Killing the process at any node and resuming gives the same final result with no duplicate side effects |
| 4 | **Agentic RAG over your docs** | Retrieval tool, grading, query rewriting, groundedness check | Every answer cites sources; a groundedness evaluator passes 90%+ |
| 5 | **Research agent** | `Send` fan-out, subgraphs or Deep Agents, citations | Produces a cited report; parallel researchers finish in one super-step |
| 6 | **Eval pipeline** | LangSmith datasets, code + LLM-judge + trajectory evaluators, pytest in CI | A deliberately bad prompt change fails CI |
| 7 | **Deployed app** | `langgraph.json`, Agent Server or FastAPI, `useStream`/Agent Chat UI, auth | A second user can't see the first user's threads or memories |
| 8 | **Capstone: an ambient agent** | Event triggers, interrupts to an inbox, long-term memory, online evals | Runs for a week on real events with a dashboard of quality, cost and latency |

## 6. Self-test

You're done with this module when you can, without notes:

- [ ] Draw the LangChain/LangGraph/Deep Agents/LangSmith stack and say what each layer is for
- [ ] Explain super-steps, reducers, `Send`, `Command`, interrupts and checkpoints, and implement a toy version (as in `code/24`)
- [ ] Build a `create_agent` agent with custom middleware and human approval
- [ ] Choose the right pattern (workflow, agent, supervisor, swarm, deep agent) for a given problem and justify it
- [ ] Set up tracing, a dataset, evaluators and CI evals
- [ ] Deploy an agent with persistence, streaming, auth and per-thread concurrency control
- [ ] Explain two industry case studies' architectures and what you'd copy
- [ ] Argue when *not* to use the framework

## 7. Staying current

The ecosystem moves fast. Every quarter, check:

- The [LangChain changelog and release notes](https://docs.langchain.com/oss/python/releases/langchain-v1) and the [LangChain blog](https://www.langchain.com/blog)
- Talks from the **Interrupt** conference on the [LangChain YouTube channel](https://www.youtube.com/@LangChain)
- New [customer stories](https://www.langchain.com/customers): they show which patterns are spreading
- Your own pinned versions: upgrade on a branch, run your eval suite, read the diff of behavior

## Watch (a curated path)

| Order | Video | Channel | Length |
|-------|-------|---------|--------|
| 1 | [LangGraph: Intro](https://www.youtube.com/watch?v=5h-JBkySK34) | LangChain | 2:59 |
| 2 | [Build AI Agents in LangChain with create_agent](https://www.youtube.com/watch?v=qVJV0YpcCIo) | sayanteka chakraborty | 9:10 |
| 3 | [LangChain 1.0 Unpacked: Middleware and Human-in-the-Loop](https://www.youtube.com/watch?v=fJ9o0EPXdHk) | GrabDuck! | 16:59 |
| 4 | [LangGraph Complete Course For Beginners](https://www.youtube.com/watch?v=DtW_Lc9hYoU) | Ansh Lamba | 6:12:21 |
| 5 | [Implementing deepagents: a technical walkthrough](https://www.youtube.com/watch?v=TTMYJAw5tiA) | LangChain | 23:40 |
| 6 | [LangSmith Evaluations (playlist)](https://www.youtube.com/playlist?list=PLfaIDFEXuae0um8Fj0V4dHG37fGFU8Q5S) | LangChain | 33 videos |
| 7 | [How Uber Built AI Agents That Save 21,000 Developer Hours with LangGraph](https://www.youtube.com/watch?v=Bugs0dVcNI8) | LangChain | 16:39 |
| 8 | [How JP Morgan Built An AI Agent for Investment Research with LangGraph](https://www.youtube.com/watch?v=yMalr0jiOAc) | LangChain | 14:11 |
| 9 | [The Agent Development Lifecycle: Build, Test, Deploy, Monitor](https://www.youtube.com/watch?v=jWy39wavbjY) | LangChain | 44:58 |
| 10 | [Andrew Ng: State of AI Agents](https://www.youtube.com/watch?v=4pYzYmSdSH4) | LangChain | 26:58 |

All videos in this module are also listed in [VIDEOS.md](../VIDEOS.md#18--langchain-and-langgraph).
