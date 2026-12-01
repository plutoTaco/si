# Deployment & Production

> A LangGraph app in a notebook is a function. In production it needs an API, durable storage, a task queue, streaming to a UI, per-thread concurrency control, scheduled runs, authentication, monitoring and a way to ship new versions safely. You can use LangChain's **Agent Server** (part of LangSmith), which provides these for any LangGraph graph, or build them yourself around the open-source library. This chapter covers both, plus testing, migration and a production checklist.

General production practice (SLOs, cost, latency, incident response) is in [14-production](../14-production/); durable execution in general is in [17/06](../17-agentic-engineering/06-reliability-and-durable-execution.md).

## 1. The shape of a deployed agent

```mermaid
flowchart TB
    subgraph C["Clients"]
        direction LR
        UI["Web UI<br/>(useStream)"]
        SDK["Backend services<br/>(LangGraph SDK)"]
        MCP["MCP / A2A clients"]
    end
    subgraph AS["Agent Server"]
        direction LR
        API["HTTP API:<br/>assistants, threads, runs,<br/>crons, store"]
        Q["Task queue"]
        W["Workers run<br/>your graphs"]
        API --> Q --> W
    end
    PG[("Postgres:<br/>threads, runs,<br/>checkpoints, store")]
    RD[("Redis:<br/>signals and streaming<br/>(ephemeral)")]
    LS["LangSmith:<br/>traces, evals"]
    C --> API
    W --> PG
    W --> RD
    W -.-> LS
```

Whether you use the Agent Server or build your own, these are the parts you need. In the Agent Server, the API server enqueues each run and a queue worker executes it; Postgres holds assistants, threads, runs, checkpoints and the store, while Redis carries only ephemeral data (cancellation signals and streamed events between API servers and workers). If a worker dies, the run resumes from its last checkpoint.

## 2. Project layout and `langgraph.json`

```text
support-agent/
├── langgraph.json
├── pyproject.toml          # dependencies
├── .env                    # secrets for local dev (never commit)
└── src/support/
    ├── graph.py            # builds and exports the compiled graph
    ├── tools.py
    └── prompts.py
```

```json
{
  "dependencies": ["."],
  "graphs": {
    "support_agent": "./src/support/graph.py:app"
  },
  "env": "./.env"
}
```

`graphs` maps an ID to a compiled graph (or a function that builds one). Don't configure a checkpointer or store in graph code you deploy to the Agent Server: the server injects its own at runtime and needs to manage them.

## 3. Local development with Studio

```bash
pip install -U "langgraph-cli[inmem]"
langgraph dev            # API on http://127.0.0.1:2024, opens Studio in the browser
```

`langgraph dev` runs the Agent Server in memory with hot reload. **Studio** connects to it and shows your graph, lets you run it, inspect state at every step, edit state, fork from any checkpoint, answer interrupts and open each run's trace. It's the fastest way to debug control flow. For production you deploy with persistent Postgres; `langgraph build` produces a Docker image.

## 4. Agent Server concepts

| Concept | What it is |
|---------|------------|
| **Assistant** | A graph plus a configuration (model, prompt, tools). Versioned, so you can run several configs of one graph and roll back |
| **Thread** | A persistent conversation or job with its checkpoint history |
| **Run** | One execution of an assistant on a thread: streamed, waited on, or in the **background**. **Stateless** runs use no thread |
| **Cron** | A scheduled run (for example a daily report), on a new or existing thread |
| **Webhook** | A URL called when a run finishes |
| **Store** | The long-term memory store ([05](05-persistence-hitl-and-memory.md#6-long-term-memory-stores)), served over the API |
| **Double-texting** | What happens when a user sends a new message while a run on that thread is still going: `multitask_strategy` is `reject`, `enqueue`, `interrupt` or `rollback` |
| **MCP and A2A endpoints** | Expose deployed agents as MCP tools or to other agents over the A2A protocol |
| **Auth** | Custom authentication handlers, plus per-user rules for threads and the store |

Calling a deployment from Python with the LangGraph SDK:

```python
from langgraph_sdk import get_client

client = get_client(url="http://127.0.0.1:2024")             # or your deployment URL + API key
thread = await client.threads.create()

async for chunk in client.runs.stream(thread["thread_id"], "support_agent",
                                      input={"messages": [{"role": "user", "content": "Refund order A1"}]},
                                      stream_mode="updates", multitask_strategy="enqueue"):
    print(chunk.event, chunk.data)

# the run paused at an interrupt: answer it
await client.runs.wait(thread["thread_id"], "support_agent",
                       command={"resume": {"decisions": [{"type": "approve"}]}})

await client.crons.create("support_agent", schedule="0 8 * * 1-5",
                          input={"messages": [{"role": "user", "content": "Summarize yesterday's escalations"}]})
```

## 5. Frontends

- **`useStream`** (React, plus Vue, Svelte and an Angular equivalent) connects a UI to a deployment: it streams messages and state, exposes tool calls and pending interrupts, and handles thread switching and reconnection.
- **[Agent Chat UI](https://github.com/langchain-ai/agent-chat-ui)** is an open-source chat app for any LangGraph deployment, including interrupt handling. Use it for internal tools and demos.

```tsx
import { useStream } from "@langchain/react";

const stream = useStream({ apiUrl: "http://localhost:2024", assistantId: "support_agent" });
// render stream.messages; send with stream.submit({ messages: [{ type: "human", content: text }] });
// if stream.interrupt is set, show an approval card
```

## 6. Where to host

| Option | Who runs what | Choose when |
|--------|---------------|-------------|
| **Cloud** | LangChain runs everything (AWS, Azure or GCP regions); deploy from a Git repo | Fastest path; data residency needs are met by available regions |
| **Hybrid** | You run the Agent Servers (and their Postgres and Redis) in your infrastructure; traces go to LangSmith | Data must stay in your network, but you want LangSmith's tracing and UI |
| **Self-hosted with control plane** | You run LangSmith and the servers, deploying through the UI | Full control, regulated environments |
| **Standalone servers** | You run Agent Server containers yourself (Docker, Compose, Kubernetes), without the control plane | You want the runtime without the platform |
| **Your own server** | You wrap the open-source library yourself (next section) | You need full control or want no platform dependency |

The open-source libraries are MIT-licensed. The Agent Server and LangSmith are commercial products with free tiers; check current pricing and licensing before you commit.

## 7. Doing it yourself

The open-source library already gives you checkpoints, interrupts and streaming. A minimal FastAPI service:

```python
import json
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncPostgresSaver.from_conn_string(DB_URL) as saver:
        await saver.setup()
        app.state.agent = build_graph().compile(checkpointer=saver)
        yield

app = FastAPI(lifespan=lifespan)

@app.post("/threads/{thread_id}/messages")
async def send(thread_id: str, body: dict):
    cfg = {"configurable": {"thread_id": thread_id}}
    async def events():
        async for mode, chunk in app.state.agent.astream({"messages": [body]}, cfg,
                                                         stream_mode=["updates", "messages"]):
            yield f"event: {mode}\ndata: {json.dumps(chunk, default=str)}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")

@app.post("/threads/{thread_id}/resume")
async def resume(thread_id: str, decision: dict):
    cfg = {"configurable": {"thread_id": thread_id}}
    return await app.state.agent.ainvoke(Command(resume=decision), cfg)
```

What you then have to build yourself: **one run at a time per thread** (a lock or queue keyed by thread ID, or two requests will race on the same checkpoints), background runs that survive a closed HTTP connection, retries after worker crashes, scheduled runs, authentication and per-tenant authorization, checkpoint cleanup (TTLs) and horizontal scaling. That list is what you pay for when you buy a platform, so be honest about it when you choose.

## 8. Testing

```mermaid
flowchart TB
    U["Unit tests: nodes and tools as plain functions<br/>(fast, every commit)"]
    G["Graph tests: whole graph with a fake model and InMemorySaver<br/>(routing, interrupts, resume, error paths)"]
    E["Evals: real model on a dataset<br/>(nightly and before release, see 07)"]
    U --> G --> E
```

- **Nodes are functions**: call them with a state dict and assert on the update.
- **Fake models** (`GenericFakeChatModel` in `langchain_core.language_models.fake_chat_models`) return scripted messages, including tool calls. `code/25` runs an agent with tools, middleware, an interrupt and a resume entirely offline this way.
- **Test the control flow**: every conditional edge, the retry path, the interrupt and resume, the recursion limit, and resuming after a simulated crash (`code/25` part 6).
- `LLMToolEmulator` middleware fakes tools with a model when real tools are expensive or unsafe to call in tests.

## 9. Migrating older LangChain code

| If you have | Move to |
|-------------|---------|
| `langgraph.prebuilt.create_react_agent(..., prompt=...)` | `langchain.agents.create_agent(..., system_prompt=...)` |
| `pre_model_hook`, `post_model_hook`, `state_modifier` | Middleware (`before_model`, `after_model`, `wrap_model_call`) |
| `LLMChain`, `ConversationChain`, `RetrievalQA`, old retrievers, indexing API, `langchain.hub` | `pip install langchain-classic` and update imports, then rewrite gradually as LCEL or LangGraph |
| `AgentExecutor` | `create_agent` |
| `message.text()` | `message.text` (a property in v1) |

LangChain 1.x needs Python 3.10+ and promises no breaking changes until 2.0. The [migration guide](https://docs.langchain.com/oss/python/migrate/langchain-v1) lists every change.

## 10. Cost, latency and security

**Cost and latency**

- Use **prompt caching** (`AnthropicPromptCachingMiddleware`) and keep the system prompt and tool list stable, so the cache stays warm.
- **Route** easy turns to a smaller model (`wrap_model_call` or `ModelRouterMiddleware`); cap calls with the limit middleware.
- Run independent nodes in **parallel**; stream tokens to the user.
- Keep **state small**: it's written to the checkpointer at every step. Choose a durability mode per workload ([05](05-persistence-hitl-and-memory.md#2-durability-modes)).

**Security** ([17/08](../17-agentic-engineering/08-securing-agents.md))

- Pass the user and tenant identity in **runtime context** or auth, never through the model; check permissions inside tools.
- Isolate **threads and memory per user** (Agent Server auth handlers, or namespaces in your own store).
- Gate risky tools behind **HITL middleware**; run code and shell tools in a **sandbox**.
- Use `PIIMiddleware` and trace redaction for sensitive data; keep secrets out of state, since state is persisted.

## 11. Production checklist

- [ ] Postgres (or equivalent) checkpointer; thread IDs mapped to your domain objects
- [ ] Side effects in their own nodes, idempotency keys on external writes
- [ ] Retry policies with explicit `retry_on`; timeouts on nodes and tools; recursion limit set
- [ ] Interrupts for irreversible or high-value actions; an approval UI and an audit log
- [ ] Per-thread concurrency control (double-texting strategy chosen)
- [ ] Tracing on, with redaction where needed; dashboards and alerts on cost, latency, errors
- [ ] Offline evals in CI; online evaluators and user feedback in production
- [ ] Prompt and model versions pinned, with assistant or config versioning and a rollback path
- [ ] Auth, per-tenant isolation of threads and memory, sandboxed code execution
- [ ] Checkpoint TTLs and memory retention that match your privacy policy

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [The Agent Development Lifecycle: Build, Test, Deploy, Monitor (Interrupt 26)](https://www.youtube.com/watch?v=jWy39wavbjY) | LangChain | 44:58 | The full lifecycle as LangChain describes it |
| [Building Deep Agents and Deploying in Production](https://www.youtube.com/watch?v=IZabCqyBJLg) | LangChain | 15:39 | Taking a long-running agent to production |

## Key resources

- [Agent Server](https://docs.langchain.com/langsmith/agent-server), [application structure](https://docs.langchain.com/langsmith/application-structure), [local server](https://docs.langchain.com/oss/python/langgraph/local-server), [Studio](https://docs.langchain.com/langsmith/studio)
- [Double texting](https://docs.langchain.com/langsmith/double-texting), [cron jobs](https://docs.langchain.com/langsmith/cron-jobs), [deployment options](https://docs.langchain.com/langsmith/deployments)
- [Frontend overview (`useStream`)](https://docs.langchain.com/oss/python/langchain/frontend/overview), [Agent Chat UI](https://github.com/langchain-ai/agent-chat-ui)
- [Testing LangChain agents](https://docs.langchain.com/oss/python/langchain/test), [LangChain v1 migration guide](https://docs.langchain.com/oss/python/migrate/langchain-v1)

## Check yourself

1. What does `langgraph.json` declare, and why shouldn't you compile with your own checkpointer for the Agent Server?
2. A user sends three messages in two seconds while the agent is still working. Compare the four double-texting strategies for a support chat.
3. List five things you must build yourself if you serve LangGraph from your own FastAPI app.
4. How do you test an interrupt-and-resume flow without calling a real model?
5. Which items on the production checklist would have prevented the most incidents in a system you know?
