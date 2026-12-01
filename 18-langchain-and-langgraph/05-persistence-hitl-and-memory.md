# Persistence, Human-in-the-Loop & Memory

> Persistence is LangGraph's most important feature and the main reason teams adopt it. Because every super-step can be saved as a checkpoint, a run can pause for a human for days, survive a crash or a deploy, be inspected step by step, and be rewound and replayed with a different decision. Long-term memory is a separate store that outlives any single conversation.

Run alongside: [`code/24`](../code/24_langgraph_from_scratch.py) part 5 (the mechanism from scratch) and [`code/25`](../code/25_langchain_langgraph.py) parts 6–8 (SQLite checkpoints surviving a restart, a store, the functional API).

## 1. Checkpointers and threads

```python
from langgraph.checkpoint.memory import InMemorySaver        # tests and demos
from langgraph.checkpoint.sqlite import SqliteSaver          # pip install langgraph-checkpoint-sqlite
from langgraph.checkpoint.postgres import PostgresSaver      # pip install langgraph-checkpoint-postgres

with PostgresSaver.from_conn_string(DB_URL) as checkpointer:
    checkpointer.setup()                                     # create the tables once
    app = graph.compile(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": "customer-42"}}  # one thread = one conversation or run
    app.invoke({"messages": [...]}, config)
```

```mermaid
flowchart TB
    subgraph T["thread customer-42"]
        C0["checkpoint 0<br/>input"] --> C1["checkpoint 1<br/>after classify"] --> C2["checkpoint 2<br/>after search x3"] --> C3["checkpoint 3<br/>paused: approval"]
    end
    C3 -. "resume days later,<br/>from any process" .-> C4["checkpoint 4<br/>after approval"]
    C1 -. "fork: update_state<br/>and replay" .-> F2["checkpoint 2'<br/>alternate branch"]
```

- A **thread** is an ID you choose (per conversation, per ticket, per job). All checkpoints for it form its history.
- **Which checkpointer**: `InMemorySaver` for tests; SQLite for local apps and demos; **Postgres** (or the managed platform's) for production. Others exist for Redis, MongoDB and more.
- **Inspect** with `app.get_state(config)` (values, `next` nodes, pending interrupts) and `app.get_state_history(config)` (every checkpoint, newest first).
- **Fault tolerance**: if one node in a step fails, the successful nodes' writes from that step are kept as pending writes, so a resume doesn't redo them.

`code/25` part 6 pauses a refund workflow, closes the SQLite connection (the "process dies"), opens a new one in a fresh graph object, and resumes the same thread: `process 2 sees pending node: ('human',)`.

## 2. Durability modes

How eagerly checkpoints are written is a trade-off between speed and safety:

| `durability=` | Writes | Use when |
|---------------|--------|----------|
| `"exit"` | Only when the run finishes or pauses | Fastest; fine for short runs where losing in-progress work is acceptable |
| `"async"` | In the background while the next step runs | Good default balance |
| `"sync"` | Before each next step starts | Maximum safety for long or expensive runs |

Pass it per run: `app.invoke(input, config, durability="sync")`.

## 3. Interrupts: pausing for a human

```python
from langgraph.types import interrupt, Command

def approve_refund(state):
    decision = interrupt({"question": "Approve this refund?", "amount": state["amount"]})
    return {"approved": decision == "yes"}

out = app.invoke(input, config)              # stops at interrupt(); out["__interrupt__"] holds the payload
# ... show the payload in your UI, wait for the reviewer ...
app.invoke(Command(resume="yes"), config)    # the node re-runs and interrupt() returns "yes"
```

How it works: `interrupt()` raises inside the node; LangGraph saves a checkpoint with the payload and stops. On resume, **the node runs again from the top**, and this time `interrupt()` returns the resume value. Consequences:

- **Code before `interrupt()` in the same node runs twice.** Keep it free of side effects, or move side effects after the interrupt or into another node.
- Multiple interrupts in one node are matched to resume values **by order**, so don't put interrupts in conditionally skipped branches.
- The payload must be JSON-serializable: it's what your UI shows.

Common patterns:

| Pattern | Payload | Resume with |
|---------|---------|-------------|
| **Approve or reject** an action | The action and its arguments | `"approve"` / `"reject"` |
| **Edit** before continuing | A draft, a plan, tool arguments | The edited version |
| **Answer a question** | The agent's question | The answer |
| **Review a tool call** (agents) | `HumanInTheLoopMiddleware` action requests | `{"decisions": [...]}` ([03](03-agents-and-middleware.md#4-human-in-the-loop)) |

**Static breakpoints** (`interrupt_before=["node"]` / `interrupt_after=[...]` at compile or run time) pause without code changes. They're mainly for debugging; use `interrupt()` for product features.

## 4. Time travel: replay and fork

```python
history = list(app.get_state_history(config))
before = next(h for h in history if h.next == ("human",))     # a past checkpoint
app.invoke(None, before.config)                                # replay from there
fork_config = app.update_state(before.config, {"amount": 50})  # change the past, creating a new branch
app.invoke(None, fork_config)
```

Uses: debugging ("what if the model had chosen the other tool?"), letting users edit an earlier message and regenerate, recovering from a bad step without rerunning everything before it, and building eval cases from real trajectories. `code/25` forks the refund workflow from just before approval and takes the "no" branch: `forked from before approval -> ['proposed $500', 'human: no', 'cancelled']`.

## 5. Short-term memory for chats

For a chatbot or agent, the thread's message history *is* its short-term memory. Long threads need trimming, summarizing or clearing old tool results; in `create_agent` that's `SummarizationMiddleware` and `ContextEditingMiddleware`, and in a custom graph it's a node or `before_model` step you write ([17/05](../17-agentic-engineering/05-context-memory-and-state.md)).

## 6. Long-term memory: stores

Checkpoints are scoped to a thread. Facts that should outlive a conversation (user preferences, learned procedures, org knowledge) go in a **store**, a key-value database with namespaces and optional semantic search:

```python
from langgraph.store.memory import InMemoryStore           # Postgres-backed stores for production
from langgraph.runtime import Runtime

store = InMemoryStore()                                     # pass index={...} to enable semantic search
store.put(("users", "u42"), "preferences", {"tone": "formal"})

def personalize(state, runtime: Runtime):
    prefs = runtime.store.get(("users", "u42"), "preferences").value
    ...

app = graph.compile(checkpointer=checkpointer, store=store)
```

```mermaid
flowchart TB
    subgraph TH["Thread-scoped (checkpointer)"]
        T1["thread 1 history"]
        T2["thread 2 history"]
    end
    subgraph ST["Cross-thread (store)"]
        N1["('users', 'u42') → preferences, facts"]
        N2["('org', 'acme') → policies, procedures"]
    end
    T1 <-->|"read / write"| ST
    T2 <-->|"read / write"| ST
```

Design questions that matter more than the API:

- **What gets written, and who decides?** The agent (a "remember this" tool), a background job that extracts memories after each conversation, or explicit user settings. The [LangMem](https://github.com/langchain-ai/langmem) library provides tools and background extraction for this.
- **Semantic, episodic or procedural?** Facts, past episodes, or updated instructions ([17/05](../17-agentic-engineering/05-context-memory-and-state.md)).
- **Scope and privacy**: namespace by user and tenant; let users see and delete their memories; treat memory writes as a prompt-injection target ([17/08](../17-agentic-engineering/08-securing-agents.md)).

## 7. Idempotency and side effects

Persistence makes re-execution normal: retries, resumes after interrupts, and replays all run nodes again. Rules:

- Put each side effect in **its own node or task**, after any `interrupt()`.
- Pass **idempotency keys** (for example `f"{thread_id}:{node}"`) to external APIs.
- In the functional API, wrap side effects in `@task` so a resume uses the saved result instead of repeating the call.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| [LangChain Academy: Building Ambient Agents with LangGraph (course trailer)](https://www.youtube.com/watch?v=1HTXbcj3gWE) | LangChain | 3:02 | A free course on long-running agents with human-in-the-loop and memory |
| [Ambient Agents and the New Agent Inbox ft. Harrison Chase](https://www.youtube.com/watch?v=egSh4TxS5go) | Sequoia Capital | 8:04 | Why interrupts and an inbox matter for background agents |
| [Why Every AI Agent Needs Durable Execution](https://www.youtube.com/watch?v=w4spcXq5uCw) | Lightspeed Venture Partners | 45:52 | The general case for durable execution |

## Key resources

- ⭐ [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence), [interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts), [durable execution](https://docs.langchain.com/oss/python/langgraph/durable-execution) docs
- [Memory](https://docs.langchain.com/oss/python/langgraph/add-memory) docs and [LangMem](https://github.com/langchain-ai/langmem)

## Check yourself

1. What's the difference between a thread, a checkpoint and a store?
2. A node sends an email and then calls `interrupt()` for approval of something else. What goes wrong on resume, and how do you fix it?
3. Choose a durability mode for (a) a 2-second chat turn and (b) a 3-hour research job. Explain.
4. How would you let a user edit their third message and regenerate the conversation from there?
5. Design the namespaces and write policy for a support agent's long-term memory.
