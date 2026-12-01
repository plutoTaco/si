# LangGraph Fundamentals

> LangGraph is a runtime for **stateful, long-running workflows and agents**. You describe your application as a graph of plain functions (nodes) that read and update a shared state, connected by edges that may branch, loop and fan out. In exchange for that structure, LangGraph gives you persistence, human-in-the-loop, time travel, streaming and fault tolerance without writing them yourself.

Run alongside: [`code/24_langgraph_from_scratch.py`](../code/24_langgraph_from_scratch.py) (the execution model rebuilt in plain Python) and [`code/25_langchain_langgraph.py`](../code/25_langchain_langgraph.py) part 5 (the real library).

## 1. The execution model: super-steps

LangGraph's runtime is modeled on Google's **Pregel** system for large-scale graph processing: a program runs in discrete **super-steps** (bulk synchronous parallel execution).

```mermaid
flowchart TB
    subgraph S1["Super-step 1"]
        A["node A"]
    end
    subgraph S2["Super-step 2 (parallel)"]
        B["node B"]
        C["node C"]
    end
    subgraph S3["Super-step 3"]
        D["node D"]
    end
    S1 -->|"merge writes with reducers,<br/>save checkpoint"| S2
    S2 -->|"merge writes with reducers,<br/>save checkpoint"| S3
```

In every super-step:

1. **All triggered nodes run**, conceptually in parallel, each reading the **same snapshot** of state.
2. Their returned updates are **merged into the state** through each key's **reducer**.
3. A **checkpoint** is saved (if you configured a checkpointer).
4. **Edges** are evaluated against the new state to decide which nodes run in the next step.
5. The run ends when no nodes are triggered, or stops at the **recursion limit** (a safety cap on the number of steps).

This one design is why the rest works: parallel branches can't see each other's half-finished writes, every step is a consistent restore point, and an interrupted run can resume exactly where it stopped. `code/24` implements it in under 200 lines; run it with tracing on and you'll see the three parallel searches finish in one step before `combine` runs once.

## 2. State and reducers

```python
from typing import Annotated, TypedDict
import operator
from langgraph.graph import MessagesState
from langgraph.graph.message import add_messages

class Ticket(TypedDict):
    text: str                                         # no reducer: a write replaces the value
    findings: Annotated[list[str], operator.add]      # reducer: writes are concatenated
    reviews: Annotated[int, operator.add]             # reducer: writes are summed
    messages: Annotated[list, add_messages]           # append, update by message ID, handle removals
```

- State can be a `TypedDict`, dataclass or Pydantic model. Pydantic validates inputs, at some speed cost.
- A key **without a reducer** may receive only one write per super-step. Two parallel nodes writing it raise `InvalidUpdateError` (demonstrated in `code/24`).
- `add_messages` is the standard reducer for chat history; `MessagesState` is a ready-made state with just `messages`.
- Nodes **return only what they change**: `return {"findings": ["docs: hit"]}`, not the whole state.
- Use separate **input/output schemas** to hide internal keys from callers, and private state channels for scratch data.

## 3. Nodes and edges

```python
from langgraph.graph import StateGraph, START, END

g = StateGraph(Ticket)
g.add_node("classify", classify)                  # any function: (state) -> dict of updates
g.add_node("billing_lookup", billing_lookup, retry_policy=RetryPolicy(max_attempts=4))
g.add_node("search", search)
g.add_node("draft", draft)
g.add_edge(START, "classify")                     # static edge
g.add_conditional_edges("classify", route, ["billing_lookup", "search"])   # router decides
g.add_edge("billing_lookup", "draft")
g.add_edge("search", "draft")
app = g.compile(checkpointer=..., store=...)
```

- A **node** is a function (sync or async) that takes the state, plus optionally a `runtime` argument that gives access to the store and per-run context, and returns updates.
- A **static edge** always goes from A to B. A **conditional edge** calls a router function on the state and returns the next node name(s). List the possible destinations so the graph can be drawn and validated.
- Several separate edges into one node make it run once in the next super-step after any of them fire. `add_edge(["a", "b"], "c")` instead makes `c` wait until **both** `a` and `b` have finished, even if they finish in different steps. `defer=True` on a node delays it until all other pending work is done, which is useful for a reduce step after uneven branches.
- `app.get_graph().draw_mermaid()` prints the graph as Mermaid, the fastest way to review a design.

## 4. `Send`: dynamic fan-out (map-reduce)

When the number of parallel tasks is known only at runtime, a router returns a list of `Send` objects, each with its **own input**:

```python
from langgraph.types import Send

def route(state):
    return [Send("search", {"source": s, "text": state["text"]}) for s in ["docs", "past_tickets", "status_page"]]
```

```mermaid
flowchart LR
    P["classify / plan"] -->|"Send x N"| W1["search<br/>(docs)"] & W2["search<br/>(past tickets)"] & W3["search<br/>(status page)"]
    W1 & W2 & W3 -->|"reducer merges<br/>findings"| R["draft (reduce)"]
```

This is how LangGraph builds orchestrator–worker systems and research agents that spawn one sub-task per topic ([06](06-patterns-and-architectures.md)).

## 5. `Command`: update and route in one return

A node can return a `Command` to update state **and** choose the next node, which is the natural way to write loops and agent handoffs:

```python
from langgraph.types import Command

def review(state) -> Command:
    if needs_revision(state["draft"]):
        return Command(update={"reviews": 1, "draft": revise(state["draft"])}, goto="review")
    return Command(update={"reviews": 1}, goto=END)

g.add_node("review", review, destinations=("review", END))   # declare targets for drawing/validation
```

`Command(goto=..., graph=Command.PARENT)` lets a node inside a subgraph hand control to a node in the parent graph, which is how multi-agent handoffs work. `Command(resume=...)` resumes an interrupted run ([05](05-persistence-hitl-and-memory.md)).

## 6. Subgraphs

A compiled graph can be a node in another graph. Use subgraphs to give each agent or team its own state and logic, to reuse components, and to let different teams own different parts. Parent and child communicate through shared state keys, or through a function node that transforms state in and out. Each subgraph can be checkpointed, streamed (`stream(..., subgraphs=True)`) and inspected.

## 7. Streaming

`app.stream(input, config, stream_mode=...)` yields progress as it happens:

| Mode | Yields | Use for |
|------|--------|---------|
| `values` | Full state after each step | Debugging, simple UIs |
| `updates` | Each node's update as it finishes | Progress UIs, logs |
| `messages` | LLM tokens with metadata, from any node | Chat UIs that stream text |
| `custom` | Anything a node writes via `get_stream_writer()` | Progress bars, partial results |
| `tasks`, `checkpoints`, `debug` | Task starts and finishes, checkpoints, everything | Tooling and deep debugging |

Pass a list (`["updates", "custom"]`) to get several; `code/25` part 5 streams both while three searches fan out.

## 8. Retries, caching and timeouts per node

```python
from langgraph.types import RetryPolicy, CachePolicy

g.add_node("call_api", call_api,
           retry_policy=RetryPolicy(max_attempts=4, initial_interval=0.5, retry_on=(ConnectionError, TimeoutError)),
           cache_policy=CachePolicy(ttl=300),
           timeout=30)
```

The default `retry_on` retries connection-type errors (and server errors from HTTP clients) but **not** `TimeoutError` or `ValueError`, so set it explicitly for your failure modes. `code/25` shows a node failing twice with `ConnectionError` and succeeding on the third attempt. Node caching needs a cache passed to `compile(cache=...)`. Remember that a retried node runs again: **make side effects idempotent** ([17/06](../17-agentic-engineering/06-reliability-and-durable-execution.md)).

## 9. The functional API

For code that reads more naturally as a function than a graph, `@entrypoint` and `@task` give the same persistence and interrupts with ordinary control flow:

```python
from langgraph.func import entrypoint, task
from langgraph.types import interrupt

@task
def estimate_refund(order_id: str) -> float:
    return lookup_total(order_id)

@entrypoint(checkpointer=InMemorySaver())
def refund_workflow(order_id: str) -> dict:
    amount = estimate_refund(order_id).result()        # task results are checkpointed
    approved = interrupt(f"Refund ${amount:.2f}?")     # pause for a human
    return {"amount": amount, "approved": approved}
```

On resume, the entrypoint re-runs from the top, but completed tasks return their saved results instead of running again. So **put side effects and non-deterministic work inside tasks**. Choose the graph API when you want a visual, inspectable structure and parallel branches; choose the functional API to add persistence and HITL to existing procedural code.

## 10. Common mistakes

- Returning the **whole state** from a node (overwrites concurrent updates); return only changed keys.
- Forgetting a **reducer** on keys written by parallel nodes.
- Doing side effects **outside** tasks/nodes in the functional API, so they repeat on resume.
- **Unbounded loops**: always have an exit condition, and know that hitting the recursion limit raises an error.
- **Huge state**: everything in state is checkpointed every step; keep large blobs in files or a store and keep references in state.
- Putting **LLM-decided routing** where a deterministic rule would do.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [LangChain Academy: Introduction to LangGraph (course trailer)](https://www.youtube.com/watch?v=29XE10U6ooc) | LangChain | 2:37 | Points to the free course that covers this chapter in depth |
| [LangChain Academy: LangGraph Essentials (course trailer)](https://www.youtube.com/watch?v=B_BCeWhyD5Q) | LangChain | 1:37 | The shorter, newer essentials course |
| [LangGraph Complete Course For Beginners](https://www.youtube.com/watch?v=DtW_Lc9hYoU) | Ansh Lamba | 6:12:21 | A long community course, hands-on |
| [Agentic AI Full Course with LangGraph (Part 1)](https://www.youtube.com/watch?v=4RtKGasvNC0) | DSwithBappy | 11:35:50 | A very long community course, from zero |

## Key resources

- ⭐ [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) and [Functional API](https://docs.langchain.com/oss/python/langgraph/functional-api) docs
- [Pregel runtime](https://docs.langchain.com/oss/python/langgraph/pregel), [streaming](https://docs.langchain.com/oss/python/langgraph/streaming), [subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs)
- Malewicz et al., [Pregel: A System for Large-Scale Graph Processing](https://research.google/pubs/pregel-a-system-for-large-scale-graph-processing/) (SIGMOD 2010): the original model
- [LangGraph GitHub](https://github.com/langchain-ai/langgraph)

## Check yourself

1. Explain a super-step. Why do parallel nodes see the same snapshot, and what does that buy you?
2. Two parallel nodes write `notes`. What happens without a reducer, and how do you fix it?
3. When do you use a conditional edge, `Send`, and `Command`? Give an example of each.
4. In the functional API, why must side effects live inside `@task` functions?
5. Your chat UI needs tokens as they're generated plus a progress bar. Which stream modes do you request?
