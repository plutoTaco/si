# Agents & Middleware

> `create_agent` is LangChain's standard agent: a model calling tools in a loop until it's done, compiled to a LangGraph graph so it gets persistence, streaming and interrupts for free. **Middleware** is how you customize it: small, composable hooks that run before and after model and tool calls, where context engineering, guardrails, approvals, budgets and retries live.

Run alongside: [`code/25_langchain_langgraph.py`](../code/25_langchain_langgraph.py), parts 3–4. The loop itself, from scratch, is in [17/02](../17-agentic-engineering/02-the-agent-loop-from-scratch.md).

## 1. `create_agent`

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model="anthropic:claude-opus-5-5",          # or a BaseChatModel instance
    tools=[lookup_order, issue_refund],
    system_prompt="You are a careful support agent. Look orders up before refunding.",
    middleware=[...],                            # section 3
    response_format=None,                        # or a schema (section 5)
    checkpointer=InMemorySaver(),                # thread memory and interrupts
)
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Refund order A1"}]},
    {"configurable": {"thread_id": "customer-42"}},
)
print(result["messages"][-1].content)
```

It replaced `langgraph.prebuilt.create_react_agent` in v1. Under the hood it's the loop you'd write by hand, as a LangGraph graph:

```mermaid
flowchart TB
    S(("start")) --> BA["before_agent hooks"]
    BA --> BM["before_model hooks"]
    BM --> MC["model call<br/>(wrapped by wrap_model_call)"]
    MC --> AM["after_model hooks"]
    AM -->|"tool calls"| T["tools<br/>(each wrapped by wrap_tool_call)"]
    T --> BM
    AM -->|"no tool calls<br/>or structured response"| AA["after_agent hooks"]
    AA --> E(("end"))
```

Because the result is a compiled LangGraph graph, everything in chapters 04–05 works on it: `stream`, `get_state`, `get_state_history`, interrupts, Studio, and using it as a node inside a bigger graph.

## 2. The hooks

| Hook | Runs | Typical uses |
|------|------|--------------|
| `before_agent` | Once at the start of a run | Load user profile, check permissions, set up state |
| `before_model` | Before every model call | Trim or summarize history, inject reminders, enforce budgets |
| `wrap_model_call` | Around every model call (you call `handler(request)`) | Dynamic model choice, dynamic tools, retries, fallbacks, caching, editing the request |
| `after_model` | After every model call | Guardrails on output, human approval of pending tool calls, stop conditions |
| `wrap_tool_call` | Around every tool call | Auditing, permission checks, retries, sandboxing, error shaping |
| `after_agent` | Once at the end | Persist memories, notify, clean up |

Each is available as a decorator for quick middleware, or as a method on an `AgentMiddleware` subclass for reusable, configurable middleware. `dynamic_prompt` builds the system prompt per call from state and context.

```python
from langchain.agents.middleware import before_model, wrap_tool_call, dynamic_prompt

@before_model
def trace_model_calls(state, runtime):
    print(f"{len(state['messages'])} messages in context")
    return None                                   # or a dict of state updates

@wrap_tool_call
def audit_tools(request, handler):
    log(request.tool_call["name"], request.tool_call["args"])
    return handler(request)                       # run the tool (or don't)

@dynamic_prompt
def by_tier(request):
    tier = request.runtime.context.get("tier", "free")
    return f"You are a support agent. Customer tier: {tier}. Be concise."
```

## 3. Built-in middleware (LangChain 1.5)

| Middleware | What it does | Maps to |
|------------|--------------|---------|
| `SummarizationMiddleware` | Summarizes older history when a trigger such as `("tokens", 4000)` is reached; keeps the last N messages | Compaction ([17/05](../17-agentic-engineering/05-context-memory-and-state.md)) |
| `ContextEditingMiddleware` | Prunes old tool results (`ClearToolUsesEdit`) when the context grows too large | Tool-result clearing |
| `HumanInTheLoopMiddleware` | Pauses before chosen tools for approve / edit / reject / respond | Approvals ([section 4](#4-human-in-the-loop)) |
| `AutoModeMiddleware` | Lets a decision model allow low-risk tool calls and block risky ones | Automated approval policy |
| `PIIMiddleware` | Detects PII (built-in types or your regex) and redacts, masks, hashes or blocks | Privacy guardrail |
| `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware` | Caps per thread or per run | Budgets ([17/06](../17-agentic-engineering/06-reliability-and-durable-execution.md)) |
| `ModelRetryMiddleware`, `ToolRetryMiddleware` | Retries with backoff on chosen exceptions | Reliability |
| `ModelFallbackMiddleware` | Tries backup models in order when the primary fails | Availability |
| `ToolErrorMiddleware` | Returns selected tool exceptions to the model as error messages | Errors as data |
| `ModelRefusalMiddleware` | Treats a model refusal as an error you can handle | Safety handling |
| `LLMToolSelectorMiddleware` | A cheaper model picks the relevant tools before the main call | Tool overload |
| `ProviderToolSearchMiddleware` | Defers tools behind the provider's native tool search | Tool overload, cache-friendly |
| `TodoListMiddleware` | Adds a `write_todos` planning tool | Explicit plans |
| `ShellToolMiddleware` | A persistent shell tool, with host, Docker or sandbox execution policies | Code execution (sandbox it) |
| `FilesystemFileSearchMiddleware` | Glob and grep tools over files | Agentic search |
| `LLMToolEmulator` | Emulates tools with a model for testing | Testing |

Provider packages add their own, such as `AnthropicPromptCachingMiddleware`. **Order matters**: `before_*` hooks run in list order, `after_*` hooks in reverse order, and the first middleware's `wrap_*` hooks are the outermost. So put approval before retry middleware if a retried call must still be approved.

## 4. Human in the loop

```python
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.types import Command

agent = create_agent(model, tools=[lookup_order, issue_refund],
                     middleware=[HumanInTheLoopMiddleware(interrupt_on={"issue_refund": True})],
                     checkpointer=InMemorySaver())                     # interrupts need a checkpointer
out = agent.invoke({"messages": [...]}, cfg)
while "__interrupt__" in out:
    request = out["__interrupt__"][0].value["action_requests"][0]      # {'name', 'args', 'description'}
    decision = ask_reviewer(request)                                   # your UI
    out = agent.invoke(Command(resume={"decisions": [decision]}), cfg)
```

Decisions are `{"type": "approve"}`, `{"type": "edit", ...}` with new arguments, `{"type": "reject", ...}` with a message for the model, or `respond` (answer on the tool's behalf). The default mode batches all gated calls of one model turn into one interrupt; `interrupt_mode="per_call"` gives one typed interrupt per call. The run is paused in the checkpointer, so the reviewer can answer seconds or days later, from another process ([05](05-persistence-hitl-and-memory.md)).

`code/25` part 4 shows the pause (`PAUSED for approval: issue_refund({'order_id': 'A1', 'amount': 99.98})`), the resume, and the audit log written by `wrap_tool_call`.

## 5. Structured output from agents

`response_format=` makes the agent finish with a validated object in `result["structured_response"]`:

| Strategy | How | Use when |
|----------|-----|----------|
| `ToolStrategy(Schema)` | The agent gets a tool shaped like your schema and "answers" by calling it | Works with any tool-calling model |
| `ProviderStrategy(Schema)` | Uses the provider's native structured output | The provider supports it; strongest guarantee |
| Pass the schema directly / `AutoStrategy` | LangChain picks a strategy for the model | Convenience |

```python
from langchain.agents.structured_output import ToolStrategy
agent = create_agent(model, tools=[...], response_format=ToolStrategy(Triage))
agent.invoke({...})["structured_response"]          # Triage(category='billing', priority=1)
```

## 6. Memory and context in agents

- **Short-term memory** is the message history in the agent's state, saved per `thread_id` by the checkpointer. In `code/25` the follow-up question in the same thread is answered from it.
- **Custom state**: pass `state_schema=` (extending `AgentState`) to keep fields such as the user's plan or uploaded files alongside messages; middleware and tools can read and update them.
- **Runtime context**: `context_schema=` defines per-run data (user ID, tenant, permissions) passed with `agent.invoke(..., context={...})` and read by middleware and tools through the runtime, never shown to the model as something it can change.
- **Long-term memory**: give the agent a `store=` and read or write it from tools and middleware ([05](05-persistence-hitl-and-memory.md#6-long-term-memory-stores)).
- **Context engineering** is mostly middleware: what goes into each model call (dynamic prompt, selected tools, trimmed history) and what's kept out ([docs](https://docs.langchain.com/oss/python/langchain/context-engineering)).

## 7. When to outgrow `create_agent`

Stay with `create_agent` while your agent is "a model with tools and guardrails." Move to a custom LangGraph graph (often with `create_agent` agents inside it as nodes) when you need:

- deterministic steps the model must not skip (validation, approvals by policy, compliance checks);
- branches and parallel work you control;
- several agents with different prompts, tools or models;
- custom state beyond messages that drives control flow.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| [LangChain 1.0 Unpacked: Build AI Agents with the New Middleware and Human-in-the-Loop Controls](https://www.youtube.com/watch?v=fJ9o0EPXdHk) | GrabDuck! | 16:59 | A community walkthrough of `create_agent`, middleware and HITL |
| [LangChain 1.0 Unpacked: Summarization Middleware for AI Agents](https://www.youtube.com/watch?v=QFi5TS54ZQ0) | GrabDuck! | 14:00 | Summarization middleware in practice |
| [Rewriting Deep Agents on top of LangChain 1.0](https://www.youtube.com/watch?v=AZ6257Ya_70) | LangChain | 11:49 | How the harness was rebuilt as middleware |
| [Middleware for Managed Deep Agents](https://www.youtube.com/watch?v=d6aNbE-3dxo) | LangChain | 4:42 | Middleware in the hosted product |

## Key resources

- [Middleware docs](https://docs.langchain.com/oss/python/langchain/middleware) (built-in list and custom middleware)
- [What's new in LangChain v1](https://docs.langchain.com/oss/python/releases/langchain-v1)
- [Context engineering in LangChain](https://docs.langchain.com/oss/python/langchain/context-engineering)

## Check yourself

1. Draw the `create_agent` loop and mark where each hook runs.
2. Which hook would you use to (a) pick a cheaper model for simple turns, (b) block a tool call that touches another tenant's data, (c) summarize history?
3. Why does `HumanInTheLoopMiddleware` require a checkpointer? What happens between the interrupt and the resume?
4. When should you pass data through runtime context rather than in messages?
5. Name three signs that you should move from `create_agent` to a custom graph.
