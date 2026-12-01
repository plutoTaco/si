# Patterns & Architectures

> Almost every production LangGraph system is a combination of a dozen patterns. This chapter shows each as a graph, with the LangGraph features that implement it and when to use it. The general theory is in [17/04](../17-agentic-engineering/04-architectures-planning-and-multi-agent.md) and [10/01](../10-agents/01-agent-patterns.md); here the focus is how to build them.

## 1. Workflow patterns (code controls the flow)

| Pattern | Graph shape | LangGraph features |
|---------|-------------|--------------------|
| **Prompt chaining** | `A → B → C`, with a check between steps | Static edges, conditional edge to a "fix" node |
| **Routing** | Classifier → one of N handlers | `add_conditional_edges`, structured output for the classifier |
| **Parallelization** | Fan-out to independent branches → combine | Multiple edges from one node, reducers |
| **Orchestrator–workers** | Planner → N workers decided at runtime → synthesizer | `Send` |
| **Evaluator–optimizer** | Generate → evaluate → loop until good enough | `Command(goto=...)` loop with a counter |

```mermaid
flowchart LR
    subgraph EO["Evaluator-optimizer"]
        direction LR
        G["generate"] --> EV{"evaluate"}
        EV -->|"not good enough<br/>(max 3 tries)"| G
        EV -->|"good"| OUT["return"]
    end
```

`code/25` part 5 combines routing, `Send` fan-out and an evaluator loop in one graph.

## 2. The tool-calling agent (ReAct)

The loop of model → tools → model, which is exactly what `create_agent` builds ([03](03-agents-and-middleware.md)). Writing it yourself in LangGraph is a good exercise:

```python
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

model_with_tools = model.bind_tools(tools)

def call_model(state: MessagesState):
    return {"messages": [model_with_tools.invoke(state["messages"])]}

g = StateGraph(MessagesState)
g.add_node("model", call_model)
g.add_node("tools", ToolNode(tools))                   # runs every tool call, returns ToolMessages
g.add_edge(START, "model")
g.add_conditional_edges("model", tools_condition)      # tool calls -> "tools", otherwise END
g.add_edge("tools", "model")
agent = g.compile(checkpointer=checkpointer)
```

Use `create_agent` in production (middleware, structured output, maintained), and write the graph yourself when you need a non-standard loop.

## 3. Plan-and-execute

```mermaid
flowchart LR
    P["planner<br/>(writes a step list)"] --> X["executor<br/>(agent does one step)"]
    X --> R{"replanner"}
    R -->|"steps left"| X
    R -->|"plan changed"| P
    R -->|"done"| F["final answer"]
```

The plan lives in state (a list), so it's checkpointed, visible in Studio and editable by a human through an interrupt before execution. With today's reasoning models, a simpler form is common: give one agent a `write_todos` tool (`TodoListMiddleware`) and let it maintain its own plan.

## 4. Reflection

A generator node drafts; a critic node (a different prompt, sometimes a different model) critiques; a router decides whether to revise. Prefer **grounded critics**: run tests, validators or retrieval checks in the critic node instead of asking a model whether the draft "looks good" ([17/06](../17-agentic-engineering/06-reliability-and-durable-execution.md#2-verification-everywhere)).

## 5. Agentic RAG

```mermaid
flowchart TD
    Q["question"] --> D{"need retrieval?"}
    D -->|"no"| A["answer directly"]
    D -->|"yes"| R["retrieve"]
    R --> G{"grade documents:<br/>relevant?"}
    G -->|"yes"| GEN["generate with citations"]
    G -->|"no"| RW["rewrite query /<br/>try web search"]
    RW --> R
    GEN --> H{"grounded in the<br/>documents?"}
    H -->|"no"| GEN
    H -->|"yes"| OUT["answer"]
```

This combines ideas from corrective RAG and self-RAG: grade what you retrieved, rewrite the query when retrieval fails, and check the answer is supported before returning it ([09/03](../09-rag/03-advanced-rag.md)). In practice, many teams start with a simpler version: an agent with a `search_docs` tool, plus a groundedness check node.

## 6. Multi-agent systems

```mermaid
flowchart TB
    subgraph SUP["Supervisor"]
        S["supervisor"] -->|"delegate"| A1["research agent"]
        S -->|"delegate"| A2["SQL agent"]
        S -->|"delegate"| A3["writer agent"]
        A1 & A2 & A3 -->|"report back"| S
    end
    subgraph SW["Swarm (handoffs)"]
        B1["triage agent"] -->|"handoff via Command"| B2["billing agent"]
        B2 -->|"handoff"| B3["refunds agent"]
        B3 -->|"handoff"| B1
    end
    SUP ~~~ SW
```

| Architecture | How in LangGraph | Use when | Library |
|--------------|------------------|----------|---------|
| **Supervisor** | A supervisor agent whose "tools" are other agents; workers return to it | Clear decomposition, central control, audit trail | [`langgraph-supervisor`](https://github.com/langchain-ai/langgraph-supervisor-py) |
| **Swarm / handoffs** | Each agent can hand control to another with `Command(goto=..., graph=Command.PARENT)`; the active agent is remembered | Conversations that move between specialists | [`langgraph-swarm`](https://github.com/langchain-ai/langgraph-swarm-py) |
| **Hierarchical teams** | Supervisors of supervisors, each team a subgraph | Large systems with team-owned components | Subgraphs |
| **Agents as tools** | Wrap a sub-agent as a tool of a main agent | Isolated sub-tasks that return a summary | `create_agent` + `@tool` |

The trade-offs from [17/04](../17-agentic-engineering/04-architectures-planning-and-multi-agent.md#4-multi-agent-systems) apply: multi-agent costs more tokens and adds handoff failures; use it for parallel, context-heavy work, or for clean ownership boundaries between teams. In [09](09-industry-case-studies.md), 11x describes moving its sales agent from a single ReAct agent to a multi-agent graph, and Cisco, Vodafone and LinkedIn describe multi-agent designs (a supervisor at Cisco, one subgraph per agent at Vodafone).

## 7. Map-reduce research

```mermaid
flowchart LR
    Q["question"] --> PL["plan:<br/>split into topics"]
    PL -->|"Send per topic"| R1["researcher<br/>(own context)"] & R2["researcher"] & R3["researcher"]
    R1 & R2 & R3 --> C["compress findings"]
    C --> W["write report<br/>with citations"]
```

LangChain's open-source [Open Deep Research](https://github.com/langchain-ai/open_deep_research) follows this shape: a supervisor scopes the question, spawns researchers in parallel with separate contexts, compresses their findings and writes the report.

## 8. Deep Agents

[Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview) packages the "long-running agent" recipe (popularized by coding and research agents) as a harness on top of LangChain and LangGraph:

| Capability | How |
|------------|-----|
| **Planning** | A todo-list tool the agent maintains |
| **A virtual filesystem** | `ls`, read, write and edit tools over pluggable backends (state, store, local disk, sandboxes), so large results live in files rather than in context |
| **Subagents** | Spawn general or specialized subagents with isolated context windows, including in parallel |
| **Context management** | Summarization and offloading of large tool results |
| **Human approval, memory, skills** | Built in as middleware |

```python
from deepagents import create_deep_agent

agent = create_deep_agent(
    model="anthropic:claude-opus-5-5",
    tools=[internet_search],
    system_prompt="You are an expert researcher. Write a well-sourced report.",
)
agent.invoke({"messages": [{"role": "user", "content": "Compare EU and US AI regulation in 2026"}]})
```

It's also offered hosted ("Managed Deep Agents"). Reach for it when your task looks like "work for a long time on an open-ended goal"; for narrow, well-defined agents, `create_agent` or a custom graph is simpler and cheaper.

## 9. Ambient agents

Agents triggered by events (a new email, a failed deploy, a schedule) instead of chat, which surface decisions to humans through interrupts and an "agent inbox." LangGraph supplies the pieces: persistence so a run can wait for days, interrupts for approval, cron or webhooks to trigger runs, and threads per item.

## 10. Choosing

```mermaid
flowchart TD
    S["New feature"] --> A{"Fixed steps?"}
    A -->|"yes"| WF["Workflow graph<br/>(chain / route / parallel)"]
    A -->|"no"| B{"Open-ended and long-running?"}
    B -->|"yes"| DA["Deep Agents<br/>or a custom graph with planning + subagents"]
    B -->|"no"| C{"One domain, < ~15 tools?"}
    C -->|"yes"| CA["create_agent + middleware"]
    C -->|"no"| MA["Supervisor or swarm<br/>of create_agent agents"]
    WF & CA & MA & DA --> H{"Risky actions?"}
    H -->|"yes"| I["Add interrupts / HITL middleware"]
```

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Implementing deepagents: a technical walkthrough](https://www.youtube.com/watch?v=TTMYJAw5tiA) | LangChain | 23:40 | How the Deep Agents harness works |
| [Dynamic Subagents: How to Run Parallel Agents Reliably in Deep Agents](https://www.youtube.com/watch?v=5AkdMangfNk) | LangChain | 25:54 | Parallel subagents in practice |
| [Building Deep Agents and Deploying in Production](https://www.youtube.com/watch?v=IZabCqyBJLg) | LangChain | 15:39 | From prototype to production |
| [How 11x Rebuilt Their Alice Agent: From ReAct to Multi-Agent with LangGraph](https://www.youtube.com/watch?v=fegwPmaAPQk) | LangChain | 20:28 | A real architecture migration |

## Key resources

- [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api), [subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs), [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview)
- [langgraph-supervisor](https://github.com/langchain-ai/langgraph-supervisor-py), [langgraph-swarm](https://github.com/langchain-ai/langgraph-swarm-py), [open_deep_research](https://github.com/langchain-ai/open_deep_research), [deepagents](https://github.com/langchain-ai/deepagents)
- Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents): the pattern vocabulary used here

## Check yourself

1. Build (on paper) an evaluator–optimizer loop with a maximum of three attempts. What state do you need?
2. Rewrite the ReAct graph above so a human approves any tool call whose name starts with `delete_`.
3. When would you choose a supervisor over a swarm?
4. What problem does Deep Agents' virtual filesystem solve?
5. Draw an agentic RAG graph for an internal policy assistant that must always cite its sources.
