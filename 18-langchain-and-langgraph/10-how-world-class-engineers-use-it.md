# How World-Class Engineers Use It

> Strong engineers don't treat LangChain and LangGraph as magic or as the enemy. They use them as a **runtime** (state, persistence, interrupts, streaming) and keep full control of what matters most: the prompts, the context each model call sees, the tools, and the control flow. This chapter gathers the habits, reference architectures, review checklist and anti-patterns that separate prototypes from systems that run in production for years.

## 1. Mindset

- **Know what's underneath.** You should be able to write the agent loop by hand ([17/02](../17-agentic-engineering/02-the-agent-loop-from-scratch.md)) and explain the super-step model ([`code/24`](../code/24_langgraph_from_scratch.py)). Then the framework is a shortcut you understand, not a black box.
- **Own your cognitive architecture.** The graph, the state schema, the prompts and the tool definitions are your product. Harrison Chase's 2026 keynote frames this as "owning your intelligence": the model, the harness and the context you build around it are where a team's specialization lives.
- **Simple first, agentic where it pays.** Andrew Ng's Interrupt talk makes the same point from another angle: most successful agents start as simple linear workflows, and the hard work is breaking a business process into small steps.
- **Evals and traces are part of the system**, not an afterthought ([07](07-langsmith-observability-and-evals.md)).

## 2. Principles

| # | Principle | In practice |
|---|-----------|-------------|
| 1 | **Climb the ladder only when needed** | One call → LCEL chain → workflow graph → `create_agent` → custom agent graph → multi-agent. Write down why each step up was necessary |
| 2 | **Make control flow explicit** | Deterministic edges for anything a rule can decide; the model decides only where judgment adds value ([06](06-patterns-and-architectures.md)) |
| 3 | **Design the state first** | A typed schema is the contract between nodes. Small, explicit keys; reducers where parallel writes happen; large data in files or a store, referenced by ID |
| 4 | **Engineer the context of every call** | Middleware and nodes decide what each model call sees: prompt, selected tools, trimmed history, retrieved facts ([03](03-agents-and-middleware.md#6-memory-and-context-in-agents)) |
| 5 | **Treat tools as product surfaces** | Clear names and docstrings, narrow arguments, useful errors, identity from runtime context, never from the model ([17/03](../17-agentic-engineering/03-tools-and-the-agent-computer-interface.md)) |
| 6 | **Make every side effect safe to repeat** | Own node or task, after any interrupt, with an idempotency key ([05](05-persistence-hitl-and-memory.md#7-idempotency-and-side-effects)) |
| 7 | **Put humans where the risk is** | Interrupts on irreversible or high-value actions, with a real review UI and an audit trail |
| 8 | **Measure before and after every change** | A dataset from production failures; CI evals; online scores; trajectory checks for agents |
| 9 | **Keep business logic portable** | Plain functions for domain logic and tools; the framework at the edges (graph assembly, middleware). Switching frameworks should mean rewriting the wiring, not the product |
| 10 | **Upgrade deliberately** | Pin versions, read changelogs and the source, run the eval suite on upgrades |

## 3. Reference architectures

### 3.1 Customer-facing assistant

```mermaid
flowchart LR
    U["User"] --> R["Classify and route<br/>(structured output)"]
    R --> A1["Billing agent<br/>create_agent + middleware"]
    R --> A2["Tech-support agent"]
    R --> FAQ["Answer from docs<br/>(agentic RAG)"]
    A1 -->|"refund"| HITL["Approval interrupt"]
    A1 & A2 & FAQ --> G["Output guardrails"] --> U
    M[("Store: user memory")] -.-> A1 & A2
```

Klarna-style: route deterministically, run small agents with narrow tool sets, gate money movement, and personalize from a store.

### 3.2 Research or analysis agent

```mermaid
flowchart TB
    Q["Question"] --> S["Scope and plan<br/>(clarify with the user if needed)"]
    S -->|"Send per sub-question"| W1["Researcher"] & W2["Researcher"] & W3["Researcher"]
    W1 & W2 & W3 --> C["Compress findings"]
    C --> D["Write with citations"]
    D --> V{"Verify claims<br/>against sources"}
    V -->|"gaps"| S
    V -->|"ok"| OUT["Report"]
```

J.P. Morgan-, Unify- and Open Deep Research-style: plan, fan out with isolated contexts, compress, write, verify. Deep Agents packages much of this.

### 3.3 Ambient back-office agent

```mermaid
flowchart TB
    E["Event: email, ticket,<br/>failed job, cron"] --> T["New thread per item"]
    T --> G["Graph: triage → act"]
    G -->|"needs a decision"| I["Interrupt → agent inbox"]
    I -->|"days later"| G
    G --> L["Log, notify, close"]
```

Runs on a durable runtime (checkpointer or Agent Server), because it waits for humans and must survive deploys.

## 4. Code organization

```text
src/support/
├── domain/          # plain Python business logic: no LLM, no framework, fully unit-tested
├── tools.py         # thin @tool wrappers over domain/, identity from ToolRuntime
├── prompts/         # versioned prompt files (or pulled from LangSmith by tag)
├── state.py         # TypedDict / Pydantic state, input/output schemas, context schema
├── nodes/           # one function per node, testable with a dict in, dict out
├── middleware.py    # context engineering, guardrails, budgets
├── graph.py         # the only file that wires nodes and edges together
└── evals/           # datasets, evaluators, CI entry point
```

Name nodes after what they do (`classify_ticket`, not `node_2`), draw the graph (`draw_mermaid()`) in design reviews, and keep `graph.py` short enough to read in one sitting.

## 5. Design review checklist

**Architecture**
- [ ] Could a simpler rung on the ladder do this? Why not?
- [ ] Which decisions does the model make, and which could be rules?
- [ ] Is the state schema typed, minimal and free of secrets? Reducers on parallel writes?

**Reliability**
- [ ] Every loop has an exit condition and the recursion limit is set deliberately
- [ ] Retry policies name their exceptions; nodes and tools have timeouts
- [ ] Side effects are idempotent and come after interrupts
- [ ] A crash at any node resumes correctly (tested)

**Safety**
- [ ] Irreversible actions require approval; approvals are logged
- [ ] Identity and tenant come from runtime context; tools check permissions
- [ ] Untrusted content (web pages, emails, files) can't trigger privileged tools without a check

**Quality and operations**
- [ ] A dataset with production-derived cases; evals run in CI
- [ ] Traces with useful metadata; redaction configured
- [ ] Cost per run and latency budgets known and monitored
- [ ] Prompt, model and graph versions are recorded on every trace

## 6. When to skip the framework

Using the framework is a choice, not a default. Skip it, or use only part of it, when:

| Situation | Better choice |
|-----------|---------------|
| One model call, or a short fixed pipeline | The provider SDK and a few functions |
| A tool-calling loop on one provider, without persistence or human steps | The provider's tool runner or agent SDK ([17/11](../17-agentic-engineering/11-frameworks-protocols-and-platforms.md#2-on-claude-four-ways-to-build)) |
| You need a provider feature the integration doesn't expose yet | Call the provider SDK directly, inside a LangGraph node if you still want the graph |
| Your company already runs a durable-execution engine (Temporal and similar) | Model the workflow there and call models from activities |
| Your team finds the abstractions slow it down | Teams such as Octomind wrote about dropping LangChain for exactly this reason ([01](01-the-ecosystem.md#5-criticisms-and-how-the-ecosystem-answered-them)) |

The middle path is common in strong teams: **LangGraph for orchestration and persistence, plain SDK calls inside the nodes**. Nothing requires a LangChain chat model inside a node: a node is just a function. This keeps provider features fully available while you get checkpoints, interrupts and Studio.

Whatever you choose, keep evals, datasets and tool code framework-independent; the [12-Factor Agents](https://github.com/humanlayer/12-factor-agents) principles (own your prompts, own your context window, own your control flow) apply with or without a framework.

## 7. Anti-patterns

| Anti-pattern | Why it hurts | Instead |
|--------------|--------------|---------|
| One giant agent with 40 tools and a 5-page prompt | Tool confusion, context bloat, untestable | Route to smaller agents; tool selection middleware |
| Multi-agent by default | More tokens, handoff failures, harder debugging | Start with one agent; split when evals or ownership demand it |
| LLM-decided routing for rule-shaped decisions | Slower, costlier, less reliable | Conditional edges on structured fields |
| Side effects before `interrupt()` | They run again on resume | Separate node after the interrupt |
| Huge state (documents, images) | Checkpoint cost at every step | Store references; keep blobs in files or a store |
| No evals, "it looked good in the demo" | Silent regressions | Dataset + CI evals from week one |
| Hiding prompts behind layers of wrappers | Impossible to debug | Prompts in files or a prompt hub, visible in traces |
| Copying old tutorials (`AgentExecutor`, `initialize_agent`) | Deprecated APIs | Current docs; `create_agent` and LangGraph |

## 8. Interview questions

**Concepts**
1. Explain LangGraph's super-step model. Why does it make checkpointing and parallelism safe?
2. What's the difference between a checkpointer and a store? Give an example of data for each.
3. How does `interrupt()` work internally, and what are the consequences for code inside the node?
4. Compare a conditional edge, `Send` and `Command`.
5. How do `before_model`, `wrap_model_call` and `wrap_tool_call` differ? Give a use for each.

**Design**
6. Design a refund agent for an e-commerce company. Where do humans approve, and how do you prevent double refunds?
7. Design a research agent that writes cited reports. How do you keep context small and verify citations?
8. Your agent's cost tripled after a prompt change. How do you find out why, and how do you prevent it next time?
9. A customer says the agent "forgot" their preference. Walk through where memory could have failed.
10. When would you *not* use LangGraph? Defend your answer.

**Practical**
11. Given a trace where the agent called the same tool eight times, what do you look at first?
12. Write an evaluator that checks an agent's trajectory.
13. How do you test an interrupt-and-resume flow in CI without a real model?

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Andrew Ng: State of AI Agents](https://www.youtube.com/watch?v=4pYzYmSdSH4) | LangChain | 26:58 | Why simple workflows win first, and how to break processes into steps |
| ⭐ [Why Own Your Intelligence? Harrison Chase Keynote (Interrupt London)](https://www.youtube.com/watch?v=XOUSuxY074U) | LangChain | 34:33 | Model, harness and context as the team's advantage |
| [The Agent Development Lifecycle: Build, Test, Deploy, Monitor (Interrupt 26)](https://www.youtube.com/watch?v=jWy39wavbjY) | LangChain | 44:58 | How top teams run the lifecycle |
| [How 11x Rebuilt Their Alice Agent: From ReAct to Multi-Agent with LangGraph](https://www.youtube.com/watch?v=fegwPmaAPQk) | LangChain | 20:28 | Architecture trade-offs in a real product |

## Key resources

- [The Agent Development Lifecycle](https://www.langchain.com/blog/the-agent-development-lifecycle) (LangChain blog)
- [12-Factor Agents](https://github.com/humanlayer/12-factor-agents)
- Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
- This repo: [17/12 Becoming world-class](../17-agentic-engineering/12-becoming-world-class.md) for the broader skill map

## Check yourself

1. Take an agent you've built (or `code/25`'s) and run it through the design review checklist. What fails?
2. Name three situations in which you'd skip LangChain, and what you'd use instead.
3. Explain the "LangGraph for orchestration, SDK inside nodes" pattern and its trade-offs.
4. Pick two anti-patterns you've seen in real code and describe the fix.
5. Answer interview questions 6 and 10 out loud in five minutes each.
