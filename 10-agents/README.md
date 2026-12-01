# 10 · Agents

> An **agent** is an LLM that uses tools in a loop, deciding its own next steps, to accomplish a goal. Simon Willison's one-line definition: *"An LLM agent runs tools in a loop to achieve a goal."* Everything else (planning, memory, multi-agent orchestration) is a refinement of that loop.

## The agent loop

```mermaid
flowchart TD
    G["Goal / user request"] --> CTX["Assemble context<br/>(instructions, tools, memory, history)"]
    CTX --> LLM["LLM decides:<br/>think → call tool(s) or finish"]
    LLM -->|"tool call"| EXEC["Harness executes tool<br/>(with permission checks)"]
    EXEC --> OBS["Observation / tool result"]
    OBS --> CTX
    LLM -->|"done"| OUT["Final answer / artifact"]
    ENV["Environment<br/>(files, browser, APIs, DBs, users)"] <--> EXEC
```

The model provides judgment; the **harness** (module [11](../11-harness-engineering/)) provides the loop, tools, permissions, context management and safety.

## Workflows vs. agents

Anthropic's distinction ([Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 2024):

| | Workflows | Agents |
|---|-----------|--------|
| Control flow | **Predefined** in code; LLM fills in steps | **Dynamic**: the LLM directs its own process and tool use |
| Predictability | High | Lower |
| Best for | Well-defined tasks with known steps | Open-ended tasks where steps can't be predicted |
| Cost/latency | Lower, bounded | Higher, variable |
| Debugging | Easier | Harder (needs tracing, evals) |

```mermaid
flowchart LR
    A["Single LLM call<br/>+ retrieval + examples"] --> B["Workflow<br/>(chain, router, parallel,<br/>orchestrator, evaluator)"] --> C["Single agent<br/>(tools in a loop)"] --> D["Multi-agent system"]
    A -. "increasing autonomy, capability, cost, and risk →" .-> D
```

**Start at the left and move right only when evals show you need to.** Many production "agents" are workflows, and that is a good thing.

## When an agent is the right tool

- The task is **open-ended** and the number of steps is unknown
- Success is **verifiable** (tests pass, the form submitted, the answer cites sources), so the agent can check its own work
- Errors are **recoverable** or cheap, or a human reviews before anything irreversible
- The value of the task justifies higher cost and latency

Coding agents are the canonical success: tasks are open-ended, but tests and compilers provide fast, objective feedback.

## Why agents are hard: compounding errors

If each step succeeds with probability $p$ independently, an $n$-step task succeeds with probability $p^n$:

| Per-step reliability | 10 steps | 50 steps | 100 steps |
|---------------------|----------|----------|-----------|
| 95% | 60% | 8% | 0.6% |
| 99% | 90% | 61% | 37% |
| 99.9% | 99% | 95% | 90% |

Real agents beat this math only by **detecting and recovering from errors** (verification, retries, tests, reflection), which is why feedback loops (module 11's "sensors") matter more than raw model quality. METR measures the length of tasks (in human time) that agents complete with 50% reliability; it has been doubling roughly every ~7 months ([Kwa et al., 2025](https://arxiv.org/abs/2503.14499)).

## Reading order

1. [Agent Patterns](01-agent-patterns.md): augmented LLM, the five workflow patterns, ReAct, plan-and-execute, reflection, code agents, computer use
2. [Tools, MCP & A2A](02-tools-and-mcp.md): tool design, the Model Context Protocol, agent-to-agent protocols, Agent Skills
3. [Memory](03-memory.md): working, episodic, semantic and procedural memory; implementations; risks
4. [Multi-Agent Systems](04-multi-agent-systems.md): orchestrator–workers, handoffs, when multi-agent helps and when it hurts, failure taxonomy

These chapters cover the fundamentals. For the complete path (the raw tool-use loop, tool and interface design, planning, reliability and durable execution, agent evals, agent security, agentic coding, training agentic models, and the 2026 frameworks and protocols), continue with [17-agentic-engineering](../17-agentic-engineering/).

## Hands-on

- [`code/24_langgraph_from_scratch.py`](../code/24_langgraph_from_scratch.py) and [`code/25_langchain_langgraph.py`](../code/25_langchain_langgraph.py): the same patterns with LangGraph and LangChain, covered in depth in [module 18](../18-langchain-and-langgraph/)
- [`code/07_agent_harness.py`](../code/07_agent_harness.py): a minimal but complete agent harness (loop, tool registry, permissions, hooks, compaction, sub-agents) that runs offline with a scripted model or online with a real API

## Must-read

- ⭐ Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (2024)
- ⭐ Yao et al., [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) (2022)
- ⭐ Anthropic, [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) (2025)
- ⭐ OpenAI, [A practical guide to building agents](https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf) (2025)
- Sumers et al., [Cognitive Architectures for Language Agents (CoALA)](https://arxiv.org/abs/2309.02427) (2023)
- Wang et al., [A Survey on LLM-based Autonomous Agents](https://arxiv.org/abs/2308.11432) (2023)
- Lilian Weng, [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) (2023)
- HumanLayer, [12-Factor Agents](https://github.com/humanlayer/12-factor-agents)
- [Model Context Protocol specification](https://modelcontextprotocol.io/specification/latest)
