# Frameworks, Protocols & Platforms

> The agent ecosystem moves monthly, so this chapter focuses on the **layers** and **trade-offs** that stay stable, then maps the 2026 options onto them. Rule one: write a loop yourself once ([02](02-the-agent-loop-from-scratch.md)); after that, frameworks are a way to buy durability, observability and integrations, not a substitute for understanding.

## 1. The layers

```mermaid
flowchart TB
    P["Products and agents you ship"]
    MP["Managed agent platforms<br/>hosted loop + sandbox + sessions"]
    FW["Agent frameworks<br/>graphs, state, HITL, multi-agent"]
    SDK["Model SDK helpers<br/>tool runners, structured outputs"]
    API["Model APIs<br/>messages, tools, caching, streaming"]
    PROT["Protocols across all layers:<br/>MCP · A2A · AG-UI · Agent Skills · AGENTS.md · OpenTelemetry"]
    P --> MP --> FW --> SDK --> API
    PROT -.-> P
    PROT -.-> MP
    PROT -.-> FW
```

The higher you go, the less code you own and the less control you have. Many production teams sit at the SDK or framework layer and own their tools, prompts, evals and state, which are the parts that carry their advantage.

## 2. On Claude: four ways to build

| Approach | What Anthropic provides | What you own | Choose when |
|----------|-------------------------|--------------|-------------|
| **Manual loop** (Messages API) | The model API | Everything else | Full control or a custom runtime |
| **Tool Runner** (Anthropic SDK, beta) | The loop, with per-turn hooks | Tools, hosting | Your own tools without writing the loop |
| **Claude Managed Agents** (beta) | The loop **and** a per-session sandbox, persisted and versioned agent configurations, event streams, Skills and MCP | Agent config, custom tools, integration | A hosted agent; long sessions; scheduled runs; teams of agents |
| **Claude Agent SDK** | The Claude Code harness as a library: built-in file, shell and search tools, sub-agents, hooks, permissions | Hosting, product integration | A coding or filesystem agent on your infrastructure |

Managed Agents goes further than a loop: a session can be given an **outcome** with a rubric, which a separate grader checks until it passes; agents can fan work out to sub-agents in **multi-agent workflows**; **scheduled deployments** run sessions on a cron; **vaults** inject credentials at network egress so the sandbox never sees the secret; **permission policies** decide which tool calls run, are asked about, or are evaluated automatically. See the [Managed Agents docs](https://platform.claude.com/docs/en/managed-agents/overview) and the [Agent SDK docs](https://code.claude.com/docs/en/agent-sdk).

## 3. The wider landscape

| Option | Language | Style | Strengths | Consider when |
|--------|----------|-------|-----------|---------------|
| [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) (+ AgentKit) | Python, TS | Lightweight agents with tools, handoffs, guardrails, sessions, tracing; a visual Agent Builder and embeddable ChatKit UI | Simple multi-agent handoffs | You're on OpenAI models |
| [Google ADK](https://google.github.io/adk-docs/) | Python, Java, Go and more | Agents plus workflow agents, evaluation tooling | Google Cloud and Gemini integration | You're on Google Cloud |
| [Microsoft Agent Framework](https://learn.microsoft.com/en-us/agent-framework/) | Python, .NET | Successor to AutoGen and Semantic Kernel | Azure and .NET enterprises | You're migrating from AutoGen or Semantic Kernel |
| [LangGraph](https://langchain-ai.github.io/langgraph/) | Python, JS | Agents as graphs over typed state | Checkpointing, durable runs, human-in-the-loop, streaming | Complex, stateful, long-running flows |
| [Pydantic AI](https://ai.pydantic.dev/) | Python | Type-safe agents, model-agnostic | Validation, dependency injection, durable execution via Temporal | You want typed Python and clean tests |
| [smolagents](https://huggingface.co/docs/smolagents) | Python | Minimal, "code agents" that act by writing Python | Small, readable, open models | Learning and research; code-as-action |
| [CrewAI](https://www.crewai.com/) | Python | Role-based teams of agents | Fast multi-agent prototypes | Role-shaped workflows |
| [DSPy](https://dspy.ai/) | Python | Programs of LM modules with optimizers | Automatic prompt and few-shot optimization against a metric | You have a metric and want to optimize prompts systematically |
| [Mastra](https://mastra.ai/), [Vercel AI SDK](https://ai-sdk.dev/) | TypeScript | Agents, tools, workflows for web apps | First-class TypeScript and UI streaming | Web product teams |

**How to choose:**

- **Start with the model vendor's SDK** if you're committed to one model family; move up to a framework when you need its specific feature (durable checkpoints, graphs, human-in-the-loop UI, multi-agent routing).
- **Prefer frameworks that let you see and own the prompts, tool definitions and state.** Abstractions that hide the context window make debugging hard (one of the [12-Factor Agents](https://github.com/humanlayer/12-factor-agents) themes).
- **Keep your evals framework-independent** so you can switch.
- **Check the boring things**: tracing support, async and streaming, how state is persisted, how upgrades break you.

For a complete walkthrough of one stack (LangChain, LangGraph, Deep Agents and LangSmith), including industry case studies and when to skip the framework, see [module 18](../18-langchain-and-langgraph/).

## 4. Protocols

```mermaid
flowchart LR
    U["User interface"] <-->|"AG-UI<br/>agent-user events"| AG["Your agent"]
    AG <-->|"MCP<br/>tools, resources, prompts"| TS["Tools and data<br/>(MCP servers)"]
    AG <-->|"A2A<br/>tasks between agents"| OA["Other agents<br/>(other teams or companies)"]
    INS["AGENTS.md · Agent Skills<br/>instructions and procedures"] --> AG
    AG -->|"OpenTelemetry GenAI<br/>traces"| OBS["Observability"]
```

| Protocol | Connects | Status (late 2026) |
|----------|----------|--------------------|
| **[MCP](https://modelcontextprotocol.io/)** | Agents ↔ tools, resources and prompts | The standard for tool integration; donated to the Linux Foundation's Agentic AI Foundation in December 2025; the 2026-07-28 revision made the core stateless ([03](03-tools-and-the-agent-computer-interface.md#8-designing-mcp-servers)) |
| **[A2A](https://a2a-protocol.org/)** | Agent ↔ agent, across vendors and organizations | Introduced by Google in 2025, now a Linux Foundation project; agents advertise capabilities in Agent Cards and exchange tasks ([10/02](../10-agents/02-tools-and-mcp.md)) |
| **[AG-UI](https://docs.ag-ui.com/)** | Agent ↔ front-end | An open event protocol for streaming agent state, tool calls and messages to UIs |
| **[Agent Skills](https://agentskills.io/)** | Procedures ↔ any agent | Folders with a `SKILL.md`, loaded on demand; published as an open standard |
| **[AGENTS.md](https://agents.md/)** | Repo instructions ↔ coding agents | One instructions file many coding agents read; stewarded by the Agentic AI Foundation |
| **[OpenTelemetry GenAI](https://opentelemetry.io/docs/specs/semconv/gen-ai/)** | Agents ↔ observability | Semantic conventions for model and tool spans |

**Governance matters for longevity.** In December 2025 the Linux Foundation formed the **Agentic AI Foundation** with three founding projects: Anthropic's MCP, Block's goose and OpenAI's AGENTS.md ([announcement](https://www.linuxfoundation.org/press/linux-foundation-announces-the-formation-of-the-agentic-ai-foundation)). Neutral governance makes it safer to build on these standards.

## 5. Build vs buy, by component

| Component | Usually build | Usually buy or adopt |
|-----------|---------------|----------------------|
| Tools and their descriptions | ✓ (your differentiation) | MCP servers for common systems |
| Prompts, context strategy | ✓ | |
| Evals and graders | ✓ (tasks are yours) | Harness and dashboards |
| Agent loop | Learn it; often adopt | SDK, framework or managed platform |
| Sandboxing | Rarely | Containers/microVM services, managed sandboxes |
| Durable execution | Rarely | Temporal-style engines, framework checkpointers, managed sessions |
| Tracing | Rarely | OpenTelemetry plus an LLM observability tool |

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Building Agents with Model Context Protocol (full workshop)](https://www.youtube.com/watch?v=kQmXtrmQ5Zg) | AI Engineer | 1:44:11 | MCP in depth |
| [How to Build Agents That Improve Over Time: Model, Harness, Context](https://www.youtube.com/watch?v=xy_7SzwsIjM) | LangChain | 20:20 | A framework vendor on where agent quality comes from |
| [Why Every AI Agent Needs Durable Execution](https://www.youtube.com/watch?v=w4spcXq5uCw) | Lightspeed Venture Partners | 45:52 | The durable-execution layer |
| [AI Ascent 2026](https://www.youtube.com/playlist?list=PLOhHNjZItNnOkkZThzULo1Ygg7JR6T3MG) | Sequoia Capital | 14 videos | Industry talks on where agents are going |

## Key resources

- [Claude Managed Agents](https://platform.claude.com/docs/en/managed-agents/overview), [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk), [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/), [Google ADK](https://google.github.io/adk-docs/), [Microsoft Agent Framework](https://learn.microsoft.com/en-us/agent-framework/), [LangGraph](https://langchain-ai.github.io/langgraph/)
- [MCP specification](https://modelcontextprotocol.io/specification/latest), [A2A](https://a2a-protocol.org/), [AG-UI](https://docs.ag-ui.com/), [Agent Skills](https://agentskills.io/), [AGENTS.md](https://agents.md/)
- Linux Foundation, [Agentic AI Foundation announcement](https://www.linuxfoundation.org/press/linux-foundation-announces-the-formation-of-the-agentic-ai-foundation) (2025)
- [15-frameworks](../15-frameworks/): the deep-learning frameworks underneath all of this

## Check yourself

1. Name the five layers of the stack and what you give up at each step up.
2. When would you pick Managed Agents over the Agent SDK, and vice versa?
3. Which protocol would you use for (a) giving your agent access to Jira, (b) letting a partner's agent hand tasks to yours, (c) streaming agent progress to a web UI?
4. Which components should you almost always build yourself, and why?
5. What questions would you ask before adopting a framework for a two-year project?
