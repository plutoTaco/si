# 17 · Agentic Engineering

> **Agentic engineering** means two things in 2026, and a world-class engineer needs both. The first is **building agents**: systems where a model runs tools in a loop to reach a goal, wrapped in the context, guardrails, evals and infrastructure that make them dependable. The second is **engineering *with* agents**: professional software development where coding agents write most of the code while you specify, orchestrate, verify and own the result. This module is the complete path through both, from the raw tool-use loop to training agentic models.

This module ties together material spread across the repo ([08 context](../08-context-engineering/), [10 agents](../10-agents/), [11 harnesses](../11-harness-engineering/), [12 safety](../12-guardrails-and-safety/), [13 evaluation](../13-evaluation/), [14 production](../14-production/)) and goes further: tool design, planning, reliability engineering, durable execution, agent evals, agent security, agentic coding practice, agentic RL, and the 2026 framework and protocol landscape.

## The map

```mermaid
flowchart TB
    subgraph FOUND["Foundations"]
        direction LR
        F1["01 What agentic<br/>engineering is"] --> F2["02 The agent loop<br/>from scratch"] --> F3["03 Tools and the<br/>agent-computer interface"]
    end
    subgraph SYS["Systems"]
        direction LR
        S1["04 Architectures,<br/>planning, multi-agent"] --> S2["05 Context, memory<br/>and state"] --> S3["06 Reliability and<br/>durable execution"]
    end
    subgraph QUAL["Quality and safety"]
        direction LR
        Q1["07 Evaluating<br/>agents"] --> Q2["08 Securing<br/>agents"]
    end
    subgraph PRACT["Practice and frontier"]
        direction LR
        P1["09 Agentic coding:<br/>engineering with agents"] --> P2["10 Training<br/>agentic models"] --> P3["11 Frameworks,<br/>protocols, platforms"]
    end
    W["12 Becoming a<br/>world-class agentic engineer"]
    FOUND --> SYS --> QUAL --> PRACT --> W
```

## Reading order

1. [What Agentic Engineering Is](01-what-is-agentic-engineering.md): the two meanings, vibe coding vs agentic engineering, what counts as an agent, levels of autonomy, a short history, the 2026 capability picture, when (not) to use an agent, and twelve principles
2. [The Agent Loop from Scratch](02-the-agent-loop-from-scratch.md): messages, content blocks and stop reasons; the loop in 20 lines; parallel tool calls, errors, validation, approvals; thinking, effort and caching; four ways to build an agent on Claude
3. [Tools & the Agent–Computer Interface](03-tools-and-the-agent-computer-interface.md): designing tools models use well, bash vs dedicated tools, tool evals, tool search and skills, code as the action space, computer and browser use, designing MCP servers
4. [Architectures, Planning & Multi-Agent Systems](04-architectures-planning-and-multi-agent.md): the control-flow spectrum, ReAct to tree search, orchestrator–workers and handoffs, when multi-agent pays, human-in-the-loop, background and ambient agents
5. [Context, Memory & State](05-context-memory-and-state.md): context as a budget over a trajectory, compaction and clearing, note-taking, just-in-time retrieval, KV-cache-aware design, memory types and risks, explicit state
6. [Reliability & Durable Execution](06-reliability-and-durable-execution.md): compounding errors, verification loops, retries and idempotency, budgets and loop detection, durable execution, observability, safe rollouts
7. [Evaluating Agents](07-evaluating-agents.md): tasks, trials, graders and transcripts; pass@k vs pass^k; state-based grading; simulated users; the 2026 benchmark landscape; evals in CI
8. [Securing Agents](08-securing-agents.md): prompt injection, the lethal trifecta and the Rule of Two, the OWASP Top 10 for agentic applications, design patterns that bound injection, sandboxing and least agency, MCP supply chain
9. [Agentic Coding: Engineering with Agents](09-agentic-coding.md): the coding-agent landscape, the explore–plan–implement–verify loop, context files, skills and hooks, verification, parallel agents, review, what the evidence says, team practices
10. [Training Agentic Models](10-training-agentic-models.md): where agentic ability comes from, trajectory data, agentic RL in environments, reward hacking, and when you should fine-tune
11. [Frameworks, Protocols & Platforms](11-frameworks-protocols-and-platforms.md): build-vs-buy layers, Claude's four ways to build, vendor SDKs and open frameworks, MCP, A2A, AG-UI, Agent Skills, AGENTS.md, and how to choose
12. [Becoming a World-Class Agentic Engineer](12-becoming-world-class.md): the skills matrix, a 12-week roadmap, ten projects from tiny to capstone, daily habits, and how to stay current

Next: [18 · LangChain & LangGraph](../18-langchain-and-langgraph/) applies all of this with the most widely used open-source agent stack, and shows how companies build production systems with it.

## Learning path

```mermaid
flowchart TD
    A["Read 01 and 02"] --> B["Run code/22: a real agent loop,<br/>offline then --live"]
    B --> C["Read 03: build two tools and an MCP server"]
    C --> D["Read 04 to 06, then run code/23:<br/>reliability, cost and durability, measured"]
    D --> E["Read 07: write an eval suite with<br/>state-based graders and pass^k"]
    E --> F["Read 08: red-team your agent"]
    F --> G["Read 09: ship real work with a coding agent<br/>for two weeks, keeping notes"]
    G --> H["Read 10 and 11: pick your stack"]
    H --> I["Read 12: start the capstone"]
```

## Hands-on

- [`code/22_agent_from_scratch.py`](../code/22_agent_from_scratch.py): the raw tool-use loop over the Claude Messages API (strict tools, parallel read-only calls, errors as data, validation, a sandbox, an approval gate, every stop reason). Offline with a scripted model, or `--live` with Claude
- [`code/23_agent_engineering_lab.py`](../code/23_agent_engineering_lab.py): the engineering math, simulated and checked: compounding errors with and without verification, pass@k vs pass^k, three architectures compared, caching and compaction cost over 60 turns, durable execution through a crash, taint tracking against prompt injection, loop detection, and an eval harness with state-based graders
- [`code/07_agent_harness.py`](../code/07_agent_harness.py): a full harness (permissions, hooks, compaction, sub-agents, tracing), from [11-harness-engineering](../11-harness-engineering/)
- [`code/08_guardrails.py`](../code/08_guardrails.py): layered guardrails evaluated on attacks, from [12-guardrails-and-safety](../12-guardrails-and-safety/)

## Must-read

- ⭐ Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (2024): workflows vs agents, and "start simple"
- ⭐ Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) and [Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents) (2025)
- ⭐ Anthropic, [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) (2026)
- ⭐ Simon Willison, [Agentic Engineering Patterns](https://simonwillison.net/guides/agentic-engineering-patterns/) (2026, ongoing) and [The lethal trifecta](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) (2025)
- OpenAI, [A practical guide to building agents](https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf) (2025)
- HumanLayer, [12-Factor Agents](https://github.com/humanlayer/12-factor-agents): principles for production LLM software
- Chip Huyen, [Agents](https://huyenchip.com/2025/01/07/agents.html) (2025) and Lilian Weng, [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) (2023)
- Sumers et al., [Cognitive Architectures for Language Agents (CoALA)](https://arxiv.org/abs/2309.02427) (2023)

## Must-watch

| Video | Channel | Length |
|-------|---------|--------|
| ⭐ [Andrej Karpathy: From Vibe Coding to Agentic Engineering](https://www.youtube.com/watch?v=96jN2OCOfLs) | Sequoia Capital | 29:49 |
| ⭐ [How We Build Effective Agents: Barry Zhang, Anthropic](https://www.youtube.com/watch?v=D7_ipDqhtwk) | AI Engineer | 15:09 |
| [LLM Agents: History & Overview, Shunyu Yao (Berkeley CS294-196)](https://www.youtube.com/watch?v=RM6ZArd2nVc) | Berkeley RDI | 1:08:43 |
| [Building Agents with Model Context Protocol (full workshop)](https://www.youtube.com/watch?v=kQmXtrmQ5Zg) | AI Engineer | 1:44:11 |
| [Context Engineering for AI Agents with LangChain and Manus](https://www.youtube.com/watch?v=6_BcCthVvb8) | LangChain | 1:00:53 |
| [Claude Code best practices](https://www.youtube.com/watch?v=gv0WHhKelSE) | Anthropic | 25:53 |

Full courses: Berkeley's [LLM Agents MOOC (Fall 2024)](https://www.youtube.com/playlist?list=PLS01nW3RtgopsNLeM936V4TNSsvvVglLc) and [Advanced LLM Agents MOOC (Spring 2025)](https://www.youtube.com/playlist?list=PLS01nW3RtgorL3AW8REU9nGkzhvtn6Egn); more videos in each chapter and in [VIDEOS.md](../VIDEOS.md#17--agentic-engineering).
