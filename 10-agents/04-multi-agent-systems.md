# Multi-Agent Systems

A multi-agent system uses several LLM agents, each with its own context, instructions and tools, coordinating to complete a task.

## 1. Why use multiple agents

- **Context isolation**: each sub-agent explores in a clean window and returns a condensed result, so the lead agent's context stays focused.
- **Parallelism**: independent subtasks (research angles, files, data sources) run simultaneously, reducing wall-clock time.
- **Specialization**: different prompts, tools, permissions or even models per role.
- **Scaling test-time compute**: more agents means more total tokens spent on the problem. In Anthropic's analysis of its research system, token usage alone explained most of the performance variance on their browsing eval.

## 2. Why not (most of the time)

- **Cost**: Anthropic reported its multi-agent research system used ~15× the tokens of a chat interaction (agents generally ~4×).
- **Coordination failures**: sub-agents duplicate work, misunderstand the task, or make conflicting decisions they can't see.
- **Lost context**: each handoff compresses information; nuance and implicit decisions get dropped.
- **Harder debugging and evaluation**: non-deterministic interactions between agents.

Cognition's ["Don't Build Multi-Agents"](https://cognition.ai/blog/dont-build-multi-agents) (2025) argues that for tightly coupled tasks like coding, where every action carries implicit decisions, a **single agent with good context management** is more reliable than parallel agents that can't see each other's choices. Both views are consistent:

| Multi-agent fits | Single agent fits |
|-----------------|-------------------|
| Breadth-first, parallelizable work (research, search, data gathering, review from several angles) | Tightly coupled, sequential work (writing one program, editing one document) |
| Subtasks with clear, narrow interfaces | Decisions that depend on each other |
| Exploration that would pollute the main context | Tasks that fit comfortably in one context |

## 3. Architectures

### Orchestrator–workers (supervisor)

```mermaid
flowchart TB
    U["User task"] --> LEAD["Lead agent<br/>plans, delegates, synthesizes"]
    LEAD -->|"subtask + context + output format"| S1["Sub-agent 1<br/>(own context, tools)"]
    LEAD --> S2["Sub-agent 2"]
    LEAD --> S3["Sub-agent 3"]
    S1 -->|"condensed findings"| LEAD
    S2 --> LEAD
    S3 --> LEAD
    LEAD --> MEM[("Shared memory / files<br/>for plans and artifacts")]
    LEAD --> OUT["Final result"]
```

The most common and most robust pattern. Lessons from Anthropic's research system:
- Give each sub-agent a **clear objective, output format, tool guidance and task boundaries**. Vague delegation ("research X") produces duplicated, unfocused work.
- **Scale effort to complexity**: simple queries get one sub-agent and a few calls; complex ones get many.
- Let sub-agents write large outputs to **files/artifacts** and return references, rather than passing everything through the lead's context.
- **Parallel tool calls** in sub-agents and parallel sub-agents cut research time dramatically.

### Handoffs (peer-to-peer routing)
An agent transfers the conversation to another specialized agent (e.g., triage → billing agent), as in the OpenAI Agents SDK. Good for customer-service style flows where one agent should own the conversation at a time.

### Hierarchical
Supervisors of supervisors, for very large tasks. Each level adds compression loss; use sparingly.

### Debate / ensemble
Several agents propose and critique answers ([Du et al., 2023](https://arxiv.org/abs/2305.14325)). It can improve factuality and reasoning on some tasks, at high cost; gains are inconsistent with strong reasoning models.

## 4. How multi-agent systems fail

The MAST taxonomy ([Cemri et al., 2025, "Why Do Multi-Agent LLM Systems Fail?"](https://arxiv.org/abs/2503.13657)) analyzed 1,600+ traces across popular frameworks and grouped failures into three categories:

```mermaid
flowchart LR
    F["Multi-agent failures"] --> A["Specification & system design<br/>disobeying task/role specs,<br/>step repetition, losing history,<br/>not knowing when to stop"]
    F --> B["Inter-agent misalignment<br/>conversation resets, not asking<br/>for clarification, task derailment,<br/>withholding information,<br/>ignoring other agents' input"]
    F --> C["Task verification<br/>premature termination,<br/>no or incomplete verification,<br/>incorrect verification"]
```

Many failures trace back to **system design** (unclear roles, missing verification), not model capability. Fix the harness before blaming the model.

## 5. Engineering checklist

- [ ] Could a single agent with sub-agent *tool calls* (isolated explorations) do this instead?
- [ ] Is each agent's role, input, output format and stopping condition explicit?
- [ ] Is there a **verification** step (tests, checker agent, human) before the final result?
- [ ] Are shared artifacts stored outside contexts (files, DB) with clear ownership?
- [ ] Are budgets enforced (max agents, max turns, max tokens, wall-clock timeouts)?
- [ ] Is every agent's trace observable end to end ([14-production](../14-production/))?
- [ ] Are permissions per agent least-privilege?

## 6. Frameworks (2026)

| Framework | Notes |
|-----------|-------|
| [LangGraph](https://langchain-ai.github.io/langgraph/) | Graph-based state machines, persistence, human-in-the-loop |
| [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) | Agents, handoffs, guardrails, tracing |
| [Claude Agent SDK](https://docs.claude.com/en/api/agent-sdk/overview) | The harness behind Claude Code as a library: tools, sub-agents, hooks, permissions, compaction |
| [Google ADK](https://google.github.io/adk-docs/) | Multi-agent hierarchies, A2A integration |
| [Microsoft Agent Framework](https://github.com/microsoft/agent-framework) / AutoGen | Multi-agent conversations, enterprise integration |
| CrewAI, Pydantic AI, smolagents, Mastra (TS), DSPy | Various trade-offs in abstraction level |

Advice: understand the raw loop first (build one: [`code/07_agent_harness.py`](../code/07_agent_harness.py)), then adopt a framework for persistence, tracing and integrations, and keep the ability to see and control the exact prompts it sends.

## Key resources

- ⭐ Anthropic, [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) (2025)
- ⭐ Cognition, [Don't Build Multi-Agents](https://cognition.ai/blog/dont-build-multi-agents) (2025)
- ⭐ Cemri et al., [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) (2025)
- Wu et al., [AutoGen](https://arxiv.org/abs/2308.08155) (2023)
- Hong et al., [MetaGPT](https://arxiv.org/abs/2308.00352) (2023)
- Du et al., [Improving Factuality and Reasoning through Multiagent Debate](https://arxiv.org/abs/2305.14325) (2023)

## Check yourself

1. Give two tasks that benefit from multi-agent design and two that are hurt by it.
2. Why did token usage explain most of the performance variance in Anthropic's research system?
3. What should a lead agent include when delegating a subtask?
4. Name the three MAST failure categories with an example each.
5. How would you prevent two coding sub-agents from making incompatible changes?
