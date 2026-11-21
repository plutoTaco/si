# Architectures, Planning & Multi-Agent Systems

> Architecture is the answer to one question asked many times: **who decides the next step, your code or the model?** This chapter lays out the spectrum from fixed pipelines to swarms, the planning patterns that sit inside single agents, when multiple agents pay for themselves (and when they don't), and how to put humans and time into the design.

Basics are in [10/01](../10-agents/01-agent-patterns.md) (the five workflow patterns) and [10/04](../10-agents/04-multi-agent-systems.md) (multi-agent fundamentals). Run [`code/23`](../code/23_agent_engineering_lab.py) part 3 for measured trade-offs.

## 1. The control-flow spectrum

```mermaid
flowchart TB
    A["Fixed pipeline<br/>code decides everything"] --> B["Router<br/>model picks a branch"]
    B --> C["State machine / graph<br/>model acts inside nodes,<br/>code owns transitions"]
    C --> D["Single agent loop<br/>model picks every step"]
    D --> E["Orchestrator + workers<br/>model delegates to models"]
    E --> F["Swarms / fleets<br/>many agents, shared artifacts"]
```

Moving right buys flexibility for open-ended tasks and costs predictability, debuggability and money. Production systems usually **mix levels**: a graph whose nodes are small agents, or an agent that calls deterministic workflows as tools. A good default is *code for the parts you can specify, model for the parts you can't*.

## 2. Planning patterns inside one agent

| Pattern | Idea | When it helps | Cost |
|---------|------|---------------|------|
| **ReAct** ([2022](https://arxiv.org/abs/2210.03629)) | Interleave reasoning and tool calls: think, act, observe, repeat | The default for exploratory tasks | One model call per step |
| **Plan-and-execute** ([Plan-and-Solve, 2023](https://arxiv.org/abs/2305.04091)) | Write a plan, then execute steps, re-planning when needed | Long tasks; plans are reviewable by humans | Extra planning call; stale plans need re-planning |
| **ReWOO** ([2023](https://arxiv.org/abs/2305.18323)) | Plan all tool calls up front with placeholders, run them, then solve | Predictable lookups; saves tokens | Can't adapt mid-way |
| **LLMCompiler** ([2023](https://arxiv.org/abs/2312.04511)) | Plan a DAG of calls and run independent ones in parallel | Many independent lookups | Planner must get dependencies right |
| **Reflexion / Self-Refine** ([2023](https://arxiv.org/abs/2303.11366), [2023](https://arxiv.org/abs/2303.17651)) | Critique your own attempt, then retry with the lesson | Tasks with a feedback signal (tests, scores) | More calls per success |
| **Tree search** ([ToT](https://arxiv.org/abs/2305.10601), [LATS](https://arxiv.org/abs/2310.04406)) | Explore several branches, score them, expand the best | Hard problems with a good evaluator | Expensive; needs a reliable value signal |
| **Best-of-n + verifier** | Generate several complete attempts, keep the one that passes checks | Verifiable outputs (code with tests) | n× cost, near-free to implement |

**What changed with reasoning models.** Current models plan internally and think between tool calls, so you rarely need scaffolding that forces "Thought: … Action: …" formats. Explicit plans are still valuable as **artifacts**: a todo list the agent keeps updated (which also refreshes its attention on the goal), a plan file a human approves before work starts, or a progress log that carries the plan across context windows ([05](05-context-memory-and-state.md)).

## 3. Parallelism: the cheapest architecture win

When steps are independent, run them at the same time. For eight independent lookups, `code/23` measures (simulated latencies where a model call takes 2 s and a tool call 1 s):

| Architecture | Wall-clock | Model calls | Input tokens | Lead context peak |
|--------------|-----------:|------------:|-------------:|------------------:|
| Sequential tool calls | 32 s | 9 | 106,200 | 20,600 |
| Parallel tool calls | 6 s | 2 | 22,200 | 19,200 |
| Orchestrator + 8 workers | 10 s | 18 | 40,600 | 5,600 |

- **Parallel tool calls** are nearly free: one turn requests all eight calls, the harness runs them concurrently ([02](02-the-agent-loop-from-scratch.md)).
- **Workers** cost more calls, but each reads its own raw results and hands back a short summary, so the lead's context stays small. That matters when results are large or the work runs long.

## 4. Multi-agent systems

### When they pay

- **Breadth-first, parallelizable work**, such as research across many sources. Anthropic's research system (a Claude Opus 4 lead with Claude Sonnet 4 sub-agents) beat single-agent Claude Opus 4 by 90.2% on their internal research eval ([How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)).
- **Context isolation.** Each sub-agent explores in a fresh context and returns a condensed result. In the same analysis, token usage alone explained 80% of performance variance on BrowseComp, and spreading work across separate contexts is a way to spend more tokens usefully.
- **Different tools, permissions or models per role**, e.g. a cheap fast model for bulk reading and a stronger one for synthesis.

### When they don't

- **Tightly coupled work.** If sub-tasks depend on shared, evolving decisions, parallel agents make conflicting assumptions. Cognition's [Don't build multi-agents](https://cognition.ai/blog/dont-build-multi-agents) argues that every agent should see the full context of decisions that affect it, which favors a single thread for things like coding a feature.
- **Cost.** Anthropic measured agents using about 4× the tokens of chat, and multi-agent systems about 15×. The task has to be worth it.
- **Debuggability.** Failures hide in hand-offs. The [MAST taxonomy](https://arxiv.org/abs/2503.13657) of multi-agent failures groups them into specification and system-design problems, inter-agent misalignment, and weak task verification.

### Topologies

```mermaid
flowchart TB
    subgraph OW["Orchestrator-workers"]
        L["Lead: plans, delegates,<br/>synthesizes"] --> W1["Worker"] & W2["Worker"] & W3["Worker"]
    end
    subgraph HO["Handoffs"]
        T["Triage agent"] -->|"billing question"| B["Billing agent"]
        T -->|"tech question"| S["Support agent"]
    end
    subgraph EC["Generator-critic"]
        G["Generator"] -->|"draft"| C["Critic / verifier"]
        C -->|"feedback"| G
    end
    OW ~~~ HO ~~~ EC
```

| Topology | Use for | Watch out for |
|----------|---------|---------------|
| **Orchestrator–workers** (sub-agents) | Research, broad search, per-file or per-record work | Vague delegation; give each worker an objective, output format, tools and boundaries |
| **Handoffs** | Routing a conversation to a specialist | Losing context at the handoff; pass a summary |
| **Generator–critic** | Quality-sensitive outputs with clear criteria | Critic and generator agreeing on wrong answers (use real checks where possible) |
| **Hierarchical** | Very large tasks | Coordination overhead grows fast |
| **Peer agents across organizations** | Your agent delegating to another company's agent | Trust and auth; use a protocol like [A2A](https://a2a-protocol.org/) ([11](11-frameworks-protocols-and-platforms.md)) |

Delegation checklist for an orchestrator prompt: the sub-task's **objective**, the **output format** wanted back, **tools and sources** to use, **boundaries** (what not to do, when to stop), and an **effort budget**. Anthropic's lead agent initially spawned 50 sub-agents for simple queries until the prompt scaled effort to query complexity.

## 5. Humans in the loop

Human-in-the-loop is an architectural component, not an afterthought:

| Pattern | How | Example |
|---------|-----|---------|
| **Approve actions** | Pause before irreversible tools; show the exact action | "Send this email to 4,000 customers?" |
| **Approve plans** | Agent writes a plan; human edits or approves; agent executes | Coding agents' plan mode |
| **Answer questions** | Agent asks when blocked or uncertain, through a dedicated tool | "Which environment should I deploy to?" |
| **Review outputs** | Agent produces an artifact (a PR, a report); humans review before it takes effect | Background coding agents |
| **Agent inbox** | Many long-running agents queue notifications, questions and review requests for a human | Ambient agents |

Make approvals **specific and cheap to read** (show the diff, the recipient, the amount), and track the approval rate: if humans approve 99.9% blindly, the gate has become theater, so either remove it or make the risky cases visible.

## 6. Time: background, long-running and ambient agents

- **Background agents** take a task, work in a sandbox for minutes to hours, and come back with an artifact (often a pull request).
- **Long-running agents** span many context windows. Anthropic's pattern pairs an *initializer* session that sets up the environment, a feature list and a progress file with *worker* sessions that make incremental progress and leave notes for the next one ([Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents); [11/03](../11-harness-engineering/03-long-running-agents.md)).
- **Ambient agents** react to events (new email, failed build, new ticket) rather than chat messages, and surface work for humans through an inbox (Harrison Chase's framing).
- **Scheduled agents** run on a cron: nightly reports, weekly dependency updates.

These need durable state, budgets and observability far more than chat agents do ([06](06-reliability-and-durable-execution.md)).

## 7. Choosing

```mermaid
flowchart TD
    S["New agentic feature"] --> A{"Steps known<br/>in advance?"}
    A -->|yes| WF["Workflow or graph:<br/>code owns the flow"]
    A -->|no| B{"Sub-tasks independent<br/>and context-heavy?"}
    B -->|no| SA["Single agent loop<br/>with parallel tool calls"]
    B -->|yes| C{"Worth several times<br/>the tokens?"}
    C -->|no| SA
    C -->|yes| OW["Orchestrator + workers"]
    SA --> D{"Irreversible actions<br/>or subjective quality?"}
    OW --> D
    WF --> D
    D -->|yes| H["Add approvals or review"]
    D -->|no| G["Ship with evals and budgets"]
```

## 8. Anti-patterns

- **Agents everywhere.** A four-step deterministic process implemented as an autonomous agent: slower, costlier, less reliable.
- **Role-play org charts.** "CEO agent," "manager agent," "engineer agent" talking to each other without a reason for the split; context fragments and costs balloon.
- **Unbounded delegation.** Sub-agents spawning sub-agents with no budget.
- **Critic theater.** An LLM critic reviewing an LLM generator with no ground truth, used instead of tests that exist.
- **Re-planning never.** A plan written at step 1 followed blindly after the world changed at step 3.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Building more effective AI agents](https://www.youtube.com/watch?v=uhJJgc-0iTQ) | Anthropic | 18:58 | Includes Anthropic's multi-agent research work |
| [What's next for AI agentic workflows ft. Andrew Ng](https://www.youtube.com/watch?v=sal78ACtGTc) | Sequoia Capital | 13:40 | Reflection, tool use, planning, multi-agent collaboration |
| [Ambient Agents and the New Agent Inbox ft. Harrison Chase](https://www.youtube.com/watch?v=egSh4TxS5go) | Sequoia Capital | 8:04 | Event-driven agents and human review at scale |
| [Context Engineering Our Way to Long-Horizon Agents: Harrison Chase](https://www.youtube.com/watch?v=vtugjs2chdA) | Sequoia Capital | 39:47 | What changes when agents run for hours |
| [LLM Agents MOOC (Fall 2024)](https://www.youtube.com/playlist?list=PLS01nW3RtgopsNLeM936V4TNSsvvVglLc) | Berkeley RDI | 14 videos | Lectures on planning, reasoning and multi-agent systems |

## Key resources

- ⭐ Anthropic, [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) (2025)
- Cognition, [Don't build multi-agents](https://cognition.ai/blog/dont-build-multi-agents) (2025): the counter-argument
- Cemri et al., [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) (2025)
- Wu et al., [AutoGen](https://arxiv.org/abs/2308.08155) (2023); Hong et al., [MetaGPT](https://arxiv.org/abs/2308.00352) (2023); Fourney et al., [Magentic-One](https://arxiv.org/abs/2411.04468) (2024)
- Planning papers linked in the table in [section 2](#2-planning-patterns-inside-one-agent)

## Check yourself

1. For each step in the control-flow spectrum, give a task it suits.
2. When is an explicit plan still worth writing down with a reasoning model?
3. In `code/23`'s comparison, why does orchestrator-workers use more input tokens yet keep the lead's context smallest?
4. Give one task where multi-agent clearly beats a single agent and one where it clearly loses. Explain using context.
5. What five things should an orchestrator tell every sub-agent?
6. Your approval gate is approved 99.9% of the time. What do you do?
