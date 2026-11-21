# What Agentic Engineering Is

> A model that answers a question is a tool. A model that decides what to do next, does it, looks at what happened and decides again is an **agent**, and making that dependable is an engineering discipline of its own. This chapter defines the field, separates its two meanings, sketches its short history and current state, and sets out the principles the rest of the module builds on.

## 1. Two meanings, one discipline

| | **Building agents** | **Engineering with agents** |
|---|---|---|
| What you produce | A product or system in which a model takes actions | Software (any software), mostly written by coding agents |
| Who the agent works for | Your users | You |
| Typical examples | Support agent, research agent, data analyst, ops automation | Claude Code, Codex, Cursor or Copilot agents implementing features and fixes |
| Core skills | Tool and interface design, context engineering, evals, security, reliability, ops | Specification, decomposition, context files, verification, review, parallel orchestration |
| Typical failure | The agent takes a wrong or unsafe action in production | You ship code nobody understood or tested |
| Covered in | Chapters 02–08, 10, 11 | Chapter 09 (and everything else, because the same mechanics apply) |

The two share one core: **a model running tools in a loop, steered by context, checked by verification, and bounded by permissions.** Someone who has built a harness understands their coding agent far better, and someone who works with coding agents every day develops the instincts that agent builders need. This module treats them as one discipline.

### Vibe coding vs agentic engineering

Andrej Karpathy coined "vibe coding" in early 2025 for prompting an AI and accepting whatever code comes back without really reading it. In February 2026 he proposed **agentic engineering** for the professional version ([The New Stack](https://thenewstack.io/vibe-coding-is-passe/); his [AI Ascent 2026 talk](https://www.youtube.com/watch?v=96jN2OCOfLs)): agents write most of the code, and the engineer orchestrates them, holds the quality bar of professional software, and stays responsible for the result. Simon Willison's ongoing guide [Agentic Engineering Patterns](https://simonwillison.net/guides/agentic-engineering-patterns/) defines it as building software with coding agents, and points to **code execution** as the capability that makes it work: an agent that can run the code it writes can test and fix it.

```mermaid
flowchart LR
    V["Vibe coding<br/>prompt, accept, hope"] --> AE["Agentic engineering<br/>specify, delegate, verify, own"]
    AE --> Q["Same quality bar as<br/>hand-written software"]
    V -. "fine for throwaway<br/>prototypes" .-> P["Prototype"]
```

## 2. What counts as an agent

Definitions have converged. Willison's one-liner, which he notes matches how Anthropic uses the word: "An LLM agent runs tools in a loop to achieve a goal" ([2025](https://simonwillison.net/2025/Sep/18/agents/)). Anthropic's [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) draws the line that matters most in practice:

- **Workflows**: your code decides the sequence of steps; models fill in individual steps.
- **Agents**: the model decides the next step, dynamically, based on what it has seen.

Everything in between is a design choice about *who controls the flow*, and moving that control from code to model buys flexibility at the price of predictability ([04](04-architectures-planning-and-multi-agent.md)).

```mermaid
flowchart LR
    G["Goal"] --> M["Model decides<br/>the next action"]
    M --> T["Tool runs<br/>(search, code, API, file edit)"]
    T --> O["Observation<br/>(result, error, state)"]
    O --> M
    M --> D["Done: answer<br/>or artifact"]
    E["Environment<br/>files, APIs, browser, users"] <--> T
```

## 3. Levels of autonomy

Not every task needs a fully autonomous agent. Pick the lowest level that does the job, because every step up adds cost, latency and new ways to fail.

| Level | Shape | Who decides the next step | Example | Verification you need |
|-------|-------|---------------------------|---------|----------------------|
| 0 | Single model call | Nobody (one step) | Classify a ticket | Output schema, spot checks |
| 1 | Workflow | Your code | Extract → validate → summarize pipeline | Per-step checks |
| 2 | Router or tool call | Model picks one branch or tool | "Which department?", one API lookup | Tool-call evals |
| 3 | Agent with approvals | Model, with a human approving risky actions | Coding agent in "ask before edit" mode | Approval UX, transcript review |
| 4 | Autonomous agent | Model, inside a sandbox and budget | Background agent that opens a pull request | Tests, CI, review of the output |
| 5 | Long-running or fleets | Many agents over hours or days | Multi-session migrations, research swarms | Progress artifacts, durable state, evals at scale |

```mermaid
flowchart TB
    L0["0 · single call"] --> L1["1 · workflow"] --> L2["2 · router / tool"] --> L3["3 · agent + approvals"] --> L4["4 · autonomous<br/>in a sandbox"] --> L5["5 · long-running,<br/>many agents"]
```

## 4. A short history

```mermaid
timeline
    title From tool use to agentic engineering
    2022 : ReAct interleaves reasoning and acting
    2023 : Toolformer · function calling in chat APIs · AutoGPT · Voyager · Generative Agents
    2024 : SWE-bench and SWE-agent · Claude computer use · Model Context Protocol (MCP)
    2025 : Claude Code and Codex · deep research agents · A2A protocol · AGENTS.md · Agent Skills · Agentic AI Foundation · OWASP agentic Top 10
    2026 : Agentic engineering named · MCP goes stateless (2026-07-28) · METR finds time horizons doubling about every 3.6 months
```

The pattern: models learned to call tools (2022–23), then got good enough at long tool-using tasks that software engineering became the proving ground (2024–25), then the industry standardized the plumbing (MCP, A2A, AGENTS.md, Agent Skills, now governed by neutral foundations) and turned to reliability, security and evaluation (2025–26).

## 5. The 2026 capability picture

METR's [November 2026 update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) is the best public snapshot of what frontier agents can do on hard, realistic software and research tasks:

- **Time horizons keep doubling fast.** On METR's combined task suites, the length of task (measured in skilled-human time) that agents complete 50% of the time is doubling roughly every **3.6 months** (95% CI about 2.1–4.9 months). The original 2025 study found about 7 months ([Kwa et al.](https://arxiv.org/abs/2503.14499)).
- **Models usually match or beat skilled humans** on METR's coding and optimization tasks.
- **Judgment is the weak spot.** On tasks without clear empirical feedback, agents show worse judgment than human experts, and model judges overrate outputs from similarly strong models.
- **Swarms help where feedback is fast.** Many agents working in parallel helped on verifiable tasks with a clear metric, and had unclear or negative effects elsewhere.

The practical reading: **verifiability is the frontier.** Where you can check results cheaply (tests, metrics, state), agents can now do long stretches of real work, and your job is building the checks. Where you can't, a human's judgment stays in the loop. The rest of this module is largely about turning the second kind of task into the first.

## 6. When to use an agent

Use an agent when all four hold (adapted from Anthropic's guidance):

| Question | If "no" |
|----------|---------|
| **Complexity**: is the task multi-step and hard to specify in advance? | Use a single call or a fixed workflow |
| **Value**: does the outcome justify more cost and latency? | Use a cheaper, simpler tier |
| **Viability**: can current models actually do this kind of task? | Narrow the task or keep a human in charge |
| **Cost of error**: can mistakes be caught and undone (tests, review, rollback)? | Add approvals, sandboxes, or don't automate |

```mermaid
flowchart TD
    Q1{"Can you write the steps<br/>down in advance?"} -->|yes| WF["Workflow: code controls the steps"]
    Q1 -->|no| Q2{"Is the outcome worth<br/>extra cost and latency?"}
    Q2 -->|no| ONE["Single call or a smaller task"]
    Q2 -->|yes| Q3{"Can errors be caught<br/>and reversed?"}
    Q3 -->|no| HITL["Agent proposes,<br/>human approves each action"]
    Q3 -->|yes| AG["Agent in a sandbox,<br/>with budgets and checks"]
```

## 7. Twelve principles

These recur in every chapter. They are distilled from the sources in this module and from hard-won production experience across the industry.

1. **Start simple.** Single call, then workflow, then agent. Add autonomy only when evals show the simpler version can't do the job.
2. **The model is a component; the harness is the product.** Tools, context, permissions, state and checks decide most outcomes ([11-harness-engineering](../11-harness-engineering/)).
3. **Tools are a user interface for models.** Design them as carefully as a UI for people ([03](03-tools-and-the-agent-computer-interface.md)).
4. **Context is a budget.** Every token competes for attention; load what's needed, when it's needed ([05](05-context-memory-and-state.md)).
5. **Design for verification.** An agent is only as good as its ability to check its own work: tests, validators, state checks ([06](06-reliability-and-durable-execution.md)).
6. **Make state explicit and durable.** Plans, progress and results live in files, databases or event logs, not only in the context window.
7. **Least agency.** Give the minimum tools, permissions and autonomy the task needs; gate irreversible actions ([08](08-securing-agents.md)).
8. **Assume injection.** Any text the agent reads can try to steer it; design so a fooled agent can't do damage.
9. **Measure outcomes, not vibes.** Grade final state, run multiple trials, watch pass^k and cost per success ([07](07-evaluating-agents.md)).
10. **Read the traces.** Most improvements come from reading transcripts of real runs and fixing what you see.
11. **Keep humans where judgment lives.** Approvals, reviews and escalation at the points where errors are expensive or quality is subjective.
12. **Build for the next model.** Capabilities double every few months; keep prompts lean, re-run evals on every model upgrade, and delete scaffolding the model no longer needs.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Andrej Karpathy: From Vibe Coding to Agentic Engineering](https://www.youtube.com/watch?v=96jN2OCOfLs) | Sequoia Capital | 29:49 | The term's origin, and why verifiability matters |
| [LLM Agents: History & Overview, Shunyu Yao](https://www.youtube.com/watch?v=RM6ZArd2nVc) | Berkeley RDI | 1:08:43 | The ReAct author on how language agents emerged |
| [LLM Agents Overview, Yann Dubois (Agentic AI MOOC, Fall 2025)](https://www.youtube.com/watch?v=r1qZpYAmqmg) | Berkeley RDI | 1:58:21 | A full lecture overview of the field |
| [How We Build Effective Agents: Barry Zhang, Anthropic](https://www.youtube.com/watch?v=D7_ipDqhtwk) | AI Engineer | 15:09 | When not to build an agent, and keeping it simple |
| [What's next for AI agentic workflows ft. Andrew Ng](https://www.youtube.com/watch?v=sal78ACtGTc) | Sequoia Capital | 13:40 | Reflection, tool use, planning, multi-agent collaboration |
| [Andrej Karpathy: Software Is Changing (Again)](https://www.youtube.com/watch?v=LCEmiRjPEtQ) | Y Combinator | 39:31 | Partial autonomy and the "autonomy slider" |

## Key resources

- Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (2024)
- Simon Willison, [Agentic Engineering Patterns](https://simonwillison.net/guides/agentic-engineering-patterns/) (2026) and [his post settling on a definition of "agent"](https://simonwillison.net/2025/Sep/18/agents/) (2025)
- Addy Osmani, [Agentic Engineering](https://addyosmani.com/blog/agentic-engineering/)
- METR, [Q4 2026 capability update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) and Kwa et al., [Measuring AI Ability to Complete Long Software Tasks](https://arxiv.org/abs/2503.14499) (2025)
- Yao et al., [ReAct](https://arxiv.org/abs/2210.03629) (2022); Sumers et al., [CoALA](https://arxiv.org/abs/2309.02427) (2023); Wang et al., [A Survey on LLM-based Autonomous Agents](https://arxiv.org/abs/2308.11432) (2023)

## Check yourself

1. What separates a workflow from an agent? Give one task that should be each.
2. What is the difference between vibe coding and agentic engineering, and why does code execution matter to the second?
3. Pick a task at your job. Which autonomy level fits it, and what verification would you need to move it up one level?
4. What does METR's "time horizon" measure, and what does it *not* tell you about whether a task is safe to delegate?
5. Why is verifiability the frontier for agents? Give an example of turning a hard-to-verify task into a verifiable one.
6. Which three of the twelve principles do you think teams violate most often, and why?
