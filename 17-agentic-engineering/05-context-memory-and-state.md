# Context, Memory & State

> A chat assistant's context holds a conversation. An agent's context holds a **trajectory**: dozens or hundreds of tool calls and results, most of them stale a few steps later. Managing what is in that window, what lives outside it, and how work survives across windows is most of what makes long-running agents work.

Foundations: [08/02 context engineering](../08-context-engineering/02-context-engineering.md), [10/03 memory](../10-agents/03-memory.md), [11/03 long-running agents](../11-harness-engineering/03-long-running-agents.md).

## 1. Context is a budget spent over time

At every step the model sees:

```math
\text{context}_t = \text{system} + \text{tools} + \sum_{i<t} (\text{model output}_i + \text{tool result}_i) + \text{new input}_t
```

Three problems follow:

- **Size.** Even a 1M-token window fills up on a long task, and cost grows with the square of the turn count ([02](02-the-agent-loop-from-scratch.md#6-cost-the-quadratic-history-and-caching)).
- **Rot.** Model performance degrades as context grows, well before the window is full: relevant facts get lost in the middle ([Liu et al., 2023](https://arxiv.org/abs/2307.03172)) and distractors interfere ([Chroma's context-rot study](https://research.trychroma.com/context-rot)).
- **Drift.** After 80 tool results, the original goal is a small fraction of what the model reads.

The goal, in Anthropic's phrasing from [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), is the smallest set of high-signal tokens that gets the job done.

## 2. Six techniques for agent context

```mermaid
flowchart LR
    CTX["Agent context window"]
    CTX --> C1["Compaction<br/>summarize old history<br/>near the limit"]
    CTX --> C2["Clearing<br/>drop stale tool results,<br/>keep the call"]
    CTX --> C3["Note-taking<br/>write progress and decisions<br/>to files"]
    CTX --> C4["Just-in-time retrieval<br/>search when needed,<br/>don't preload"]
    CTX --> C5["Sub-agent isolation<br/>explore elsewhere,<br/>return a summary"]
    CTX --> C6["Progressive disclosure<br/>skills and tool search<br/>load on demand"]
```

| Technique | How | Trade-off | Claude API support |
|-----------|-----|-----------|--------------------|
| **Compaction** | Summarize the history into a dense brief and continue from it | Summaries lose detail; tune what's kept (decisions, open bugs, file paths, next step) | Server-side compaction (beta) |
| **Tool-result clearing** | Replace old tool outputs with a placeholder once acted on | The agent can re-fetch if needed | Context editing (beta) clears old tool results or thinking |
| **Structured note-taking** | Agent maintains `NOTES.md`, a todo list, a progress log | Needs discipline in the prompt; pays off across windows | Memory tool (a `/memories` directory you back) |
| **Just-in-time retrieval** | Keep references (paths, URLs, queries) and fetch content when needed | More tool calls | Your tools |
| **Sub-agent isolation** | A sub-agent burns 50K tokens exploring and returns 1K of findings | More total tokens | Sub-agents in your harness or Managed Agents |
| **Progressive disclosure** | Only names and descriptions up front; details on demand | Discovery can miss | Tool search, Agent Skills |

## 3. Agentic search vs pre-retrieval

Classic RAG retrieves chunks *before* the model starts ([09-rag](../09-rag/)). Agents can instead **search as they go**: list a directory, grep for a symbol, open the file, follow an import. Coding agents lean heavily on this because code has structure that filenames, symbols and `grep` expose cheaply and exactly. A good production design often uses both: an index for fuzzy semantic lookup, plus precise tools (grep, SQL, API filters) the agent can chain. Measure on your tasks; don't assume vectors.

## 4. Design for the KV cache

Lessons from Manus, which rebuilt its agent framework several times ([Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)), match what the cache math says:

1. **Keep the prefix stable.** No timestamps at the top of the system prompt; deterministic JSON key order; tools in a fixed order.
2. **Append-only history.** Editing earlier messages invalidates the cache from that point on.
3. **Mask tools rather than remove them** (or use tool search, which appends). Changing the tool list mid-session invalidates the cache.
4. **Use the file system as unlimited, persistent context.** Write large observations to files and keep only paths in context.
5. **Recite goals.** An agent that rewrites its todo list as it works keeps the objective near the end of the context, where attention is strongest.
6. **Keep errors in.** Failed attempts and their error messages help the model avoid repeating them.
7. **Avoid few-shot ruts.** Many near-identical past actions in context make the model imitate them; add small variation.

On Claude, mid-session operator instructions can be appended as a system message in the conversation rather than editing the top-level system prompt, which keeps the cached prefix intact.

## 5. Memory

Memory is what persists **beyond** one context window. Use the CoALA taxonomy ([Sumers et al., 2023](https://arxiv.org/abs/2309.02427)):

| Type | Holds | Agent example | Typical store |
|------|-------|---------------|---------------|
| **Working** | The current context | This session's messages | The context window |
| **Episodic** | What happened before | "Last time, the deploy failed on step 3 because…" | Logs, summaries, a vector index over past runs |
| **Semantic** | Facts about the world and user | "The user prefers metric units"; "Service X owns billing" | Key-value store, knowledge graph, documents |
| **Procedural** | How to do things | Playbooks, skills, learned workflows | Files (`AGENTS.md`, `SKILL.md`), prompts |

Two research directions worth knowing: **[Agent Workflow Memory](https://arxiv.org/abs/2409.07429)** induces reusable workflows from past successes, and **[Agentic Context Engineering](https://arxiv.org/abs/2510.04618)** grows an evolving "playbook" that the agent curates over time instead of compressing it away.

The hard parts of memory are not storage:

- **What to write**, and when. The agent should record decisions, preferences and lessons, not everything.
- **Staleness and conflicts.** Memories need timestamps, sources and a way to be corrected or deleted.
- **Poisoning.** Anything an attacker can get written into memory becomes a persistent injection (OWASP ASI06, [08](08-securing-agents.md)).
- **Privacy.** Memory about users is personal data: scope it per user, expose it, let users delete it.

## 6. State: make it explicit

The most robust agents treat the context window as a cache over state that lives somewhere durable.

```mermaid
flowchart LR
    subgraph DUR["Durable state (survives restarts and new windows)"]
        direction LR
        P["Plan / todo list"]
        PR["Progress log"]
        A["Artifacts: files, git commits, DB rows"]
        EV["Event log of actions taken"]
    end
    CW["Context window<br/>(a working view)"] <-->|"read at start,<br/>write as you go"| DUR
    NEW["New session or<br/>restarted process"] -->|"rebuilds its view from"| DUR
```

- **Own your context window**, and **unify execution state with business state**, so a run can be paused, inspected, resumed or forked. These are two of HumanLayer's [12-Factor Agents](https://github.com/humanlayer/12-factor-agents) principles.
- **For coding agents, git is memory.** Commits with good messages, plus a progress file, let a fresh session pick up where the last left off ([11/03](../11-harness-engineering/03-long-running-agents.md)).
- **Persistent instructions** live in files the harness loads every session: `AGENTS.md` (an open convention now stewarded by the Agentic AI Foundation), `CLAUDE.md`, rule files. Keep them short and current ([09](09-agentic-coding.md)).

## 7. A context budget, worked

A coding agent with a 200K working budget (well inside a 1M window, to limit rot):

| Slice | Budget | Policy |
|-------|-------:|--------|
| System prompt + tools | 12K | Stable, cached; tool search for rarely used tools |
| Project instructions (`AGENTS.md`) | 3K | Short; link out to detail |
| Plan + progress notes | 4K | Re-read every few steps; rewritten as work progresses |
| Recent turns (verbatim) | 60K | Last ~15 steps kept in full |
| Older tool results | cleared | Replaced by one-line placeholders |
| Compaction trigger | 150K | Summarize into a 6K brief; carry plan, decisions, open bugs, paths, next step |
| Exploration | sub-agents | Results return as ≤2K summaries |

`code/23` part 4 shows the cost side of this: on a 60-turn run, caching drops the bill from $17.15 to $1.83, and compaction holds peak context to 58K instead of 132K.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Context Engineering for AI Agents with LangChain and Manus](https://www.youtube.com/watch?v=6_BcCthVvb8) | LangChain | 1:00:53 | Offload, reduce, retrieve, isolate, from people running production agents |
| [Advanced Context Engineering for Agents: Dex Horthy](https://www.youtube.com/watch?v=VvkhYWFWaKI) | Chroma | 14:37 | Keeping coding agents reliable on large codebases |
| [Context Engineering Our Way to Long-Horizon Agents: Harrison Chase](https://www.youtube.com/watch?v=vtugjs2chdA) | Sequoia Capital | 39:47 | Context as the bottleneck for long tasks |
| [How to Build Agents That Improve Over Time: Model, Harness, Context](https://www.youtube.com/watch?v=xy_7SzwsIjM) | LangChain | 20:20 | Where improvements actually come from |

## Key resources

- ⭐ Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) (2025)
- ⭐ Manus, [Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) (2025)
- Chroma, [Context Rot](https://research.trychroma.com/context-rot) (2025); Liu et al., [Lost in the Middle](https://arxiv.org/abs/2307.03172) (2023)
- Packer et al., [MemGPT](https://arxiv.org/abs/2310.08560) (2023); Park et al., [Generative Agents](https://arxiv.org/abs/2304.03442) (2023): memory streams and reflection
- HumanLayer, [12-Factor Agents](https://github.com/humanlayer/12-factor-agents)

## Check yourself

1. Why does performance degrade before the context window is full?
2. Compaction vs tool-result clearing: what does each lose, and when would you use each?
3. Give three things that silently invalidate the prompt cache in an agent loop.
4. Why might a coding agent prefer grep over a vector index? When would you add the index anyway?
5. What should a compaction summary always carry forward?
6. Name two risks of long-term memory and a mitigation for each.
