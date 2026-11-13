# Long-Running Agents

Some tasks take hours or days of agent work: building an application, migrating a codebase, a deep research project. No context window holds all of that. Long-running agents must work like a team of engineers on shifts: **each session starts with no memory of the previous one**, so everything that matters has to be written down.

## 1. What goes wrong without a harness for it

Anthropic's experiments building full applications with coding agents across many sessions ([Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents), 2025) observed characteristic failures:

| Failure | What it looks like |
|---------|-------------------|
| **One-shotting** | The agent tries to build everything at once, runs out of context mid-implementation, and leaves the next session a half-built, undocumented mess |
| **Premature victory** | A later session looks around, sees a lot of code, and declares the project done |
| **Broken handoffs** | Work left uncommitted, the dev server broken, no notes about what was in progress |
| **Untested features** | Features marked complete after unit tests or a curl call, but broken when used end to end |

## 2. The initializer + worker pattern

```mermaid
flowchart TB
    subgraph INIT["Session 0: Initializer agent (runs once)"]
        direction TB
        i1["Read the spec"] --> i2["Write a FEATURE LIST<br/>(structured JSON, every feature<br/>initially marked failing)"]
        i2 --> i3["Write init.sh<br/>(how to start the dev environment)"]
        i3 --> i4["Create PROGRESS file<br/>+ initial git commit"]
    end
    subgraph WORK["Sessions 1..N: Worker (coding) agent, fresh context each time"]
        direction TB
        w1["Get bearings:<br/>read progress file + git log,<br/>run init.sh, smoke-test the app"] --> w2["Pick ONE highest-priority<br/>failing feature"]
        w2 --> w3["Implement incrementally"]
        w3 --> w4["Verify end to end<br/>(e.g., browser automation, like a user)"]
        w4 --> w5["Mark feature passing ONLY after verification"]
        w5 --> w6["Commit with a descriptive message,<br/>update progress file,<br/>leave environment clean"]
    end
    INIT --> WORK
    w6 -.-> w1
```

Key design choices from that work:
- **A structured feature list** (JSON with pass/fail flags) rather than free-form Markdown: models were less likely to inappropriately rewrite or delete entries in a structured file, and instructions forbade editing anything except the status field.
- **One feature per session**: incremental progress that fits in a context window.
- **Git as memory and undo**: the log tells the next session what happened; bad changes can be reverted.
- **A progress file** written for the *next* agent: what was done, what's in progress, known issues, next steps.
- **End-to-end verification tools** (browser automation) so "done" means done.

## 3. State that must live outside the context

```mermaid
flowchart LR
    subgraph EXT["Durable, external state"]
        FL[("feature_list.json<br/>what 'done' means")]
        PR[("progress.md<br/>handoff notes")]
        GIT[("git history<br/>what changed, why")]
        PLAN[("plan / todo<br/>current step")]
        TESTS[("test suite<br/>executable spec")]
    end
    S1["Session k"] -->|"write"| EXT
    EXT -->|"read at start"| S2["Session k+1"]
```

Each piece answers a question a fresh session will ask: *What's the goal? What's done? What's in progress? What broke? How do I run this? How do I know it works?*

## 4. Within a session: compaction

When a single session approaches its context limit:
1. **Pre-compact hook**: flush notes to the progress file and commit work in progress.
2. **Summarize**: goal, decisions (with reasons), current state, open issues, key file paths and IDs, the next step.
3. **Restart** with system prompt + instruction files + summary + the last few turns.
4. **Re-read** files rather than trusting the summary for details. The summary says *where* to look; the repo is the truth.

Good compaction is lossy in the right places: drop raw tool outputs and dead ends, keep decisions and unresolved problems.

## 5. Operating long-running agents in production

| Concern | Practice |
|---------|----------|
| Durability | Run the loop on a durable workflow engine or checkpoint after every step; survive crashes and deploys |
| Resumability | Persist transcript + harness state; `resume(session_id)` continues exactly where it stopped |
| Budgets | Per-task caps on tokens, cost, wall-clock time and tool calls; alert before hitting them |
| Human checkpoints | Approval at plan time, before irreversible steps, and at the end (PR review) |
| Background execution | Run in cloud sandboxes; notify on completion or when blocked on a human |
| Concurrency | Separate branches/worktrees per agent; never let two agents edit the same files unsupervised |
| Drift detection | Watch for loops (same action repeated), growing error rates, stalls; stop and escalate |
| Auditability | Full trace of every action, permission decision and file change |

## 6. Measuring long-horizon ability

- METR's **time-horizon** metric: the length of tasks (measured in human expert time) that an agent completes with 50% success. It has grown exponentially, doubling roughly every 7 months over 2019–2025 ([Kwa et al., 2025](https://arxiv.org/abs/2503.14499)).
- Long-horizon benchmarks for coding and research agents: SWE-bench variants, Terminal-Bench, and multi-hour research and engineering tasks ([13-evaluation/01](../13-evaluation/01-benchmarks.md)).
- Your own: replay real multi-session projects and measure features passing, regressions introduced and human interventions per hour.

## Key resources

- ⭐ Anthropic, [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) (2025)
- ⭐ Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) (2025): compaction, note-taking, sub-agents
- OpenAI, [Harness engineering](https://openai.com/index/harness-engineering/) (2026): plans as artifacts, agent-to-agent review
- Kwa et al., [Measuring AI Ability to Complete Long Tasks](https://arxiv.org/abs/2503.14499) (METR, 2025)
- HumanLayer, [12-Factor Agents](https://github.com/humanlayer/12-factor-agents): "pause/resume," "own your control flow," "stateless reducer"

## Check yourself

1. Why does an agent that "one-shots" a large project fail even with a big context window?
2. What does the initializer agent produce, and why is each artifact needed?
3. Why might a JSON feature list be safer than a Markdown checklist?
4. What should happen in a pre-compact hook?
5. How would you run five long-running coding agents in parallel on one repo safely?
