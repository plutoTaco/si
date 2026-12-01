# 04 · A Coding-Agent Harness with a Benchmark

> Build the harness around a model that lets it fix real bugs: tools, sandbox, sensors, a stop hook, planning and compaction. Then build a small benchmark and show, one change at a time, how each harness decision moved success rate and cost.

**Difficulty:** ★★★☆ · **Time:** 4 weeks · **Roles:** agent engineer, developer-tools and AI-coding teams · **Modules:** [10](../10-agents/), [11](../11-harness-engineering/), [13](../13-evaluation/), [17](../17-agentic-engineering/) · **Starter code:** [`code/22_agent_from_scratch.py`](../code/22_agent_from_scratch.py), [`code/07_agent_harness.py`](../code/07_agent_harness.py)

## Why it impresses

Coding agents are the biggest agent market, and the teams building them care about exactly this: **harness engineering measured on a benchmark**. A results table where each row is one harness change is rare and memorable.

## Architecture

```mermaid
flowchart TB
    T["Task: repo + issue"] --> L["Agent loop<br/>(raw API, no framework)"]
    L --> TOOLS["Tools: read, grep, edit (str-replace),<br/>run_tests, todo"]
    TOOLS --> SB["Sandbox: container,<br/>no network, time limits"]
    SB --> SEN["Sensors after edits:<br/>formatter, linter, type check"]
    SEN --> L
    L --> STOP{"Stop hook:<br/>tests pass?"}
    STOP -->|"no"| L
    STOP -->|"yes"| OUT["Patch + transcript"]
    OUT --> GR["Grader: hidden tests"]
```

## Milestones

1. **The loop** against the raw Messages API with strict tool schemas, errors returned as data, and token/turn budgets ([17/02](../17-agentic-engineering/02-the-agent-loop-from-scratch.md)).
2. **Tools** designed for the model: `read_file` with line ranges, `grep`, `edit_file` (exact string replace with clear failure messages), `run_tests` with a timeout ([17/03](../17-agentic-engineering/03-tools-and-the-agent-computer-interface.md)).
3. **Sandbox**: run everything in a container with no network and resource limits.
4. **Sensors and a stop hook**: format/lint/type-check after each edit; refuse "done" until tests pass ([11/02](../11-harness-engineering/02-guides-and-sensors.md)).
5. **Planning and compaction**: a todo tool backed by a file, and compaction that preserves it ([11/03](../11-harness-engineering/03-long-running-agents.md)).
6. **Benchmark**: 20–30 small tasks across 3–5 repos, each with hidden tests. Or use a subset of [SWE-bench](https://github.com/SWE-bench/SWE-bench) Verified.
7. **Ablations**: change one thing at a time (tool descriptions, an AGENTS.md repo map, the stop hook, a new sensor, a different model) and record pass@1, pass^3, tokens and cost per solved task.

## Measure

| Metric | Why |
|--------|-----|
| pass@1 and pass^3 | Capability versus reliability ([17/07](../17-agentic-engineering/07-evaluating-agents.md)) |
| Cost and tokens per *solved* task | Efficiency that matters |
| Turns and wall-clock per task | User experience |
| Failure taxonomy (wrong file, broke other tests, gave up, loop) | Where to invest next |

## Stretch goals

- Run on a public benchmark subset and compare with published scaffolds.
- Subagents for search with isolated context; measure context savings.
- A permission system (allow/ask/deny rules) and a prompt-injection test via a malicious file in the repo.
- Parallel attempts with test-based selection (best-of-n) and its cost curve.

## Pitfalls

- Hidden tests visible to the agent (it will find them).
- Tasks so easy every variant scores 100%, or so hard none pass. Calibrate.
- Measuring with one run per task. Agents are stochastic: use pass^k.
- Changing two things at once and attributing the gain to one.

## Résumé bullets

- Built a coding-agent harness (sandboxed tools, post-edit sensors, test-gated stop hook, compaction) that solves [X]% of a 30-task benchmark at $[y] per solved task; ablations showed the stop hook alone added [z] points of pass^3.
- Designed tool interfaces and a repo map that cut tokens per solved task by [k]% without lowering success.

## Interview questions

1. Walk me through one failed trajectory and what you changed because of it.
2. Why pass^3 and not just pass@1?
3. How does your sandbox stop the agent from damaging the host or leaking secrets?
4. What did compaction cost you, and how did you know?
5. How would this change for a 1M-line monorepo?

## Read first

[11-harness-engineering](../11-harness-engineering/) · [17/09 Agentic coding](../17-agentic-engineering/09-agentic-coding.md) · [17/06 Reliability](../17-agentic-engineering/06-reliability-and-durable-execution.md) · [SWE-bench](https://www.swebench.com)
