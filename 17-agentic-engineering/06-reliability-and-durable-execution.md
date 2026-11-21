# Reliability & Durable Execution

> An agent that works in a demo and fails one time in five in production is not a product. Reliability for agents is ordinary distributed-systems engineering (retries, idempotency, timeouts, durable state, observability) plus two new ingredients: verification of a model's work, and bounds on a model's behavior.

Run alongside: [`code/23_agent_engineering_lab.py`](../code/23_agent_engineering_lab.py) parts 1, 5 and 7. Production basics: [14-production](../14-production/).

## 1. Why agents fail

```mermaid
flowchart LR
    F["Agent failures"] --> M["Model<br/>wrong plan, wrong tool, invented facts,<br/>declares victory early"]
    F --> T["Tools and environment<br/>timeouts, rate limits, flaky APIs,<br/>changed pages and schemas"]
    F --> C["Context<br/>lost goal, rot, missing information,<br/>stale memory"]
    F --> L["Loop<br/>repeating calls, no stopping rule,<br/>runaway cost"]
    F --> S["Specification<br/>ambiguous task, wrong definition of done"]
    F --> X["Adversarial<br/>prompt injection, poisoned data"]
```

The common thread is **compounding**: a long task is a chain of steps, and the chain is only as strong as their product. `code/23` part 1:

| Steps | No checks ($0.95^n$) | Each step checked (90% recall, 2 retries) |
|------:|---------------------:|------------------------------------------:|
| 1 | 0.950 | 0.995 |
| 10 | 0.599 | 0.948 |
| 20 | 0.358 | 0.899 |
| 50 | 0.077 | 0.766 |

With per-step success $p$, verifier recall $r$ and up to $k$ retries, each step succeeds with probability

```math
s = p \sum_{i=0}^{k} \bigl((1-p)\,r\bigr)^i
```

and a task of $n$ steps with $s^n$; the simulation matches the formula. The lesson: **long tasks need checks inside the loop**, not just a stronger model.

## 2. Verification everywhere

| Check | Catches | Cost |
|-------|---------|------|
| Schema validation (strict tools, structured outputs) | Malformed calls and outputs | Free |
| Deterministic checks: tests, type checkers, linters, compilers | Broken code, wrong formats | Cheap |
| State checks: query the DB, read the file back, check the API | Actions that "succeeded" but didn't | Cheap |
| Invariants and policies: amounts, recipients, rate limits | Dangerous or out-of-policy actions | Cheap |
| LLM critic or judge with a rubric | Quality issues without a ground truth | A model call; can share the generator's blind spots |
| Human review | Judgment calls, high stakes | Expensive and slow |

Principles:

- **Define "done" in checkable terms** before the agent starts: tests pass, record exists, file matches a schema. Agents declare victory early when "done" is vague.
- **Put checks where errors are cheapest to fix**: validate a tool call before running it, not the final report after twenty steps.
- **Prefer ground truth over opinions.** A test suite beats an LLM critic; an LLM critic beats nothing.
- **Make the agent run the checks itself** (tests, linters, a screenshot of the UI) and feed results back into its loop. That is the core of reliable coding agents ([09](09-agentic-coding.md)).

## 3. Errors, retries and idempotency

```mermaid
flowchart TD
    E["Tool or API error"] --> R{"Retryable?<br/>(timeout, 429, 5xx, network)"}
    R -->|no: 400, 403, 404, validation| D["Return is_error to the model<br/>with what to do instead"]
    R -->|yes| B["Retry with exponential backoff + jitter,<br/>respect retry-after, cap attempts"]
    B --> I{"Has side effects?"}
    I -->|yes| K["Send an idempotency key<br/>so a repeat is a no-op"]
    I -->|no| OK["Safe to repeat"]
    B --> CB["Too many failures:<br/>open a circuit breaker, degrade gracefully"]
```

- **Classify errors.** Model-fixable errors (bad arguments, not found) go back to the model as `is_error` results. Infrastructure errors (timeouts, rate limits, 5xx) are retried by the harness, invisibly to the model.
- **Idempotency is non-negotiable for side effects.** A retry after a timeout must not charge a card twice. `code/23` part 5 crashes a workflow right after charging a card: restarting from scratch charges **twice**; an idempotency key or a replayed event log charges **once**.
- **Timeouts at every layer**: per tool call, per model call, per run.
- **Fallbacks**: a second model or provider for outages; on Claude, server-side refusal fallbacks retry a declined request on a fallback model automatically (`code/22`'s live mode turns them on).
- **Graceful degradation**: if search is down, say so and continue with what you have, rather than looping.

## 4. Budgets and loop detection

Every agent run needs hard limits, enforced by the harness, not requested of the model:

| Budget | Typical guard |
|--------|---------------|
| Turns / tool calls | Stop and report at N |
| Tokens | Stop or compact at N; on Claude, a *task budget* also lets the model see a countdown and pace itself |
| Dollars | Per run, per user, per day |
| Wall-clock | Per step and per run |
| Repetition | Same tool with same arguments ≥3 times in a short window → stop or intervene |

`code/23` part 7 stops a stuck agent at step 8 instead of step 35 by hashing `(tool, args)` and counting repeats in a sliding window. When a budget trips: **stop, save state, report what was done and what's left**, and escalate if needed.

## 5. Durable execution

Long-running agents meet the same problem as any long-running process: machines restart, deploys happen, networks drop. **Durable execution** makes a run survive by recording every completed step in an **event log**, so a restarted run **replays** to where it was instead of starting over.

```mermaid
sequenceDiagram
    participant W as Workflow (agent run)
    participant L as Event log
    participant P as Payments API
    W->>L: step 1 reserve_inventory completed
    W->>P: charge (idempotency key order-42)
    P-->>W: charged
    Note over W: process crashes before recording step 2
    W->>L: restart: replay log
    L-->>W: step 1 done, step 2 not recorded
    W->>P: charge again (same key order-42)
    P-->>W: duplicate ignored
    W->>L: step 2 completed
    W->>L: steps 3 and 4 completed
```

The model, mapped onto agents:

| Durable-execution concept | In an agent |
|---------------------------|-------------|
| **Workflow** (deterministic orchestration code, replayable) | The agent loop: deciding the next step from recorded history |
| **Activity** (side-effecting, retried, idempotent) | A model call or a tool call; results are recorded, not recomputed on replay |
| **Signal** (external input to a running workflow) | A human approval, an answer to a question, a cancel |
| **Timer** | "Wait 2 hours, then check the deploy" |
| **Event history** | The transcript plus tool results, persisted |

Options: [Temporal](https://docs.temporal.io/) (with integrations for the OpenAI Agents SDK and Pydantic AI), Restate, DBOS and Inngest; LangGraph checkpointers for graph-based agents; hosted platforms such as Claude Managed Agents keep session state for you. Even without a framework, apply the core idea: **persist every step's input and output, make side effects idempotent, and make resume a first-class operation.**

## 6. Observability

You can't fix what you can't see, and agent bugs live in trajectories.

- **Trace every run** as a tree: one span per model call and per tool call, with inputs, outputs, tokens, latency, cost and errors. Use the [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) so traces work across tools. The MCP 2026-07-28 spec documents propagating `traceparent` through MCP calls.
- **Dashboards**: task success rate, cost per successful task, p50/p95 latency, tool error rate by tool, loop-detector trips, escalation rate, refusal rate.
- **Read transcripts every week**, sampled from failures *and* successes. Most fixes come from reading.
- **Alert on drift**: a jump in tool errors often means an upstream API changed; a jump in turns per task often means a prompt or model change.

## 7. Shipping changes safely

Prompts, tool descriptions, models and harness code are all deployable artifacts:

- **Version everything**, including prompts and tool definitions, and record versions on every trace.
- **Gate releases on evals**: regression suites must stay near 100%; capability suites must not drop ([07](07-evaluating-agents.md)).
- **Roll out gradually**: shadow mode (run the new agent, don't act), then canary traffic, then everyone, with a fast rollback.
- **Treat model upgrades as migrations**: re-run evals, re-tune effort, and audit prompts for instructions the new model no longer needs.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Why Every AI Agent Needs Durable Execution](https://www.youtube.com/watch?v=w4spcXq5uCw) | Lightspeed Venture Partners | 45:52 | Temporal's CEO on durable execution for agents |
| [Closing the gap: AI agent hype and production reality](https://www.youtube.com/watch?v=9ntjBh8biBM) | Qodo | 49:49 | Dex Horthy on what broke when unsupervised agents shipped to production, and what fixed it |
| [Evals for High-Stakes AI Agents](https://www.youtube.com/watch?v=obfPzbapMIM) | AI Engineer | 53:32 | Tracing and evaluation where failures are costly |

## Key resources

- Anthropic, [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) (2025)
- HumanLayer, [12-Factor Agents](https://github.com/humanlayer/12-factor-agents): small focused agents, explicit state, pause and resume
- [Temporal documentation](https://docs.temporal.io/) and [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
- Kapoor et al., [AI Agents That Matter](https://arxiv.org/abs/2407.01502) (2024): cost-aware evaluation and the reliability gap
- [14-production/01](../14-production/01-observability-and-reliability.md): observability and reliability for LLM systems in general

## Check yourself

1. A 30-step task has 97% per-step reliability. What's the task success rate, and what would per-step checks with 90% recall and two retries make it?
2. Which errors should the model see, and which should the harness retry silently?
3. Why must every side-effecting tool be idempotent before you add retries?
4. Map an agent loop onto workflow, activity and signal.
5. What five metrics belong on an agent's production dashboard?
6. Describe a safe rollout for a new system prompt.
