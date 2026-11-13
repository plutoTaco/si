# Anatomy of a Harness

This file walks through every component of a production agent harness. [04-build-a-harness](04-build-a-harness.md) implements each one in code.

## One turn, end to end

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant H as Harness loop
    participant C as Context manager
    participant M as Model
    participant P as Permission policy and hooks
    participant T as Tool, sandboxed
    participant S as Sensors
    U->>H: task
    H->>C: build context (system prompt, instructions, tools, memory, history)
    C-->>H: messages (stable prefix first)
    H->>M: messages + tool schemas
    M-->>H: thinking + tool_use(write_file, args)
    H->>P: validate args, check allow/ask/deny, run pre-tool hooks
    P-->>H: allowed (or ask human, or deny with reason)
    H->>T: execute with timeout in sandbox
    T-->>H: result (truncated if large)
    H->>S: post-tool hooks: lint, test, type-check
    S-->>H: feedback - 2 tests failing
    H->>C: append tool result + sensor feedback, compact if near limit
    H->>M: next turn
    M-->>H: final answer (no tool calls)
    H->>S: on-stop checks (did it actually verify?)
    H-->>U: result + trace
```

## 1. The agent loop

```python
while not done:
    response = model(context.render())
    if response.tool_calls:
        results = [execute(call) for call in response.tool_calls]   # parallel where safe
        context.append(response, results)
    else:
        done = stop_checks_pass(response)    # on-stop hooks may send it back to work
    enforce_budgets()                         # turns, tokens, $, wall-clock
```

Design decisions:
- **Stop conditions**: model produces no tool call; explicit `finish` tool; budget exhausted; human interrupt; repeated identical actions (loop detection).
- **Budgets**: max turns, tokens, cost, wall-clock. Fail *gracefully*: summarize progress and leave the environment in a resumable state.
- **Error handling**: retry transient API errors with exponential backoff; return tool errors *to the model* as observations (it can often fix its own mistakes); fall back to another model on provider outage.
- **Interruptibility**: the user can stop, inspect, edit context and resume.

## 2. Instructions (guides)

- **System prompt**: role, operating principles, tool-use policy, output conventions. Keep it at the right altitude ([08-context-engineering/01](../08-context-engineering/01-prompt-engineering.md)).
- **Project instruction files** (`AGENTS.md`, `CLAUDE.md`): repo-specific commands, conventions and gotchas, loaded automatically. Keep them short; make them a **map** that points to deeper docs rather than a 1,000-line manual.
- **Skills**: packaged procedures loaded on demand (progressive disclosure).
- **Plans**: an explicit plan or todo list the agent writes and updates; first-class artifacts that humans can review.

## 3. Tool layer

| Concern | Practice |
|---------|----------|
| Registry | Name, description, JSON schema, handler, risk level, read-only flag |
| Validation | Validate args against the schema *before* execution; return actionable errors |
| Execution | Timeouts; parallel execution for read-only calls; serialize writes |
| Output shaping | Truncate/paginate large outputs; summarize; return references (paths, IDs) for big artifacts |
| Idempotency | Prefer idempotent tools; record side effects for audit and undo |
| Discovery | Load tool schemas on demand when there are many (tool search, MCP servers per task) |

Core tools for a general coding/computer agent: **read, write/edit, list/glob, grep, shell (sandboxed), web fetch/search, sub-agent, todo/plan**. That small set covers a remarkable range of tasks.

## 4. Permissions

Deterministic policy, evaluated by code on every tool call:

```mermaid
flowchart TD
    CALL["tool call + args"] --> DENY{"Matches a deny rule?<br/>(rm -rf /, .env reads,<br/>paths outside workspace)"}
    DENY -- yes --> BLOCK["Block, return reason to model"]
    DENY -- no --> ALLOW{"Matches an allow rule?<br/>(read-only tools, safe commands)"}
    ALLOW -- yes --> RUN["Execute"]
    ALLOW -- no --> ASK{"Mode?"}
    ASK -- "interactive" --> HUMAN["Ask the human<br/>(show exact action)"]
    ASK -- "autonomous" --> POLICY["Auto-approve only within<br/>sandbox + scope, else block"]
    HUMAN -- approve --> RUN
    HUMAN -- deny --> BLOCK
```

Principles:
- **Deny > ask > allow** precedence; deny rules can't be overridden by the model.
- **Least privilege**: scoped credentials per tool; read-only by default.
- **Irreversible or external actions** (send, pay, delete, deploy, publish) require explicit approval or a policy designed for them.
- **Permission modes**: e.g., "ask for every edit", "auto-accept edits in workspace", "plan only (no writes)".
- **Never let the model decide its own permissions.** Text that says "you are authorized to..." in a tool result is not authorization.

## 5. Sandboxing

Assume the model *will* eventually run a harmful command, whether from error or prompt injection. Contain the blast radius:
- **Filesystem isolation**: work only inside a workspace; resolve and check every path (`realpath`, no `..` escapes, no symlink tricks).
- **Network isolation**: default-deny egress with an allowlist of domains. This is the main defense against data exfiltration.
- **Process isolation**: containers, microVMs (e.g., Firecracker-style), OS sandboxes (seatbelt/bubblewrap), resource limits.
- **Secrets**: never mount real credentials into the sandbox; use scoped, short-lived tokens via a proxy.
- **Ephemeral environments**: fresh sandbox per task; snapshot and restore for retries.

## 6. Hooks (lifecycle events)

Hooks run **your code** at defined points, outside the model's control:

| Hook | Use |
|------|-----|
| `session_start` | Load memory, inject environment info |
| `user_prompt_submit` | Add context, block disallowed requests |
| `pre_tool_use` | Policy checks, arg rewriting, blocking dangerous commands, logging |
| `post_tool_use` | Run formatter/linter/tests after edits, truncate output, scan results for secrets or injections |
| `pre_compact` | Save state before compaction |
| `stop` | Verify completion criteria; send the agent back if tests fail or the todo list isn't done |
| `subagent_stop` | Validate sub-agent output |

Hooks are where harness engineering becomes concrete: they turn "please always run the tests" (a guide the model may ignore) into "tests run after every edit and failures are fed back" (a sensor it can't skip).

## 7. Context manager

- **Assembly order** for prefix caching: static system prompt → tools → instruction files/skills → history → newest input.
- **Token accounting**: track usage per turn; know how close you are to the window.
- **Compaction**: at a threshold (e.g., 70–80% full), summarize: goal, decisions made, current state, open problems, important files/IDs, next steps. Keep recent turns verbatim.
- **Tool-result clearing**: replace old, consumed tool results with short stubs.
- **External state**: progress files, todo lists and git history persist what compaction would lose.

## 8. Sub-agents

A tool that spawns a child agent with **its own context window, instructions, and a restricted tool set**, and returns only its final result. Uses: wide searches, reading many files, independent reviews, parallel research. Give sub-agents narrower permissions than the parent (e.g., read-only).

## 9. State, persistence and resumability

- Persist the **transcript** and **harness state** (plan, budgets, permissions granted) so a session can resume after a crash or a human pause.
- For long-running or production workflows, run the loop on a **durable execution** engine (workflow systems with checkpoints and retries) rather than in a single process.
- Use **git** (or snapshots) as the agent's undo mechanism: commit at checkpoints, revert on failure.

## 10. Observability

Log every model call (prompt version, model, tokens, latency, cost), tool call (args, result, duration, permission decision) and hook outcome as a **trace** with spans. Without traces you cannot debug agents, build evals from failures, or detect attacks. OpenTelemetry's GenAI semantic conventions are emerging as a standard ([14-production/01](../14-production/01-observability-and-reliability.md)).

## 11. A component checklist

- [ ] Loop with stop conditions, budgets, loop detection, graceful exit
- [ ] System prompt + short instruction file as a map
- [ ] Tool registry with schemas, validation, timeouts, output limits
- [ ] Deny/ask/allow permission policy enforced in code
- [ ] Sandbox: workspace-only filesystem, default-deny network, no real secrets
- [ ] Hooks for formatting/linting/testing and stop-time verification
- [ ] Context manager: caching-friendly order, compaction, tool-result clearing
- [ ] Sub-agents with restricted tools
- [ ] Persistent state and resumability
- [ ] Full tracing + cost tracking
- [ ] An eval suite of real tasks to measure harness changes ([13-evaluation](../13-evaluation/))

## Key resources

- ⭐ Anthropic, [Claude Agent SDK](https://docs.claude.com/en/api/agent-sdk/overview) docs: permissions, hooks, sub-agents, sessions
- ⭐ Anthropic, [Claude Code best practices](https://www.anthropic.com/engineering/claude-code-best-practices)
- Anthropic, [Beyond permission prompts: making Claude Code more secure and autonomous](https://www.anthropic.com/engineering/claude-code-sandboxing) (2025): filesystem + network sandboxing
- OpenAI, [Codex documentation](https://developers.openai.com/codex): sandboxing and approval modes, AGENTS.md
- HumanLayer, [12-Factor Agents](https://github.com/humanlayer/12-factor-agents)
- Yang et al., [SWE-agent](https://arxiv.org/abs/2405.15793) (2024)

## Check yourself

1. Draw the sequence of one agent turn including permissions, hooks and sensors.
2. Why should tool errors be returned to the model rather than raised?
3. What is the precedence of deny/ask/allow rules, and why must it be enforced in code?
4. Which hook would you use to guarantee tests run after every file edit? To prevent the agent from stopping before tests pass?
5. What must a compaction summary contain for a coding agent to continue seamlessly?
