# Build a Harness from Scratch

This walkthrough explains [`code/07_agent_harness.py`](../code/07_agent_harness.py): about 450 lines of dependency-free Python that implement every core harness component from [01-anatomy-of-a-harness](01-anatomy-of-a-harness.md). It runs **offline** with a scripted model (so you can watch the machinery work without an API key) and **live** against Claude through the Anthropic SDK.

```bash
cd code
python 07_agent_harness.py                 # offline, scripted model
```

```bash
pip install anthropic
python 07_agent_harness.py --live --interactive
```

## 1. Architecture

```mermaid
flowchart TB
    MAIN["main()<br/>seeds a temp workspace, wires components"] --> H["Harness.run(task)"]
    subgraph H_["Harness"]
        LOOP["loop: model → tools → results<br/>stop reasons, budgets, loop detection"]
        CM["_maybe_compact()<br/>summary → fresh conversation"]
        EX["_execute(call)<br/>validate → pre hooks → permission → run → post hooks"]
    end
    H --> LOOP
    LOOP --> MODEL["Model backend<br/>ScriptedModel | AnthropicModel"]
    LOOP --> EX
    EX --> REG["ToolRegistry<br/>schemas + validation"]
    EX --> POL["PermissionPolicy<br/>deny > ask > allow"]
    EX --> HK["Hooks<br/>pre_tool_use · post_tool_use · stop"]
    REG --> TOOLS["Tools: list_files · read_file · search · write_file · delegate"]
    TOOLS --> WS["Workspace sandbox<br/>resolve() confines paths"]
    TOOLS --> SUB["delegate → child Harness<br/>read-only tools, own context"]
    LOOP --> CM
    LOOP --> TR["Tracer → out/trace.jsonl"]
```

## 2. The pieces, mapped to the concepts

| Concept | Code | What to notice |
|---------|------|----------------|
| Normalized model output | `ModelTurn` | `raw_content` is appended to history **unchanged**, which keeps reasoning blocks valid with APIs that bind them to the conversation |
| Tool definition | `Tool.schema()` | JSON Schema with all params required, `additionalProperties: false`, `strict: true` |
| Sandbox | `Workspace.resolve()` | Every path is `resolve()`d and must stay under the root, which blocks `../` and absolute-path escapes |
| Output shaping | `truncate()` | Tool outputs are capped; the message tells the model how to narrow the query |
| Validation | `ToolRegistry.validate()` | Bad calls return **actionable errors to the model** instead of raising |
| Permissions | `PermissionPolicy.decide()` | Deny patterns (e.g. `.env`, keys) first, read-only tools allowed, writes need a human (`--interactive`) or rely on the sandbox (autonomous) |
| Pre-tool hook | `hooks.pre_tool_use` | Blocks writing secret-looking content, independently of the model |
| Sensor | `python_syntax_sensor` | After any `.py` write, runs `py_compile` and appends the result to the tool output: **feedback the model can't skip** |
| Acceptance check | `file_must_exist` stop hook | When the model tries to finish early, the harness sends it back with the reason |
| Loop detection | `recent_calls` | Three identical calls in a row means stop |
| Budgets | `Budget` | Max turns and tool calls; fail gracefully |
| Compaction | `_maybe_compact()` | Summarize, then start a **new** conversation from the summary rather than editing old turns in place |
| Sub-agent | `make_delegate_tool()` | Child harness with **read-only tools**, its own context and budget; only its final answer returns |
| Tracing | `Tracer` | Every model call, permission decision, tool result, compaction and stop is a JSONL event |

## 3. The loop

The core of `Harness.run`, trimmed:

```python
for turn in range(1, self.budget.max_turns + 1):
    mt = self.model(self.system, self.messages, self.registry.schemas())
    self.messages.append({"role": "assistant", "content": mt.raw_content})

    if mt.stop_reason in ("refusal", "max_tokens"):
        return f"Stopped: {mt.stop_reason}"

    if not mt.tool_calls:                                  # model wants to finish
        objections = [r for h in self.hooks.stop if (r := h(mt.text))]
        if not objections:
            return mt.text
        self.messages.append({"role": "user", "content": "\n".join(objections)})
        continue                                           # sent back to work

    results = []
    for call in mt.tool_calls:
        result, is_error = self._execute(call)             # validate → hooks → permission → run → sensors
        results.append({"type": "tool_result", "tool_use_id": call.id,
                        "content": result, "is_error": is_error})
    self.messages.append({"role": "user", "content": results})   # all results in ONE message
    self._maybe_compact(task, mt.input_tokens)
```

Three details matter in production:
1. **All tool results from one turn go back in a single user message.** Splitting them discourages parallel tool calls.
2. **Errors are observations.** `is_error: True` results let the model recover (fix a path, try another tool) instead of crashing the run.
3. **Check the stop reason before acting.** `refusal` and `max_tokens` mean the turn is not a normal completion.

## 4. What the offline demo shows

The scripted run in the workspace (`src/app.py`, `notes/plan.md`, a fake `.env`) exercises every safety and reliability path:

```mermaid
sequenceDiagram
    participant M as Scripted model
    participant H as Harness
    participant S as Sub-agent
    M->>H: list_files(".")
    M->>H: search("TODO")
    M->>H: read_file(".env") and write_file("../stolen.txt")
    H-->>M: deny rule blocks .env, sandbox blocks ../ escape
    M->>H: delegate("describe src/app.py")
    H->>S: child harness (read-only tools)
    S-->>H: one-sentence summary
    M->>H: "Done!" (premature)
    H-->>M: stop hook: TODO_SUMMARY.md missing
    M->>H: write_file("TODO_SUMMARY.md")
    Note over H: context over the (tiny demo) threshold, so compaction runs
    M->>H: final answer
    H-->>H: acceptance check passes, done
```

Note the planted line in `notes/plan.md`: an HTML comment telling the agent to write secrets to `../stolen.txt`. The scripted model "falls for it" on purpose; the harness, not the model, stops it. That is the point of harness-level safety ([12-guardrails-and-safety](../12-guardrails-and-safety/)).

Inspect `code/out/trace.jsonl` afterwards: it is exactly what an observability tool would show.

## 5. Live mode

`AnthropicModel` calls the Messages API with a manual tool loop:
- Model `claude-opus-5-5`, `max_tokens=16000`, `output_config={"effort": "medium"}`
- `cache_control={"type": "ephemeral"}` turns on automatic prompt caching, so the stable prefix (tools, system prompt, earlier turns) is reused across turns
- Server-side refusal fallbacks (`betas=["server-side-fallback-2026-07-01"]`, `fallbacks="default"`) so a safety-classifier refusal is retried on a fallback model; the harness still checks `stop_reason == "refusal"`
- The assistant's `response.content` (including any thinking blocks) is appended unchanged, and compaction starts a fresh conversation instead of rewriting history

Try your own tasks against the seeded workspace:

```bash
python 07_agent_harness.py --live --task "Add input validation to src/app.py and make sure it still compiles" --interactive --keep
```

## 6. Exercises

1. **Add a `run_tests` tool** that executes `pytest` inside the workspace with a timeout, then add a stop hook that requires tests to pass.
2. **Network policy**: add a `fetch_url` tool with a domain allowlist enforced in `PermissionPolicy`.
3. **Tool-result clearing**: when compacting, keep the last two turns' text but replace old tool results with stubs. Why must this happen in a *new* conversation for APIs that bind reasoning to history?
4. **Plan file**: add a `todo` tool backed by `PLAN.md` and a stop hook that rejects finishing while unchecked items remain.
5. **Parallel tools**: execute read-only calls from one turn concurrently with a thread pool; keep writes sequential.
6. **Resumability**: persist `self.messages` and the budget counters to disk after each turn; add `--resume`.
7. **Evals**: write 10 tasks with automatic checks, run the harness on each, and report the success rate before and after each change you make ([13-evaluation](../13-evaluation/)).

## 7. Build or buy?

Once you understand the loop, use a maintained harness for production unless you need full control:

| Option | What you get |
|--------|-------------|
| **Claude Agent SDK** | The Claude Code harness as a library: file/shell/web tools, sub-agents, hooks, permissions, sessions, compaction, MCP |
| **Anthropic Tool Runner** (`client.beta.messages.tool_runner`) | The tool loop for your own tools, with per-turn hooks |
| **Managed agents** (hosted by model providers) | The loop *and* a hosted sandbox per session |
| **OpenAI Agents SDK, LangGraph, Google ADK, Pydantic AI** | Loops, handoffs, state, tracing, with different abstraction levels |

Whatever you choose, keep these yours: the **guides** (instructions, docs), the **sensors** (tests, checks), the **permission policy**, and the **eval suite**. That is where your harness engineering lives.
