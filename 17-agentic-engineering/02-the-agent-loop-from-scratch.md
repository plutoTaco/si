# The Agent Loop from Scratch

> Every agent, from a weekend script to Claude Code, runs the same loop: send the conversation and the tool definitions to the model, run whatever tools it asks for, send the results back, repeat until it stops asking. This chapter builds that loop from the raw API, explains every detail that matters in production, and then shows the four ways to avoid writing it yourself.

Run alongside: [`code/22_agent_from_scratch.py`](../code/22_agent_from_scratch.py). Offline it uses a scripted model that returns responses in exactly the API's shape; `--live` runs the same loop on Claude.

## 1. The primitives

An agent built on the Claude Messages API (`POST /v1/messages`) uses five things.

| Primitive | What it is | Notes |
|-----------|------------|-------|
| **Messages** | The conversation: alternating `user` and `assistant` turns | The API is stateless; you send the whole history every call |
| **Content blocks** | Each message is a list of typed blocks | `text`, `tool_use`, `tool_result`, `thinking`, images, documents |
| **Tool definitions** | `name`, `description`, `input_schema` (JSON Schema), optional `strict` | Sent with every request; the description is a prompt |
| **Stop reason** | Why the model stopped this turn | `end_turn`, `tool_use`, `max_tokens`, `pause_turn`, `refusal` |
| **Usage** | Token counts for the call | `input_tokens`, `output_tokens`, cache reads and writes |

A tool call and its result, as they appear in the conversation:

```json
{"role": "assistant", "content": [
  {"type": "text", "text": "Reading the order and the policy together."},
  {"type": "tool_use", "id": "toolu_02", "name": "read_file", "input": {"path": "orders.json"}},
  {"type": "tool_use", "id": "toolu_03", "name": "read_file", "input": {"path": "policy.txt"}}]}
{"role": "user", "content": [
  {"type": "tool_result", "tool_use_id": "toolu_02", "content": "{\"customer\": \"ACME\", ...}"},
  {"type": "tool_result", "tool_use_id": "toolu_03", "content": "Discount policy ..."}]}
```

The model never executes anything. It *asks*, by emitting `tool_use` blocks; **your code** decides whether and how to run them. That boundary is where every permission, sandbox, approval and audit lives.

## 2. The loop

```mermaid
sequenceDiagram
    participant U as User
    participant H as Your harness
    participant M as Model (Messages API)
    participant T as Tools
    U->>H: task
    loop until stop_reason is end_turn
        H->>M: system + tools + full message history
        M-->>H: content blocks + stop_reason
        H->>H: append the FULL assistant content
        alt stop_reason is tool_use
            H->>H: validate inputs, check permissions
            H->>T: run calls (read-only ones in parallel)
            T-->>H: results or errors
            H->>H: append ALL results in ONE user message
        end
    end
    H-->>U: final answer
```

The heart of `code/22`, with logging removed:

```python
def run_agent(model, tools, task, max_turns=12):
    messages = [{"role": "user", "content": task}]
    for _ in range(max_turns):
        resp = model(SYSTEM, messages, tools.api_definitions())
        messages.append({"role": "assistant", "content": resp.content})   # full content, always
        if resp.stop_reason == "end_turn":
            return "".join(b.text for b in resp.content if b.type == "text")
        if resp.stop_reason == "pause_turn":            # server-side tool loop paused: resend to resume
            continue
        if resp.stop_reason in ("refusal", "max_tokens"):
            return f"[stopped: {resp.stop_reason}]"     # never run tools from a cut-off turn
        calls = [b for b in resp.content if b.type == "tool_use"]
        results = execute_tool_calls(tools, calls)      # validate, sandbox, approve, run
        messages.append({"role": "user", "content": results})   # all results, one message
    return "[stopped: turn budget exhausted]"
```

That is a complete agent. Everything else in this module is about what goes *around* it.

## 3. A run, turn by turn

`python 22_agent_from_scratch.py` asks the agent what a customer owes after a discount policy is applied, and to save the answer:

```text
turn 1: context   478 tokens in,   33 out, stop_reason=tool_use
  calls:     list_files({})
turn 2: context   551 tokens in,   65 out, stop_reason=tool_use
  calls:     read_file({"path": "orders.json"})
  calls:     read_file({"path": "policy.txt"})          <- two calls, run in parallel
turn 3: context   788 tokens in,   30 out, stop_reason=tool_use
  calls:     calculate({"expression": "sum([2*49.99, 1*89.5, 3*4.25])"})
  result:    ERROR Error: 'sum(...)' is not allowed. Use only numbers, + - * / and parentheses ...
turn 4: context   894 tokens in,   70 out, stop_reason=tool_use
  calls:     calculate({"expression": "(2*49.99 + 1*89.5 + 3*4.25) * 0.85 + 7.50"})
  result:    179.40
turn 5: ... write_file({"path": "answer.txt", "content": "179.40"})
  approval:  allow write_file {'path': 'answer.txt'}? -> yes (sandbox)
turn 6: stop_reason=end_turn  "The customer owes $179.40 ..."
context re-sent per turn: [478, 551, 788, 894, 1000, 1070] -> 4781 input tokens in total.
```

Four things to notice:

1. **Parallel calls.** Turn 2 asks for two independent reads at once. The harness runs read-only tools concurrently and returns both results together.
2. **Errors are data.** Turn 3's call fails. The tool returns `is_error: true` with a message that says *what to do instead*, and the model corrects itself in turn 4. A raised exception would have ended the run.
3. **Side effects go through a gate.** The write in turn 5 passes an approval check before it runs.
4. **Context grows every turn.** The whole history is re-sent each time, so total input tokens grow roughly with the square of the number of turns. That is why prompt caching matters ([section 6](#6-cost-the-quadratic-history-and-caching)).

The script ends by firing bad calls at the tool layer: a path that escapes the sandbox, a misspelled argument and an unknown tool. All three come back as errors the model can read; none of them run.

## 4. Details that separate a demo from a real agent

| Detail | Why it matters | In `code/22` |
|--------|----------------|--------------|
| Append the **full** assistant content | It carries `tool_use` and `thinking` blocks the next call needs; text alone breaks the protocol | `messages.append({"role": "assistant", "content": resp.content})` |
| All tool results in **one** user message | Splitting them across messages teaches the model to stop making parallel calls | `execute_tool_calls` returns one list |
| Match every `tool_use_id` | Each `tool_use` needs exactly one `tool_result` | `run_one` copies `block.id` |
| Run read-only tools in parallel, side effects in order | Speed without races | `parallel_safe` flag per tool |
| Failures become `is_error` results | The model can recover; an exception ends the run | `run_one` catches everything |
| Validate inputs before running | A truncated or malformed input must never execute | `validate()` against the schema |
| Use `strict: true` schemas | Guarantees inputs match the schema exactly (`additionalProperties: false`, explicit `required`) | `schema()` helper |
| Sandbox paths, allow-list tools | The model's arguments are untrusted input | `_resolve()`, unknown-tool error |
| Gate irreversible actions | Approval before writes, sends, deletes, payments | `approve` callback on `write_file` |
| Handle every stop reason | `max_tokens` can cut a tool input mid-way; `refusal` means don't run that turn's tools | the `if` chain in the loop |
| Bound the loop | A confused agent can loop forever | `max_turns` (and in production, token and dollar budgets: [06](06-reliability-and-durable-execution.md)) |
| Descriptions say **when** to call | The model chooses tools from their descriptions | "Call this first when you don't know what files exist." |

Two API facts that catch people out on current Claude models: **forced tool choice** (`tool_choice: {"type": "any"}` or naming a tool) is rejected by the newest models, so you steer with the prompt and keep schema guarantees with `strict: true`; and **assistant prefill** is gone, so use structured outputs or instructions to shape replies.

## 5. Thinking, effort and speed

Current models **think** before answering and between tool calls (adaptive thinking); you control how hard with **effort** (`output_config: {"effort": "low" | "medium" | "high" | "xhigh" | "max"}`).

- Lower effort means fewer, more consolidated tool calls and terser output; higher effort means more exploration and checking. Long-horizon coding and agentic work responds strongly to effort; chat and classification often don't.
- Tune effort per route, on your evals, and judge **cost per completed task**, not per request: a cheap turn that needs three retries isn't cheap.
- Thinking blocks come back in `resp.content`. Pass them back unchanged in the history (another reason to append the full content).
- For long outputs or large tool inputs, **stream** the response so requests don't hit HTTP timeouts.

## 6. Cost: the quadratic history and caching

Because every turn re-sends everything before it, a 60-turn run with 1,800 new tokens per turn bills millions of input tokens. [`code/23`](../code/23_agent_engineering_lab.py) prices the same run three ways (Claude Opus 5.5 list prices: input $4/M, cache write $5/M, cache read $0.20/M, output $20/M):

| Strategy | Total cost | Peak context |
|----------|-----------:|-------------:|
| No caching | $17.15 | 131,900 |
| Prompt caching | $1.83 | 131,900 |
| Caching + compaction at 60K | $1.66 | 58,400 |

**Prompt caching** bills the repeated prefix at a small fraction of the normal input price. It works on exact prefix matches, so keep the prefix stable: tools and system prompt first and unchanging, history append-only, no timestamps or random IDs early in the prompt. `code/22`'s live mode turns on automatic caching with a single `cache_control={"type": "ephemeral"}` argument. Context management ([05](05-context-memory-and-state.md)) handles the other half of the problem.

## 7. Four ways to build an agent on Claude

You should write the loop once, to understand it. After that, choose how much of it to own:

| # | Approach | You write | Who runs the loop and hosts it | Use when |
|---|----------|-----------|--------------------------------|----------|
| 1 | **Manual loop** over the Messages API | The whole loop (as above) | You, on your infrastructure | You need full control, a custom transport, or no beta dependency |
| 2 | **Tool Runner** in the Anthropic SDK | Tool functions only | SDK runs the loop; you host | Your own tools, without writing the loop; hooks still allow approvals and interception |
| 3 | **Claude Managed Agents** (beta) | Agent configuration and your custom tools | Anthropic runs the loop and a per-session sandbox | Hosted agents: long sessions, files, bash and code execution, MCP, scheduled runs |
| 4 | **Claude Agent SDK** | A prompt and options | The Claude Code harness as a library; you host | A ready-made coding or filesystem agent with built-in tools, subagents, hooks and permissions |

The Tool Runner version of a tool, in Python:

```python
import anthropic
from anthropic import beta_tool

client = anthropic.Anthropic()

@beta_tool
def read_file(path: str) -> str:
    """Read a text file from the workspace. Call this before answering questions about a file.

    Args:
        path: Path relative to the workspace, e.g. 'orders.json'.
    """
    return open(path).read()  # add the same sandboxing as code/22 in real use

runner = client.beta.messages.tool_runner(
    model="claude-opus-5-5",
    max_tokens=16000,
    tools=[read_file],
    messages=[{"role": "user", "content": "What's in orders.json?"}],
)
for message in runner:      # yields each assistant message; ends when Claude stops calling tools
    print(message)
```

Other vendors offer the same layers (OpenAI's Agents SDK, Google's ADK, Microsoft Agent Framework) and open frameworks such as LangGraph add graphs, checkpoints and human-in-the-loop on top ([11](11-frameworks-protocols-and-platforms.md)).

## 8. Exercises

1. Run `python 22_agent_from_scratch.py --live` and compare Claude's trajectory with the scripted one. Does it make parallel calls? Does it use `calculate`?
2. Add a `search_orders(customer)` tool with pagination, and make the agent find the order itself.
3. Make `write_file` ask for approval on the terminal, and decline once. Watch the model react to "The user declined this write."
4. Add a token budget: stop when total input tokens exceed 20,000 and report what was done.
5. Change the `effort` in `ClaudeModel` to `low` and then `high` (live mode) and compare turns, tool calls and tokens.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Tips for building AI agents](https://www.youtube.com/watch?v=LP5OCa20Zpg) | Anthropic | 18:19 | Anthropic engineers on agents vs workflows and common mistakes |
| [How We Build Effective Agents: Barry Zhang](https://www.youtube.com/watch?v=D7_ipDqhtwk) | AI Engineer | 15:09 | Keep the loop simple; think like your agent |
| [Deep Dive into LLMs: tool use and working memory](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=4832s) | Andrej Karpathy | ~20 min | Why the context window is the agent's working memory |
| [Building more effective AI agents](https://www.youtube.com/watch?v=uhJJgc-0iTQ) | Anthropic | 18:58 | Follow-up with a co-author of "Building effective agents" |

## Key resources

- Claude docs: [tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) and [Managed Agents](https://platform.claude.com/docs/en/managed-agents/overview); [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk)
- Simon Willison, [Designing agentic loops](https://simonwillison.net/2025/Sep/30/designing-agentic-loops/) (2025)
- Anthropic, [Building agents with the Claude Agent SDK](https://www.anthropic.com/engineering/building-agents-with-the-claude-agent-sdk) (2025)
- [`code/07_agent_harness.py`](../code/07_agent_harness.py) and [11-harness-engineering/04](../11-harness-engineering/04-build-a-harness.md): the same loop grown into a full harness

## Check yourself

1. Why must you append the assistant's full content rather than its text?
2. What goes wrong if you return two tool results in two separate user messages?
3. A tool call arrives with `stop_reason == "max_tokens"`. Should you run it? Why not?
4. Why return errors as `tool_result` blocks with `is_error: true` instead of raising?
5. Why do total input tokens grow roughly quadratically with the number of turns, and what are two ways to fight it?
6. When would you choose the Tool Runner over a manual loop, and Managed Agents over both?
