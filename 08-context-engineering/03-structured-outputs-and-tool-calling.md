# Structured Outputs & Tool Calling

## 1. Structured outputs

When a program consumes model output, free text is a liability. Three levels of reliability:

| Level | How | Reliability |
|-------|-----|-------------|
| Prompt for JSON | "Respond with JSON like {...}" | Usually works; occasionally invalid or wrong shape |
| JSON mode | API guarantees syntactically valid JSON | Valid JSON, but may not match your schema |
| **Schema-constrained decoding** | API/engine enforces a JSON Schema via grammar-masked decoding | Guaranteed to match the schema |

Constrained decoding works by masking invalid tokens at each step ([03-llms/02](../03-llms/02-decoding-and-sampling.md)). Define schemas in code (Pydantic, Zod) and validate on receipt anyway.

```python
from pydantic import BaseModel, Field
from typing import Literal

class TicketTriage(BaseModel):
    reasoning: str = Field(description="Brief justification, written first")
    category: Literal["billing", "bug", "feature_request", "account", "other"]
    urgency: Literal["low", "medium", "high"]
    needs_human: bool
```

Design tips:
- Put a **reasoning field first** if the decision needs thought: fields are generated in order, so reasoning before the answer acts as a mini chain of thought.
- Use **enums** for categorical fields and **descriptions** on every field (the model reads them).
- Keep schemas shallow; deeply nested optional structures hurt quality.
- Have an explicit escape hatch (`"other"`, `"unknown"`, `null`) so the model isn't forced to fabricate.

## 2. Tool (function) calling

The model doesn't execute anything. It **emits a structured request**; *your code* executes it and returns the result.

```mermaid
sequenceDiagram
    participant App as Your application
    participant LLM as Model
    participant Tool as Tool / API
    App->>LLM: messages + tool definitions (name, description, JSON schema)
    LLM-->>App: tool_use: get_weather({"city": "Paris"})
    App->>App: validate args, check permissions
    App->>Tool: call get_weather("Paris")
    Tool-->>App: {"temp_c": 18, "conditions": "cloudy"}
    App->>LLM: tool_result (+ full history)
    LLM-->>App: "It's 18 °C and cloudy in Paris."
```

Mechanics:
- Tool definitions are serialized into the prompt (they cost tokens on every call).
- Models are post-trained to decide **when** to call, **which** tool, and with **what** arguments.
- **Parallel tool calls**: one turn can request several independent calls; execute concurrently and return all results.
- `tool_choice` can force a specific tool, require any tool, or let the model decide.
- The loop of call → execute → return → call again until done *is* an agent ([10-agents](../10-agents/)).

## 3. Designing tools agents can use well

Tools are a new kind of interface: a contract between deterministic systems and a non-deterministic agent. Design them for the agent the way you'd design a UI for a person ([Anthropic, "Writing effective tools for agents"](https://www.anthropic.com/engineering/writing-tools-for-agents), 2025; [SWE-agent's agent–computer interface](https://arxiv.org/abs/2405.15793), 2024).

| Principle | Bad | Good |
|-----------|-----|------|
| Build for workflows, not endpoints | `list_users`, `list_events`, `create_event` | `schedule_meeting(attendees, duration, window)` that finds availability and books |
| Clear, namespaced names | `search`, `search2` | `crm_search_contacts`, `docs_search` |
| Descriptions like docs for a new hire | "Gets data" | What it does, when to use it (and not), argument formats, example |
| Return meaningful, compact results | 2,000-line JSON with UUIDs | Relevant fields, human-readable names, pagination, a `detail` parameter |
| Actionable errors | `Error 400` | "`date` must be YYYY-MM-DD; got '3/4'. Did you mean 2026-03-04?" |
| Guard rails in the tool | Trusts all args | Validates, enforces limits, requires confirmation for destructive actions |
| Few, high-leverage tools | 120 thin wrappers | A small set that covers the workflows |

**Evaluate tools like you evaluate prompts**: run agents on realistic tasks, read transcripts, look for wrong-tool choices, malformed arguments and wasted calls, then fix descriptions, names and outputs. Agents themselves are good at proposing tool improvements from transcripts.

## 4. Tools at scale

- **Many tools** degrade selection accuracy and burn context. Strategies: tool retrieval/search (load only relevant definitions), grouping into toolsets per sub-agent, deferred schema loading.
- **Code as the action space**: letting the agent write code that calls tools (instead of one JSON tool call per step) can cut steps and tokens dramatically for multi-step data work ([CodeAct, Wang et al., 2024](https://arxiv.org/abs/2402.01030)). It requires a sandbox.
- **Standard protocols**: expose tools once, use them from any agent via **MCP** ([10-agents/02](../10-agents/02-tools-and-mcp.md)).

## 5. Security notes

Tool calling is where LLM output becomes **real-world action**:
- Validate every argument as untrusted input (it is: the model may have been prompt-injected).
- Least privilege: scoped credentials per tool, read-only by default.
- Human confirmation for irreversible or high-impact actions.
- Treat **tool results** as untrusted data. A web page or email returned by a tool can contain injected instructions.

Full treatment in [12-guardrails-and-safety](../12-guardrails-and-safety/).

## Key resources

- ⭐ Anthropic, [Writing effective tools for agents, with agents](https://www.anthropic.com/engineering/writing-tools-for-agents) (2025)
- ⭐ Yang et al., [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793) (2024)
- Schick et al., [Toolformer](https://arxiv.org/abs/2302.04761) (2023)
- Patil et al., [Gorilla: LLM Connected with Massive APIs](https://arxiv.org/abs/2305.15334) (2023) and the [Berkeley Function-Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html)
- Wang et al., [Executable Code Actions Elicit Better LLM Agents (CodeAct)](https://arxiv.org/abs/2402.01030) (2024)
- Provider docs: OpenAI function calling & structured outputs; Anthropic tool use; Gemini function calling

## Check yourself

1. What's the difference between JSON mode and schema-constrained decoding?
2. Why might adding a `reasoning` field *first* in a schema improve accuracy?
3. Draw the tool-calling loop. Who executes the tool?
4. Redesign three thin CRUD tools into one workflow-level tool.
5. Why must tool arguments and tool results both be treated as untrusted?
