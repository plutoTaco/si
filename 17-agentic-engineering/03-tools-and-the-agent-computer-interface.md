# Tools & the Agent–Computer Interface

> Tools are the user interface of an agent: the only way it can see or change the world. The SWE-agent paper called this the **agent–computer interface (ACI)** and showed that redesigning the interface, with the same model, changed results dramatically. This chapter is about designing tools a model uses well, scaling to hundreds of them, using code as the action space, operating real computers and browsers, and building MCP servers.

Basics (tool calling, schemas, MCP overview) are in [08/03](../08-context-engineering/03-structured-outputs-and-tool-calling.md) and [10/02](../10-agents/02-tools-and-mcp.md). This chapter goes deeper.

## 1. Tools are a UI for a different kind of user

A person using your API reads docs once, remembers them, and calls endpoints in sensible combinations. A model sees your tool list fresh on every call, decides from names and descriptions alone, pays in context tokens for every byte you return, and can't ask you what you meant. Good tools are designed for that user.

```mermaid
flowchart TB
    API["Your API<br/>(designed for programs)"] --> W["Thin wrappers:<br/>one tool per endpoint"]
    W --> BAD["Agent juggles IDs, pages through<br/>raw JSON, makes 6 calls per task"]
    API --> ACI["Agent-facing tools<br/>(designed for models)"]
    ACI --> GOOD["One call per intent,<br/>concise readable results,<br/>errors that say what to do"]
```

## 2. Principles for tool design

From Anthropic's [Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents) and practice:

| Principle | Weak | Strong |
|-----------|------|--------|
| **Build for tasks, not endpoints** | `list_users`, `list_events`, `create_event` | `schedule_event(attendees, duration, window)` finds a free slot and books it |
| **Search, don't dump** | `read_logs()` returns everything | `search_logs(query, since, limit)` returns matching lines with context |
| **Namespace related tools** | `search` (which system?) | `asana_projects_search`, `jira_issues_search` |
| **Return meaningful context** | `{"uuid": "8f3a…", "mime": "…"}` | `{"name": "Q3 plan.docx", "owner": "Priya", "url": "…"}` |
| **Let the agent choose verbosity** | Always the full record | `response_format: "concise" \| "detailed"` |
| **Be token-efficient** | 40,000-token responses | Pagination, filters, sensible defaults; truncation with a hint ("showing 50 of 1,203; refine with `since`") |
| **Unambiguous parameters** | `user`, `id` | `user_email`, `invoice_id`, enums for fixed choices |
| **Actionable errors** | `500 Internal Error` | `"No invoice INV-9; recent invoices for this customer: INV-7, INV-8"` |
| **Say when to call it** | "Gets weather." | "Get current weather. Call this when the user asks about present conditions, not forecasts." |
| **Declare side effects** | Destructive tool looks like any other | Read-only vs write is explicit; destructive tools gated; supports `dry_run` |
| **Idempotent writes** | Retry creates a duplicate | Accepts an idempotency key, or upserts by natural key |

Claude Code caps tool responses at 25,000 tokens by default, which is a useful reference point for "too big."

### The tool description is a prompt

Write it for a capable colleague who has never seen your system: what the tool does, when to use it (and when not), what each parameter means with an example, what comes back, and any gotchas. Include **examples of correct calls** for tools with non-obvious inputs. Small wording changes move tool-selection accuracy measurably, so test them ([section 4](#4-evaluate-your-tools)).

## 3. Bash or dedicated tools?

A **bash** (or general code) tool gives an agent enormous reach with one definition. But to the harness, every bash call is an opaque string, so it can't treat a harmless `grep` differently from `git push --force`. Promote an action to a **dedicated tool** when you need to:

| Need | Why a dedicated tool helps |
|------|----------------------------|
| **Gate it** | `send_email(to, body)` is easy to put behind approval; `bash -c "curl -X POST …"` is not |
| **Enforce invariants** | An `edit_file` tool can reject a write if the file changed since the agent last read it |
| **Render it** | A question-asking tool can show a modal with options and pause the loop |
| **Parallelize it** | Read-only tools can be marked safe to run concurrently |
| **Audit it** | Typed arguments are easy to log, search and alert on |

Rule of thumb: start with broad tools (bash, file read/edit, search) for exploration-heavy agents; promote actions to dedicated tools as soon as you need to gate, render, audit or parallelize them.

## 4. Evaluate your tools

Treat tools like any other interface: test them with real users, who here are models.

```mermaid
flowchart TB
    P["Prototype tools"] --> T["Write 20-50 realistic tasks<br/>that need them"]
    T --> R["Run the agent,<br/>collect transcripts"]
    R --> M["Measure: success, wrong-tool rate,<br/>tool errors, calls and tokens per task"]
    M --> A["Read transcripts: where did<br/>the agent get confused?"]
    A --> F["Fix names, descriptions,<br/>schemas, outputs"]
    F --> R
```

Anthropic reports that letting a model analyze transcripts and rewrite tool descriptions beat hand-written versions on held-out tasks. Use the agent to improve its own interface, then verify on tasks it didn't see.

## 5. Scaling to many tools

Every tool definition costs context on every call, and a long list makes selection harder. Remedies:

- **Fewer, better tools.** Consolidate before you add.
- **Tool search.** Mark most tools as deferred; the agent searches the catalog and loads only what it needs. Anthropic measured an 85% reduction in tool-definition tokens on a large library, and MCP-evaluation accuracy rising from 49% to 74% (Claude Opus 4) and from 79.5% to 88.1% (Opus 4.5) with its Tool Search Tool ([Introducing advanced tool use](https://www.anthropic.com/engineering/advanced-tool-use)). Because loaded definitions are *appended*, the cached prefix survives.
- **Skills (progressive disclosure).** An [Agent Skill](https://agentskills.io/) is a folder with a `SKILL.md`: only its short description sits in context; the agent opens the full instructions, scripts and references when a task calls for them ([10/02](../10-agents/02-tools-and-mcp.md)).
- **Sub-agents with their own tool sets**, so no single context carries everything ([04](04-architectures-planning-and-multi-agent.md)).

## 6. Code as the action space

JSON tool calls do one thing per round trip, and every intermediate result lands in the context. Letting the agent **write code that calls tools** removes both limits:

- **CodeAct** ([Wang et al., 2024](https://arxiv.org/abs/2402.01030)) showed agents acting through executable Python outperform the same agents acting through JSON tool calls, because code composes: loops, conditionals, variables.
- **Programmatic tool calling** runs model-written code in a sandbox; when the code calls a tool, the result goes back to the *code*, not into the model's context, and only the script's final output does.
- **Code execution with MCP**: present MCP servers to the agent as code modules it can import, instead of loading every tool definition up front. In Anthropic's example this cut token use from about 150,000 to about 2,000, a 98.7% saving ([Code execution with MCP](https://www.anthropic.com/engineering/code-execution-with-mcp)); Cloudflare calls the same idea "Code Mode."

```mermaid
flowchart TB
    subgraph JSON["JSON tool calls"]
        direction LR
        J1["call get_orders"] --> J2["10,000-token result<br/>into context"] --> J3["call get_inventory<br/>for each order"] --> J4["more results<br/>into context"]
    end
    subgraph CODE["Code that calls tools"]
        direction LR
        C1["model writes a script:<br/>loop, filter, join"] --> C2["sandbox runs it;<br/>tool results stay in the sandbox"] --> C3["only a short summary<br/>enters context"]
    end
    JSON ~~~ CODE
```

The trade-off: code execution needs a real sandbox ([08](08-securing-agents.md)), and it's harder to gate individual actions inside a script. Keep irreversible actions as separate, approved tools.

## 7. Computer use and browser agents

When there's no API, an agent can operate a GUI: take a screenshot, decide where to click or what to type, observe the new screen.

| Approach | How it sees | Strengths | Weaknesses |
|----------|-------------|-----------|------------|
| Pixels (computer use) | Screenshots, acts with coordinates and keystrokes | Works on any app | Slow, many steps, sensitive to layout changes |
| DOM / accessibility tree | Structured page elements | Faster, more precise on the web | Web-only; complex pages produce huge trees |
| Hybrid | Both, picking per step | Robust | More engineering |
| API or MCP instead | Structured data | Fast, cheap, reliable | Needs an integration |

Engineering rules for GUI agents: run them in a disposable VM or container, never on a machine with your logins; restrict network egress; set step budgets; prefer an API whenever one exists; treat every page as untrusted input (web pages are a prime prompt-injection vector); require approval for purchases, sends and account changes. Benchmarks: [OSWorld](https://arxiv.org/abs/2404.07972) for desktops, [WebArena](https://arxiv.org/abs/2307.13854) for websites, [BrowseComp](https://arxiv.org/abs/2504.12516) for hard browsing research.

## 8. Designing MCP servers

The [Model Context Protocol](https://modelcontextprotocol.io/) lets you write an integration once and use it from any MCP-capable agent ([10/02](../10-agents/02-tools-and-mcp.md)). Design guidance:

- **One server per domain** (your CRM, your docs, your deploy system), exposing **tools** for actions, **resources** for readable data and **prompts** for reusable workflows.
- **Apply every principle above.** An MCP server that mirrors a REST API endpoint-for-endpoint is a weak server.
- **Return tools in a deterministic order.** The 2026-07-28 spec asks servers to, so clients can cache and prompt caches stay warm.
- **Know what changed in 2026-07-28**, the biggest revision so far ([changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)):
  - **Stateless core.** Sessions and the initialize handshake are gone. Each request carries its protocol version and client capabilities, servers advertise themselves through a new `server/discover` call, and state across calls uses explicit handles passed as tool arguments.
  - **Multi round-trip requests.** These replace server-initiated requests: a server returns `input_required`, and the client retries with the answers.
  - **Tasks become an official extension**, and a formal extensions framework is added.
  - **Deprecations.** Roots, Sampling and Logging are deprecated, as is Dynamic Client Registration (in favor of Client ID Metadata Documents).
  - **Authorization.** Clients must validate the `iss` issuer parameter.
- **Secure it.** OAuth for remote servers, least-privilege scopes, no secrets in tool descriptions, and pinned, reviewed versions; tool descriptions themselves can carry injection ([08](08-securing-agents.md)).

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Building Agents with Model Context Protocol (full workshop)](https://www.youtube.com/watch?v=kQmXtrmQ5Zg) | AI Engineer | 1:44:11 | MCP from the protocol up, building servers |
| [Tips for building AI agents](https://www.youtube.com/watch?v=LP5OCa20Zpg) | Anthropic | 18:19 | Tool design lessons from building agents |
| [Claude Code best practices](https://www.youtube.com/watch?v=gv0WHhKelSE) | Anthropic | 25:53 | A production harness's tool surface, from the user's side |

## Key resources

- ⭐ Anthropic, [Writing effective tools for agents, with agents](https://www.anthropic.com/engineering/writing-tools-for-agents) (2025)
- ⭐ Yang et al., [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793) (2024)
- Anthropic, [Introducing advanced tool use](https://www.anthropic.com/engineering/advanced-tool-use) and [Code execution with MCP](https://www.anthropic.com/engineering/code-execution-with-mcp) (2025)
- Wang et al., [Executable Code Actions Elicit Better LLM Agents (CodeAct)](https://arxiv.org/abs/2402.01030) (2024)
- Patil et al., [Gorilla](https://arxiv.org/abs/2305.15334) (2023) and Schick et al., [Toolformer](https://arxiv.org/abs/2302.04761) (2023): the research roots of tool use
- [MCP specification](https://modelcontextprotocol.io/specification/latest) and [Agent Skills](https://agentskills.io/)

## Check yourself

1. You're wrapping a REST API with 40 endpoints for an agent. What do you build instead of 40 tools?
2. Rewrite this description well: `get_user: gets a user`.
3. When should an action be a dedicated tool rather than something the agent does through bash?
4. Why does tool search preserve the prompt cache while swapping tool sets mid-session breaks it?
5. Why does code-as-action save tokens, and what do you give up?
6. Name three changes in the MCP 2026-07-28 revision and why statelessness helps operators.
