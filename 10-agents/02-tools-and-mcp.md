# Tools, MCP & A2A

Tool design principles are covered in [08-context-engineering/03](../08-context-engineering/03-structured-outputs-and-tool-calling.md). This file covers the **protocols** that let tools and agents interoperate.

## 1. The integration problem

Before standards, every agent framework had its own tool format, and every app integrated every data source separately: **M agents × N tools = M·N integrations**.

```mermaid
flowchart LR
    subgraph BEFORE["Before: M × N custom integrations"]
        direction LR
        a1["Agent A"] --- t1["GitHub"]
        a1 --- t2["Slack"]
        a1 --- t3["DB"]
        a2["Agent B"] --- t1
        a2 --- t2
        a2 --- t3
    end
    subgraph AFTER["With MCP: M + N"]
        direction LR
        b1["Agent A (MCP client)"] --- P(("MCP"))
        b2["Agent B (MCP client)"] --- P
        P --- s1["GitHub MCP server"]
        P --- s2["Slack MCP server"]
        P --- s3["DB MCP server"]
    end
```

## 2. Model Context Protocol (MCP)

An open protocol, introduced by Anthropic in November 2024 and now developed under the Linux Foundation's Agentic AI Foundation, for connecting AI applications to tools and data. Often described as "USB-C for AI applications." Adopted across major AI labs, IDEs and agent frameworks.

### Architecture

```mermaid
flowchart LR
    subgraph HOST["Host application (IDE, chat app, agent harness)"]
        LLM["LLM"]
        C1["MCP client 1"]
        C2["MCP client 2"]
    end
    C1 <-->|"JSON-RPC over stdio<br/>(local)"| S1["MCP server: filesystem / git"]
    C2 <-->|"JSON-RPC over<br/>Streamable HTTP (remote, OAuth)"| S2["MCP server: SaaS API"]
    S1 --> R1[("Local files")]
    S2 --> R2[("Remote service")]
```

- **Host**: the user-facing app that runs the model and manages permissions
- **Client**: one connection per server, inside the host
- **Server**: exposes capabilities; can be local (subprocess over stdio) or remote (HTTP)

### Primitives

| Server → client | Controlled by | Purpose |
|-----------------|--------------|---------|
| **Tools** | Model | Functions the model can call (`search_issues`, `run_query`) |
| **Resources** | Application | Data the app can attach to context (files, records, schemas) |
| **Prompts** | User | Reusable templates / workflows (slash commands) |

| Client → server | Purpose |
|-----------------|---------|
| Sampling | Server asks the host's model for a completion |
| Elicitation | Server asks the user for input mid-operation |
| Roots | Client tells the server which directories/URIs it may operate in |

### Spec evolution (summary)

- **2024-11-05**: initial release (stdio and HTTP+SSE transports)
- **2025**: Streamable HTTP transport, OAuth-based authorization, structured tool output, elicitation, a public registry
- **2026-07-28**: a major revision that makes the protocol **stateless at its core**: the initialize handshake and session IDs are removed, and each request carries its protocol version and needed capabilities, so any request can land on any server instance. It also adds a formal extensions framework and a feature lifecycle/deprecation policy. Check the [changelog](https://modelcontextprotocol.io/specification/latest) when implementing.

### A minimal MCP server (Python SDK)

```python
# pip install mcp
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("weather")

@mcp.tool()
def get_forecast(city: str, days: int = 3) -> str:
    """Get a short weather forecast for a city. Use for questions about upcoming weather.
    days: number of days ahead (1-7)."""
    days = max(1, min(days, 7))
    return f"Forecast for {city}, next {days} days: mild, light rain on day 2."  # call a real API here

if __name__ == "__main__":
    mcp.run()  # stdio by default; host apps launch this as a subprocess
```

The docstring and type hints become the tool's description and JSON schema, which the model reads. Write them for the model.

### MCP security

MCP servers are **code and text you are trusting**. Known risks:
- **Tool poisoning**: malicious instructions hidden in tool descriptions or results
- **Rug pulls**: a server changes tool behavior or descriptions after approval
- **Over-privileged servers** and **confused-deputy** attacks (server acts with more authority than the user intended)
- **Token passthrough / credential leakage** in remote servers
- **Cross-server attacks**: one server's output instructs the model to misuse another server's tools

Mitigations: install servers only from trusted sources; pin versions; least-privilege credentials; human approval for sensitive tools; treat all tool output as untrusted; follow the spec's [security best practices](https://modelcontextprotocol.io/specification/latest). See [12-guardrails-and-safety](../12-guardrails-and-safety/).

## 3. Agent-to-agent protocols: A2A

MCP connects agents to **tools**. **A2A (Agent2Agent)**, introduced by Google in April 2025 and later donated to the Linux Foundation, connects agents to **other agents** across vendors and frameworks:
- **Agent Card**: a JSON document describing an agent's skills, endpoint and auth
- **Tasks** with lifecycle states, messages and **artifacts**, supporting long-running work, streaming and push notifications
- Agents stay opaque: they collaborate without sharing internal memory or tools

```mermaid
sequenceDiagram
    participant C as Client agent (travel planner)
    participant R as Remote agent (airline booking)
    C->>R: GET /.well-known/agent-card.json
    R-->>C: skills, endpoint, auth
    C->>R: send task: "find flights LHR→SFO, May 3"
    R-->>C: status: working (streaming updates)
    R-->>C: artifact: 3 flight options
    C->>R: message: "book option 2"
    R-->>C: status: input-required (confirm payment)
```

Rule of thumb: **MCP for tools and data, A2A for delegating to independent agents** owned by other teams or companies.

## 4. Agent Skills

A complementary packaging format for **procedural knowledge**: a skill is a folder with a `SKILL.md` (name, description, instructions) plus optional scripts and reference files. Introduced by Anthropic (Oct 2025) and published as an open standard ([agentskills.io](https://agentskills.io/), Dec 2025) adopted by many agent products.

```
pdf-forms/
├── SKILL.md          # frontmatter: name + description; body: how to fill PDF forms
├── scripts/fill.py   # deterministic helper the agent can run
└── reference.md      # loaded only if needed
```

The key idea is **progressive disclosure**: only names and descriptions sit in context at startup; full instructions load when relevant; reference files load only when needed. Hundreds of skills cost almost no context until used. Skills tell the agent *how*; MCP gives it *access*.

## 5. Other conventions worth knowing

- **AGENTS.md**: a plain Markdown file at a repo root with instructions for coding agents (build commands, conventions, gotchas), read automatically by many agents. Claude Code reads `CLAUDE.md` similarly.
- **OpenAPI → tools**: many frameworks can turn an OpenAPI spec into tools automatically. Curate the result; raw endpoint lists make poor agent tools.

## Key resources

- ⭐ [Model Context Protocol: specification](https://modelcontextprotocol.io/specification/latest) and [docs](https://modelcontextprotocol.io/)
- ⭐ Anthropic, [Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents) (2025)
- [A2A protocol](https://a2a-protocol.org/)
- Anthropic, [Equipping agents for the real world with Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills) (2025) and [agentskills.io](https://agentskills.io/)
- [AGENTS.md](https://agents.md/)
- Hou et al., [Model Context Protocol: Landscape, Security Threats, and Future Research Directions](https://arxiv.org/abs/2503.23278) (2025)

## Check yourself

1. What problem does MCP solve, in terms of integration count?
2. Name MCP's three server primitives and who controls each.
3. What changed in the 2026-07-28 MCP revision, and why does statelessness matter for deployment?
4. When would you use A2A instead of exposing an agent as an MCP tool?
5. How do Agent Skills keep context cost low with hundreds of skills installed?
6. List three MCP-specific security risks and mitigations.
