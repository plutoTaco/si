# Secure Agent Design

> Assume the model will be compromised by injected instructions eventually. Design the system so that **a fully compromised model still can't do unacceptable damage.**

## 1. The core principle

Filtering inputs and asking the model to be careful are probabilistic defenses. **Architectural constraints** are deterministic. The strongest designs ensure that once an agent has ingested untrusted input, that input cannot trigger consequential actions ([Beurer-Kellner et al., 2025](https://arxiv.org/abs/2506.08837)).

## 2. Design patterns that bound prompt injection

From [Design Patterns for Securing LLM Agents against Prompt Injections](https://arxiv.org/abs/2506.08837) (2025):

| Pattern | Idea | Trade-off |
|---------|------|-----------|
| **Action-selector** | The LLM only picks from a fixed set of predefined actions; tool outputs never come back to it | Very safe; very limited |
| **Plan-then-execute** | The LLM commits to a plan (sequence of tool calls) *before* seeing untrusted data; data can't change which actions run | Injection can still alter arguments within the plan |
| **LLM map-reduce** | Untrusted documents are processed by isolated sub-calls that return constrained outputs (e.g., booleans, enums); a trusted step aggregates | Good for batch processing of untrusted items |
| **Dual LLM** ([Willison, 2023](https://simonwillison.net/2023/Apr/25/dual-llm-pattern/)) | A **privileged** LLM plans and calls tools but never sees untrusted content; a **quarantined** LLM reads untrusted content but has no tools; content is passed by reference (`$VAR1`) | Complex; the quarantined output can still mislead the user |
| **Code-then-execute** | The LLM writes a program (in a restricted language) that the system executes; untrusted data flows only as values | Generalization of dual LLM; basis of CaMeL |
| **Context minimization** | Remove the user's original prompt (or other context) before steps that process untrusted data | Limits what injected text can latch onto |

```mermaid
flowchart LR
    U["User request<br/>(trusted)"] --> P["Privileged LLM<br/>plans & calls tools<br/>NEVER reads untrusted text"]
    P -->|"fetch_email() → $EMAIL1"| T["Tools"]
    T -->|"raw content stored as $EMAIL1"| STORE[("Variable store")]
    P -->|"summarize($EMAIL1) → $SUM1"| Q["Quarantined LLM<br/>reads untrusted content<br/>NO tools"]
    STORE --> Q
    Q -->|"$SUM1"| STORE
    P -->|"display($SUM1)"| OUT["User sees summary"]
```

### CaMeL: capabilities and data-flow control

**CaMeL** ([Debenedetti et al., 2025](https://arxiv.org/abs/2503.18813), Google DeepMind) turns the user's request into code executed by a custom interpreter that tracks **where every value came from** (provenance) and attaches **capabilities** (who may read it, where it may flow). Security policies are checked before each tool call: e.g., "an email address that came from an untrusted document can't be used as a recipient without user confirmation." In the AgentDojo benchmark it solved 77% of tasks with provable security, versus 84% for an undefended agent. Strong guarantees cost some utility.

## 3. Identity and authorization for agents

- **Act as the user, not as a superuser.** Agents should use delegated, user-scoped credentials (OAuth with minimal scopes), so they can never access more than the user can.
- **Short-lived, narrowly scoped tokens**, issued per task where possible; never long-lived master keys in the agent's environment.
- **Keep secrets out of the context.** Tools authenticate via a proxy or vault that injects credentials at the network boundary; the model never sees them.
- **Authorization in code, at the tool.** Check permissions in the tool implementation (and the downstream API), never by trusting the model's claim about who the user is.
- **Distinct identities for agents** ("non-human identities") with audit trails, so actions are attributable.

## 4. Human-in-the-loop that actually works

Approval prompts are a control only if humans can make good decisions:
- Show **exactly** what will happen (recipient, amount, diff, command), not a vague summary written by the model.
- Require approval for **irreversible, external or high-impact** actions; auto-approve safe, sandboxed ones to avoid **approval fatigue** (people click "yes" to everything).
- Beware **trust exploitation** (OWASP ASI09): an injected agent may produce persuasive justifications. Approval UIs should show the provenance of the request.

## 5. Sandboxing and egress

- Run code and shell tools in **isolated sandboxes** (containers, microVMs) with no access to host credentials.
- **Default-deny network egress** with a domain allowlist. This single control breaks most exfiltration chains (the third leg of the lethal trifecta).
- Block auto-rendering of images/links to arbitrary domains in chat UIs.
- Ephemeral environments per task; wipe after.

## 6. Supply-chain hygiene for agent tooling

- Install MCP servers, skills and plugins only from trusted sources; **pin versions**; review tool descriptions (they are prompts).
- Watch for **tool poisoning** (malicious instructions in tool descriptions) and **rug pulls** (descriptions or behavior changing after approval).
- Load model weights in safe formats (safetensors); verify checksums and signatures.
- Keep an inventory (an "AI bill of materials") of models, datasets, prompts and tools in production.

## 7. Multi-agent and memory risks

- Authenticate and integrity-protect **inter-agent messages** (OWASP ASI07); treat other agents' outputs as untrusted.
- Guard **memory writes** from untrusted contexts (ASI06); provide memory review and deletion.
- Contain **cascading failures** (ASI08): budgets, circuit breakers, and isolation between agents.

## 8. Secure-agent checklist

- [ ] Threat model done: data, untrusted inputs, actions, egress, worst case ([01-threat-model](01-threat-model.md))
- [ ] At least one leg of the lethal trifecta removed for every context that holds private data
- [ ] Tools are least-privilege, user-scoped, with authorization enforced in code
- [ ] Irreversible/external actions require informed human approval or a strict policy
- [ ] Code runs sandboxed; network egress allowlisted; no secrets in context
- [ ] Untrusted content is delimited/spotlighted and never treated as instructions
- [ ] Output sanitization blocks exfiltration via links and images
- [ ] MCP servers/tools pinned and reviewed
- [ ] Full audit logging of tool calls and permission decisions
- [ ] Adaptive red-teaming before launch and a regression suite of known attacks

## Key resources

- ⭐ Beurer-Kellner et al., [Design Patterns for Securing LLM Agents against Prompt Injections](https://arxiv.org/abs/2506.08837) (2025) and Willison's [summary](https://simonwillison.net/2025/Jun/13/prompt-injection-design-patterns/)
- ⭐ Debenedetti et al., [Defeating Prompt Injections by Design (CaMeL)](https://arxiv.org/abs/2503.18813) (2025)
- Willison, [The Dual LLM pattern](https://simonwillison.net/2023/Apr/25/dual-llm-pattern/) (2023)
- Debenedetti et al., [AgentDojo](https://arxiv.org/abs/2406.13352) (2024)
- [MCP security best practices](https://modelcontextprotocol.io/specification/latest)
- Anthropic, [Claude Code sandboxing](https://www.anthropic.com/engineering/claude-code-sandboxing) (2025)

## Check yourself

1. Explain the dual LLM pattern. What attack does it stop, and what can still go wrong?
2. How does CaMeL decide whether a tool call is allowed?
3. Why should an agent use the user's delegated credentials instead of a service account?
4. Design approvals for an email agent that avoids approval fatigue.
5. Which single control most reliably prevents data exfiltration from a coding agent?
