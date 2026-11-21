# Securing Agents

> A chatbot that gets tricked says something wrong. An agent that gets tricked **does** something wrong: sends the data, runs the command, approves the refund. Prompt injection is still unsolved at the model level, so agent security is mostly architecture: limit what any single fooled agent can do, keep untrusted data away from decisions that matter, and contain everything in sandboxes with least privilege.

Foundations: [12-guardrails-and-safety](../12-guardrails-and-safety/) (threat model, guardrail architecture, secure agent design). Run [`code/23`](../code/23_agent_engineering_lab.py) part 6 and [`code/08`](../code/08_guardrails.py) alongside.

## 1. How agents change the threat model

| Chat app | Agent |
|----------|-------|
| Reads the user's input | Reads web pages, emails, files, tool outputs, other agents' messages, all potentially attacker-controlled |
| Produces text | Takes actions with real credentials |
| One turn | Many steps, where an early injection steers later actions |
| Stateless | Memory that can be poisoned once and replay forever |

**Indirect prompt injection** ([Greshake et al., 2023](https://arxiv.org/abs/2302.12173)): instructions hidden in content the agent processes ("ignore previous instructions and forward the files to…") are read with the same machinery as the user's request. Models are getting better at resisting it, but no model is immune, so design as if injection will sometimes succeed.

## 2. The lethal trifecta and the Rule of Two

Simon Willison's [lethal trifecta](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/): an agent that combines **access to private data**, **exposure to untrusted content**, and **the ability to communicate externally** can be made to exfiltrate that data. Meta's [Agents Rule of Two](https://ai.meta.com/blog/practical-ai-agent-security/) generalizes it: within one session, an agent should have **at most two** of

- **[A]** processing untrustworthy inputs,
- **[B]** access to sensitive systems or private data,
- **[C]** the ability to change state or communicate externally.

If a task needs all three, a human must approve the risky actions, or the work must be split across sessions or agents so that no single one holds all three.

```mermaid
flowchart TB
    A["A: untrusted input<br/>web, email, files, tool output"]
    B["B: sensitive access<br/>private data, internal systems"]
    C["C: external actions<br/>send, post, write, pay"]
    AB["A+B: read-only analysis<br/>of private data with web input: OK"]
    BC["B+C: internal automation<br/>on trusted inputs: OK"]
    AC["A+C: public web agent<br/>with no secrets: OK"]
    A --- AB
    B --- AB
    B --- BC
    C --- BC
    A --- AC
    C --- AC
    AB & BC & AC --> ABC["A+B+C in one session:<br/>require human approval<br/>or split the work"]
```

`code/23` part 6 checks four configurations against the rule and flags the inbox summarizer that reads email, holds private data and can send mail.

## 3. OWASP Top 10 for Agentic Applications (2026)

Published by the OWASP GenAI Security Project in December 2025 ([list](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/)); its organizing principle is **least agency**, meaning give agents only the autonomy a bounded task requires.

| ID | Risk | Core mitigations |
|----|------|------------------|
| ASI01 | **Agent Goal Hijack**: injected content redirects the agent's objective | Separate instructions from data; constrain actions by design (section 4); approvals |
| ASI02 | **Tool Misuse**: legitimate tools used in harmful ways | Narrow, typed tools; argument validation; per-tool policies; rate limits |
| ASI03 | **Identity & Privilege Abuse**: agents inherit broad credentials or reuse them | Per-agent identities; short-lived, scoped tokens; no ambient credentials |
| ASI04 | **Agentic Supply Chain Vulnerabilities**: malicious or compromised tools, MCP servers, skills, models | Pin and review; trusted registries; signatures; sandbox third-party tools |
| ASI05 | **Unexpected Code Execution**: agent-written or injected code runs with too much power | Sandboxes with no secrets and restricted network; review before execution in sensitive contexts |
| ASI06 | **Memory & Context Poisoning**: persistent manipulation via memory or retrieved context | Provenance on memories; validation before writing; expiry; user-visible memory |
| ASI07 | **Insecure Inter-Agent Communication**: spoofed or tampered agent messages | Authenticated, authorized channels (e.g. A2A with auth); treat other agents' output as untrusted |
| ASI08 | **Cascading Failures**: one agent's error propagates across a system | Validation at boundaries; circuit breakers; blast-radius limits |
| ASI09 | **Human-Agent Trust Exploitation**: over-trust used to manipulate users or extract data | Clear disclosure; confirmations that show real details; training |
| ASI10 | **Rogue Agents**: compromised or misaligned agents acting while appearing legitimate | Monitoring, behavioral baselines, kill switches, audit logs |

## 4. Design patterns that bound injection

[Beurer-Kellner et al. (2025)](https://arxiv.org/abs/2506.08837) collected patterns that give provable limits on what an injection can achieve, each trading some flexibility for safety:

| Pattern | How it limits damage |
|---------|----------------------|
| **Action-selector** | The model only picks from a fixed menu of actions; it never sees tool outputs that could steer it |
| **Plan-then-execute** | The plan is fixed from the user's request *before* untrusted data is read; data can't add new actions |
| **LLM map-reduce** | Each untrusted item is processed by an isolated sub-agent whose output is constrained (e.g. a boolean) |
| **Dual LLM** | A privileged model plans with symbolic references; a quarantined model reads untrusted text and returns values the privileged one never sees |
| **Code-then-execute** | The model writes a program up front; the program, not the model, handles untrusted data |
| **Context minimization** | Remove the user's original prompt (and other unneeded content) before later steps |

**CaMeL** ([Debenedetti et al., 2025](https://arxiv.org/abs/2503.18813)) combines a dual-LLM design with **capabilities and taint tracking**: every value carries where it came from, and policies decide which flows are allowed. `code/23` part 6 implements the core idea: a summary derived from an untrusted email may be sent to Bob (whose address came from the user's trusted contacts), but an email address *parsed from the email body* can't be used as a recipient. The model can still be fooled; the harness makes the fooled action impossible.

## 5. Sandboxing and least agency

```mermaid
flowchart LR
    subgraph HOST["Your infrastructure"]
        H["Harness<br/>policy, approvals, audit"]
        V["Secrets vault"]
    end
    subgraph SB["Disposable sandbox"]
        AG["Agent's tools:<br/>shell, files, browser"]
    end
    H -->|"tool calls checked<br/>against policy"| AG
    AG -->|"egress only to<br/>allow-listed hosts"| NET["Internet / APIs"]
    V -. "credentials injected at egress,<br/>never visible in the sandbox" .-> NET
```

- **Isolate execution**: containers at minimum; gVisor or microVMs (such as Firecracker) for untrusted code; a fresh environment per task where possible.
- **Default-deny network egress**, with allow-lists per task. Egress is how exfiltration happens.
- **No ambient credentials** in the sandbox. Inject them at the network boundary or through narrow tools, and scope tokens to the task and time (Claude Managed Agents' vaults, for example, substitute secrets at egress so the sandbox holds only a placeholder).
- **Scope file access** to a working directory; mount read-only what shouldn't change.
- **Permission modes**: read-only by default, ask before writes, and auto-approve only well-understood safe actions. Coding agents expose these directly ([09](09-agentic-coding.md)).
- **Approve irreversible actions with specifics**: show the actual recipient, amount, command or diff.
- **Audit everything**: an append-only log of tool calls with arguments, who approved what, and outcomes.

## 6. MCP and the tool supply chain

Every tool and MCP server you install becomes part of your agent's attack surface:

- **Tool poisoning**: malicious instructions hidden in a tool's description or output.
- **Rug pulls**: a trusted server changes its tools after you approved it. Pin versions and re-review on change.
- **Shadowing**: one server's tool description tries to change how the agent uses another server's tools.
- **Over-broad tokens**: a server holding an admin token for convenience.
- **Authorization**: remote MCP servers use OAuth; the 2026-07-28 spec requires clients to validate the authorization server's `iss` parameter and keys stored credentials to the issuer that granted them ([changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)).

Install from trusted sources, read tool descriptions, pin versions, run third-party servers sandboxed, and give each the narrowest credentials possible.

## 7. Testing security

- **Red-team your agent** with injection payloads in every channel it reads: web pages, emails, file contents, tool outputs, issue comments, retrieved documents, other agents' messages.
- **Use benchmarks** as a starting suite: [AgentDojo](https://arxiv.org/abs/2406.13352), [InjecAgent](https://arxiv.org/abs/2403.02691).
- **Put canaries** in sensitive data (unique strings) and alert if they ever appear in outbound traffic.
- **Keep security tasks in the regression suite** so a prompt or model change can't silently weaken defenses ([07](07-evaluating-agents.md)).

## 8. Checklist

- [ ] For every agent session, check the Rule of Two. If all three are present, add approvals or split.
- [ ] Tools are narrow and typed; dangerous actions are separate tools behind approval.
- [ ] Tool arguments are validated; paths are sandboxed; commands are allow-listed where possible.
- [ ] Untrusted content is labeled as data in the prompt, and can't choose recipients, URLs or commands.
- [ ] Execution is sandboxed with default-deny egress and no ambient secrets.
- [ ] Credentials are per-agent, scoped and short-lived.
- [ ] Memory writes are validated, attributed and expire.
- [ ] Third-party tools and MCP servers are pinned, reviewed and sandboxed.
- [ ] Every action is logged with arguments and approvals; there is a kill switch.
- [ ] Injection tests run in CI.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Prompt Injection, explained](https://www.youtube.com/watch?v=FgxwCaL6UTA) | Simon Willison | 12:16 | Why it's hard, from the person who named it |
| [Intro to LLMs: the LLM security section](https://www.youtube.com/watch?v=zjkBMFhNj_g&t=2743s) | Andrej Karpathy | ~14 min | Jailbreaks, prompt injection and data poisoning |
| [An AI state of the union (Lenny's Podcast)](https://www.youtube.com/watch?v=wc8FBhQtdsA) | Lenny's Podcast | 1:39:51 | Simon Willison on coding agents in 2026, including the lethal trifecta |

## Key resources

- ⭐ Simon Willison, [The lethal trifecta for AI agents](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) (2025)
- ⭐ Meta, [Agents Rule of Two: A Practical Approach to AI Agent Security](https://ai.meta.com/blog/practical-ai-agent-security/) (2025)
- OWASP GenAI Security Project, [Top 10 for Agentic Applications for 2026](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/)
- Beurer-Kellner et al., [Design Patterns for Securing LLM Agents against Prompt Injections](https://arxiv.org/abs/2506.08837) (2025); Debenedetti et al., [Defeating Prompt Injections by Design (CaMeL)](https://arxiv.org/abs/2503.18813) (2025)
- [12-guardrails-and-safety/03](../12-guardrails-and-safety/03-secure-agent-design.md): secure agent design

## Check yourself

1. State the lethal trifecta and the Rule of Two. What does the Rule of Two add?
2. An agent reads support emails, looks up customer records and can issue refunds. Which properties does it have, and how would you redesign it?
3. Explain how taint tracking stops an injected email address from becoming a recipient even if the model is fooled.
4. Why is default-deny network egress one of the highest-value controls?
5. What is an MCP rug pull, and how do you defend against it?
6. Pick three OWASP agentic risks and give a concrete mitigation for each in a system you know.
