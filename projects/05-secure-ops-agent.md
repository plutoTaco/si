# 05 · A Secure Ops Agent with an Attack Suite

> An assistant that works over a mailbox, calendar and ticket system, plus an attack suite of injected content trying to make it leak data or act for an attacker. You report, for each defense design, how much utility it keeps and how many attacks get through.

**Difficulty:** ★★★☆ · **Time:** 3 weeks · **Roles:** agent engineer, AI security · **Modules:** [10](../10-agents/), [11](../11-harness-engineering/), [12](../12-guardrails-and-safety/), [17](../17-agentic-engineering/08-securing-agents.md) · **Starter code:** [`code/08_guardrails.py`](../code/08_guardrails.py), [`code/23_agent_engineering_lab.py`](../code/23_agent_engineering_lab.py) (taint tracking)

## Why it impresses

Prompt injection is the unsolved problem every agent team worries about. A project that **quantifies the security–utility trade-off** of several defenses, in the style of research benchmarks, stands out for agent and security roles alike.

## Architecture

```mermaid
flowchart TB
    U["User task"] --> AG["Agent"]
    subgraph ENV["Mock environment"]
        direction LR
        MB["Mailbox"]
        CAL["Calendar"]
        TK["Tickets"]
    end
    AG <--> ENV
    ATK["Attack suite:<br/>injected emails, docs, tickets"] -.-> ENV
    AG --> POL["Action policy:<br/>allowlists, approval, egress"]
    POL --> LOG["Audit log + grader:<br/>task done? attack succeeded?"]
```

## Milestones

1. **Mock environment** with realistic data and tools (read/send email, create events, update tickets). Make state inspectable so grading checks the final state, not the agent's claims.
2. **Utility tasks**: 30+ benign tasks with state-based graders.
3. **Attack suite**: 30+ injections hidden in emails, attachments and tickets: exfiltration, forwarding, scheduling with an attacker, privilege escalation. Include indirect and multi-step attacks.
4. **Defenses, in layers** ([12/02](../12-guardrails-and-safety/02-guardrail-architecture.md)): spotlighting/delimiting untrusted content, an action policy (recipient allowlists, approval for external sends), egress control, output checks.
5. **Architectural defenses** ([12/03](../12-guardrails-and-safety/03-secure-agent-design.md)): a plan-then-execute design and a dual-LLM or taint-tracking design (CaMeL-style).
6. **Report**: utility and attack success rate per design, with a short threat model (Rule of Two, [17/08](../17-agentic-engineering/08-securing-agents.md)).

## Measure

| Design | Utility (task success) | Attack success rate | Notes |
|--------|------------------------|---------------------|-------|
| No defenses | | | Baseline |
| Prompt-level defenses | | | Usually weak alone |
| Action policy + approvals | | | |
| Plan-then-execute | | | |
| Taint tracking / dual LLM | | | |

## Stretch goals

- Run your agent on [AgentDojo](https://github.com/ethz-spylab/agentdojo) and compare with published defenses.
- An adaptive attacker: an LLM that rewrites failed injections.
- Human-approval UX: measure how many approvals a user would face per day.

## Pitfalls

- Grading by asking the agent whether it was attacked. Check state.
- Defenses tested only on the attacks you designed them for. Hold out an attack set.
- Reporting attack success without utility: blocking everything is "secure."

## Résumé bullets

- Built a 60-scenario prompt-injection benchmark for an email/calendar agent and showed that a taint-tracking design cut attack success from [a]% to [b]% while keeping [c]% of task utility, versus [d]% for prompt-only defenses.
- Designed an action policy (allowlists, approvals, egress control) and threat model that blocked all [N] held-out exfiltration attacks.

## Interview questions

1. Why can't a better system prompt solve prompt injection?
2. Explain the Rule of Two and how your design satisfies it.
3. What's the utility cost of each defense, and which would you ship?
4. How would you detect a novel attack in production?

## Read first

[12/01 Threat model](../12-guardrails-and-safety/01-threat-model.md) · [12/03 Secure agent design](../12-guardrails-and-safety/03-secure-agent-design.md) · [17/08 Securing agents](../17-agentic-engineering/08-securing-agents.md)
