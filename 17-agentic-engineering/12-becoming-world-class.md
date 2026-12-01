# Becoming a World-Class Agentic Engineer

> World-class agentic engineers aren't defined by knowing every framework. They reliably turn vague, valuable tasks into agents (or agent-assisted work) that succeed, stay safe, cost what they should, and keep improving, and they can explain why. This chapter turns the module into a skills matrix, a 12-week roadmap, a ladder of ten projects, and the habits that compound.

## 1. The skill map

```mermaid
flowchart LR
    W["World-class agentic engineer"]
    W --> F["Foundations<br/>LLM mechanics, tokens, sampling,<br/>reasoning models, the API (modules 02-07; ch. 02)"]
    W --> D["Design<br/>tools and ACI, context, architecture,<br/>autonomy level (03-05)"]
    W --> R["Reliability<br/>verification, retries, idempotency,<br/>durable state, budgets (06)"]
    W --> E["Evaluation<br/>graders, pass^k, error analysis,<br/>CI gates (07)"]
    W --> S["Security<br/>injection, Rule of Two, sandboxing,<br/>least agency (08)"]
    W --> P["Practice<br/>shipping with coding agents,<br/>review, team process (09)"]
    W --> O["Operations<br/>tracing, cost, rollouts,<br/>model upgrades (06, 14)"]
    W --> X["Frontier<br/>agentic RL, environments,<br/>protocols (10, 11)"]
    W --> J["Judgment<br/>when not to build an agent,<br/>where humans stay in the loop"]
```

## 2. Skills matrix

Use this to find your level honestly; each row has observable behavior, not knowledge alone.

| Area | Getting started | Solid | Advanced | World-class |
|------|-----------------|-------|----------|-------------|
| **Agent loop** | Uses a framework's example | Writes a loop with tools, errors and budgets from scratch | Chooses between manual loop, SDK, framework and managed platform with clear reasons | Designs harnesses others build on; spots protocol-level bugs from a trace |
| **Tools** | Wraps API endpoints | Designs task-shaped tools with good descriptions and errors | Evaluates and iterates tools on transcripts; uses tool search, code-as-action | Ships MCP servers and tool sets that measurably raise success across models |
| **Context** | Stuffs everything in | Budgets context; uses caching | Compaction, clearing, note-taking, sub-agent isolation tuned per task | Designs long-horizon systems that stay coherent across many windows |
| **Architecture** | Builds multi-agent systems for everything | Picks workflow vs agent correctly | Mixes graphs, agents and parallelism; designs HITL | Knows when *not* to use an agent and can prove it with evals |
| **Reliability** | Retries on error | Classifies errors; idempotent side effects; budgets | Durable execution; loop detection; graceful degradation | Runs agents with SLOs; postmortems that change the system |
| **Evaluation** | "It looked good" | A task suite with code-based graders | pass^k, state-based grading, simulated users, CIs, CI gates | Builds eval culture: suites grow from production failures every week |
| **Security** | Trusts tool output | Sandboxes, allow-lists, approvals | Rule of Two analysis, taint-style controls, red-team suites | Designs systems where a fooled model can't cause serious harm |
| **Agentic coding** | Accepts large diffs | Plans, tests, reviews; good `AGENTS.md` | Parallel agents, hooks and skills; measures impact | Raises a whole team's practice; codifies it |
| **Operations** | Logs to console | Traces with cost and latency | Dashboards, alerting, safe rollouts | Treats prompts, tools and models as versioned, tested deployables |
| **Frontier** | Reads announcements | Knows how agentic models are trained | Has built an RL environment or fine-tuned on trajectories | Contributes environments, benchmarks, protocols or research |

## 3. A 12-week roadmap

About 8–10 hours a week. Every week ends with something running.

| Week | Read | Build | Done when |
|-----:|------|-------|-----------|
| 1 | [01](01-what-is-agentic-engineering.md), [02](02-the-agent-loop-from-scratch.md) | Run `code/22` offline and `--live`; add a tool | You can explain every line of the loop |
| 2 | [03](03-tools-and-the-agent-computer-interface.md) | An MCP server for a real API you use, with 3 task-shaped tools | Another agent uses it successfully on 10 tasks |
| 3 | [05](05-context-memory-and-state.md) | Add caching, tool-result clearing and a notes file to your agent | Cost per task drops measurably; context stays under budget |
| 4 | [04](04-architectures-planning-and-multi-agent.md) | Parallel tool calls; then an orchestrator with 3 workers | You can show when the workers help and when they don't |
| 5 | [06](06-reliability-and-durable-execution.md) | Run `code/23`; add retries, idempotency keys, budgets, loop detection | A forced crash mid-run resumes without duplicating side effects |
| 6 | [07](07-evaluating-agents.md) | A 30-task eval suite with state-based graders, 5 trials each | You report pass@1, pass^5, cost per success with intervals |
| 7 | [07](07-evaluating-agents.md) | Error analysis on 50 transcripts; fix the top 2 failure types | pass^5 improves without hurting cost per success |
| 8 | [08](08-securing-agents.md) | Red-team your agent with injection in every input channel; apply the Rule of Two | Injection tasks pass in your regression suite |
| 9 | [09](09-agentic-coding.md) | Two weeks of real work with a coding agent: plans, tests, hooks, `AGENTS.md` | You have notes on what worked, with cycle-time data |
| 10 | [09](09-agentic-coding.md) | Parallel agents in worktrees; a custom skill and a hook for your team | Review, not typing, is your bottleneck |
| 11 | [10](10-training-agentic-models.md), [11](11-frameworks-protocols-and-platforms.md) | Port your agent to one framework or managed platform; compare with your own loop | A written build-vs-buy decision for your use case |
| 12 | This chapter | Capstone (below) | Published, with an eval report |

## 4. Ten projects, from tiny to capstone

For full résumé-grade specs (architecture, metrics, sample bullets, interview questions), see [projects/](../projects/), especially [04 coding-agent harness](../projects/04-coding-agent-harness.md), [05 secure ops agent](../projects/05-secure-ops-agent.md) and [10 LangGraph research agent](../projects/10-langgraph-research-agent.md).

1. **The raw loop.** A command-line agent with four tools, strict schemas, error handling and budgets. No framework.
2. **An MCP server** for something you use daily (calendar, notes, a database), designed with the principles in [03](03-tools-and-the-agent-computer-interface.md), with a tool eval.
3. **A research agent** that combines search, fetch and a vector index, cites sources, and refuses to answer beyond its evidence.
4. **A coding harness** that fixes failing tests in a toy repo, with sandboxing and a stop hook that runs the tests before "done."
5. **An eval suite** for one of the above: state-based graders, pass^k, CI gate, cost per success.
6. **A durable workflow agent** (for example, an expense-report processor) with human approval as a signal, idempotent actions and resume after crash.
7. **Orchestrator–workers research** comparing single-agent and multi-agent on 20 queries, with a cost/quality chart.
8. **Security**: a red-team suite for your agent and a taint-tracking guard like `code/23` part 6; show attacks blocked.
9. **A computer-use or browser agent** in a disposable VM with egress limits, doing one real multi-step web task end to end.
10. **Stretch: train.** Build a small environment with a verifier, collect trajectories, fine-tune a small open model (SFT, then RL if you can), and evaluate it against the base model on held-out tasks.

**Capstone:** pick a real problem at work or in a community you care about, and ship an agent for it with an eval report (tasks, graders, pass^k, cost per success, known failure modes), a threat model (Rule of Two analysis), and a postmortem of one real failure.

## 5. Habits that compound

- **Read traces every week**, successes and failures. Write down one surprising thing each time.
- **Grow evals from failures**: every bug becomes a task in the suite.
- **Re-run evals on every model release**, then delete scaffolding the new model doesn't need.
- **Keep a playbook**: prompts, tool patterns, skills, hooks that worked, with the evidence. (Willison calls this hoarding things you know how to do.)
- **Measure cost per successful task**, not per call.
- **Write short postmortems** for agent incidents: what happened, why the system allowed it, what changed.
- **Teach it.** Pairing, internal talks and written guides expose gaps in your own understanding fastest.

## 6. Showing your work

What hiring managers and collaborators look for:

- Working agents with **eval reports**, not demos. Show the numbers and the failure cases.
- **Design documents** explaining autonomy level, architecture, threat model and why simpler options were rejected.
- Open-source contributions: MCP servers, skills, eval tasks, bug fixes in agent frameworks.
- Writing: a blog post on a hard bug you found in a trace teaches readers more than a feature list.

Interview-style questions to practice:

1. Design an agent that handles refunds for an online store. Where are the approvals? How do you evaluate it?
2. Here is a transcript where the agent looped for 40 turns. What went wrong, and what would you change?
3. Our agent reads customer emails and can send replies. Do a security review.
4. pass@1 went up 3 points but users complain more. What might be happening?
5. When would you *not* use an agent for this task?

## 7. Staying current

The field changes every few months; keep a short list of high-signal sources:

- **Engineering blogs**: [Anthropic Engineering](https://www.anthropic.com/engineering/building-effective-agents), [Simon Willison](https://simonwillison.net/guides/agentic-engineering-patterns/), [LangChain](https://langchain-ai.github.io/langgraph/), [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus), [Cognition](https://cognition.ai/blog/dont-build-multi-agents), [Chip Huyen](https://huyenchip.com/2025/01/07/agents.html)
- **Measurement**: [METR](https://metr.org/blog/2026-11-20-q4-2026-capability-update/), benchmark leaderboards ([SWE-bench](https://www.swebench.com/), [Terminal-Bench](https://www.tbench.ai/))
- **Standards**: [MCP changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog), [OWASP GenAI](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/), [Agentic AI Foundation](https://www.linuxfoundation.org/press/linux-foundation-announces-the-formation-of-the-agentic-ai-foundation)
- **Talks**: the AI Engineer channel, Berkeley's [agents courses](https://llmagents-learning.org/), Sequoia's [AI Ascent](https://www.youtube.com/playlist?list=PLOhHNjZItNnOkkZThzULo1Ygg7JR6T3MG)
- **Courses**: [Hugging Face Agents Course](https://huggingface.co/learn/agents-course), Berkeley [LLM Agents](https://www.youtube.com/playlist?list=PLS01nW3RtgopsNLeM936V4TNSsvvVglLc) and [Advanced LLM Agents](https://www.youtube.com/playlist?list=PLS01nW3RtgorL3AW8REU9nGkzhvtn6Egn) MOOCs

## 8. Final checklist

You're operating at a high level when you can:

- [ ] Write an agent loop from memory and explain every stop reason and protocol rule.
- [ ] Design tools that another engineer's agent uses correctly on the first try.
- [ ] Choose an autonomy level and architecture, and justify it with evals and cost.
- [ ] Keep a long-running agent coherent across many context windows.
- [ ] Make a run survive a crash without repeating side effects.
- [ ] Build an eval suite that grades outcomes, reports pass^k with intervals, and gates releases.
- [ ] Perform a Rule-of-Two security review and design a system where a fooled model can't cause serious harm.
- [ ] Ship real software with coding agents at professional quality, faster, and show the data.
- [ ] Explain how agentic models are trained, and decide when fine-tuning is worth it.
- [ ] Say "this shouldn't be an agent" and be right.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Andrej Karpathy: From Vibe Coding to Agentic Engineering](https://www.youtube.com/watch?v=96jN2OCOfLs) | Sequoia Capital | 29:49 | Where the discipline is going |
| [Open Questions for AI Engineering: Simon Willison](https://www.youtube.com/watch?v=AjLVoAu-u-Q) | AI Engineer | 24:33 | An older talk whose open questions are still worth asking |
| [Agentic AI MOOC: LLM Agents Overview (Fall 2025)](https://www.youtube.com/watch?v=r1qZpYAmqmg) | Berkeley RDI | 1:58:21 | A full-length foundation lecture |

## Check yourself

1. Place yourself on the skills matrix. Which two cells would move you up fastest?
2. Which of the ten projects would best demonstrate your skills for the job you want next?
3. What will you read and measure every week from now on?
