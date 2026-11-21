# 11 · Harness Engineering

> **Agent = Model + Harness.** The *harness* is everything in an agent except the model: the loop, the instructions, the tools, the context management, the permissions and sandbox, the feedback checks, the memory, and the observability. Two products using the *same* model can differ enormously in reliability because of their harnesses. By 2026, building harnesses had become a discipline of its own.

## Where the term comes from

```mermaid
flowchart LR
    PE["Prompt engineering<br/>What do I say?"] --> CE["Context engineering<br/>What does the model see?"] --> HE["Harness engineering<br/>What does the system enable, prevent,<br/>measure and correct?"]
```

- **"Harness"** has long meant the scaffolding that runs a model on a task (evaluation harnesses, agent harnesses such as the one behind Claude Code, exposed as the Claude Agent SDK).
- Anthropic's [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) (Nov 2025) described harness patterns for agents that work across many context windows.
- OpenAI's [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/) (Feb 2026) described a team shipping a product of over a million lines of code with no manually written code. The engineers' job became designing the environment, constraints and feedback loops that let agents do reliable work.
- Birgitta Böckeler's [Harness engineering for coding agent users](https://martinfowler.com/articles/harness-engineering.html) (martinfowler.com, 2026) gave the vocabulary of **guides** (feedforward controls) and **sensors** (feedback controls), each either **computational** (deterministic) or **inferential** (AI-based).
- Practitioners such as Mitchell Hashimoto describe the core habit: **every time the agent makes a mistake, engineer a permanent fix into its environment** (a rule, a tool, a check, a doc) so that class of mistake doesn't recur.

## The harness, drawn

```mermaid
flowchart TB
    USER["User / trigger<br/>(chat, CLI, CI, schedule)"]

    subgraph HARNESS["HARNESS"]
        direction TB
        LOOP["Agent loop<br/>turns, stop conditions, budgets"]
        subgraph GUIDES["Guides (feedforward)"]
            SP["System prompt"]
            INS["Instruction files<br/>AGENTS.md / CLAUDE.md"]
            SK["Skills, docs, examples, plans"]
        end
        subgraph CTXM["Context manager"]
            ASM["Assemble prompt<br/>(cache-friendly order)"]
            CMP["Compaction, tool-result clearing"]
            MEMO["Memory & progress files"]
        end
        subgraph TOOLS["Tool layer"]
            REG["Tool registry + schemas"]
            PERM["Permission policy<br/>allow / ask / deny"]
            HOOK["Hooks<br/>pre/post tool use, on stop"]
            SBX["Sandbox<br/>fs + network isolation"]
            SUB["Sub-agents"]
        end
        subgraph SENSORS["Sensors (feedback)"]
            COMP["Computational<br/>tests, linters, type checks, builds"]
            INF["Inferential<br/>AI review, judges"]
        end
        OBS["Observability<br/>traces, cost, metrics"]
    end

    USER --> LOOP
    LOOP <--> MODEL["MODEL"]
    GUIDES --> ASM
    ASM --> LOOP
    LOOP --> REG --> PERM --> HOOK --> SBX
    SBX --> ENV["Environment<br/>repo, shell, browser, APIs"]
    ENV --> SENSORS
    SENSORS --> LOOP
    LOOP --> OBS
    HUMAN["Human<br/>steers the harness"] -.-> GUIDES
    HUMAN -.-> SENSORS
    HUMAN -.-> PERM
```

## Why the harness matters as much as the model

- **Reliability compounds** over many steps ([10-agents](../10-agents/)). Sensors that catch errors early turn a 60%-reliable agent into a 95%-reliable one.
- **Safety lives in the harness**: permissions, sandboxing and approvals are enforced by deterministic code, not by asking the model nicely.
- **Cost and latency** are dominated by context management (cache hits, compaction, tool-output size).
- **Models change every few months; harnesses accumulate knowledge.** Every guide and sensor you add encodes a lesson that survives a model upgrade.

## Reading order

1. [Anatomy of a Harness](01-anatomy-of-a-harness.md): every component, what it does, and design choices
2. [Guides & Sensors](02-guides-and-sensors.md): feedforward and feedback controls; computational vs inferential; lessons from agent-first teams
3. [Long-Running Agents](03-long-running-agents.md): working across context windows and sessions; initializer/worker pattern; progress files; resumability
4. [Build a Harness from Scratch](04-build-a-harness.md): a walkthrough of [`code/07_agent_harness.py`](../code/07_agent_harness.py)

The harness is one part of agentic engineering. [17-agentic-engineering](../17-agentic-engineering/) puts it in context: the raw loop it wraps ([17/02](../17-agentic-engineering/02-the-agent-loop-from-scratch.md)), reliability and durable execution ([17/06](../17-agentic-engineering/06-reliability-and-durable-execution.md)), evals and security for agents, and the practice of engineering with coding agents ([17/09](../17-agentic-engineering/09-agentic-coding.md)).

## Must-read

- ⭐ OpenAI (Lopopolo), [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/) (2026)
- ⭐ Böckeler, [Harness engineering for coding agent users](https://martinfowler.com/articles/harness-engineering.html) (martinfowler.com, 2026) and [Maintainability sensors for coding agents](https://martinfowler.com/articles/sensors-for-coding-agents.html)
- ⭐ Anthropic, [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) (2025)
- ⭐ Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) (2025)
- Anthropic, [Claude Code: best practices for agentic coding](https://www.anthropic.com/engineering/claude-code-best-practices) (2025)
- Anthropic, [Claude Agent SDK overview](https://docs.claude.com/en/api/agent-sdk/overview): a production harness as a library (tools, hooks, permissions, sub-agents, compaction)
- HumanLayer, [12-Factor Agents](https://github.com/humanlayer/12-factor-agents)
- Yang et al., [SWE-agent: Agent-Computer Interfaces](https://arxiv.org/abs/2405.15793) (2024): the harness interface design changes results dramatically
