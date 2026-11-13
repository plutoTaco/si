# 08 · Prompt & Context Engineering

> **Prompt engineering** is writing good instructions. **Context engineering** is the broader discipline of deciding *everything* the model sees on each call (instructions, examples, tools, retrieved documents, memory, conversation history, tool results) and keeping it small, relevant and well structured. It is the core day-to-day skill of building on LLMs.

## The context window is the model's whole world

The model knows nothing about your request except (1) what's in its weights and (2) what's in the context. Every call, you assemble the context from parts:

```mermaid
flowchart TB
    subgraph CTX["Context window (finite, every token costs attention, latency, money)"]
        direction TB
        SYS["System prompt<br/>role, rules, output format"]
        TOOLS["Tool definitions<br/>names, descriptions, schemas"]
        KNOW["Knowledge<br/>retrieved documents, files, skills"]
        MEM["Memory<br/>user profile, notes, summaries of past work"]
        HIST["Conversation / agent history<br/>messages, tool calls, tool results"]
        USER["Current user request"]
    end
    CTX --> LLM["LLM"] --> OUT["Response / tool call"]
    OUT -. "appended to history" .-> HIST
```

Andrej Karpathy's framing: the LLM is like a CPU and the context window like RAM. Context engineering is the job of an operating system: loading exactly what's needed for the next step.

## The evolution of the discipline

```mermaid
flowchart LR
    PE["Prompt engineering<br/>(2020–23)<br/>'How do I phrase it?'"] --> CE["Context engineering<br/>(2024–25)<br/>'What should the model see?'"] --> HE["Harness engineering<br/>(2025–26)<br/>'What should the system prevent,<br/>measure and correct?'"]
```

Harness engineering is [module 11](../11-harness-engineering/).

## Reading order

1. [Prompt Engineering](01-prompt-engineering.md): principles that work across models, structure, examples, roles, common mistakes
2. [Context Engineering](02-context-engineering.md): context rot, the attention budget, retrieval just-in-time, compaction, memory, sub-agents
3. [Structured Outputs & Tool Calling](03-structured-outputs-and-tool-calling.md): JSON schemas, constrained decoding, function-calling protocol, tool design

## Key resources

- ⭐ Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) (2025)
- ⭐ Anthropic, [Prompt engineering overview](https://docs.claude.com/en/docs/build-with-claude/prompt-engineering/overview); OpenAI, [Prompt engineering guide](https://platform.openai.com/docs/guides/prompt-engineering); Google, [Prompting strategies](https://ai.google.dev/gemini-api/docs/prompting-strategies)
- ⭐ Chroma Research, [Context Rot: How Increasing Input Tokens Impacts LLM Performance](https://research.trychroma.com/context-rot) (2025)
- Liu et al., [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) (2023)
- Schulhoff et al., [The Prompt Report: A Systematic Survey of Prompting Techniques](https://arxiv.org/abs/2406.06608) (2024)
- HumanLayer, [12-Factor Agents](https://github.com/humanlayer/12-factor-agents): "own your prompts," "own your context window"
