# Context Engineering

> "The smallest possible set of high-signal tokens that maximize the likelihood of some desired outcome." (Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), 2025)

## 1. Context is a finite resource, even with a big window

A 1M-token window does not mean 1M tokens of *reliable attention*. Every token you add:
- **Dilutes attention.** Attention weights are a softmax over all tokens; more tokens means less weight available for each relevant one.
- **Adds latency and cost**, since prefill grows with context and decode reads the whole KV cache.
- **Adds distraction**, especially content that is similar to the relevant information but wrong.

### Evidence

- **Lost in the middle** ([Liu et al., 2023](https://arxiv.org/abs/2307.03172)): retrieval accuracy was highest for information at the start or end of the context and dropped in the middle (a U-shaped curve).
- **Context rot** ([Chroma, 2025](https://research.trychroma.com/context-rot)): across 18 models, performance degraded as input length grew, even on simple tasks, and well before the window limit. Semantically similar distractors made it worse. Near-perfect needle-in-a-haystack scores did not predict real long-context reliability.
- **Effective vs. advertised context**: benchmarks like RULER ([Hsieh et al., 2024](https://arxiv.org/abs/2404.06654)) found many models' effective context was far shorter than claimed.

```mermaid
xychart-beta
    title "Schematic: task accuracy vs. context length"
    x-axis "input tokens" ["1K", "8K", "32K", "64K", "128K", "256K"]
    y-axis "accuracy" 0 --> 100
    line [95, 93, 88, 80, 70, 60]
```

## 2. How long contexts fail

| Failure | What happens | Example |
|---------|--------------|---------|
| **Poisoning** | A hallucination or error enters the context and gets referenced repeatedly | Agent "remembers" a wrong file path and keeps using it |
| **Distraction** | Accumulated history drowns out the task; the model repeats past actions instead of planning | Long agent runs drifting |
| **Confusion** | Irrelevant content (e.g., 80 tool definitions) degrades choices | Wrong tool selected |
| **Clash** | Contradictory information from different turns or sources | Old requirements vs. new ones |

(Taxonomy adapted from Drew Breunig, ["How Long Contexts Fail"](https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html), 2025.)

## 3. The four strategies: write, select, compress, isolate

```mermaid
flowchart TB
    subgraph W["WRITE: save outside the window"]
        w1["Scratchpads / notes files<br/>(NOTES.md, todo lists)"]
        w2["Long-term memory stores"]
    end
    subgraph S["SELECT: pull in only what's needed"]
        s1["Retrieval (RAG), just-in-time file reads"]
        s2["Tool selection / tool search"]
        s3["Progressive disclosure (skills)"]
    end
    subgraph C["COMPRESS: keep the signal, drop the bulk"]
        c1["Summarize / compact history"]
        c2["Clear stale tool results"]
        c3["Trim, dedupe, structure"]
    end
    subgraph I["ISOLATE: split across contexts"]
        i1["Sub-agents with clean windows"]
        i2["Sandboxed state (files, code env)"]
    end
```

(Framing from LangChain, ["Context Engineering for Agents"](https://blog.langchain.com/context-engineering-for-agents/), 2025.)

### Write
- Agents keep **structured notes** outside the window (a progress file, a todo list, a decisions log) and re-read them when needed. This persists state across compaction and across sessions ([11-harness-engineering/03](../11-harness-engineering/03-long-running-agents.md)).
- **Memory** systems store user preferences and facts for future sessions ([10-agents/03](../10-agents/03-memory.md)).

### Select
- **Just-in-time retrieval**: rather than stuffing everything up front, give the agent lightweight references (file paths, URLs, IDs) and tools to load content when needed, the way a person uses a file system. Coding agents navigate repos with `ls`, `grep` and file reads instead of loading the whole codebase.
- **Hybrid**: load a small amount of critical context up front (e.g., a project instruction file such as `AGENTS.md`), retrieve the rest on demand.
- **Tool selection**: don't expose 200 tools at once; retrieve relevant tools, group them, or defer loading their full schemas until needed.
- **Progressive disclosure**: Agent Skills load only each skill's name and description at startup; full instructions and reference files load only when the skill is relevant ([agentskills.io](https://agentskills.io/)).

### Compress
- **Compaction**: when the conversation nears the limit, summarize it (decisions, open issues, current state, key file paths) and restart with the summary plus recent turns.
- **Tool-result clearing**: once a tool result has been used, replace it with a stub. Old raw outputs are the lowest-value tokens in an agent's context.
- **Return concise tool outputs** in the first place: paginate, filter, truncate, summarize ([03-structured-outputs-and-tool-calling](03-structured-outputs-and-tool-calling.md)).

### Isolate
- **Sub-agents** explore in their own clean context window (searching, reading many files) and return only a condensed result, often 1–2K tokens distilled from tens of thousands ([Anthropic multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system), 2025).
- **Sandboxes**: keep large artifacts (datasets, images, logs) in a code environment and let the model inspect them with code instead of reading them into context.

## 4. A context budget

Think in budgets, like memory in an embedded system:

| Section | Example budget (200K window agent) | Notes |
|---------|-----------------------------------|-------|
| System prompt + rules | 2–5K | Stable → cache-friendly prefix |
| Tool definitions | 2–15K | Load on demand when there are many |
| Project/skill instructions | 1–10K | Progressive disclosure |
| Retrieved knowledge | 5–30K | Rerank and trim |
| Working history | Grows | Compact around 60–80% of the window |
| Headroom for output + thinking | 10–64K | Reasoning models need room |

## 5. Ordering for cache hits and attention

```
[ static system prompt ][ tool definitions ][ static docs/skills ][ conversation history … ][ newest message ]
 ←──────────────── stable prefix: cached, cheap, fast ───────────────→ ←──── changes every turn ────→
```

- Stable content first maximizes **prefix-cache** hits (much cheaper and faster on APIs and engines; [07-inference/01](../07-inference/01-kv-cache-and-attention-kernels.md)).
- Don't inject timestamps or random IDs at the top of the prompt; that breaks the cache every call.
- Prefer appending over editing earlier context, so the prefix stays identical.

## 6. Checklist

- [ ] Can I explain why every section of the context is there?
- [ ] Is anything stale, duplicated or contradictory?
- [ ] Are tool outputs concise and relevant?
- [ ] Is there a compaction strategy for long runs, and does it preserve decisions and open issues?
- [ ] Are large explorations isolated in sub-agents?
- [ ] Is the prefix stable for caching?
- [ ] Have I measured quality at the context lengths I actually use?

## Key resources

- ⭐ Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) (2025)
- ⭐ Chroma, [Context Rot](https://research.trychroma.com/context-rot) (2025)
- ⭐ Liu et al., [Lost in the Middle](https://arxiv.org/abs/2307.03172) (2023)
- LangChain, [Context Engineering for Agents](https://blog.langchain.com/context-engineering-for-agents/) (2025)
- Drew Breunig, [How Long Contexts Fail](https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html) (2025)
- Manus, [Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) (2025): KV-cache-aware design, file system as memory

## Check yourself

1. Why does performance degrade with context length even when the needle is findable?
2. Name the four context failure modes and a fix for each.
3. Explain write / select / compress / isolate with one agent example each.
4. What should a compaction summary preserve, and what can it drop?
5. Why does putting a timestamp at the start of a system prompt increase cost?
