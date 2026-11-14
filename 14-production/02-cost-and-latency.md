# Cost & Latency

## 1. Anatomy of latency

```mermaid
flowchart LR
    N["Network +<br/>gateway"] --> Q["Queueing<br/>(rate limits,<br/>server load)"] --> PF["Prefill<br/>∝ uncached input tokens<br/>→ TTFT"] --> TH["Thinking tokens<br/>(reasoning models)"] --> DC["Decode<br/>output tokens × TPOT"] --> PP["Post-processing<br/>guardrails, parsing"]
```

```math
\text{latency} \approx \text{network} + \text{queue} + \underbrace{\text{prefill}(\text{uncached input})}_{\text{TTFT}} + (\text{thinking} + \text{output tokens}) \times \text{TPOT} + \text{post}
```

For agents, multiply by the number of sequential turns, plus tool execution time.

**Output tokens dominate** for most chat responses: at ~50 tokens/s, a 1,000-token answer takes 20 s regardless of how fast prefill is. Reasoning models add thinking tokens on top.

## 2. Anatomy of cost

```math
\text{cost per task} = \sum_{\text{calls}} \Big(\text{uncached in} \times p_{in} + \text{cache writes} \times p_{cw} + \text{cache reads} \times p_{cr} + (\text{thinking} + \text{out}) \times p_{out}\Big) + \text{tools, retrieval, infra}
```

- Output tokens typically cost **4–5×** input tokens; cached input reads are typically a **small fraction** (often ~10%) of the uncached input price. Check your provider's current pricing.
- Agents resend the growing context every turn, so input tokens (and therefore **caching**) dominate agent cost.
- Measure **cost per successful task**, including retries and failures.

## 3. Levers, roughly in order of "free wins first"

| Lever | Saves | Trade-off |
|-------|-------|-----------|
| **Prompt caching** (stable prefix: tools → system → docs → history) | Large input cost and TTFT reductions, especially for agents and RAG over fixed docs | Requires prompt-order discipline; no timestamps or random IDs at the top |
| **Trim context** (fewer/shorter tool definitions, compact tool outputs, rerank and send fewer chunks, compaction) | Input cost, latency, often *quality* | Engineering effort |
| **Control output length** (instructions, `max_tokens`, structured outputs, no preamble) | Output cost and latency | Risk of truncation; check stop reasons |
| **Batch API** for offline work | Typically ~50% discount | Results within hours, not seconds |
| **Right-size reasoning** (effort/thinking settings per route) | Thinking tokens, latency | Measure quality per route |
| **Model routing / cascades** (small model for easy traffic) | Large cost savings | Needs a router and per-route evals; caches are per model |
| **Streaming** | *Perceived* latency (first words appear fast) | Harder to post-process and moderate |
| **Parallelize** independent calls (retrieval + classification, parallel tool calls, sub-agents) | Wall-clock time | More total tokens for sub-agents |
| **Response / semantic caching** | Repeat questions cost ~0 | Semantic caches can return wrong answers for subtly different questions; scope by user/tenant to avoid leaks |
| **Speculative execution / prefetch** | Latency (start likely next steps early) | Wasted work when wrong |
| **Fine-tune / [distill](../05-training/08-knowledge-distillation.md) a small model** for a high-volume narrow task | Large cost and latency reduction at scale | Data, training and maintenance overhead |
| **Self-host open models** at high, steady volume | Can beat API prices at high utilization | Ops burden; utilization is everything ([07-inference/04](../07-inference/04-serving-systems.md), [04-foundation-models/04](../04-foundation-models/04-open-vs-closed-models.md)) |

Always validate a lever against your eval suite: many "savings" quietly cost quality.

## 4. Budgets and abuse controls

- Per-user and per-tenant **token/cost quotas** (daily, monthly)
- Per-task **agent budgets** (turns, tokens, tool calls, wall-clock)
- Max input size and max file size
- Alerts on cost anomalies (a single user or loop burning thousands of dollars)
- Rate limits per API key; CAPTCHA/abuse detection for public endpoints

## 5. A worked example

A support agent averages 6 model turns per conversation, with a 12K-token stable prefix (system prompt, tools, policies), 3K tokens of growing history per turn on average, and 400 output tokens per turn. Use illustrative prices of input \$3/M, output \$15/M, cache read \$0.30/M, and ignore cache-write premiums for simplicity:

| | Without caching | With prefix caching |
|---|---|---|
| Input per conversation | 6 × 15K = 90K × \$3/M = \$0.27 | 6 × 12K cached × \$0.30/M + 6 × 3K × \$3/M = \$0.0216 + \$0.054 = \$0.076 |
| Output | 6 × 400 = 2.4K × \$15/M = \$0.036 | \$0.036 |
| **Total** | **≈ \$0.31** | **≈ \$0.11** (≈ 64% cheaper) |

Routing the 50% of conversations that are simple FAQs to a model ~5× cheaper would cut the total by roughly another 40%. Plug in your provider's real prices and your measured token counts.

## Key resources

- ⭐ Provider documentation on prompt caching, batch processing, and pricing (Anthropic, OpenAI, Google)
- ⭐ Chip Huyen, *AI Engineering* (2025), ch. 9: inference optimization
- Applied LLMs, [What We've Learned From A Year of Building with LLMs](https://applied-llms.org/)
- Chen et al., [FrugalGPT: How to Use LLMs While Reducing Cost and Improving Performance](https://arxiv.org/abs/2305.05176) (2023): cascades and routing
- Ong et al., [RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665) (2024)

## Check yourself

1. Why do output tokens usually dominate chat latency, while input tokens dominate agent cost?
2. Rank five cost levers from least to most engineering effort.
3. What breaks prompt caching, and how do you detect it in production?
4. What are the risks of a semantic cache in a multi-tenant app?
5. Redo the worked example with your own model's prices and a 20K-token prefix.
