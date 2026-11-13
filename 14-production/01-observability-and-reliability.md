# Observability & Reliability

## 1. Traces: the unit of LLM observability

A single user request may involve retrieval, several model calls, tool calls, sub-agents and guardrail checks. Log it as a **trace** of nested **spans**:

```mermaid
flowchart TB
    T["trace: support_request (4.8 s, $0.031, outcome=resolved)"]
    T --> S1["span: input_guardrail (40 ms, pass)"]
    T --> S2["span: retrieve (180 ms, 12 chunks, top score 0.81)"]
    T --> S3["span: llm.chat turn 1 (1.9 s, model=X, in=6.2K, cached=5.1K, out=310, stop=tool_use)"]
    T --> S4["span: tool.get_order (220 ms, ok)"]
    T --> S5["span: llm.chat turn 2 (2.2 s, in=6.9K, out=420, stop=end_turn)"]
    T --> S6["span: output_guardrail (60 ms, pass)"]
    T --> S7["event: user_feedback (thumbs_up)"]
```

**What to record per LLM span:** model and version, prompt template ID and version, parameters (temperature, effort/thinking budget, max tokens), input/output/cached/thinking token counts, latency (TTFT and total), stop reason, cost, errors and retries, tool calls with arguments and results, and the full prompt and response (subject to privacy policy).

**Standards:** the OpenTelemetry [GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) define span names and attributes (`gen_ai.request.model`, `gen_ai.usage.input_tokens`, ...), so traces can flow into any backend. Model provider SDKs and agent frameworks increasingly emit them.

**Platforms:** Langfuse, LangSmith, Braintrust, Arize Phoenix, W&B Weave, Helicone, Datadog/Grafana LLM observability, and others. Most combine tracing, datasets, evals and prompt management.

**Privacy:** traces contain user data. Redact PII, restrict access, set retention limits, honor deletion requests, and don't log secrets.

## 2. What to monitor

| Category | Metrics |
|----------|---------|
| Quality | Online judge pass rates per criterion, user feedback, task success, escalation rate, regeneration/edit rate |
| Latency | TTFT p50/p95/p99, total latency, agent wall-clock time |
| Cost | $ per request, per task, per user, per tenant; tokens by type (input, cached, output, thinking) |
| Reliability | Error rates by type (rate limit, timeout, 5xx, refusals, truncation from max_tokens, invalid JSON), retry counts, fallback activations |
| Safety | Guardrail trigger rates, blocked actions, injection detections, permission denials |
| Usage | Requests by feature, model, route; context length distributions; cache hit rate |
| Drift | Changes in input distribution (topics, languages, lengths), in output length, refusal rate |

Alert on **changes**, not just thresholds: a sudden rise in refusals or output length after a provider model update is a classic incident.

## 3. Reliability patterns

```mermaid
flowchart LR
    REQ["Request"] --> TO["Timeout +<br/>retry with exponential<br/>backoff & jitter<br/>(429, 5xx, network)"]
    TO --> CB{"Circuit breaker:<br/>provider healthy?"}
    CB -- yes --> PRIMARY["Primary model"]
    CB -- no --> FB["Fallback model / provider"]
    PRIMARY -->|"invalid output"| REPAIR["Validate → repair / re-ask once"]
    FB --> REPAIR
    REPAIR -->|"still failing"| DEGRADE["Graceful degradation<br/>(cached answer, simpler flow,<br/>handoff to human)"]
    REPAIR --> OK["Response"]
```

| Pattern | Notes |
|---------|-------|
| Timeouts | Set per call; long reasoning calls need long timeouts or streaming |
| Retries | Only for retryable errors (429, 5xx, timeouts); honor `retry-after`; cap attempts; make tool side-effects idempotent before retrying agent steps |
| Fallbacks | Alternate model/provider; test fallbacks with your eval suite, since prompts don't transfer perfectly |
| Output validation | Schema-check every structured output; one repair attempt, then fail clearly |
| Truncation handling | Check the stop reason; `max_tokens` means incomplete output |
| Rate-limit management | Client-side token buckets, queues, priority lanes, batch APIs for offline work |
| Idempotency | Request IDs for tool actions so retries don't double-send emails or payments |
| Graceful degradation | A degraded but safe experience beats an error page |

## 4. Versioning and change management

Everything that changes behavior must be versioned and tied to traces:
- **Prompts** (templates, few-shot examples, tool descriptions): in git or a prompt registry
- **Model IDs**: pin exact versions/snapshots; track provider deprecation schedules
- **Retrieval config**: embedding model, chunking, index version
- **Guardrail policies** and **harness config** (permissions, budgets)

**Rollouts:**
1. Offline evals pass in CI
2. **Shadow** traffic (new version runs on real inputs, results not shown) or internal dogfooding
3. **Canary** (small % of traffic) with online metrics compared to control
4. Gradual ramp behind a feature flag, with instant rollback

**Model upgrades** are migrations: re-run evals, re-tune prompts (newer models often need *less* prescriptive prompting), re-check cost (token usage and pricing change), and watch online metrics closely after the switch.

## 5. Incident response for AI systems

Typical incidents: quality regression after a provider update; prompt-injection exploit; data leak through retrieval; cost spike from a loop or abuse; harmful output going viral.

Runbook essentials:
- **Kill switches**: per feature, per tool (e.g., disable `send_email`), per model route
- **Trace search**: find all affected sessions quickly
- **Rollback**: previous prompt/model/config in one step
- **Post-incident**: add the failing cases to eval and red-team suites; fix at the harness/guardrail level, not just the prompt

## Key resources

- ⭐ OpenTelemetry, [GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
- ⭐ Chip Huyen, [Building A Generative AI Platform](https://huyenchip.com/2024/07/25/genai-platform.html) (2024)
- Applied LLMs, [What We've Learned From A Year of Building with LLMs](https://applied-llms.org/) (2024)
- Google, [Site Reliability Engineering book](https://sre.google/books/): SLOs, incident response fundamentals
- Langfuse / LangSmith / Braintrust / Phoenix documentation on tracing and online evals

## Check yourself

1. What should be recorded on every LLM span, and why the prompt version in particular?
2. Which errors should be retried, and what must be true of tools before you retry an agent step?
3. Describe a safe rollout plan for switching to a new model version.
4. Your refusal rate doubled overnight with no deploy on your side. What happened, and what do you do?
5. Design kill switches for an email-sending agent.
