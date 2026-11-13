# 14 · Production & LLMOps

> Shipping an LLM feature is the start, not the end. Production AI systems are non-deterministic, depend on external models that change, cost money per token, and fail in new ways. **LLMOps** is the discipline of running them reliably: observability, evaluation on live traffic, cost and latency control, safe rollouts and incident response.

## A production LLM application, end to end

```mermaid
flowchart TB
    U["Users / clients"] --> GW["API gateway<br/>auth · quotas · rate limits"]
    GW --> APP["Application / agent harness"]
    APP --> GR["Guardrails<br/>(input/output rails)"]
    APP --> CACHE[("Caches<br/>prompt-prefix (provider) ·<br/>response / semantic cache")]
    APP --> ROUTER["Model router<br/>task → model tier · fallbacks"]
    ROUTER --> P1["Provider A / model X"]
    ROUTER --> P2["Provider B / model Y"]
    ROUTER --> P3["Self-hosted model (vLLM/SGLang)"]
    APP --> RAG["Retrieval / tools / MCP servers"]
    APP --> OBS["Observability<br/>traces · metrics · logs · costs"]
    OBS --> EVAL["Online evals · dashboards · alerts"]
    EVAL --> DS[("Eval datasets<br/>from production failures")]
    DS --> CI["Offline evals in CI"]
    CI --> APP
    REG[("Prompt & config registry<br/>versioned")] --> APP
```

## What's different from traditional services

| Traditional service | LLM service |
|---------------------|-------------|
| Deterministic outputs | Stochastic outputs; "correct" is fuzzy |
| Errors are exceptions | Errors are plausible-looking wrong answers |
| Cost per request ≈ fixed | Cost varies 100× with input/output/thinking length |
| Dependencies change on your schedule | Provider models are updated, deprecated, rate-limited |
| Unit tests define correctness | Eval suites + monitoring define correctness |
| Latency in ms | Latency in seconds to minutes (agents) |

## Reading order

1. [Observability & Reliability](01-observability-and-reliability.md): tracing, what to log, online monitoring, retries, fallbacks, versioning, rollouts, incident response
2. [Cost & Latency](02-cost-and-latency.md): the anatomy of latency, cost per task, and every lever (caching, routing, batching, effort, output control, distillation)

## Key resources

- ⭐ Chip Huyen, *AI Engineering* (O'Reilly, 2025), ch. 9–10 and her blog post [Building A Generative AI Platform](https://huyenchip.com/2024/07/25/genai-platform.html)
- ⭐ OpenTelemetry, [Semantic conventions for generative AI](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
- Eugene Yan et al., [What We've Learned From A Year of Building with LLMs](https://applied-llms.org/) (2024)
- Provider docs on prompt caching, batch APIs, rate limits and model deprecation schedules
- HumanLayer, [12-Factor Agents](https://github.com/humanlayer/12-factor-agents)
