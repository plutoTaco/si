# 07 · An Eval Platform for an LLM Feature

> Take an existing LLM feature (yours or an open-source app) and give it what most teams lack: tracing, error analysis, validated judges, CI regression gates and online monitoring, so that any prompt or model change shows its quality, cost and latency impact automatically.

**Difficulty:** ★★☆☆ · **Time:** 2–3 weeks · **Roles:** applied AI engineer, MLOps / LLMOps · **Modules:** [13](../13-evaluation/), [14](../14-production/), [18/07](../18-langchain-and-langgraph/07-langsmith-observability-and-evals.md)

## Why it impresses

"How do you know it got better?" is the question that separates demos from products. A working eval pipeline, especially in a pull request that comments its own quality deltas, shows the engineering maturity teams hire for.

## Architecture

```mermaid
flowchart TB
    APP["LLM feature"] --> TR["Tracing<br/>(OpenTelemetry GenAI spans)"]
    TR --> EA["Error analysis:<br/>read 100 traces, tag failures"]
    EA --> DS["Dataset per failure mode"]
    DS --> GR["Graders: code checks +<br/>judges validated on human labels"]
    GR --> CI["CI: run on every PR,<br/>gate regressions, comment deltas"]
    TR --> ON["Online: judges on sampled<br/>traffic, alerts"]
    ON --> EA
```

## Milestones

1. **Instrument** the feature with traces (OpenTelemetry [GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/), LangSmith, Langfuse or Phoenix): prompts, outputs, tokens, latency, version tags.
2. **Error analysis**: read 100 real traces, write open-ended notes, cluster them into a failure taxonomy with counts ([13/03](../13-evaluation/03-eval-driven-development.md)).
3. **Graders**: code checks where possible; for the rest, LLM judges with explicit rubrics, each validated against 50+ human labels ([13/02](../13-evaluation/02-llm-as-judge.md)).
4. **Datasets** per failure category, with a frozen test split.
5. **CI**: run the suite on every PR, post per-category quality, cost and latency deltas as a comment, fail the build on significant regressions.
6. **Online**: run cheap judges on sampled production traffic, chart them, and alert on drops.

## Measure

| Metric | Target |
|--------|--------|
| Judge–human agreement (per judge) | ≥ 85%, or Cohen's κ reported |
| Suite runtime and cost per CI run | Small enough to run on every PR |
| Regressions caught | Demonstrate at least one real or seeded regression |
| Statistical test for "significant" | Bootstrap CI or paired test, stated |

## Stretch goals

- Pairwise judging for subjective quality, with position-bias checks.
- A synthetic test generator for rare categories, validated by spot-checking.
- Cost-quality frontier across 3–4 models, chosen per route.

## Pitfalls

- Starting with generic metrics ("helpfulness") before reading traces.
- Judges that grade their own model's outputs favorably. Validate, and prefer a different model.
- A test set that drifts because people keep "fixing" it.

## Résumé bullets

- Built an eval pipeline (tracing, failure taxonomy, [N] validated judges with [x]% human agreement, CI gates) that catches regressions on every PR; it blocked [k] regressions in the first month.
- Cut the team's iteration loop from manual spot checks to an automated [m]-minute suite reporting per-category quality, cost and latency deltas.

## Interview questions

1. How did you decide what to measure?
2. How do you know your LLM judge is trustworthy, and how does it fail?
3. A change improves one category and hurts another. Ship it?
4. How big must the eval set be to detect a 3-point change?

## Read first

[13-evaluation](../13-evaluation/) · [14/01 Observability](../14-production/01-observability-and-reliability.md) · [17/07 Evaluating agents](../17-agentic-engineering/07-evaluating-agents.md) · [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) for benchmark-style evals
