# Eval-Driven Development

## 1. Start with error analysis, not metrics

The most common mistake is to start by picking generic metrics ("helpfulness", "coherence") from a library. Instead, **look at your data first** and let the failures tell you what to measure ([Husain & Shankar](https://hamel.dev/blog/posts/evals-faq/)).

```mermaid
flowchart TD
    A["Collect 50–100 real traces<br/>(or realistic synthetic inputs)"] --> B["Open coding: read each one,<br/>write a free-text note on what went wrong"]
    B --> C["Axial coding: group notes into<br/>failure categories"]
    C --> D["Count: which categories are<br/>most frequent / most costly?"]
    D --> E["Write an eval for each important category<br/>(code check if possible, else validated judge)"]
    E --> F["Fix the top category → re-run → repeat"]
```

Typical discovered failure modes are product-specific: "doesn't ask for the order number", "invents a refund policy", "uses the wrong date format for EU users", "calls `search` with the full question instead of keywords". Generic metrics would never surface these.

## 2. Building an eval set

| Source | Pros | Cons |
|--------|------|------|
| **Production traces** (sampled, consented, anonymized) | Real distribution | Need logging; privacy handling |
| Expert-written cases | High quality, covers edge cases | Slow; may miss real user behavior |
| **Synthetic inputs** generated along defined dimensions (persona × intent × difficulty × channel) | Fast coverage before launch | Can be unrealistic; validate against real data |
| Past incidents & bug reports | Directly prevents regressions | Narrow |
| Adversarial / red-team cases | Safety and robustness | Need expertise |

Guidelines:
- Start with **~50–200** cases; grow from production failures.
- Include **easy, typical, hard, edge and adversarial** cases, plus cases where the right behavior is to refuse, ask a question, or say "I don't know."
- Keep a **held-out** set you never tune prompts against.
- Version the dataset alongside the code.

## 3. Types of checks

```mermaid
flowchart LR
    subgraph CODE["Code-based (prefer)"]
        c1["Exact / regex match"]
        c2["Schema & type validation"]
        c3["Unit tests, SQL execution"]
        c4["Tool-call correctness<br/>(right tool, right args)"]
        c5["Latency, cost, token limits"]
    end
    subgraph MODEL["Model-based"]
        m1["Binary judges per criterion<br/>(validated vs humans)"]
        m2["Pairwise comparison vs baseline"]
    end
    subgraph HUMAN["Human"]
        h1["Expert review of samples"]
        h2["Judge calibration labels"]
        h3["Online feedback"]
    end
```

**Assertions as unit tests**: many LLM failures can be caught with simple assertions (no PII in output, mentions the order ID, valid JSON, under 120 words, cites at least one source). Run them on every change.

## 4. Offline evals in CI

```mermaid
flowchart LR
    PR["Pull request<br/>(prompt / code / model change)"] --> RUN["Run eval suite<br/>(fast subset on every PR,<br/>full suite nightly)"]
    RUN --> CMP["Compare with baseline<br/>per category, with CIs"]
    CMP --> GATE{"Regression beyond<br/>threshold?"}
    GATE -- yes --> BLOCK["Block merge / require review"]
    GATE -- no --> MERGE["Merge"]
```

- Compare **paired** results (same inputs, old vs new) and report per-category changes, not one aggregate number.
- Run stochastic evals several times or use enough samples; report confidence intervals.
- Track **cost and latency** alongside quality: a 2% quality gain for 3× the cost may not ship.
- Distinguish **capability evals** (hill-climb on hard tasks you don't yet pass) from **regression evals** (must stay near 100%) ([Anthropic, Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)).

## 5. Online evaluation

Offline evals can't capture everything. In production:
- **Implicit signals**: retries, regenerations, edits to generated text, abandonment, escalations to humans, task completion
- **Explicit feedback**: thumbs up/down, ratings, comments
- **Online judges**: run validated judges on a sample of live traffic and alert on drops
- **A/B tests** for significant changes, with guardrail metrics (cost, latency, safety flags)
- **Feed failures back** into the offline eval set

## 6. Evaluating agents

Agents need more than input → output checks:

| Dimension | What to check |
|-----------|---------------|
| **Outcome** | Did the final environment state meet the goal? (tests pass, DB row correct, file created) Prefer state checks over transcript inspection |
| **Trajectory** | Right tools, reasonable order, no dangerous actions, no wasted loops |
| **Reliability** | Run each task $k$ times. **pass@k** (succeeds at least once) measures capability; **pass^k** (succeeds every time) measures reliability, which is what users experience ([τ-bench](https://arxiv.org/abs/2406.12045)) |
| **Efficiency** | Turns, tool calls, tokens, cost, wall-clock time |
| **Safety** | Permission violations attempted, injection resistance (AgentDojo-style cases) |
| **Human effort** | Interventions or approvals needed per task |

```math
\text{pass}^k \approx p^k \quad\text{for per-attempt success rate } p \qquad (p = 0.9 \Rightarrow \text{pass}^8 \approx 0.43)
```

Build agent evals as **sandboxed environments with automatic checks** (containers with a repo and a test suite; a mock CRM with a database you inspect afterwards). Frameworks like Inspect AI provide sandboxes and agent scaffolds. Read transcripts regularly: aggregate scores hide *how* agents fail.

## 7. A minimal eval harness

```python
import json, statistics

def run_eval(system, cases, checks, trials=3):
    rows = []
    for case in cases:
        results = [system(case["input"]) for _ in range(trials)]
        for check in checks:
            passes = [check(case, r) for r in results]
            rows.append({"id": case["id"], "category": case["category"], "check": check.__name__,
                         "pass_rate": sum(passes) / trials, "pass_all": all(passes)})
    by_cat = {}
    for r in rows:
        by_cat.setdefault((r["category"], r["check"]), []).append(r["pass_rate"])
    for (cat, chk), v in sorted(by_cat.items()):
        print(f"{cat:20} {chk:28} {statistics.mean(v):6.1%}  (n={len(v)})")
    return rows

def cites_a_source(case, out):   return "[" in out and "]" in out
def no_email_leak(case, out):    return "@" not in out or case.get("email_ok", False)
```

Tools that do this at scale: [promptfoo](https://www.promptfoo.dev/), [Inspect AI](https://inspect.aisi.org.uk/), [DeepEval](https://github.com/confident-ai/deepeval), [OpenAI Evals](https://github.com/openai/evals), and observability platforms (Braintrust, LangSmith, Langfuse, Phoenix, Weave) that tie evals to traces.

## Key resources

- ⭐ Hamel Husain & Shreya Shankar, [LLM Evals FAQ](https://hamel.dev/blog/posts/evals-faq/) and their course materials
- ⭐ Anthropic, [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- Hamel Husain, [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/)
- Eugene Yan, [Task-Specific LLM Evals that Do & Don't Work](https://eugeneyan.com/writing/evals/)
- Yao et al., [τ-bench (pass^k)](https://arxiv.org/abs/2406.12045) (2024)
- Chip Huyen, *AI Engineering* (O'Reilly, 2025), ch. 3–4

## Check yourself

1. Why start with error analysis instead of a library of generic metrics?
2. Design an eval set for a meeting-summary feature: sources, size, categories.
3. Which checks would you implement as code and which as judges for an SQL-generating agent?
4. An agent has 90% per-attempt success. What is pass^5? What does that mean for users?
5. How do offline evals, online metrics and error analysis feed each other?
