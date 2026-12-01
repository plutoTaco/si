# LangSmith: Observability & Evals

> You can't improve an agent you can't see. LangSmith is LangChain's platform for **tracing** (seeing every model call, tool call and state change of every run), **evaluation** (measuring quality before and after changes) and **monitoring** (watching quality in production). It works with or without LangChain. Every serious case study in [09](09-industry-case-studies.md) credits this loop, more than the framework itself, for getting agents into production.

The general discipline (what to measure, how to build eval sets, LLM judges) is in [17/07](../17-agentic-engineering/07-evaluating-agents.md), [13-evaluation](../13-evaluation/) and [14/01](../14-production/01-observability-and-reliability.md). This chapter is how to do it with LangSmith and the open-source eval libraries.

## 1. The improvement loop

```mermaid
flowchart TB
    P["Production traces"] --> F["Find failures:<br/>feedback, online evals,<br/>search, annotation"]
    F --> D["Add them to a dataset"]
    D --> E["Offline experiments:<br/>compare prompts, models, graphs"]
    E --> CI["Gate releases in CI"]
    CI --> DEP["Deploy"]
    DEP --> P
```

The teams that ship reliable agents run this loop weekly or daily. BlackRock describes running evals in CI/CD every day; Klarna describes test-driven development of its assistant with LangSmith ([09](09-industry-case-studies.md)).

## 2. Tracing

Turn it on with environment variables; LangChain and LangGraph code is then traced automatically:

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=...            # from smith.langchain.com
export LANGSMITH_PROJECT=support-agent  # traces are grouped by project
```

For code that doesn't use LangChain, decorate functions and wrap SDK clients:

```python
from langsmith import traceable
from langsmith.wrappers import wrap_anthropic
import anthropic

client = wrap_anthropic(anthropic.Anthropic())        # every messages.create call is traced

@traceable(run_type="tool", name="lookup_order")
def lookup_order(order_id: str) -> dict:
    ...

@traceable                                            # becomes the parent run of everything inside it
def handle_ticket(text: str) -> str:
    ...
```

A **trace** is a tree of **runs**: the top-level request, each graph node, each model call (with full prompt, response, tokens, latency and cost) and each tool call. Useful extras:

- **Metadata and tags** (`config={"metadata": {"user_tier": "pro"}, "tags": ["v2-prompt"]}`) let you filter and compare slices later.
- **Threads**: runs that share a conversation ID are shown together as one multi-turn conversation.
- **OpenTelemetry**: LangSmith can ingest OTel traces, and LangChain can export to other OTel backends, so tracing isn't tied to one vendor.
- **Privacy**: hide inputs and outputs, or redact fields, before traces leave your process. Decide this before tracing production traffic.

What to look for in traces: the slowest step, the most expensive step, tool errors, loops (the same tool called repeatedly), and runs where the model never used the tool it should have.

## 3. Datasets and offline evaluation

```python
from langsmith import Client, evaluate

client = Client()
ds = client.create_dataset("support-triage")
client.create_examples(dataset_id=ds.id, examples=[
    {"inputs": {"text": "I was charged twice"}, "outputs": {"category": "billing"}},
    {"inputs": {"text": "The app crashes on login"}, "outputs": {"category": "technical"}},
])

def target(inputs: dict) -> dict:                       # the system under test
    return {"category": triage(inputs["text"]).category}

def correct_category(outputs: dict, reference_outputs: dict) -> bool:   # a code evaluator
    return outputs["category"] == reference_outputs["category"]

evaluate(target, data="support-triage", evaluators=[correct_category],
         experiment_prefix="claude-opus-5-5-json-schema", max_concurrency=4)
```

- **Datasets** come from hand-written cases, **production traces** (add a failed run to a dataset in one click, or by query), and synthetic generation. Production failures make the best test cases.
- An **experiment** is one run of your target over a dataset. Compare experiments side by side to see which examples improved or regressed when you changed a prompt, model or graph.
- `num_repetitions=` runs each example several times, because agents are non-deterministic. Look at pass rates, not single runs.
- **Summary evaluators** compute dataset-level metrics (precision, recall, F1).

## 4. Evaluators, including for agents

| Kind | Example | Notes |
|------|---------|-------|
| **Code** | Exact match, JSON validity, "did it call `issue_refund` with the right order?" | Cheap and deterministic; prefer when possible |
| **LLM-as-judge** | Correctness against a reference, groundedness, tone | Calibrate against human labels first ([13/02](../13-evaluation/02-llm-as-judge.md)) |
| **Pairwise** | Is version A's answer better than version B's? | Good for subjective quality |
| **Human** | Annotation queues | Ground truth for calibrating judges |

Agents need three levels ([17/07](../17-agentic-engineering/07-evaluating-agents.md)):

```mermaid
flowchart TB
    subgraph L["What to evaluate in an agent"]
        direction LR
        FR["Final response<br/>Was the outcome right?"]
        TR["Trajectory<br/>Were the right tools called,<br/>in a sensible order?"]
        SS["Single step<br/>Given this state, was the<br/>next decision right?"]
    end
```

The open-source libraries [openevals](https://github.com/langchain-ai/openevals) and [agentevals](https://github.com/langchain-ai/agentevals) provide ready-made evaluators that work with LangSmith or on their own:

```python
from openevals.llm import create_llm_as_judge
from openevals.prompts import CORRECTNESS_PROMPT
from agentevals.trajectory.match import create_trajectory_match_evaluator

correctness = create_llm_as_judge(prompt=CORRECTNESS_PROMPT, model="anthropic:claude-opus-5-5",
                                  feedback_key="correctness")
trajectory = create_trajectory_match_evaluator(trajectory_match_mode="superset")   # also strict / unordered / subset
```

A trajectory "superset" match passes if the agent made at least the reference tool calls; "strict" requires the same calls in the same order. Multi-turn evaluations simulate a user over several turns and score the whole thread.

## 5. Evals in your test suite

LangSmith integrates with pytest (and Vitest/Jest), so evals run in CI like other tests and their results are logged as experiments:

```python
import pytest
from langsmith import testing as t

@pytest.mark.langsmith
def test_refund_requires_lookup():
    result = agent.invoke({"messages": [{"role": "user", "content": "Refund order A1"}]}, cfg)
    t.log_inputs({"request": "Refund order A1"})
    t.log_outputs({"final": result["messages"][-1].content})
    tool_names = [c["name"] for m in result["messages"] for c in getattr(m, "tool_calls", [])]
    assert tool_names.index("lookup_order") < tool_names.index("issue_refund")
```

Split tests into **fast deterministic tests** (fake models, scripted tool results: see `code/25`) that run on every commit, and **live evals** that call real models and run nightly or before release.

## 6. Production monitoring

- **Online evaluators** score a sample of live traces automatically (an LLM judge for helpfulness, a code check for policy violations) and chart the scores over time.
- **User feedback**: send thumbs up or down and comments from your UI with `client.create_feedback(run_id=..., key="user_score", score=1)`, and slice by it.
- **Annotation queues** route selected traces (low scores, negative feedback, random samples) to domain experts for review; their labels become dataset examples.
- **Dashboards and alerts** on latency, cost, error rate and eval scores.

## 7. Prompts and the playground

Prompts can be versioned in LangSmith, tagged (for example `prod`, `staging`) and pulled at runtime, so non-engineers can iterate on them. The playground re-runs any traced model call with an edited prompt or a different model, which is the fastest way to fix a failure you found in a trace. Treat production prompt changes like code changes: run the eval suite before promoting a new version.

## 8. Alternatives

LangSmith is one option; the practices in this chapter matter more than the tool.

| Tool | Notes |
|------|-------|
| [Langfuse](https://langfuse.com) | Open-source tracing, evals and prompt management; self-hostable |
| [Arize Phoenix](https://phoenix.arize.com) | Open-source, OpenTelemetry-based tracing and evals |
| [Braintrust](https://www.braintrust.dev) | Eval-first platform with tracing |
| [OpenTelemetry](https://opentelemetry.io) | Vendor-neutral standard, with conventions for generative-AI spans |

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| [LangSmith: Agent observability, evaluation, and deployment](https://www.youtube.com/watch?v=IocRDxaNr3s) | LangChain | 1:14 | The product in one minute |
| ⭐ [LangSmith Evaluations (playlist)](https://www.youtube.com/playlist?list=PLfaIDFEXuae0um8Fj0V4dHG37fGFU8Q5S) | LangChain | 33 videos | Datasets, evaluators, LLM judges, regression tests, agent evals |
| [Agent Trajectory, LangSmith Evaluation Part 26](https://www.youtube.com/watch?v=pvlT056DAHs) | LangChain | 8:14 | Evaluating the path an agent took, not only its answer |
| [Create a Dataset from Production Traces in LangSmith](https://www.youtube.com/watch?v=qDWBGyqUqdI) | LangChain | 9:08 | Turning real traffic into test cases |
| [Get Started with LangSmith Multi-turn Evaluations](https://www.youtube.com/watch?v=sC0KhJHJTP0) | LangChain | 5:01 | Scoring whole conversations |
| [LangSmith Evaluations Explained: Dataset, Target Function & Evaluators](https://www.youtube.com/watch?v=5LVV1WwqB1o) | CodeCraft Academy | 3:20 | A quick community recap of the three parts |

## Key resources

- ⭐ [LangSmith evaluation docs](https://docs.langchain.com/langsmith/evaluation) and [evaluation concepts](https://docs.langchain.com/langsmith/evaluation-concepts)
- [Observability docs](https://docs.langchain.com/langsmith/observability), [tracing with OpenTelemetry](https://docs.langchain.com/langsmith/trace-with-opentelemetry)
- [pytest integration](https://docs.langchain.com/langsmith/pytest), [online evaluations](https://docs.langchain.com/langsmith/online-evaluations), [annotation queues](https://docs.langchain.com/langsmith/annotation-queues), [managing prompts](https://docs.langchain.com/langsmith/manage-prompts)
- [openevals](https://github.com/langchain-ai/openevals), [agentevals](https://github.com/langchain-ai/agentevals)
- Free course: *Quickstart: LangSmith Essentials* on [LangChain Academy](https://academy.langchain.com)

## Check yourself

1. Which environment variables turn on LangSmith tracing, and how do you trace code that doesn't use LangChain?
2. Design a dataset for a refund agent. Where do the examples come from, and how many do you need to start?
3. Write a code evaluator that fails if `issue_refund` is called before `lookup_order`.
4. When is an LLM judge appropriate, and how do you know you can trust it?
5. Describe the full loop from a user's thumbs-down to a regression test in CI.
