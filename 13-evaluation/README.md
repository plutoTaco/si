# 13 · Evaluation

> "Evals are where AI engineering becomes engineering." Without measurement, every prompt tweak, model swap and harness change is a guess. Evaluation is the single most important practice separating demos from production systems, and the skill most correlated with shipping reliable AI products.

## Two very different kinds of evaluation

| | **Model benchmarks** | **Application evals** |
|---|---|---|
| Question | How capable is this model in general? | Does *my system* do *my task* well enough? |
| Data | Public, standardized (MMLU, SWE-bench, GPQA) | Your real inputs, your failure modes |
| Who uses it | Labs, researchers, model selection | Every team shipping AI features |
| Pitfalls | Contamination, saturation, gaming | Too few examples, unvalidated judges, eval drift |

This module covers both, with emphasis on the second: that's where AI engineers spend their time.

## The eval-driven development loop

```mermaid
flowchart LR
    A["Look at real data<br/>(traces, transcripts)"] --> B["Error analysis:<br/>categorize failures"]
    B --> C["Build evals for the<br/>failure modes that matter<br/>(code checks + calibrated judges)"]
    C --> D["Change the system<br/>(prompt, retrieval, tools,<br/>model, harness)"]
    D --> E["Run evals: compare to baseline,<br/>check regressions, CIs"]
    E --> F{"Better?"}
    F -- yes --> G["Ship behind a flag →<br/>monitor online metrics"]
    F -- no --> D
    G --> A
```

## Reading order

1. [Benchmarks](01-benchmarks.md): the major benchmarks by capability, how to read them, contamination and other pitfalls
2. [LLM-as-Judge](02-llm-as-judge.md): when judges work, their biases, rubric design, validating judges against humans
3. [Eval-Driven Development](03-eval-driven-development.md): error analysis, building eval sets, code-based vs model-based checks, CI gating, online evals, agent evals

## Must-read

- ⭐ Hamel Husain, [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/) and [A Field Guide to Rapidly Improving AI Products](https://hamel.dev/blog/posts/field-guide/)
- ⭐ Hamel Husain & Shreya Shankar, [LLM Evals FAQ](https://hamel.dev/blog/posts/evals-faq/)
- ⭐ Zheng et al., [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) (2023)
- ⭐ Anthropic, [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) and the [evaluation docs](https://docs.claude.com/en/docs/test-and-evaluate/develop-tests)
- Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024)
- Liang et al., [HELM: Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110) (2022)
- Shankar et al., [Who Validates the Validators?](https://arxiv.org/abs/2404.12272) (2024)
- Tools: [Inspect AI](https://inspect.aisi.org.uk/) (UK AISI), [promptfoo](https://www.promptfoo.dev/), [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), [OpenAI Evals](https://github.com/openai/evals); platforms such as Braintrust, LangSmith, Langfuse, Arize Phoenix, W&B Weave
