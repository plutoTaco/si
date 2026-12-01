# Portfolio Projects

> Reading builds understanding; building builds skill; **measured, written-up projects get you hired.** These twelve projects are the kind strong AI engineers put on their résumés: each one is hard enough to be a real signal, ends in numbers you can defend, and maps to a specific job. Every project has its own spec with an architecture, milestones, metrics, pitfalls, sample résumé bullets and the interview questions you'll get about it.

## The projects

| # | Project | Difficulty | Time* | Best for roles | Modules |
|---|---------|-----------|-------|----------------|---------|
| 01 | [GPT from scratch, then make it modern](01-gpt-from-scratch.md) | ★★☆☆ | 3–4 wk | Research engineer, ML engineer | 00–03, 15 |
| 02 | [Fine-tune and distill a small model for a real task](02-fine-tune-and-distill.md) | ★★☆☆ | 3 wk | Applied AI / LLM engineer | 04, 05, 13 |
| 03 | [A production-grade RAG system](03-production-rag.md) | ★★☆☆ | 3–4 wk | LLM engineer, AI product engineer | 08, 09, 12–14 |
| 04 | [A coding-agent harness with a benchmark](04-coding-agent-harness.md) | ★★★☆ | 4 wk | Agent engineer, developer-tools teams | 10, 11, 13, 17 |
| 05 | [A secure ops agent with an attack suite](05-secure-ops-agent.md) | ★★★☆ | 3 wk | Agent engineer, AI security | 10–12, 17 |
| 06 | [Teach a small model to reason with RL](06-reasoning-with-rl.md) | ★★★★ | 4–6 wk | Research engineer, post-training | 05, 06, 13 |
| 07 | [An eval platform for an LLM feature](07-eval-platform.md) | ★★☆☆ | 2–3 wk | Applied AI, MLOps / LLMOps | 13, 14 |
| 08 | [An optimized LLM inference server](08-llm-inference-server.md) | ★★★☆ | 3–4 wk | Inference / ML systems engineer | 07, 14 |
| 09 | [Distributed training of a small LM in PyTorch](09-distributed-training.md) | ★★★★ | 4 wk | ML systems, pretraining teams | 05, 15, 16 |
| 10 | [A durable multi-agent research assistant with LangGraph](10-langgraph-research-agent.md) | ★★★☆ | 3–4 wk | Agent engineer, AI product engineer | 17, 18 |
| 11 | [Multimodal document extraction with a VLM](11-multimodal-document-extraction.md) | ★★☆☆ | 2–3 wk | Applied AI (fintech, insurance, legal, health) | 04, 08, 13 |
| 12 | [Interpretability: sparse autoencoders and steering](12-interpretability-sae.md) | ★★★★ | 4 wk | Research engineer, AI safety | 02, 12 |

\*At about 10 focused hours a week. Double it if you're new to the area; halve it full-time.

```mermaid
flowchart TB
    subgraph M["Models: how they work and are made"]
        direction LR
        P01["01 GPT from scratch"] --> P09["09 Distributed training"]
        P01 --> P12["12 Interpretability"]
        P02["02 Fine-tune + distill"] --> P06["06 Reasoning with RL"]
    end
    subgraph S["Systems: how they're served and used"]
        direction LR
        P08["08 Inference server"]
        P03["03 Production RAG"] --> P10["10 LangGraph research agent"]
        P11["11 Document extraction"]
    end
    subgraph A["Agents, safety and quality"]
        direction LR
        P04["04 Coding-agent harness"] --> P05["05 Secure ops agent"]
        P07["07 Eval platform"]
    end
    M ~~~ S ~~~ A
```

## Choose three or four, by target role

A focused portfolio beats a long list. Pick projects that tell one story about the job you want, and go deep on each.

| Target role | Core projects | Add one of |
|-------------|---------------|------------|
| **LLM / applied AI engineer** (most job postings) | 03 RAG, 07 eval platform, 02 fine-tune | 11 extraction, 10 agent |
| **AI agent engineer** | 04 harness, 10 LangGraph agent, 05 security | 07 eval platform |
| **Inference / ML systems engineer** | 08 inference server, 09 distributed training | 01 GPT from scratch |
| **Research engineer (pretraining, post-training)** | 01 GPT, 06 RL, 09 distributed training | 12 interpretability |
| **AI safety / interpretability** | 12 interpretability, 05 security | 06 RL, 01 GPT |
| **Career switcher from software engineering** | 03 RAG, 07 eval platform, 04 harness | 08 inference server |

Every portfolio should show the same four things: you can **build** it, you can **measure** it, you can **ship** it, and you can **explain the trade-offs**.

## What makes a project résumé-grade

| Tutorial project | Résumé-grade project |
|------------------|----------------------|
| "Chat with your PDF" built from a tutorial | A RAG system over a real corpus with a labeled eval set, recall@k and faithfulness numbers |
| "I fine-tuned Llama" | A fine-tuned 3B model that matches a frontier model on *your* eval at 1/20th the cost, with error bars |
| "I built an agent" | An agent with a 30-task benchmark, pass^k, cost per success, an attack suite and a threat model |
| One run, one number | Baselines, ablations (one change at a time), several seeds or repetitions, confidence intervals |
| A notebook | A repo that installs and runs in one command, with tests, a README, and a demo (video or hosted) |
| "It works" | A write-up of what *didn't* work, failure modes, and what you'd do next |

Checklist before you call a project done:

- [ ] **A real problem and real data**, not a toy dataset everyone has used, unless the point is reproducing a known result
- [ ] **A baseline** (the simplest thing that could work, and a strong off-the-shelf option)
- [ ] **An eval you built** and trust, with the numbers in a table
- [ ] **Ablations**: what each design choice was worth
- [ ] **Cost and latency**, not only quality
- [ ] **A one-command setup** (`make demo`, `docker compose up`, or `uv run ...`)
- [ ] **A write-up** (README or blog post) following [the template](TEMPLATE.md)
- [ ] **A 2–3 minute demo video** or a hosted demo

## Writing the résumé bullet

Use the formula **"Accomplished [X], as measured by [Y], by doing [Z]."** Lead with the result, include a number, and name the hard technical choice.

| Weak | Strong |
|------|--------|
| Built a RAG chatbot using LangChain and Pinecone | Built a RAG assistant over [N]K internal docs; raised recall@10 from [a]% to [b]% with hybrid BM25 + dense retrieval and a reranker, and cut hallucinated answers from [c]% to [d]% with a validated faithfulness judge |
| Fine-tuned an LLM | LoRA-fine-tuned a 3B model on [N] synthetic, filtered examples to match a frontier model's [score] on a 200-case eval at [k]× lower cost per request |
| Worked on LLM inference | Served an 8B model with vLLM; increased throughput [k]× at p95 latency under [t] ms using FP8 quantization, prefix caching and speculative decoding, verified with a load-test harness |

Every bracket must be a number you measured and can reproduce. Interviewers will ask how you got it.

## Presenting it

- **GitHub**: pin the 3–4 projects; each README starts with the result table and a diagram.
- **Write-ups**: a short blog post per project travels much further than code alone. Lead with the finding, not the setup.
- **Interviews**: be ready to whiteboard the architecture, defend every metric, and say what you'd change with 10× the traffic or budget. Each spec ends with the questions you should expect.
- **Honesty**: say which parts are yours, which are libraries, and where numbers come from. Overclaiming is the fastest way to fail a deep-dive interview.

## Related

- [ROADMAP.md](../ROADMAP.md): the order to learn the material these projects use
- [17/12 Becoming world-class](../17-agentic-engineering/12-becoming-world-class.md): ten smaller agent projects and a skills matrix
- [18/11 Study guide](../18-langchain-and-langgraph/11-study-guide.md): eight LangChain/LangGraph projects in increasing difficulty
- [code/](../code/): from-scratch starting points used by several specs
