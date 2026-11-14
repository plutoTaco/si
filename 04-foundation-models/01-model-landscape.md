# The Model Landscape (late 2026)

> Specific model versions go stale within months. This page focuses on the **structure** of the landscape and **how to choose**, which changes slowly. Check the live leaderboards at the bottom for current rankings.

## 1. Two ecosystems

```mermaid
flowchart TB
    subgraph CLOSED["Closed / API-only frontier"]
        direction LR
        OA["OpenAI<br/>GPT-5 family, o-series lineage,<br/>Codex"]
        AN["Anthropic<br/>Claude (Opus / Sonnet / Haiku tiers)"]
        GO["Google DeepMind<br/>Gemini (Pro / Flash / Flash-Lite tiers)"]
        XA["xAI<br/>Grok"]
    end
    subgraph OPEN["Open-weight"]
        direction LR
        DS["DeepSeek<br/>V3 → R1 → V3.x → V4"]
        QW["Alibaba Qwen<br/>Qwen3 → Qwen3-Next → Qwen3.5+"]
        MO["Moonshot<br/>Kimi K2 / Kimi Linear"]
        ZM["Zhipu GLM, MiniMax"]
        ME["Meta Llama 3 / 4"]
        GG["Google Gemma"]
        OO["OpenAI gpt-oss"]
        MI["Mistral"]
        FO["Fully open (data + code):<br/>AI2 OLMo, others"]
    end
```

| | Closed API models | Open-weight models |
|---|---|---|
| Peak capability | Usually ahead by months | Close behind, sometimes level on specific tasks |
| Cost | Pay per token; no infrastructure | Pay for GPUs and ops; cheap at high, steady volume |
| Data control | Data goes to a provider (contracts, zero-retention options) | Can run fully on-prem / air-gapped |
| Customization | Prompting, provider fine-tuning APIs | Full fine-tuning, LoRA, distillation, interpretability |
| Latency control | Provider-dependent | Fully yours |
| Operational burden | Low | High (serving, scaling, upgrades) |
| Licensing | Terms of service | Varies: MIT/Apache-2.0 for many; custom licenses with restrictions for others |

"Open-weight" ≠ "open-source." Most releases share weights but not training data or full training code. Fully open releases (e.g., AI2's OLMo series with data, code and checkpoints) matter for research and reproducibility. Licenses, the capability gap, economics, safety and how to choose are covered in depth in [04-open-vs-closed-models](04-open-vs-closed-models.md).

## 2. Architecture trends across the landscape

- **MoE everywhere** at the high end, with growing sparsity (3–5% of parameters active)
- **KV-cache-efficient attention**: GQA as the floor; MLA, sliding-window interleaving, sparse attention, linear-attention hybrids at the frontier ([02-transformers/06](../02-transformers/06-architecture-variants.md))
- **Hybrid reasoning**: one model with a "thinking" mode and a fast mode, sometimes with a user-controllable thinking budget
- **Native multimodality**: image (and often audio) input standard; image/audio output increasingly common
- **Long context**: 128K is the floor for frontier models; 1M+ available, with uneven effective use
- **Agentic post-training**: models trained specifically for tool use, coding agents and long multi-step tasks

## 3. Model tiers and cascades

Every major family offers size tiers that trade capability for speed and cost, often by 10–30× in price.

```mermaid
flowchart LR
    Q["Request"] --> R{"Router / classifier"}
    R -- "simple: classify, extract, short answers" --> S["Small/fast tier"]
    R -- "typical" --> M["Mid tier"]
    R -- "hard: complex reasoning, long agentic tasks" --> L["Frontier tier + thinking"]
    S -. "low confidence → escalate" .-> M
    M -. "escalate" .-> L
```

Common production pattern: **route by difficulty**, or **cascade** (try cheap first, escalate on low confidence or failed validation). Do it only once evals prove the cheap tier is good enough for a slice of traffic.

## 4. How to choose a model

```mermaid
flowchart TD
    A["Define the task + build a small eval set (50–200 real examples)"] --> B{"Hard constraints?<br/>on-prem, data residency,<br/>license, modality"}
    B -- "must self-host" --> OW["Shortlist open-weight models<br/>that fit your GPUs"]
    B -- "API OK" --> API["Shortlist 2–3 frontier + 2–3 cheaper models"]
    OW --> E["Run your eval: quality, latency (TTFT, tokens/s), cost per task"]
    API --> E
    E --> F{"Cheapest model that<br/>meets the quality bar?"}
    F --> G["Ship it with monitoring;<br/>re-run eval when new models release"]
```

Criteria to score:

| Criterion | Questions |
|-----------|-----------|
| Task quality | On *your* eval, not a public leaderboard |
| Tool use / instruction following | Does it call tools correctly, respect formats, follow system prompts? |
| Reasoning | Does it need a thinking mode? How much does the budget help? |
| Latency | TTFT and output tokens/s at your prompt lengths |
| Cost | $/task, not $/token: reasoning models use many more tokens |
| Context | Effective long-context performance on your documents |
| Safety & reliability | Refusal behavior, hallucination rate on your domain, jailbreak robustness |
| Ecosystem | SDKs, structured output, prompt caching, batch APIs, regional availability |

**Rule:** build the eval harness *before* choosing a model. Models change every few months; your eval set is the durable asset ([13-evaluation](../13-evaluation/)).

## 5. Where to track the landscape

| Source | What it measures |
|--------|-----------------|
| [LMArena](https://lmarena.ai/) | Human pairwise preferences (Elo-style) across text, vision, coding, search |
| [Artificial Analysis](https://artificialanalysis.ai/) | Independent quality indices, speed, latency, price across providers |
| [Epoch AI](https://epoch.ai/data) | Training compute, model trends, benchmark hub |
| [SWE-bench](https://www.swebench.com/) | Real-world coding agent performance |
| [OpenRouter rankings](https://openrouter.ai/rankings) | What developers actually use (by token volume) |
| [Hugging Face Hub](https://huggingface.co/models) | Open-weight models, model cards, community evals |
| Lab technical reports & model cards | Architecture, training, evals, safety |

Leaderboards are useful for shortlisting and useless for final decisions; see benchmark pitfalls in [13-evaluation/01](../13-evaluation/01-benchmarks.md).

## Key technical reports worth reading

- ⭐ [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (Meta, 2024): the most detailed end-to-end account of a large training run
- ⭐ [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (2024) and [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) (2025)
- [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) (2025)
- [OLMo 2](https://arxiv.org/abs/2501.00656) (AI2, 2024): fully open recipe
- [Kimi K2](https://arxiv.org/abs/2507.20534) (Moonshot, 2025): 1T-parameter MoE trained with the Muon-based MuonClip optimizer, agentic post-training
- [gpt-oss model card](https://openai.com/index/introducing-gpt-oss/) (OpenAI, 2025)
- System cards from OpenAI, Anthropic and Google DeepMind: the main public source on frontier capability and safety evals

## Check yourself

1. List five trade-offs between closed API models and self-hosted open-weight models.
2. Why is "$ per token" a misleading cost metric for reasoning models?
3. Design a cascade for a customer-support bot and describe how you'd decide escalation.
4. What would you need to see before switching your production model to a newly released one?
