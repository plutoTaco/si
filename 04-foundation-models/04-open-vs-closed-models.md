# Open vs Closed Models

> Every AI product starts with a decision: call a **closed** model through an API, or run an **open** model yourself. The choice shapes cost, latency, privacy, customization, safety responsibilities and vendor risk. This chapter explains what "open" really means, how the two ecosystems compare in 2026, and how to choose. [01-model-landscape](01-model-landscape.md) lists the families; this file goes deeper on the decision.

## 1. What "open" and "closed" mean

| Term | What you get | Examples |
|------|-------------|----------|
| **Closed (proprietary)** | Access through an API or app only; weights, data and most training details stay private | GPT, Claude, Gemini, Grok model families |
| **Open-weight** | Downloadable weights you can run, fine-tune and inspect, under a license that may restrict some uses; usually no training data | Llama, Qwen, DeepSeek, Mistral, Gemma, gpt-oss, Kimi, GLM |
| **Open-source AI** (OSI definition) | Weights *and* the full training and inference code *and* enough information about the training data to rebuild a substantially equivalent system, all under terms that grant the freedom to use, study, modify and share | Few frontier-scale models qualify |
| **Fully open** | Everything above plus the actual datasets, intermediate checkpoints and training logs | AI2's OLMo, EleutherAI's Pythia ([Biderman et al., 2023](https://arxiv.org/abs/2304.01373)), Hugging Face's SmolLM |

The Open Source Initiative published the **Open Source AI Definition 1.0** in October 2024 ([opensource.org](https://opensource.org/ai/open-source-ai-definition)). It requires the "preferred form for making modifications": parameters, complete code for training and running the model, and detailed **data information**. It stops short of requiring the full dataset to be published, which critics argue is a gap. Most models marketed as "open source" are, more precisely, **open-weight**.

### Openness is a spectrum

[Solaiman (2023)](https://arxiv.org/abs/2302.04844) described release strategies as a gradient rather than a binary:

```mermaid
flowchart LR
    A["Fully closed<br/>internal only"] --> B["Gradual / staged<br/>release"] --> C["Hosted access<br/>(chat app)"] --> D["API access<br/>(programmatic)"] --> E["Downloadable<br/>weights"] --> F["Fully open<br/>weights + code + data"]
    A -. "more control for the developer,<br/>easier to monitor and update" .-> A
    F -. "more transparency, customization<br/>and independence for users" .-> F
```

The **Model Openness Framework** ([White et al., 2024](https://arxiv.org/abs/2403.13784)) grades releases by which artifacts are published and under which licenses. The **Foundation Model Transparency Index** ([Bommasani et al., 2023](https://arxiv.org/abs/2310.12941)) scores developers on how much they disclose about data, compute, risks and usage, regardless of whether weights are released.

## 2. What a release can include

| Artifact | Closed API model | Typical open-weight release | Fully open release |
|----------|-----------------|---------------------------|-------------------|
| API access | ✓ | Often (via the lab or third-party hosts) | Sometimes |
| Final weights | — | ✓ | ✓ |
| Inference code | — | ✓ | ✓ |
| Technical report / model card | System card; partial details | ✓ (detail varies widely) | ✓ |
| Training code | — | Rarely | ✓ |
| Training data | — | — (sometimes a description) | ✓ |
| Intermediate checkpoints | — | Occasionally | ✓ |
| Training logs | — | — | Often |
| Commercial use allowed | Under terms of service | Depends on the license | Usually |

## 3. Licenses: read them

"Open" licenses range from fully permissive to heavily restricted, and they change between versions of the same family. Always check the license on the specific model card you deploy.

| License type | What it allows | Examples (check the current card) |
|-------------|---------------|-----------------------------------|
| **Permissive (Apache 2.0, MIT)** | Use, modify, redistribute, commercial use; attribution and notice requirements | gpt-oss (Apache 2.0), Qwen3 (Apache 2.0), DeepSeek-R1 (MIT), OLMo (Apache 2.0), several Mistral models |
| **Community / custom licenses** | Broad use with conditions: acceptable-use policies, naming requirements, user-count thresholds | The Llama community licenses require a separate license above 700M monthly active users and include an acceptable-use policy; Gemma has its own terms of use |
| **Modified permissive** | Permissive with extra conditions, e.g., attribution for very large products | Kimi K2 (modified MIT) |
| **Responsible AI licenses (RAIL / OpenRAIL)** | Permissive except listed harmful uses, which pass to derivatives | Many image and early LLM releases |
| **Research / non-commercial** | No commercial deployment | Some research checkpoints |

Things to check: commercial use, user or revenue thresholds, acceptable-use restrictions, whether you may use outputs to train other models, attribution and naming rules, geographic restrictions, and patent terms. Closed models have their own rules in their **terms of service**, which commonly prohibit using outputs to build competing models ([05-training/08](../05-training/08-knowledge-distillation.md)).

## 4. The capability gap

Open-weight models used to trail the closed frontier by more than a year. By 2026 the gap had narrowed to months. Epoch AI measured that the best open-weight models have trailed the best closed models by **about four months on average since January 2026** on its aggregate capability index, and noted the gap had widened slightly since late 2025 ([Epoch AI, 2026](https://epoch.ai/data-insights/open-closed-eci-gap)). The gap varies by domain: Epoch found a 6–7 month lag on cyber capabilities. Human-preference leaderboards show their own, fluctuating gaps.

Two caveats when reading such numbers:
- Closed labs don't always release their strongest internal models, so measured gaps can understate the real one.
- Averages hide task differences. Open models are often close on math and coding benchmarks and further behind on long-horizon agentic work, very long contexts, and polish (instruction following, tool use reliability, safety behavior). **Measure on your task.**

## 5. How to decide

| Factor | Favors closed APIs | Favors open weights |
|--------|-------------------|--------------------|
| **Peak capability** | Hardest reasoning, long-horizon agents, newest features | Tasks where a months-old frontier level is enough |
| **Cost** | Low or bursty volume; no idle GPUs; prompt caching and batch discounts | High, steady volume where you can keep GPUs busy |
| **Latency** | Global, well-optimized endpoints | Co-located serving, small fine-tuned models, on-device |
| **Data privacy & residency** | Acceptable with contracts, zero-retention options and regional endpoints | Data must never leave your environment; air-gapped or regulated settings |
| **Customization** | Prompting, context engineering, provider fine-tuning APIs | Full fine-tuning, LoRA, RL, logit distillation, quantization, pruning, architecture changes |
| **Control & stability** | Fine if you can absorb model updates and deprecations | You decide when weights change; reproducibility for years |
| **Operations** | No infrastructure team needed | You own serving, scaling, upgrades, security patches |
| **Safety & abuse handling** | Provider-side classifiers, monitoring and policies are built in | You must build guardrails and monitoring yourself |
| **Transparency & research** | Limited (system cards, some interpretability tools) | Inspect activations, interpretability, steering, audits |
| **Vendor risk** | Pricing changes, outages, policy changes, lock-in to provider features | Weights are yours once downloaded (subject to license) |

```mermaid
flowchart TD
    A{"Must data stay inside your environment,<br/>or must it run offline / on-device?"} -- yes --> OPEN["Open weights, self-hosted"]
    A -- no --> B{"Does an open model meet your quality bar<br/>on YOUR eval set?"}
    B -- no --> CLOSED["Closed frontier API<br/>(re-check every few months)"]
    B -- yes --> C{"High, steady volume or<br/>deep customization needed?"}
    C -- yes --> D{"Have (or want) an inference team?"}
    D -- yes --> OPEN
    D -- no --> HOST["Open weights via an inference provider<br/>(managed hosting)"]
    C -- no --> E["Either works: pick on latency, features,<br/>price; keep a fallback"]
```

## 6. Deployment options, from least to most control

```mermaid
flowchart LR
    A["Closed model,<br/>first-party API"] --> B["Closed model through<br/>a cloud platform<br/>(regional, enterprise contracts)"]
    B --> C["Open weights via<br/>inference providers<br/>(pay per token)"]
    C --> D["Open weights on<br/>your cloud GPUs<br/>(vLLM, SGLang)"]
    D --> E["On-prem /<br/>air-gapped cluster"]
    E --> F["On-device<br/>(llama.cpp, Ollama,<br/>MLX, mobile NPUs)"]
```

Moving right gives more control and privacy and more operational work. Many teams start at the left, then move specific high-volume or sensitive workloads right once they've measured them.

## 7. Economics: API vs self-hosting

API cost is linear in tokens. Self-hosting cost is mostly fixed per GPU-hour, so the cost per token depends on **utilization**:

```math
\text{self-host \$ per M tokens} = \frac{\text{GPU \$ per hour} \times \text{\#GPUs}}{\text{sustained tokens/s} \times 3600 \times \text{utilization}} \times 10^6
```

- A well-utilized GPU serving a small or mid-sized open model can produce tokens far more cheaply than frontier APIs. The same GPU at 10% utilization costs 10× more per token ([07-inference/04](../07-inference/04-serving-systems.md)).
- Count the hidden costs: engineers, on-call, monitoring, upgrades, evaluation of each new model, and idle capacity for peaks.
- Compare **cost per successful task**, not per token: a cheaper model that needs more retries or produces more errors may cost more overall.
- Size the hardware before you commit: weights plus KV cache for your context lengths and concurrency ([02-transformers/05](../02-transformers/05-transformer-arithmetic.md)).

> Try it: [`code/15_model_sizing.py`](../code/15_model_sizing.py) estimates GPU memory for open models (weights plus KV cache at your context length and concurrency) and computes the traffic level where self-hosting becomes cheaper than an API.

## 8. Customization: what each option allows

| Technique | Closed API | Open weights |
|-----------|-----------|--------------|
| Prompting, context engineering, RAG, tools | ✓ | ✓ |
| Structured outputs, prompt caching, batch APIs | ✓ (provider features) | ✓ (serving-engine features) |
| Supervised fine-tuning | Some providers, on some models | ✓ (full or LoRA) |
| Preference tuning / RL | Limited | ✓ |
| Logit-level distillation into your own model | ✗ (no logits; ToS limits) | ✓ |
| Quantization, pruning, custom kernels | ✗ | ✓ |
| Interpretability, activation steering | ✗ | ✓ |
| Run offline / on-device | ✗ | ✓ |

## 9. Safety and the openness debate

**Arguments for openness:** independent research and auditing, transparency about capabilities and failure modes, competition and lower prices, data sovereignty for organizations and countries, resilience against a single provider's decisions, and education.

**Arguments for caution:** released weights can't be recalled or patched; safety training can be removed cheaply with fine-tuning ([Qi et al., 2023](https://arxiv.org/abs/2310.03693)) or, without any training, by editing out the refusal direction ([abliteration](../12-guardrails-and-safety/05-abliteration.md)); misuse can't be monitored; and at high capability levels, misuse risks (cyber, bio) become serious.

**Marginal risk** is the useful frame: what additional risk does releasing this model create, compared with what is already possible using closed models, the internet and existing tools ([Kapoor et al., 2024](https://arxiv.org/abs/2403.07918))? In practice:
- Labs run **dangerous-capability evaluations before open releases**, including deliberately fine-tuning the model to be as capable as possible at a harmful task to estimate the worst case (e.g., OpenAI's analysis before releasing gpt-oss: [Wallace et al., 2025](https://arxiv.org/abs/2508.03153)).
- **Staged release** (API first, weights later) lets developers learn how a model is used before release.
- **Regulation** treats them differently: the EU AI Act gives open-source general-purpose models some exemptions from transparency obligations, but not models designated as posing systemic risk ([12-guardrails-and-safety/04](../12-guardrails-and-safety/04-alignment-and-interpretability.md)).

**For engineers deploying open models:** the provider-side protections you get with an API (input/output classifiers, abuse monitoring, policy enforcement) are now your job. Add guardrails, rate limits, logging and red-teaming before exposing an open model to users ([12-guardrails-and-safety](../12-guardrails-and-safety/)).

## 10. Supply-chain security for open weights

- **Use safe formats**: prefer `safetensors`. Pickle-based checkpoints (`.bin`, `.pt`) can execute arbitrary code when loaded.
- **Verify provenance**: download from the official organization's repository; check hashes; be wary of re-uploads, "uncensored" merges and third-party quantizations.
- **Watch for backdoors and poisoning**: a model can behave normally on benchmarks and misbehave on a trigger ([12-guardrails-and-safety/04](../12-guardrails-and-safety/04-alignment-and-interpretability.md)). Evaluate on your own data and red-team before deployment.
- **Track an inventory** of which model, version, quantization and license runs where (an AI bill of materials).

## 11. Running closed models well

- **Pin model versions** and track deprecation schedules; treat every model change as a migration with evals ([14-production/01](../14-production/01-observability-and-reliability.md)).
- **Know the data terms**: retention periods, zero-data-retention options, training-on-your-data policies, regional processing.
- **Design for outages and rate limits**: retries with backoff, fallbacks to another model or provider, gateways that abstract providers.
- **Use the cost features**: prompt caching, batch APIs, model tiers ([14-production/02](../14-production/02-cost-and-latency.md)).
- **Avoid hard lock-in where it's cheap to avoid**: keep prompts, tools and evals portable; isolate provider-specific features behind an interface.

## 12. Hybrid strategies (what most mature teams do)

```mermaid
flowchart TD
    REQ["Incoming request"] --> CLS{"Classify:<br/>sensitivity, difficulty, volume"}
    CLS -- "contains regulated / private data" --> SELF["Self-hosted open model<br/>inside your boundary"]
    CLS -- "hard reasoning, long agentic task" --> FRONT["Closed frontier model"]
    CLS -- "high-volume, narrow task" --> SMALL["Small open model,<br/>fine-tuned or distilled"]
    CLS -- "everything else" --> MID["Mid-tier model<br/>(open or closed)"]
    FRONT -. "outage / rate limit" .-> MID
    SMALL -. "low confidence" .-> FRONT
```

Typical mixes: a frontier API for the hardest requests, a distilled open model for high-volume tasks, self-hosted models for sensitive data, and cross-provider fallbacks for resilience. Your eval suite is what makes switching safe ([13-evaluation](../13-evaluation/)).

## Key resources

- ⭐ Open Source Initiative, [The Open Source AI Definition 1.0](https://opensource.org/ai/open-source-ai-definition) (2024)
- ⭐ Kapoor et al., [On the Societal Impact of Open Foundation Models](https://arxiv.org/abs/2403.07918) (2024)
- ⭐ Epoch AI, [Open-weight models](https://epoch.ai/topics/open-models) and the [open vs closed capability gap](https://epoch.ai/data-insights/open-closed-eci-gap)
- Solaiman, [The Gradient of Generative AI Release](https://arxiv.org/abs/2302.04844) (2023)
- White et al., [The Model Openness Framework](https://arxiv.org/abs/2403.13784) (2024)
- Bommasani et al., [The Foundation Model Transparency Index](https://arxiv.org/abs/2310.12941) (2023)
- Wallace et al., [Estimating Worst-Case Frontier Risks of Open-Weight LLMs](https://arxiv.org/abs/2508.03153) (2025)
- [Hugging Face Hub](https://huggingface.co/models): model cards and licenses for open models

## Check yourself

1. What is the difference between "open-weight" and "open-source AI" under the OSI definition?
2. Name four license terms you must check before deploying an open-weight model commercially.
3. A hospital wants an assistant over patient records. Walk through the open-vs-closed decision.
4. Why does self-hosting cost per token depend so strongly on utilization?
5. What is "marginal risk," and how does it change the open-weights safety debate?
6. List three supply-chain precautions for downloading open weights.
7. Design a hybrid setup for a product with a sensitive-data path, a high-volume path and a hard-reasoning path.
