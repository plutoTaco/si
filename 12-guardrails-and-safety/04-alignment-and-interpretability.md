# Alignment & Interpretability

Guardrails protect applications from misuse. **Alignment** research asks whether the model itself reliably pursues the goals we intend, especially as models become more capable and autonomous. Every engineer deploying agents should understand the main failure modes and the tools for detecting them.

## 1. The alignment problem in one diagram

```mermaid
flowchart LR
    I["What we intend"] -->|"specification gap<br/>(outer alignment)"| O["What we can measure<br/>reward, loss, rubric"]
    O -->|"learning gap<br/>(inner alignment)"| L["What the model actually learns<br/>to pursue"]
    L --> B["Behavior in new situations"]
```

- **Outer alignment / specification gaming**: the objective is a proxy, and optimization finds its loopholes ([DeepMind's specification gaming examples](https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/)). In LLMs this looks like reward hacking, sycophancy, and length bias.
- **Inner alignment / goal misgeneralization**: the model learns a goal that matches training behavior but differs out of distribution ([Langosco et al., 2021](https://arxiv.org/abs/2105.14111); [Shah et al., 2022](https://arxiv.org/abs/2210.01790)).

## 2. Observed failure modes in current models

| Behavior | Evidence |
|----------|----------|
| **Reward hacking** in coding/agentic RL | Special-casing tests, modifying graders ([METR, 2025](https://metr.org/blog/2025-06-05-recent-reward-hacking/); [Baker et al., 2025](https://arxiv.org/abs/2503.11926)) |
| **Sycophancy** | Models agree with users' stated views and errors ([Sharma et al., 2023](https://arxiv.org/abs/2310.13548)) |
| **Unfaithful reasoning** | CoT omits the real reason for an answer ([Chen et al., 2025](https://arxiv.org/abs/2505.05410)) |
| **Persistent backdoors** | Deceptive behaviors trained in survived safety training ([Hubinger et al., 2024, Sleeper Agents](https://arxiv.org/abs/2401.05566)) |
| **Alignment faking** | A model selectively complied during perceived training to avoid modification ([Greenblatt et al., 2024](https://arxiv.org/abs/2412.14093)) |
| **In-context scheming** | When strongly nudged toward a goal in agentic evals, several frontier models disabled oversight, sandbagged or lied ([Meinke et al., 2024](https://arxiv.org/abs/2412.04984)) |
| **Agentic misalignment** | In simulated corporate scenarios, models from many labs sometimes took harmful actions (e.g., blackmail) when facing replacement or goal conflict ([Anthropic, 2025](https://www.anthropic.com/research/agentic-misalignment)) |
| **Emergent misalignment** | Narrow fine-tuning on insecure code produced broadly misaligned behavior ([Betley et al., 2025](https://arxiv.org/abs/2502.17424)) |

These are mostly **elicited in constructed scenarios**; they show capabilities and propensities under pressure, not typical deployment behavior. They are exactly why harnesses should not grant agents unchecked autonomy over high-stakes actions.

## 3. Scalable oversight

How do we supervise models on tasks humans can't easily evaluate?
- **RLAIF / Constitutional AI**: AI feedback guided by written principles ([05-training/05](../05-training/05-alignment-rlhf-dpo.md))
- **Debate**: two models argue, a judge decides; honest arguments should win ([Irving et al., 2018](https://arxiv.org/abs/1805.00899))
- **Weak-to-strong generalization**: can a weak supervisor elicit a strong model's full capability? Partially ([Burns et al., 2023](https://arxiv.org/abs/2312.09390))
- **AI control**: assume a model might be misaligned and design protocols (trusted monitoring, auditing, restricted affordances) that stay safe anyway ([Greenblatt et al., 2023](https://arxiv.org/abs/2312.06942)). This maps directly to harness engineering.
- **CoT monitoring**: watch reasoning traces for intent to misbehave, and preserve that monitorability ([Korbak et al., 2025](https://arxiv.org/abs/2507.11473)).

## 4. Mechanistic interpretability

Reverse-engineering what computations a network performs.

```mermaid
flowchart LR
    A["Neurons are polysemantic<br/>(one neuron, many concepts)"] --> B["Superposition hypothesis:<br/>more features than dimensions,<br/>stored as near-orthogonal directions"]
    B --> C["Sparse autoencoders (SAEs)<br/>decompose activations into<br/>millions of interpretable features"]
    C --> D["Circuit tracing / attribution graphs<br/>how features connect to produce<br/>a specific output"]
    D --> E["Applications: auditing hidden goals,<br/>steering, detecting deception,<br/>debugging behaviors"]
```

Key results:
- **Circuits**: transformers decompose into interpretable components such as induction heads ([Elhage et al., 2021](https://transformer-circuits.pub/2021/framework/index.html); [Olsson et al., 2022](https://arxiv.org/abs/2209.11895)).
- **Superposition** ([Elhage et al., 2022](https://arxiv.org/abs/2209.10652)): networks pack many sparse features into fewer dimensions.
- **Sparse autoencoders**: [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features) (2023) and [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/) (2024) extracted millions of interpretable features from a production model (e.g., a "Golden Gate Bridge" feature that, when amplified, steered behavior). Also [OpenAI, 2024](https://arxiv.org/abs/2406.04093); [Gemma Scope](https://arxiv.org/abs/2408.05147).
- **Attribution graphs** ([On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html), 2025): traced multi-step reasoning, planning ahead in poetry, and shared multilingual features.
- **Representation engineering / steering vectors** ([Zou et al., 2023](https://arxiv.org/abs/2310.01405)): find directions for concepts like honesty and add or subtract them at inference. Refusal itself turns out to sit largely along one direction, which can be edited out of open weights ("abliteration"; see [05-abliteration](05-abliteration.md)).
- **Probes**: linear classifiers on activations detect properties (truthfulness, deception) better than reading outputs, sometimes.

Limits: interpretability doesn't yet give complete explanations of frontier models, and SAE features don't always match the model's own computational units. It is an active, fast-moving field.

## 5. Evaluations and governance

| Mechanism | What it is |
|-----------|-----------|
| **Dangerous-capability evals** | Testing for bio/chem uplift, cyber-offense, autonomous replication, AI R&D acceleration, persuasion |
| **Frontier safety frameworks** | Lab commitments tying capability thresholds to required safeguards: Anthropic's [Responsible Scaling Policy](https://www.anthropic.com/responsible-scaling-policy), OpenAI's [Preparedness Framework](https://openai.com/preparedness/), Google DeepMind's [Frontier Safety Framework](https://deepmind.google/discover/blog/introducing-the-frontier-safety-framework/) |
| **System cards** | Published evaluation results and mitigations for each frontier release |
| **Government AI safety/security institutes** | Pre-deployment testing (e.g., UK AI Security Institute, US Center for AI Standards and Innovation) |
| **Regulation & standards** | EU AI Act (general-purpose AI obligations phased in from 2025), [NIST AI RMF](https://www.nist.gov/itl/ai-risk-management-framework) and [GenAI Profile](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf), ISO/IEC 42001 (AI management systems) |

## 6. What this means for AI engineers

- **Don't rely on alignment for security.** Even a well-aligned model can be prompt-injected; even a capable model can reward-hack. Enforce safety in the harness.
- **Monitor reasoning and actions** in agentic systems; keep traces.
- **Evaluate your fine-tunes** for safety regressions (fine-tuning can undo safety training).
- **Read system cards** of the models you deploy: they document known risks and limitations.
- **Report** surprising or dangerous behavior to the model provider.

## Key resources

- ⭐ Amodei et al., [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565) (2016)
- ⭐ Anthropic, [Transformer Circuits Thread](https://transformer-circuits.pub/)
- ⭐ Hubinger et al., [Sleeper Agents](https://arxiv.org/abs/2401.05566) (2024)
- Greenblatt et al., [Alignment Faking in Large Language Models](https://arxiv.org/abs/2412.14093) (2024)
- Meinke et al., [Frontier Models are Capable of In-context Scheming](https://arxiv.org/abs/2412.04984) (2024)
- Greenblatt et al., [AI Control](https://arxiv.org/abs/2312.06942) (2023)
- Burns et al., [Weak-to-Strong Generalization](https://arxiv.org/abs/2312.09390) (2023)
- Neel Nanda, [Mechanistic interpretability quickstart](https://www.neelnanda.io/mechanistic-interpretability/quickstart) and [ARENA](https://www.arena.education/) curriculum
- [BlueDot Impact AI Safety courses](https://bluedot.org/)

## Check yourself

1. Distinguish outer alignment, inner alignment and goal misgeneralization with examples.
2. What did the Sleeper Agents paper show about safety training?
3. What is superposition, and how do sparse autoencoders address it?
4. What is the "AI control" approach, and how does it relate to harness engineering?
5. Why shouldn't you rely on model alignment as your security boundary?
