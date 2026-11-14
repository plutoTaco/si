# Alignment: RLHF, DPO & Constitutional AI

## 1. Why pretraining isn't enough

A base model imitates the internet. Ask it a question and it may answer, continue with more questions, produce toxic text, or confidently make things up, because all of those occur in its training data. **Alignment** post-training shapes the model to be **helpful, honest and harmless** (HHH; [Askell et al., 2021](https://arxiv.org/abs/2112.00861)) and to follow a specification of intended behavior.

The core difficulty: "good response" is easy for humans to *recognize* and hard to *write down* as a loss function. So we learn it from **human preferences**.

## 2. RLHF: the classic pipeline (InstructGPT)

```mermaid
flowchart LR
    subgraph S1["Step 1 · SFT"]
        a1["Prompts + human-written<br/>demonstrations"] --> a2["Fine-tune base model<br/>→ π_SFT"]
    end
    subgraph S2["Step 2 · Reward model"]
        b1["Sample 2+ responses per prompt"] --> b2["Humans rank them"] --> b3["Train RM r_φ(x, y)<br/>(Bradley–Terry)"]
    end
    subgraph S3["Step 3 · RL (PPO)"]
        c1["Policy generates y for x"] --> c2["RM scores y"] --> c3["PPO update with<br/>KL penalty to π_ref"]
        c3 --> c1
    end
    S1 --> S2 --> S3
```

From [Christiano et al. (2017)](https://arxiv.org/abs/1706.03741) → [Stiennon et al. (2020)](https://arxiv.org/abs/2009.01325) → [Ouyang et al. (2022)](https://arxiv.org/abs/2203.02155). Headline InstructGPT result: labelers preferred outputs of the **1.3B** RLHF model over the **175B** GPT-3.

### The reward model

A transformer (usually initialized from the SFT model) with a scalar head, trained on pairs where $y_w$ was preferred over $y_l$:

```math
\mathcal{L}_{RM} = -\mathbb{E}_{(x, y_w, y_l)}\Big[\log\sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)\Big]
```

This is the **Bradley–Terry** model: $P(y_w \succ y_l) = \sigma(r_w - r_l)$. Only reward *differences* matter.

### The RL objective

```math
\max_{\pi_\theta}\; \mathbb{E}_{x\sim\mathcal{D},\, y\sim\pi_\theta(\cdot|x)}\big[r_\phi(x,y)\big] \;-\; \beta\,\mathbb{D}_{\mathrm{KL}}\big[\pi_\theta(y|x)\,\|\,\pi_{\text{ref}}(y|x)\big]
```

The KL term keeps the policy near the SFT/reference model, preserving fluency and knowledge and limiting **reward hacking**.

### PPO, briefly

Treat each generated token as an action. **PPO** ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)) maximizes a *clipped* surrogate so that each update can't move the policy too far:

```math
\mathcal{L}^{\text{CLIP}} = \mathbb{E}_t\Big[\min\big(\rho_t A_t,\; \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,A_t\big)\Big], \qquad \rho_t = \frac{\pi_\theta(a_t|s_t)}{\pi_{\text{old}}(a_t|s_t)}
```

Advantages $A_t$ come from a learned **value model** (critic) via GAE ([Schulman et al., 2015](https://arxiv.org/abs/1506.02438)). RLHF-PPO therefore juggles **four models**: policy, reference, reward model, value model. That is expensive and finicky, which motivated simpler methods. (Where PPO comes from, and how policy gradients and critics work, is derived step by step in [01-ml-foundations/09](../01-ml-foundations/09-deep-rl-and-policy-gradients.md).)

## 3. Failure modes of preference optimization

- **Reward hacking / over-optimization**: the policy exploits RM flaws; true quality rises, then falls as the proxy reward keeps rising ([Gao et al., 2022](https://arxiv.org/abs/2210.10760)).
- **Length bias**: RMs (and humans) tend to prefer longer answers, so verbosity creeps in.
- **Sycophancy**: telling people what they want to hear gets rewarded ([Sharma et al., 2023](https://arxiv.org/abs/2310.13548)).
- **Mode collapse**: lower diversity and worse calibration than the base model.
- **Labeler disagreement and bias**: "human preference" is many humans with different values.

## 4. Direct Preference Optimization (DPO)

[Rafailov et al. (2023)](https://arxiv.org/abs/2305.18290) observed that the KL-regularized objective above has a **closed-form optimal policy**:

```math
\pi^*(y|x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y|x)\,\exp\!\Big(\frac{1}{\beta}r(x,y)\Big)
```

Rearranged, the reward is implied by the policy:

```math
r(x,y) = \beta\log\frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta\log Z(x)
```

Substitute into Bradley–Terry. The intractable $Z(x)$ **cancels** in the difference $r(x,y_w) - r(x,y_l)$, leaving a simple classification loss on the policy itself:

```math
\boxed{\mathcal{L}_{\text{DPO}} = -\mathbb{E}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right]}
```

"Your language model is secretly a reward model." No reward model, no sampling during training, no value network: just two forward passes (policy and frozen reference) per pair.

```mermaid
flowchart LR
    subgraph RLHF["RLHF (PPO)"]
        direction LR
        p1["Preferences"] --> rm["Reward model"] --> ppo["PPO loop:<br/>sample, score, update<br/>(4 models)"]
    end
    subgraph DPO["DPO"]
        direction LR
        p2["Preferences"] --> dpo["Supervised loss on<br/>(chosen, rejected) log-ratios<br/>(2 models)"]
    end
```

### The DPO family

| Method | Change |
|--------|--------|
| IPO ([Azar et al., 2023](https://arxiv.org/abs/2310.12036)) | Squared loss; avoids overfitting to deterministic preferences |
| KTO ([Ethayarajh et al., 2024](https://arxiv.org/abs/2402.01306)) | Needs only thumbs-up/down labels, not pairs |
| ORPO ([Hong et al., 2024](https://arxiv.org/abs/2403.07691)) | Merges SFT and preference loss; no reference model |
| SimPO ([Meng et al., 2024](https://arxiv.org/abs/2405.14734)) | Length-normalized, reference-free |
| Online / iterative DPO | Generate fresh pairs from the current policy each round, closing much of the gap to online RL |

**DPO vs PPO in practice:** offline DPO is cheap, stable and widely used for style and safety tuning. Well-tuned **online RL** generally wins at the frontier, especially when rewards are verifiable ([Xu et al., 2024](https://arxiv.org/abs/2404.10719); [Ivison et al., 2024](https://arxiv.org/abs/2406.09279)). Many pipelines use both: SFT → DPO → RL.

## 5. RLAIF and Constitutional AI

Human labels are slow, expensive and inconsistent. **Constitutional AI** ([Bai et al., 2022](https://arxiv.org/abs/2212.08073)) replaces most harmlessness labels with AI feedback guided by a written set of principles (a "constitution"):

```mermaid
flowchart TB
    subgraph SL["Supervised phase"]
        direction LR
        r1["Model responds to<br/>red-team prompt"] --> r2["Model critiques its response<br/>against a principle"] --> r3["Model revises"] --> r4["SFT on revisions"]
    end
    subgraph RL["RL phase (RLAIF)"]
        direction LR
        s1["Sample response pairs"] --> s2["AI judge picks better one<br/>per constitution"] --> s3["Train preference model"] --> s4["RL against it"]
    end
    SL --> RL
```

Benefits: scalable, transparent (the principles are written down and can be inspected), and less evasive ("harmless but not helpful") than pure human-labeled harmlessness training. RLAIF can match RLHF on several tasks ([Lee et al., 2023](https://arxiv.org/abs/2309.00267)).

**Specification-driven alignment** has since become standard: labs publish model specifications or constitutions describing intended behavior, and train models to reason about them. **Deliberative alignment** trains reasoning models to explicitly recall and reason over the safety spec before answering ([Guan et al., 2024](https://arxiv.org/abs/2412.16339)).

## 6. Where this sits in a 2026 pipeline

```mermaid
flowchart LR
    SFT["SFT<br/>(format, persona, CoT)"] --> PO["Preference optimization<br/>(DPO-family and/or RM + RL)<br/>helpfulness, style, harmlessness"]
    PO --> RLVR["Large-scale RL with verifiable rewards<br/>+ rubric / model-graded rewards<br/>(reasoning, coding, agents)"]
    RLVR --> SAFE["Safety training, spec compliance,<br/>red-teaming → targeted fixes"]
```

Reward signals now mix: **verifiers** (unit tests, math checkers), **reward models** trained on human/AI preferences, **rubric-based LLM judges**, and **human spot checks**. See [06-rl-for-reasoning](06-rl-for-reasoning.md).

## Key resources

- ⭐ Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (2022)
- ⭐ Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) (2023)
- ⭐ Bai et al., [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073) (2022)
- ⭐ Nathan Lambert, [RLHF Book](https://rlhfbook.com/)
- Bai et al., [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862) (2022)
- Christiano et al., [Deep RL from Human Preferences](https://arxiv.org/abs/1706.03741) (2017)
- Gao et al., [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) (2022)
- Casper et al., [Open Problems and Fundamental Limitations of RLHF](https://arxiv.org/abs/2307.15217) (2023)
- Hugging Face, [Illustrating RLHF](https://huggingface.co/blog/rlhf)

## Check yourself

1. Write the reward-model loss and explain why only reward differences matter.
2. Why does the RLHF objective include a KL penalty? What happens without it?
3. Derive the DPO loss from the closed-form optimal policy. Why does $Z(x)$ cancel?
4. Name four failure modes of RLHF and one mitigation each.
5. How does Constitutional AI reduce reliance on human labels?
