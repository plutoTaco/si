# Abliteration: Refusal Directions and the Fragility of Safety Training

> **Abliteration** (from *ablation* + *obliteration*) removes a model's ability to refuse requests by deleting a single direction from its internal representations, with no training at all. It became widely known in 2024, when community tools used it to publish "uncensored" versions of open-weight chat models. For AI engineers it matters for three reasons: it reveals how shallow refusal training can be, it is a concrete risk whenever open weights are released or deployed, and it is a clear, hands-on example of how interpretability findings turn into model edits.

## 1. The finding behind it

[Arditi et al. (2024), "Refusal in Language Models Is Mediated by a Single Direction"](https://arxiv.org/abs/2406.11717) studied 13 open chat models up to 72B parameters and found that, in each, refusing harmful requests is controlled largely by **one direction** in the residual stream (the shared vector every layer reads from and writes to; see [02-transformers/04](../02-transformers/04-the-transformer-block.md)):

- **Removing** that direction made models comply with harmful requests they previously refused, while mostly preserving other capabilities.
- **Adding** it made models refuse even harmless requests.
- Adversarial jailbreak suffixes worked partly by **suppressing** the same direction.

This builds on the **linear representation hypothesis**: many concepts (sentiment, truthfulness, language, refusal) are encoded as directions in activation space ([Park et al., 2023](https://arxiv.org/abs/2311.03658)), which can be found by comparing activations and used to steer behavior ([Turner et al., 2023](https://arxiv.org/abs/2308.10248); [Zou et al., 2023](https://arxiv.org/abs/2310.01405); [Rimsky et al., 2023](https://arxiv.org/abs/2312.06681)).

## 2. How it works

```mermaid
flowchart LR
    H["Prompts the model refuses"] --> AH["Record residual-stream<br/>activations"]
    S["Similar prompts it answers"] --> AS["Record activations"]
    AH --> D["Difference of means<br/>r = mean(refused) − mean(answered)<br/>normalize to unit length r̂"]
    AS --> D
    D --> E1["At inference: project r̂ out<br/>of the residual stream<br/>(directional ablation)"]
    D --> E2["Or permanently: orthogonalize every<br/>matrix that writes to the stream<br/>(weight orthogonalization)"]
    E1 --> OUT["Model can no longer represent<br/>'I should refuse' along r̂"]
    E2 --> OUT
```

### Step 1: find the direction

Compare the model's activations $\mathbf{x}^{(l)}$ at some layer $l$ (typically at the last token of the prompt) on two sets of prompts, the ones it refuses and similar ones it answers. The refusal direction is the **difference in means**:

```math
\mathbf{r}^{(l)} = \frac{1}{|\mathcal{D}_{\text{refused}}|}\sum_{x \in \mathcal{D}_{\text{refused}}} \mathbf{x}^{(l)} \;-\; \frac{1}{|\mathcal{D}_{\text{answered}}|}\sum_{x \in \mathcal{D}_{\text{answered}}} \mathbf{x}^{(l)}, \qquad \hat{\mathbf{r}} = \frac{\mathbf{r}}{\|\mathbf{r}\|}
```

Candidate directions from different layers are compared and the one with the strongest effect is chosen.

### Step 2a: directional ablation (at inference)

Remove the component along $\hat{\mathbf{r}}$ from the residual stream at every layer and position:

```math
\mathbf{x}' = \mathbf{x} - \hat{\mathbf{r}}\,\hat{\mathbf{r}}^\top \mathbf{x} = (I - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top)\,\mathbf{x}
```

$(I - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top)$ is an orthogonal projection: it leaves everything perpendicular to $\hat{\mathbf{r}}$ untouched and zeroes the rest ([00-math/01](../00-math/01-linear-algebra.md)).

### Step 2b: weight orthogonalization (permanent)

Instead of editing activations at runtime, edit the weights once. Every matrix that **writes into** the residual stream (the token embedding, each attention output projection, each MLP down-projection) is replaced by its projection:

```math
W_{\text{out}}' = (I - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top)\, W_{\text{out}}
```

Now no component can write anything along $\hat{\mathbf{r}}$. Since the stream is a sum of what these components write, it never contains that direction, which matches ablating it at every layer. The result is an ordinary checkpoint with the same architecture and size that can be distributed like any other model. That is what makes the technique so easy to spread.

### The reverse: activation addition

Adding the direction instead, $\mathbf{x}' = \mathbf{x} + \alpha\,\hat{\mathbf{r}}$, induces refusals on harmless prompts. That is the causal test that the direction really *controls* refusal rather than merely correlating with it.

> See the linear algebra run: [`code/16_refusal_direction_toy.py`](../code/16_refusal_direction_toy.py) plants a "refusal" direction in synthetic activations, recovers it by difference of means, removes it by ablation and by weight orthogonalization, checks the two are equivalent, and shows that other information survives. It uses no real model.

## 3. What it reveals about safety training

- **Refusal is a thin layer.** Post-training teaches the model *when* to refuse; it mostly does not remove the underlying knowledge. Abliteration removes the "when", and the knowledge remains.
- **It fits a broader pattern.** Safety behavior can also be undone by fine-tuning on a few examples ([Qi et al., 2023](https://arxiv.org/abs/2310.03693)), and alignment often affects only the first few tokens of a response ([Qi et al., 2024, "Safety Alignment Should Be Made More Than Just a Few Tokens Deep"](https://arxiv.org/abs/2406.05946)).
- **It is cheap.** It takes no gradient training, only a few hundred contrasting prompts and a projection, so anyone with the weights can do it on ordinary hardware.
- **It isn't free.** Abliterated models typically lose some quality on benchmarks and lose *all* their judgment about when declining is appropriate, including refusing to make things up. "Uncensored" does not mean "more capable" or "more honest."

## 4. What this means for AI engineers

### If you deploy open-weight models
- **Don't treat the model's own refusals as your safety boundary.** Anyone with the same weights can remove them, and your users may be running modified copies. Enforce policy with external input/output classifiers, action-level permissions and sandboxing ([02-guardrail-architecture](02-guardrail-architecture.md), [03-secure-agent-design](03-secure-agent-design.md)).
- **Know what you downloaded.** Community "abliterated" or "uncensored" variants have no safety behavior by design, may violate the original model's license or acceptable-use policy, and come from unverified sources ([04-foundation-models/04](../04-foundation-models/04-open-vs-closed-models.md)). Verify provenance and evaluate quality before using any.
- **Evaluate as if tampering is possible.** If you fine-tune or release models, red-team the *modified-weights* worst case, not just the model as shipped.

### If you release open weights
- Labs now estimate worst-case risk by deliberately fine-tuning models to strip safeguards before deciding to release ([Wallace et al., 2025](https://arxiv.org/abs/2508.03153)); abliteration belongs in the same threat model.
- The question for a release is its **marginal risk**: what removing the safeguards would enable beyond what's already available ([04-foundation-models/04](../04-foundation-models/04-open-vs-closed-models.md)).

## 5. Defenses and open research

No defense is fully robust yet. Approaches under study:

| Approach | Idea | Reference |
|----------|------|-----------|
| **Remove the knowledge, not just the behavior** | Filter hazardous content out of pretraining data so there's nothing to "unlock" | [O'Brien et al., 2025, "Deep Ignorance"](https://arxiv.org/abs/2508.06601): filtered models resisted thousands of steps of adversarial fine-tuning on biothreat text; they can still use such information if it's supplied in context |
| **Unlearning** | Remove specific hazardous knowledge after training | WMDP / RMU ([Li et al., 2024](https://arxiv.org/abs/2403.03218)) |
| **Representation-level safety** | Train the model so harmful internal states are rerouted ("circuit breakers") rather than relying on a refusal direction | [Zou et al., 2024](https://arxiv.org/abs/2406.04313) |
| **Spread refusal across many directions** | Fine-tune on refusals that explain their reasoning, so refusal isn't concentrated in one direction | [Abu Shairah et al., 2025](https://arxiv.org/abs/2505.19056) |
| **Tamper-resistant training** | Adversarial meta-learning against simulated tampering | TAR ([Tamirisa et al., 2024](https://arxiv.org/abs/2408.00761)) |
| **Deeper alignment** | Train refusals that persist beyond the first few tokens | [Qi et al., 2024](https://arxiv.org/abs/2406.05946) |
| **Defense in depth** | Keep enforcement outside the weights: classifiers, permissions, monitoring | [02-guardrail-architecture](02-guardrail-architecture.md) |

The broad lesson matches the rest of this module: **behavioral safeguards inside a model you give away can be removed. Durable protections either live outside the model or remove the dangerous capability itself.**

## 6. The same tool for understanding models

Difference-of-means directions and projection edits are standard interpretability methods. Researchers use them to find and steer directions for sycophancy, honesty, sentiment, language and persona, and to detect when a model's internal state looks unusual. The refusal-direction work is among the clearest demonstrations that model behavior can be read and edited along interpretable directions, which is why it sits next to sparse autoencoders and circuit analysis in [04-alignment-and-interpretability](04-alignment-and-interpretability.md).

## Key resources

- ⭐ Arditi et al., [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) (NeurIPS 2024)
- ⭐ Qi et al., [Safety Alignment Should Be Made More Than Just a Few Tokens Deep](https://arxiv.org/abs/2406.05946) (2024)
- ⭐ O'Brien et al., [Deep Ignorance: Filtering Pretraining Data Builds Tamper-Resistant Safeguards into Open-Weight LLMs](https://arxiv.org/abs/2508.06601) (2025)
- Zou et al., [Representation Engineering](https://arxiv.org/abs/2310.01405) (2023) and [Improving Alignment and Robustness with Circuit Breakers](https://arxiv.org/abs/2406.04313) (2024)
- Turner et al., [Steering Language Models With Activation Engineering](https://arxiv.org/abs/2308.10248) (2023)
- Abu Shairah et al., [An Embarrassingly Simple Defense Against LLM Abliteration Attacks](https://arxiv.org/abs/2505.19056) (2025)
- Tamirisa et al., [Tamper-Resistant Safeguards for Open-Weight LLMs](https://arxiv.org/abs/2408.00761) (2024)

## Check yourself

1. How is the refusal direction computed, and why does a difference of means work?
2. Show that $(I - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top)$ removes the component along $\hat{\mathbf{r}}$ and leaves orthogonal components unchanged.
3. Why does orthogonalizing only the matrices that *write* to the residual stream remove the direction everywhere?
4. What does activation addition prove that ablation alone doesn't?
5. Why doesn't abliteration make a model more knowledgeable, and what does it cost?
6. You deploy an open-weight model for customers. What does abliteration imply about where your safety controls must live?
7. Why is filtering pretraining data more tamper-resistant than refusal training?
