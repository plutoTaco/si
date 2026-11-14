# Test-Time Compute

> **Test-time (inference-time) compute** is computation spent *while answering* rather than while training. The key 2024 finding: for many problems, spending more compute at inference can substitute for a much larger model.

## 1. Two ways to spend it

```mermaid
flowchart TB
    subgraph PAR["Parallel: sample many, pick one"]
        direction LR
        p["prompt"] --> s1["sample 1"] & s2["sample 2"] & s3["sample …N"]
        s1 & s2 & s3 --> sel["select: vote / verifier / reward model"]
    end
    subgraph SEQ["Sequential: think longer, revise"]
        direction LR
        q["prompt"] --> r1["attempt"] --> r2["critique & revise"] --> r3["…"] --> r4["final"]
    end
```

| | Parallel (best-of-N, voting, search) | Sequential (long CoT, revision) |
|---|---|---|
| Latency | Low (runs concurrently) | High (serial tokens) |
| Good when | Model can solve the problem sometimes; a selector exists | Problem needs building on previous steps |
| Needs | A verifier, reward model or vote | A model trained to use long chains well |
| Example | Self-consistency; pass@k with unit tests | o1/R1-style reasoning |

Modern systems combine both: reasoning models (sequential) sampled several times with selection (parallel).

## 2. Coverage scales, selection is the bottleneck

[Brown et al. (2024), "Large Language Monkeys"](https://arxiv.org/abs/2407.21787): the fraction of problems solved by **at least one** of $k$ samples (coverage, pass@k) grows log-linearly with $k$ over orders of magnitude. With 250 samples, a small open model solved more SWE-bench Lite issues than the single-sample state of the art at the time.

But coverage only counts if you can **pick** the right sample:
- With a **perfect verifier** (unit tests, proof checker), repeated sampling is extremely effective.
- With **majority vote** or **reward models**, gains plateau, because selection errors grow as the pool grows.

**Verification is the bottleneck of test-time scaling.** This is the same lesson as RLVR training ([05-training/06](../05-training/06-rl-for-reasoning.md)): wherever you can verify, you can scale.

## 3. Verifiers: outcome vs process reward models

| | Outcome Reward Model (ORM) | Process Reward Model (PRM) |
|---|---|---|
| Scores | The final answer / whole solution | **Each step** of the reasoning |
| Training data | (solution, correct?) labels, cheap to get automatically | Step-level labels: human (PRM800K) or estimated by rollouts (Math-Shepherd) |
| Strength | Simple | Denser signal; can guide search step by step and catch "right answer, wrong reasoning" |
| Weakness | Rewards lucky guesses | Expensive labels; hackable; "what is a step?" |

[Lightman et al. (2023), "Let's Verify Step by Step"](https://arxiv.org/abs/2305.20050) found process supervision beat outcome supervision for selecting among samples on MATH, and released PRM800K. [Math-Shepherd](https://arxiv.org/abs/2312.08935) estimated step labels automatically from Monte-Carlo rollouts. **Generative verifiers** (an LLM that reasons about whether a solution is correct, then outputs a verdict) are often stronger than scalar-head RMs ([Zhang et al., 2024](https://arxiv.org/abs/2408.15240)).

## 4. Search

With a step-level scorer you can run search over reasoning steps:

- **Beam search with a PRM**: keep the top-$b$ partial solutions by PRM score at each step.
- **Lookahead / MCTS**: expand promising branches, back up value estimates (AlphaGo-style). Effective in narrow domains (AlphaProof for formal math), hard to make work in open-ended language.

## 5. Compute-optimal test-time scaling

[Snell et al. (2024)](https://arxiv.org/abs/2408.03314):
- The best strategy depends on **problem difficulty**: easy problems benefit from sequential revision; hard ones from broader parallel search; the hardest from neither (need a better model).
- Allocating test-time compute **adaptively per prompt** was ~4× more efficient than best-of-N.
- On problems where a small model has non-trivial success, extra test-time compute could outperform a **14× larger** model.

```mermaid
flowchart LR
    Q["Query"] --> D{"Estimated difficulty"}
    D -- easy --> E["Answer directly<br/>(System 1)"]
    D -- medium --> M["Think / revise<br/>(sequential)"]
    D -- hard --> H["Think + sample N + verify<br/>(parallel + sequential)"]
    D -- "beyond model" --> X["Escalate to a bigger model,<br/>a tool, or a human"]
```

## 6. Controlling thinking length

- **Budget forcing** ([s1, Muennighoff et al., 2025](https://arxiv.org/abs/2501.19393)): fine-tune on just 1,000 high-quality reasoning traces, then control length at inference: stop thinking early by forcing the end-of-thinking token, or extend it by suppressing that token and appending "Wait". Accuracy scaled with the thinking budget.
- **API-level thinking budgets / effort settings**: most providers expose a parameter (e.g., a token budget or low/medium/high effort) that trades latency and cost for accuracy.
- **Adaptive thinking**: models trained to decide for themselves how long to think, so easy questions get short thoughts.

## 7. The economics

Test-time compute shifts cost from training (paid once) to inference (paid per query):

```math
\text{cost per task} = (\text{input tokens} \times p_{in}) + (\text{thinking tokens} + \text{output tokens}) \times p_{out} \;\times\; N_{\text{samples}}
```

Reasoning can multiply output tokens 10–100× and latency from seconds to minutes. Engineering levers:
- **Route** easy queries to non-thinking modes; set budgets per task type
- **Cache** stable prompt prefixes ([07-inference](../07-inference/))
- **Distill** reasoning into small models for high-volume tasks, or distill System 2 answers into a System 1 model ([05-training/08](../05-training/08-knowledge-distillation.md))
- **Measure cost per successful task**, not cost per token

## Key resources

- ⭐ Snell et al., [Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314) (2024)
- ⭐ Brown et al., [Large Language Monkeys: Scaling Inference Compute with Repeated Sampling](https://arxiv.org/abs/2407.21787) (2024)
- ⭐ Lightman et al., [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) (2023)
- Muennighoff et al., [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393) (2025)
- Wang et al., [Math-Shepherd](https://arxiv.org/abs/2312.08935) (2023)
- Zhang et al., [Generative Verifiers](https://arxiv.org/abs/2408.15240) (2024)
- Hugging Face, [Scaling test-time compute with open models](https://huggingface.co/spaces/HuggingFaceH4/blogpost-scaling-test-time-compute)

## Check yourself

1. Compare parallel and sequential test-time compute in latency, requirements and best use.
2. Why does pass@k keep rising with $k$ while majority-vote accuracy plateaus?
3. What is the difference between an ORM and a PRM? Give one advantage of each.
4. According to Snell et al., when is test-time compute better spent than model size, and when not?
5. How would you cap reasoning cost in a production app while preserving accuracy on hard queries?
