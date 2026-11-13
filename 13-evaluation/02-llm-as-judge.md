# LLM-as-Judge

Many qualities of LLM output (helpfulness, faithfulness, tone, correctness of free-form answers) can't be checked with string matching. An **LLM judge** grades outputs against criteria. Done well, it scales human judgment; done badly, it produces confident, meaningless numbers.

## 1. Modes

| Mode | Prompt shape | Best for |
|------|-------------|----------|
| **Pointwise, binary** | "Does this response satisfy criterion X? PASS/FAIL, with reasoning" | Most application evals; clear, actionable |
| Pointwise, scale | "Rate 1–5 on X" | Avoid unless anchored with detailed level descriptions; scales drift and compress |
| **Pairwise** | "Which response is better for this request, A or B?" | Comparing two system versions; preference data |
| Reference-based | "Does the response match the reference answer's key facts?" | Correctness when you have gold answers |
| Reference-free | "Is every claim supported by the provided context?" | Faithfulness/groundedness in RAG |

## 2. Known biases

From [Zheng et al. (2023)](https://arxiv.org/abs/2306.05685) and follow-ups:

| Bias | Mitigation |
|------|-----------|
| **Position bias**: prefers the first (or second) option in pairwise | Evaluate both orders; count only consistent verdicts |
| **Verbosity bias**: prefers longer answers | Instruct to ignore length; length-controlled comparisons |
| **Self-preference**: favors outputs from its own model family | Use a different model family as judge, or several judges |
| **Leniency / sycophancy**: passes plausible-sounding wrong answers | Provide references; ask for specific evidence; binary criteria |
| **Format/style sensitivity** | Normalize formatting before judging |

Strong judges agree with humans about as often as humans agree with each other on many tasks (~80%+ on MT-Bench-style comparisons), but **only after validation on your task**.

## 3. Designing a good judge

```
You are evaluating a customer-support reply.

<criterion>
PASS if the reply (1) answers the customer's actual question, (2) contains no claims that
contradict the policy document, and (3) gives a concrete next step. Otherwise FAIL.
</criterion>

<policy_document>{policy}</policy_document>
<customer_message>{question}</customer_message>
<reply>{answer}</reply>

First, quote the parts of the reply relevant to each condition and explain whether it is met.
Then output exactly one line: VERDICT: PASS or VERDICT: FAIL
```

Principles:
- **One criterion per judge** (or clearly separated criteria). "Overall quality" judges are hard to validate and hard to act on.
- **Binary** pass/fail with a crisp definition beats Likert scales.
- **Reasoning before verdict** improves accuracy (a small chain of thought).
- **Give it what it needs**: the context, the reference answer, the policy.
- **Use few-shot examples** of borderline cases with correct verdicts and explanations.
- **Use a strong model** as judge; cost is usually small relative to the value of a correct signal.

G-Eval ([Liu et al., 2023](https://arxiv.org/abs/2303.16634)) formalized CoT + form-filling judges; Prometheus ([Kim et al., 2023](https://arxiv.org/abs/2310.08491)) trained open judge models on rubrics.

## 4. Validate the judge (non-negotiable)

```mermaid
flowchart LR
    A["Sample 100–200 real outputs"] --> B["Domain expert labels<br/>PASS/FAIL + critique"]
    B --> C["Run judge on same items"]
    C --> D["Measure agreement:<br/>TPR, TNR, Cohen's κ"]
    D --> E{"Good enough?<br/>(e.g., TPR & TNR > 90%)"}
    E -- no --> F["Read disagreements →<br/>refine criterion/examples"]
    F --> C
    E -- yes --> G["Use judge on full eval set;<br/>re-validate periodically"]
```

- Report **true positive rate** (judge says PASS when humans say PASS) and **true negative rate** separately. A judge that passes everything has high accuracy on a mostly-passing set and is useless.
- Hold out a **test split** of human labels the judge prompt was never tuned on.
- Humans' criteria also shift as they review outputs ("criteria drift"); expect to refine the rubric itself ([Shankar et al., 2024](https://arxiv.org/abs/2404.12272)).
- With known TPR/TNR you can correct the judge's raw pass rate to estimate the true pass rate.

## 5. When not to use a judge

- When a **deterministic check** works: JSON validity, schema compliance, exact answers, regexes, unit tests, SQL execution results, tool-call correctness. Code checks are cheaper, faster and more reliable.
- When stakes are high and the judge is unvalidated: use humans.

## Key resources

- ⭐ Zheng et al., [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) (2023)
- ⭐ Hamel Husain, [Creating a LLM-as-a-Judge That Drives Business Results](https://hamel.dev/blog/posts/llm-judge/)
- Liu et al., [G-Eval](https://arxiv.org/abs/2303.16634) (2023)
- Kim et al., [Prometheus](https://arxiv.org/abs/2310.08491) (2023)
- Shankar et al., [Who Validates the Validators?](https://arxiv.org/abs/2404.12272) (2024)
- Gu et al., [A Survey on LLM-as-a-Judge](https://arxiv.org/abs/2411.15594) (2024)

## Check yourself

1. Why do binary judges usually beat 1–10 scales?
2. Describe three judge biases and a mitigation for each.
3. Your judge has 95% accuracy against humans. Why might it still be useless?
4. Write a judge prompt for "the answer is fully supported by the retrieved context."
5. List four things you'd check with code instead of a judge.
