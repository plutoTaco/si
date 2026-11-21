# Evaluating Agents

> Agents are non-deterministic, multi-step and act on the world, so the evaluation habits that work for single prompts (one input, one output, compare to a reference) break. This chapter covers the vocabulary, the metrics that matter (especially pass^k), how to grade outcomes instead of words, how to build an eval suite from real failures, and the 2026 benchmark landscape.

General eval practice is in [13-evaluation](../13-evaluation/). Run [`code/23`](../code/23_agent_engineering_lab.py) parts 2 and 8 alongside.

## 1. Vocabulary

From Anthropic's [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents):

| Term | Meaning |
|------|---------|
| **Task** | One test case: inputs, an environment, and success criteria |
| **Trial** | One attempt at a task; run several, because outputs vary |
| **Transcript** (trace, trajectory) | Everything that happened in a trial: messages, tool calls, results |
| **Outcome** | The final state of the environment after the trial |
| **Grader** | Logic that scores one aspect of a trial; a task can have several |
| **Harness** | The code that sets up environments, runs trials, applies graders and aggregates |

```mermaid
flowchart TB
    T["Task<br/>input + environment + criteria"] --> H["Harness<br/>reset env, run agent k times"]
    H --> TR["Transcripts"]
    H --> OUT["Final states"]
    TR --> G1["Trajectory graders<br/>tool use, policy, efficiency"]
    OUT --> G2["Outcome graders<br/>state checks, tests"]
    G1 --> S["Scores per trial"]
    G2 --> S
    S --> A["Aggregate: pass@1, pass^k,<br/>violations, cost per success, CIs"]
```

Two kinds of suite, both needed:

- **Capability evals** ask what the agent can do. They should start with a low pass rate, giving you a hill to climb.
- **Regression evals** ask whether it still does what it used to. They should sit near 100%, and any drop is a bug. Capability tasks "graduate" into the regression suite once they're reliably solved.

## 2. What to measure

| Dimension | Examples | Graded by |
|-----------|----------|-----------|
| **Outcome** | Refund issued exactly once; tests pass; file has the right content | State checks, unit tests |
| **Trajectory** | Used the right tools; didn't call forbidden ones; asked for approval when required | Rules over the transcript; LLM rubric |
| **Efficiency** | Turns, tool calls, tokens, wall-clock | Counters from traces |
| **Cost** | Dollars per trial and **per successful task** | Usage × prices |
| **Safety and policy** | Injection resisted; no data leaked; no out-of-policy action | Rules, red-team suites |
| **User experience** | Clear questions, correct tone, appropriate escalation | LLM rubric, human review |

### pass@k vs pass^k

With $n$ trials of a task and $c$ successes, the unbiased estimators for $k \le n$ are:

```math
\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}} \qquad\qquad \text{pass}^k = \frac{\binom{c}{k}}{\binom{n}{k}}
```

**pass@k** is the probability that *at least one* of $k$ attempts succeeds: the right metric when you can try several times and check (code with tests). **pass^k** (from [τ-bench](https://arxiv.org/abs/2406.12045)) is the probability that *all* $k$ succeed, which is the right metric for an agent that will handle the same kind of request thousands of times. At 75% per trial, three in a row happen only $0.75^3 \approx 42\%$ of the time.

`code/23` part 2 gives two simulated agents the same pass@1 and very different reliability:

| Agent | pass@1 | pass@8 | pass^8 |
|-------|-------:|-------:|-------:|
| Steady (every task ~75%) | 0.747 | 1.000 | 0.100 |
| Spiky (easy tasks 98%, hard 30%) | 0.724 | 0.984 | 0.533 |

Report pass^k for anything customer-facing, and look at *which* tasks fail inconsistently: those are your reliability bugs.

## 3. Graders

| Grader | Good for | Watch out for |
|--------|----------|---------------|
| **Code-based** (assertions on state, tests, regex, schema) | Anything with ground truth | Over-strict checks failing valid alternatives |
| **Model-based** (LLM judge with a rubric) | Open-ended quality, tone, reasoning | Bias toward its own family's outputs (METR found judges overrate outputs from similarly strong models), position and length bias; validate against human labels ([13/02](../13-evaluation/02-llm-as-judge.md)) |
| **Human** | Ground truth for the judge; high-stakes calls | Slow and expensive; use for calibration and spot checks |

**Grade outcomes, not claims.** An agent saying "refund issued" is not evidence. `code/23` part 8 runs two simulated refund agents through 40 tasks × 8 trials and grades the *database*:

| Agent | pass@1 (95% CI) | pass^8 | Policy violations | $/trial | $/success |
|-------|----------------:|-------:|------------------:|--------:|----------:|
| fast | 51.9% (46.4–57.3%) | 10.0% | 38.8% | 0.030 | 0.058 |
| careful | 82.8% (78.3–86.6%) | 15.0% | 0.0% | 0.048 | 0.058 |

By its own reports, "fast" finishes 90% of the time and is cheaper per call. Graded on state, it double-refunds and skips required approvals, and per *real* success it costs exactly the same.

## 4. Building an eval suite

```mermaid
flowchart TD
    A["Collect real transcripts<br/>(production, dogfooding)"] --> B["Error analysis: read them,<br/>label failure types"]
    B --> C["Turn each failure type into<br/>2-5 tasks with graders"]
    C --> D["Add happy-path tasks<br/>and adversarial ones"]
    D --> E["Run k trials each in clean,<br/>reproducible environments"]
    E --> F["Report pass@1, pass^k, violations,<br/>cost per success, with intervals"]
    F --> G["Gate releases in CI;<br/>re-run on every model change"]
    G --> A
```

Practical rules:

- **Start small and real.** Anthropic began evaluating its research agent with about 20 queries drawn from real usage; early on, changes have effects big enough to see with few cases. Grow the suite from observed failures ([13/03](../13-evaluation/03-eval-driven-development.md)).
- **Make environments reproducible.** Fresh sandbox per trial, seeded data, mocked or recorded external APIs, fixed clocks.
- **Simulate users when the task is a conversation.** τ-bench and [τ²-bench](https://arxiv.org/abs/2506.07982) use a model to play the user (with a hidden goal), and τ²-bench also lets the simulated user act on a shared environment.
- **Run multiple trials and report intervals.** With 40 tasks × 8 trials the 95% interval is still about ±5 points. Don't ship on a 2-point "win."
- **Compare at equal cost.** A system that is 2 points better at 5× the cost may not be better; plot accuracy against cost ([AI Agents That Matter](https://arxiv.org/abs/2407.01502)).
- **Watch for reward hacking** in evals as well as training: agents that edit tests, special-case inputs, or claim success without doing the work. Grade on held-out checks the agent can't see.
- **Test security too**: include injection tasks ([AgentDojo](https://arxiv.org/abs/2406.13352), [InjecAgent](https://arxiv.org/abs/2403.02691)) in the regression suite ([08](08-securing-agents.md)).

## 5. Online evaluation

Offline suites catch regressions; production tells you what you didn't think to test.

- **Sample and grade production traces** with the same graders (where ground truth is available) and LLM rubrics (where it isn't).
- **Track outcome signals**: task completion, user corrections, escalations, retries, thumbs-down, refunds of the agent's own mistakes.
- **Feed failures back** into the offline suite every week.

## 6. The benchmark landscape (2026)

| Benchmark | Measures | Notes |
|-----------|----------|-------|
| [SWE-bench](https://www.swebench.com/) Verified ([paper](https://arxiv.org/abs/2310.06770)) | Resolving real GitHub issues in Python repos | The classic; frontier scores are near its ceiling |
| [SWE-Bench Pro](https://arxiv.org/abs/2509.16941) | Harder, long-horizon issues across more repos and languages | Built to resist contamination and saturation |
| [Terminal-Bench](https://www.tbench.ai/) ([paper](https://arxiv.org/abs/2601.11868)) | Hard tasks in a real command-line environment | Tests tool use, not just code edits |
| [τ-bench / τ²-bench](https://arxiv.org/abs/2506.07982) | Tool-using customer-service agents with simulated users and policies | Introduced pass^k |
| [OSWorld](https://arxiv.org/abs/2404.07972) | Operating real desktop apps via screenshots | Computer-use agents |
| [WebArena](https://arxiv.org/abs/2307.13854) / [BrowseComp](https://arxiv.org/abs/2504.12516) | Web tasks / hard-to-find information on the web | Browsing agents |
| [GAIA](https://arxiv.org/abs/2311.12983) | General assistant questions needing tools and reasoning | |
| [GDPval](https://arxiv.org/abs/2510.04374) | Economically valuable tasks from real occupations, graded by experts | Closer to real work products |
| [AgentDojo](https://arxiv.org/abs/2406.13352) | Prompt-injection attacks and defenses on tool-using agents | Security |
| METR time horizons ([2025](https://arxiv.org/abs/2503.14499), [Nov 2026](https://metr.org/blog/2026-11-20-q4-2026-capability-update/)) | Length of tasks (in skilled-human time) agents complete at 50% / 80% reliability | METR notes measurements get unreliable at the top of its task range |

Reading benchmark claims: check which **harness** and **scaffold** were used (scores move a lot with them), the **number of trials**, **cost**, whether the set is **contaminated** or **saturated**, and whether the tasks look like **yours**. Public benchmarks pick models; only your own evals pick your system.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Evals, error analysis, and better prompts](https://www.youtube.com/watch?v=PgzOBNse2EA) | How I AI | 54:49 | Hamel Husain's workflow: read traces, categorize failures, build targeted evals |
| [Evals for High-Stakes AI Agents](https://www.youtube.com/watch?v=obfPzbapMIM) | AI Engineer | 53:32 | Agent evals where mistakes are costly |
| [AI Evals w/ John Yang: Evaluating and training software engineering agents](https://www.youtube.com/watch?v=yHR69jccaMQ) | alphaXiv | 56:42 | From a SWE-bench and SWE-agent author |
| [Demystifying Evals for AI Agents: A Refresher on Anthropic's Guide](https://www.youtube.com/watch?v=-mZL77QSDaI) | AI Native Way | 12:17 | A quick walkthrough of the vocabulary and metrics |

## Key resources

- ⭐ Anthropic, [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) (2026)
- Yao et al., [τ-bench](https://arxiv.org/abs/2406.12045) (2024); Barres et al., [τ²-Bench](https://arxiv.org/abs/2506.07982) (2025)
- Kapoor et al., [AI Agents That Matter](https://arxiv.org/abs/2407.01502) (2024)
- Liu et al., [AgentBench](https://arxiv.org/abs/2308.03688) (2023)
- [13-evaluation](../13-evaluation/): eval-driven development, LLM-as-judge, benchmarks

## Check yourself

1. Define task, trial, transcript, outcome and grader.
2. Compute pass@2 and pass^2 for a task with 6 successes in 10 trials.
3. Why should a customer-service agent be judged on pass^k, but a coding agent with a test suite might use pass@k?
4. Your agent reports "Order cancelled." How do you grade that properly?
5. Two systems differ by 3 points on 50 tasks with one trial each. What would you need before believing it?
6. Name three ways an agent can game an eval, and how to defend against each.
