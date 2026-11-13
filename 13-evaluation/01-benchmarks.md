# Benchmarks

## 1. The major benchmarks (2026)

Benchmarks saturate fast: a new benchmark typically goes from "frontier models score 10–30%" to "saturated" in 1–3 years. Know what each measures and whether it still discriminates between models.

| Capability | Benchmark | What it measures | Status |
|-----------|-----------|------------------|--------|
| Broad knowledge | MMLU ([Hendrycks et al., 2020](https://arxiv.org/abs/2009.03300)) | 57-subject multiple choice | Saturated, some label errors |
| | MMLU-Pro ([Wang et al., 2024](https://arxiv.org/abs/2406.01574)) | Harder, 10 options, more reasoning | Near saturation at the frontier |
| Expert reasoning | GPQA Diamond ([Rein et al., 2023](https://arxiv.org/abs/2311.12022)) | "Google-proof" PhD-level science questions | Near saturation at the frontier |
| | Humanity's Last Exam ([Phan et al., 2025](https://arxiv.org/abs/2501.14249)) | Expert-written questions at the frontier of knowledge | Still discriminating |
| Math | GSM8K, MATH ([Hendrycks et al., 2021](https://arxiv.org/abs/2103.03874)) | Grade-school / competition math | Saturated |
| | AIME (yearly), FrontierMath ([Glazer et al., 2024](https://arxiv.org/abs/2411.04872)) | Competition / research-level math | AIME near saturation; FrontierMath discriminating |
| Code | HumanEval ([Chen et al., 2021](https://arxiv.org/abs/2107.03374)) | Function-level synthesis, pass@k | Saturated |
| | LiveCodeBench ([Jain et al., 2024](https://arxiv.org/abs/2403.07974)) | Fresh contest problems over time (contamination-resistant) | Active |
| | **SWE-bench Verified** ([Jimenez et al., 2023](https://arxiv.org/abs/2310.06770)) | Resolve real GitHub issues in real repos; tests decide | Standard for coding agents; high scores at the frontier, harder variants emerging |
| | Terminal-Bench | Complete tasks in a terminal environment | Active |
| Agents & tools | τ-bench / τ²-bench ([Yao et al., 2024](https://arxiv.org/abs/2406.12045)) | Tool use + policy following with simulated users; reports **pass^k** reliability | Active |
| | GAIA ([Mialon et al., 2023](https://arxiv.org/abs/2311.12983)) | General assistant tasks needing browsing, tools, reasoning | Active |
| | WebArena ([Zhou et al., 2023](https://arxiv.org/abs/2307.13854)), OSWorld ([Xie et al., 2024](https://arxiv.org/abs/2404.07972)) | Web / desktop computer use | Active |
| | BrowseComp ([Wei et al., 2025](https://arxiv.org/abs/2504.12516)) | Hard-to-find information via browsing | Active |
| Abstraction | ARC-AGI ([Chollet, 2019](https://arxiv.org/abs/1911.01547)) and ARC-AGI-2 | Novel visual pattern puzzles, easy for humans | Discriminating |
| Instruction following | IFEval ([Zhou et al., 2023](https://arxiv.org/abs/2311.07911)) | Verifiable formatting constraints | Near saturation |
| Long context | RULER ([Hsieh et al., 2024](https://arxiv.org/abs/2404.06654)), needle-in-a-haystack | Retrieval and reasoning over long inputs | NIAH saturated; harder variants discriminate |
| Human preference | LMArena / Chatbot Arena ([Chiang et al., 2024](https://arxiv.org/abs/2403.04132)) | Crowd pairwise votes → Elo/Bradley–Terry ratings | Widely watched; style-sensitive |
| Autonomy horizon | METR time horizons ([Kwa et al., 2025](https://arxiv.org/abs/2503.14499)) | Length of tasks agents complete at 50% reliability | Doubling ~every 7 months |
| Safety | HarmBench, AgentDojo, lab dangerous-capability evals | Jailbreak/injection robustness, hazardous knowledge | Active |

## 2. How to read a benchmark score

Ask:
1. **What exactly is measured?** Format (multiple choice vs generation vs agentic), grading (exact match, tests, judge), number of items.
2. **Under what settings?** Shots, prompt template, thinking budget, tools allowed, pass@1 vs pass@k vs majority@k, scaffold/harness used. Agent scores depend heavily on the harness.
3. **Is the difference statistically meaningful?** A 1–2 point gap on a few hundred items is usually noise ([00-math/03](../00-math/03-probability-and-statistics.md); [Miller, 2024](https://arxiv.org/abs/2411.00640)).
4. **Is it contaminated?** Was the test set public before the model's training cutoff?
5. **Does it predict my use case?** Usually only loosely.

## 3. Pitfalls

- **Contamination**: test items leak into pretraining data, inflating scores. Defenses: post-cutoff test sets (LiveCodeBench, fresh AIME), private held-out sets, canary strings, perturbation tests (rephrase or change numbers and see if accuracy drops; e.g., GSM-Symbolic, [Mirzadeh et al., 2024](https://arxiv.org/abs/2410.05229)).
- **Saturation**: when everyone scores 95%, remaining errors are often label noise.
- **Prompt sensitivity**: formatting changes can move scores by several points ([Sclar et al., 2023](https://arxiv.org/abs/2310.11324)).
- **Benchmark-specific tuning ("benchmaxxing")**: optimizing for a leaderboard rather than general capability. Concerns about selective reporting and private testing on arenas are documented in [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879) (Singh et al., 2025).
- **Style over substance**: human-preference leaderboards reward formatting, length and confidence; look at style-controlled rankings.
- **Harness confounds**: an agent benchmark measures model + harness together.

## 4. Running benchmarks yourself

- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) (EleutherAI): the standard for base-model benchmarks
- [Inspect AI](https://inspect.aisi.org.uk/) (UK AISI): evals for models and agents, with sandboxes and many prebuilt benchmarks
- [HELM](https://crfm.stanford.edu/helm/) (Stanford): holistic, multi-metric evaluation
- [SWE-bench harness](https://github.com/SWE-bench/SWE-bench): containerized repo evaluation

Use public benchmarks to **shortlist** models; use **your own evals** to choose.

## Key resources

- ⭐ Liang et al., [HELM](https://arxiv.org/abs/2211.09110) (2022)
- ⭐ Jimenez et al., [SWE-bench](https://arxiv.org/abs/2310.06770) (2023)
- ⭐ Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024)
- Chiang et al., [Chatbot Arena](https://arxiv.org/abs/2403.04132) (2024)
- Yao et al., [τ-bench](https://arxiv.org/abs/2406.12045) (2024)
- Epoch AI, [Benchmarking hub](https://epoch.ai/benchmarks)

## Check yourself

1. Why is MMLU no longer useful for comparing frontier models?
2. Name three ways benchmark contamination can be detected or mitigated.
3. Two agents score 62% and 65% on SWE-bench Verified with different harnesses. What can you conclude?
4. What does pass^k measure in τ-bench, and why does it matter for production?
5. Why might a model that tops LMArena be wrong for your support-bot use case?
