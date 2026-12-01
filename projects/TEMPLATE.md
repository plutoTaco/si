# Project Write-up Template

> Copy this into your project's `README.md`. Recruiters skim the first screen; engineers read the rest. Put the result first.

```markdown
# <Project name>

<One sentence: what it does and the headline result, with a number.>

![architecture](docs/architecture.png)   <!-- or a Mermaid diagram -->

## Results

| System | <Main quality metric> | <Second metric> | Cost / 1K requests | p95 latency |
|--------|-----------------------|-----------------|--------------------|-------------|
| Baseline (simplest thing) | | | | |
| Strong off-the-shelf option | | | | |
| **This project** | | | | |

<How the numbers were measured: dataset size, number of runs or seeds, confidence intervals.>

## Quickstart

    git clone ... && cd ...
    make setup && make demo        # one command, works on a fresh machine

## Problem

Who has this problem, why existing options fall short, and what "good" means (the metric).

## Approach

The architecture, and the 2–4 design decisions that mattered, each with the alternative you rejected and why.

## Ablations

| Change (one at a time) | Metric | Δ vs previous |
|------------------------|--------|---------------|

## Failure analysis

The top failure categories from reading real outputs, with counts and examples, and which ones you fixed.

## What didn't work

Ideas you tried that failed or weren't worth their cost. This section signals maturity.

## Limitations and next steps

Known weaknesses, what you'd do with 10× data, traffic or budget, and open questions.

## Reproducibility

Versions, hardware, random seeds, data sources and licenses, and how to rerun every number above.
```

## Checklist

- [ ] The headline number is in the first two lines
- [ ] A baseline and a strong alternative are in the results table
- [ ] Every number says how it was measured
- [ ] Setup works from a fresh clone (test it in a clean container)
- [ ] There's a diagram
- [ ] "What didn't work" isn't empty
- [ ] Data sources, licenses and any personal data handling are stated
