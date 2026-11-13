# Guides & Sensors

A useful frame from Birgitta Böckeler's [Harness engineering for coding agent users](https://martinfowler.com/articles/harness-engineering.html) (martinfowler.com, 2026): the harness steers the agent with two kinds of control, in the language of control systems.

```mermaid
flowchart LR
    G["GUIDES (feedforward)<br/>steer BEFORE the agent acts<br/>instructions, docs, examples,<br/>skills, plans, templates"] --> A["Agent acts"]
    A --> S["SENSORS (feedback)<br/>observe AFTER it acts<br/>tests, linters, type checks,<br/>builds, reviews, screenshots"]
    S -->|"signals the agent can self-correct from"| A
    H["Human"] -->|"steers the harness itself:<br/>adds guides and sensors<br/>when failures recur"| G
    H --> S
```

Both kinds come in two execution types:

| | **Computational** (deterministic, fast, cheap) | **Inferential** (AI-based, slower, costlier, fuzzier) |
|---|---|---|
| **Guides** | Code templates, generators, scaffolding scripts, type definitions, schema files, `init.sh` | `AGENTS.md`, architecture docs, skills, example PRs, plans written by a planning agent |
| **Sensors** | Unit/integration tests, linters, type checkers, compilers, structural/architecture tests, security scanners, coverage, performance budgets | AI code review, LLM judges against rubrics, screenshot/visual review by a VLM, sub-agent verification |

**Prefer computational sensors wherever possible**: they are reliable, cheap and fast, so they can run after every edit. Use inferential sensors for what can't be checked mechanically (readability, design intent, UX).

## 1. Guides that work

### Give the agent a map, not a manual
OpenAI's Codex team found that a giant instruction file didn't work: it crowded out the task, went stale, and everything in it competed for attention. What worked was a **short `AGENTS.md` that acts as a table of contents**, pointing into a structured `docs/` directory (architecture, conventions, plans, product specs) that the agent reads when relevant ([OpenAI, 2026](https://openai.com/index/harness-engineering/)).

```
AGENTS.md                      ← ~100 lines: what this repo is, how to build/test, where things live
docs/
├── architecture.md            ← layers, allowed dependencies, why
├── conventions/               ← naming, error handling, logging
├── plans/                     ← active and completed execution plans (versioned)
└── product/                   ← specs the agent implements against
```

### Make plans first-class artifacts
Have the agent write a plan (goal, steps, acceptance criteria), get it reviewed, check it into the repo, and update it as work proceeds. Plans survive compaction and sessions, and make agent work reviewable at the design level.

### Encode knowledge where the agent will find it
If something matters, it must be **in the repository** (or reachable by tools). Knowledge in a chat thread, a meeting or someone's head doesn't exist for the agent.

### Prefer constraints over advice
"Keep the UI layer from importing the DB layer" as prose is a guide the agent may forget. A **structural test** that fails on such imports is a sensor it can't ignore. Convert repeated advice into mechanical checks.

## 2. Sensors that work

### Fast, local, always-on
Run formatters, linters, type checks and focused tests in **post-tool hooks** after edits, so feedback arrives within the same turn. Speed matters: slow sensors get skipped (by humans and agents).

### Error messages written for agents
A custom lint rule should say what's wrong **and how to fix it**:
```
ARCH001: ui/components/Invoice.tsx imports from db/ directly.
UI code must go through services/. Use services/invoices.getInvoice() instead.
See docs/architecture.md#layers.
```
The error message *is* a just-in-time guide.

### Make the application legible to the agent
Agents can only verify what they can observe. Give them tools to:
- Run the app and drive it (browser automation, DevTools protocol, DOM snapshots, screenshots)
- Read logs, metrics and traces from the running app
- Query the database in a dev environment

OpenAI's team wired browser tooling into the agent runtime so agents could reproduce bugs, validate fixes and check UI behavior themselves ([OpenAI, 2026](https://openai.com/index/harness-engineering/)). Anthropic found that long-running coding agents marked features "done" without end-to-end checks until given browser automation to test like a user ([Anthropic, 2025](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)).

### Stop-time verification
A `stop` hook checks completion criteria before letting the agent finish: tests pass, the todo list is done, no TODO markers were left, the build succeeds. If not, the agent is sent back with the reason.

### Continuous "garbage collection"
Agents copy whatever patterns exist in the codebase, including bad ones, so drift compounds. Run recurring cleanup agents and maintainability sensors (duplication, dead code, complexity, dependency rules) on a schedule, not only at commit time ([Böckeler, Maintainability sensors](https://martinfowler.com/articles/sensors-for-coding-agents.html)).

## 3. Where sensors run

```mermaid
flowchart LR
    E["During the agent loop<br/>(post-edit hooks: lint, typecheck, unit tests)"] --> C["At commit / PR<br/>(full test suite, AI review,<br/>security scan)"]
    C --> P["In CI/CD pipeline<br/>(integration, e2e, performance)"]
    P --> S["On a schedule<br/>(drift, dependency, cleanup agents)"]
    S --> R["In production<br/>(monitoring, error rates, evals on traffic)"]
```

Shift sensors **left** (into the loop) whenever they're fast enough: the earlier the feedback, the cheaper the fix.

## 4. The steering loop: how harnesses improve

```mermaid
flowchart TD
    F["Agent makes a mistake"] --> Q{"Could a guide have prevented it,<br/>or a sensor caught it?"}
    Q -- "missing knowledge" --> G1["Add/clarify a doc, example, or AGENTS.md pointer"]
    Q -- "repeatable rule" --> S1["Add a lint rule / structural test<br/>with a fix-it message"]
    Q -- "unverifiable behavior" --> S2["Give the agent a way to observe it<br/>(tool, log access, browser)"]
    Q -- "dangerous action" --> P1["Tighten permissions / sandbox"]
    G1 & S1 & S2 & P1 --> E["Add the case to the harness eval suite"]
    E --> N["That class of mistake is now prevented or caught"]
```

The human role shifts from writing code to **engineering the environment**: deciding what the agent should know, what it may do, and how it finds out it was wrong.

## Key resources

- ⭐ Böckeler, [Harness engineering for coding agent users](https://martinfowler.com/articles/harness-engineering.html) (martinfowler.com, 2026)
- ⭐ OpenAI, [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/) (2026)
- Böckeler, [Maintainability sensors for coding agents](https://martinfowler.com/articles/sensors-for-coding-agents.html) (martinfowler.com, 2026)
- Anthropic, [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) (2025)
- [AGENTS.md](https://agents.md/) convention

## Check yourself

1. Classify each as guide/sensor and computational/inferential: AGENTS.md, a type checker, AI code review, a project template, a screenshot diff.
2. Why should AGENTS.md be a map rather than a manual?
3. Turn the advice "don't call the payments API from the frontend" into a sensor.
4. Why does giving the agent browser automation improve reliability more than better instructions?
5. Describe the steering loop you'd run after an agent repeatedly forgets to update database migrations.
