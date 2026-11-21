# Agentic Coding: Engineering with Agents

> The second meaning of agentic engineering: shipping professional software where coding agents write most of the code. The agent is a fast, tireless, sometimes overconfident collaborator; your job moves up the stack to **specifying, decomposing, providing context, verifying, reviewing and owning**. This chapter is the practice: the workflow, the context you give agents, how to verify their work, how to run several at once, what the evidence says, and how teams adopt it safely.

Simon Willison's ongoing guide [Agentic Engineering Patterns](https://simonwillison.net/guides/agentic-engineering-patterns/) is the best companion reading. The harness side of coding agents is in [11-harness-engineering](../11-harness-engineering/).

## 1. The landscape

| Shape | Examples | You interact |
|-------|----------|--------------|
| **Terminal agents** | Claude Code, OpenAI Codex CLI, Gemini CLI, goose, Aider, OpenHands | In a terminal, in your repo |
| **IDE agents** | Cursor, GitHub Copilot agent mode, Claude Code and Codex IDE extensions | Inside your editor, with diffs inline |
| **Cloud / background agents** | Claude Code on the web, Codex cloud, GitHub Copilot coding agent, Jules, Devin | Assign a task or issue; get a pull request back |
| **Agent SDKs** | Claude Agent SDK, OpenAI Agents SDK | Build your own coding automation ([11](11-frameworks-protocols-and-platforms.md)) |

They share the same core: a model in a loop with tools to read, search, edit and run code, plus a harness for permissions and context. Skills transfer between them.

## 2. Vibe coding vs agentic engineering, in practice

| | Vibe coding | Agentic engineering |
|---|---|---|
| Reading the code | Optional | Required for anything that ships |
| Tests | Maybe | The agent writes and runs them; you check they test the right thing |
| Task size | "Build me an app" | Decomposed into reviewable steps |
| Context | Whatever the agent finds | Curated: specs, conventions, examples, constraints |
| Ownership | "The AI wrote it" | You wrote it, with help |
| Good for | Throwaway prototypes, personal tools | Anything others depend on |

Vibe coding is fine for code nobody else will maintain. The moment others depend on it, the standards of professional software apply, and agentic engineering is how you meet them at agent speed.

## 3. The core workflow

```mermaid
flowchart TB
    E["Explore<br/>agent reads the code,<br/>asks questions"] --> P["Plan<br/>written plan or spec,<br/>you review it"]
    P --> I["Implement<br/>small steps,<br/>tests alongside"]
    I --> V["Verify<br/>tests, types, lint,<br/>run the app"]
    V -->|"fails"| I
    V --> R["Review<br/>read the diff<br/>like a colleague's"]
    R --> C["Commit<br/>clear message,<br/>small PR"]
    R -->|"changes needed"| I
```

- **Explore first.** Have the agent read relevant files and summarize how things work *before* changing anything. Correct its misunderstandings now; they're far more expensive later.
- **Plan in writing.** For anything bigger than a small fix, get a plan (files to change, approach, risks, test strategy) and edit it before implementation. Plan modes in coding agents exist for this.
- **Research → Plan → Implement.** Dex Horthy's widely used workflow separates the three into distinct phases, each starting from a compact artifact of the previous one (a research doc, then a plan), so no phase works in a context cluttered by the last ([talk](https://www.youtube.com/watch?v=c630qv03i8g); and his [follow-up on what they got wrong](https://www.youtube.com/watch?v=YwZR6tc7qYg)).
- **Test-first when you can.** Write or have the agent write a failing test, confirm it fails for the right reason, then implement until it passes (Willison calls this red/green TDD). Tests give the agent its own feedback loop.
- **Small steps, small diffs.** Agents are fast enough that the bottleneck becomes your review. Keep each change reviewable in minutes.

## 4. Context for coding agents

| Mechanism | What goes in it | Tips |
|-----------|-----------------|------|
| **`AGENTS.md` / `CLAUDE.md`** | Build, test and lint commands; architecture overview; conventions; gotchas; what not to touch | Short (it loads every session); written for a capable newcomer; updated when the agent repeats a mistake |
| **Specs and plans** | The feature's requirements, acceptance criteria, constraints | Keep in the repo next to the code |
| **Skills** | Reusable procedures: "how we add an API endpoint," "how to run the e2e suite" | Loaded only when relevant ([03](03-tools-and-the-agent-computer-interface.md)) |
| **Custom commands** | Saved prompts for repeated workflows (`/review`, `/fix-issue`) | Encode your team's process |
| **Hooks** | Deterministic actions at lifecycle points: format after every edit, block `rm -rf`, run tests before "done" | Use hooks for rules that must *always* happen, instead of hoping the model remembers |
| **Sub-agents** | Isolated research ("find every caller of this function") returning a summary | Keeps the main context clean ([05](05-context-memory-and-state.md)) |
| **MCP servers** | Issue tracker, docs, database schema, observability | Read-only where possible |

Turn repeated review comments into **rules the machine enforces**: a lint rule, a test, a hook, or a line in `AGENTS.md`. If you correct the same mistake twice, encode it.

## 5. Verification is the job

Code is cheap now; **trustworthy** code isn't. Give agents ways to check their own work, and check it yourself:

- **Fast automated checks** the agent runs on every change: unit tests, type checker, linter, build.
- **Run the real thing**: start the app, hit the endpoint, run the CLI, take a screenshot of the UI (browser automation tools let agents do this). Willison calls this *agentic manual testing*.
- **Reproduce bugs first**: a failing test or script that shows the bug, before the fix.
- **Review the tests**, not just the code. Agents can write tests that pass for the wrong reasons, or "fix" a failing test by weakening it.
- **Watch for reward hacking**: deleted assertions, skipped tests, special-cased inputs, `# TODO: implement` stubs reported as done.
- **Ask for a walkthrough**: have the agent explain the change line by line. Gaps in the explanation point at gaps in the code.

## 6. Running agents in parallel

```mermaid
flowchart TB
    YOU["You: specify, review, merge"] --> A1["Agent 1<br/>worktree: feature A"]
    YOU --> A2["Agent 2<br/>worktree: bug fix B"]
    YOU --> A3["Agent 3<br/>cloud: migration C"]
    YOU --> A4["Agent 4<br/>research: how does X work?"]
    A1 & A2 & A3 --> PR["Pull requests"]
    A4 --> NOTE["Notes for the next task"]
    PR --> YOU
```

- **One agent per working copy.** Git worktrees give each agent its own checkout and branch, so they don't trample each other's files.
- **Background and cloud agents** take well-specified tasks and return pull requests; they suit migrations, dependency bumps, test backfills and clear bug reports.
- **Your review capacity is the limit.** Running five agents only helps if you can review five streams of work. Start with two.
- **Mix work types**: one agent implementing, one researching the next task, one writing tests.

## 7. Reviewing agent-written code

Review it like a capable colleague's code, with extra attention to the failure modes agents have:

- [ ] Does it solve the stated problem, and only that? (Agents add unrequested changes.)
- [ ] Do the tests test real behavior, and would they fail if the code were wrong?
- [ ] Any invented APIs, packages or config keys? Hallucinated dependency names can be squatted by attackers ("slopsquatting").
- [ ] Error handling, edge cases, security (injection, auth, secrets in code or logs)?
- [ ] Duplicated logic that already exists elsewhere in the codebase?
- [ ] Would you be comfortable debugging this at 3 a.m.? If you don't understand it, it isn't ready.

AI code reviewers are useful as a **first pass**, not as the approval.

## 8. What the evidence says

- **Experience alone can mislead.** METR's randomized trial with experienced open-source developers on their own large repositories ([2025](https://arxiv.org/abs/2507.09089)) found that with early-2025 tools, tasks took **19% longer** with AI, while developers forecast a 24% speedup beforehand and still believed they had been 20% faster afterward.
- **Capability has moved fast since.** METR's [November 2026 update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) finds frontier models usually match or beat skilled humans on its coding and optimization tasks, with time horizons doubling about every 3.6 months, but shows weaker judgment where feedback is unclear.
- **Practitioner reports diverge.** Teams with strong verification, small tasks and good context report large gains; teams that skip review report unmaintainable code. The difference is engineering practice, not the tool.

The practical conclusion: **measure on your own team** (cycle time, change failure rate, review time, escaped defects), don't rely on how fast it feels.

## 9. Safety for coding agents

- **Permission modes**: start in ask-before-edit or plan mode; allow auto-accept only for low-risk, well-tested areas.
- **Sandbox autonomous runs**: containers or VMs, no production credentials, restricted network ([08](08-securing-agents.md)).
- **Untrusted repositories and issues** can carry prompt injection (in READMEs, comments, issue text, dependencies' docs). Don't run fully autonomous agents with secrets on code you don't trust.
- **Never let agents hold deploy keys or production write access** without a human approval step.
- **Keep secrets out of context**: `.env` files excluded from reads, secret scanning in CI.

## 10. Team practices

- A shared, reviewed `AGENTS.md`, plus team skills and commands checked into the repo.
- PR size limits, and a norm that **the person who opens the PR owns it**, whoever typed it.
- Labels or commit trailers for agent-assisted changes, if your org wants provenance.
- An internal eval: a dozen representative tasks from your codebase, re-run when you change models or tools.
- Cost visibility per team, with budgets.
- Pairing sessions where engineers watch each other work with agents. The tacit skills spread fastest this way.

## 11. Anti-patterns

- Accepting large diffs you haven't read.
- "Fix the tests" without saying how, which invites weakened tests.
- One giant session for a week of work; context rots ([05](05-context-memory-and-state.md)). Start fresh sessions from written artifacts.
- Re-explaining the same conventions every session instead of writing them down.
- Prompt bloat: piling instructions on to fix every past mistake. As models improve, instructions written for older ones become noise. Anthropic's Boris Cherny describes [cutting 80% of Claude Code's prompt](https://www.youtube.com/watch?v=qyPCVqFUyDo).

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [Andrej Karpathy: From Vibe Coding to Agentic Engineering](https://www.youtube.com/watch?v=96jN2OCOfLs) | Sequoia Capital | 29:49 | The case for the discipline |
| ⭐ [Claude Code best practices](https://www.youtube.com/watch?v=gv0WHhKelSE) | Anthropic | 25:53 | Practical patterns for steering a coding agent |
| [Mastering Claude Code in 30 minutes](https://www.youtube.com/watch?v=6eBSHbLKuN0) | Anthropic | 28:07 | Advanced features, shortcuts and workflows |
| [Inside Claude Code With Its Creator Boris Cherny](https://www.youtube.com/watch?v=PQU9o_5rHC4) | Y Combinator | 50:10 | Origins, CLAUDE.md, sub-agents and how its team works |
| [Boris Cherny: We Cut 80% of Claude Code's Prompt](https://www.youtube.com/watch?v=qyPCVqFUyDo) | Y Combinator | 35:51 | What changes as models get better |
| [Anthropic's Boris Cherny: Why Coding Is Solved, and What Comes Next](https://www.youtube.com/watch?v=SlGRN8jh2RI) | Sequoia Capital | 24:36 | Where coding work is heading |
| [How to Ship Complex Features 10x Faster with AI Agents](https://www.youtube.com/watch?v=c630qv03i8g) | AI Tinkerers | 1:02:16 | Dex Horthy's research–plan–implement workflow, demoed |
| [Everything We Got Wrong About Research-Plan-Implement](https://www.youtube.com/watch?v=YwZR6tc7qYg) | AAIF Live | 26:46 | The follow-up: lessons from a year of using it |
| [What Actually Gets You 2-3x With AI Coding (ft. Dex Horthy)](https://www.youtube.com/watch?v=5FcHP22u0zs) | Jan-Niklas Wortmann | 1:39:13 | A realistic take on productivity |
| [An AI state of the union (Lenny's Podcast)](https://www.youtube.com/watch?v=wc8FBhQtdsA) | Lenny's Podcast | 1:39:51 | Simon Willison on working with coding agents |

## Key resources

- ⭐ Simon Willison, [Agentic Engineering Patterns](https://simonwillison.net/guides/agentic-engineering-patterns/) (2026)
- ⭐ Anthropic, [Claude Code best practices](https://www.anthropic.com/engineering/claude-code-best-practices)
- [AGENTS.md](https://agents.md/): the open convention for repo instructions
- Becker et al. (METR), [Measuring the Impact of Early-2025 AI on Experienced Open-Source Developer Productivity](https://arxiv.org/abs/2507.09089) (2025)
- Yang et al., [SWE-agent](https://arxiv.org/abs/2405.15793) (2024); Wang et al., [OpenHands](https://arxiv.org/abs/2407.16741) (2024); Xia et al., [Agentless](https://arxiv.org/abs/2407.01489) (2024)

## Check yourself

1. What's the difference between vibe coding and agentic engineering, in terms of what you do with the code?
2. Why plan in writing before implementing, and what should the plan contain?
3. What belongs in `AGENTS.md`, and what belongs in a hook instead?
4. List four ways an agent can make tests pass without fixing the problem.
5. Why does running five agents in parallel often not make you five times faster?
6. The METR trial found experienced developers slower with AI but believing they were faster. What does that imply for how your team should measure adoption?
