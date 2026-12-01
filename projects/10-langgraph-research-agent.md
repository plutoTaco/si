# 10 · A Durable Multi-Agent Research Assistant with LangGraph

> A research assistant that plans, fans out parallel researchers with isolated context, verifies its claims against sources, asks a human before expensive or sensitive steps, survives crashes, and is deployed with a streaming UI. Then compare it with a single-agent baseline on cost and quality.

**Difficulty:** ★★★☆ · **Time:** 3–4 weeks · **Roles:** agent engineer, AI product engineer · **Modules:** [17](../17-agentic-engineering/), [18](../18-langchain-and-langgraph/) · **Starter code:** [`code/24_langgraph_from_scratch.py`](../code/24_langgraph_from_scratch.py), [`code/25_langchain_langgraph.py`](../code/25_langchain_langgraph.py)

## Why it impresses

It combines the production agent skills companies list in job posts: stateful orchestration, human-in-the-loop, durable execution, evals and deployment. The **single-agent vs multi-agent comparison with a cost/quality chart** shows judgment, not just plumbing.

## Architecture

```mermaid
flowchart TB
    Q["Question"] --> SC["Scope: clarify with the user<br/>(interrupt) if ambiguous"]
    SC --> PL["Plan sub-questions"]
    PL -->|"Send per sub-question"| R1["Researcher"] & R2["Researcher"] & R3["Researcher"]
    R1 & R2 & R3 --> CO["Compress findings"]
    CO --> WR["Write report with citations"]
    WR --> VF{"Verify each claim<br/>against its source"}
    VF -->|"gaps"| PL
    VF -->|"ok"| OUT["Report"]
    CK[("Postgres checkpointer<br/>+ memory store")] -.-> SC & PL & WR
```

## Milestones

1. **Single-agent baseline**: `create_agent` with search and fetch tools; produce a cited report ([18/03](../18-langchain-and-langgraph/03-agents-and-middleware.md)).
2. **The graph**: scope → plan → `Send` fan-out → compress → write → verify, with typed state and reducers ([18/04](../18-langchain-and-langgraph/04-langgraph-fundamentals.md), [18/06](../18-langchain-and-langgraph/06-patterns-and-architectures.md)).
3. **Human in the loop**: an `interrupt()` to confirm the plan, and approval before any step that spends over a budget ([18/05](../18-langchain-and-langgraph/05-persistence-hitl-and-memory.md)).
4. **Durability**: a Postgres checkpointer; kill the process mid-research and resume without repeating finished researchers; idempotent tool calls.
5. **Memory**: a store of user preferences (sources to trust, report style) read through runtime context.
6. **Evals**: 20–30 research questions with reference facts; graders for citation accuracy (does the source support the claim?), coverage and hallucinated citations; trajectory checks ([18/07](../18-langchain-and-langgraph/07-langsmith-observability-and-evals.md)).
7. **Deploy**: `langgraph dev` / Agent Server or your own FastAPI service, with a streaming UI showing researcher progress and approval cards ([18/08](../18-langchain-and-langgraph/08-deployment-and-production.md)).

## Measure

| System | Coverage | Citation accuracy | Hallucinated citations | Cost per report | Wall-clock |
|--------|----------|-------------------|------------------------|-----------------|------------|
| Single agent | | | | | |
| Multi-agent graph | | | | | |
| Multi-agent + verifier | | | | | |

## Stretch goals

- Rebuild the same system on Deep Agents and compare code size, cost and quality.
- Model routing: a cheap model for researchers, a strong model for planning and writing.
- An ambient version triggered by a schedule (a weekly competitor brief) with an inbox for approvals.

## Pitfalls

- Parallel researchers duplicating each other's work. Give each a distinct sub-question and dedupe sources.
- A verifier that only asks "is this right?". Check claim–source support explicitly.
- Side effects before `interrupt()`; they run twice on resume.
- Comparing systems at different budgets.

## Résumé bullets

- Built a LangGraph research assistant with parallel researchers, a claim verifier, human approval and Postgres-backed durable execution; versus a single-agent baseline it raised citation accuracy from [a]% to [b]% at [k]× the cost, with a crash-resume test suite.
- Deployed it with streaming progress and approval UI, and LangSmith evals (coverage, citation accuracy, trajectory checks) gating every change in CI.

## Interview questions

1. Why a graph and not one agent with more tools?
2. How does `interrupt()` work, and what did you change because nodes re-run on resume?
3. How do you evaluate citation accuracy automatically?
4. Where does the multi-agent version waste tokens, and how did you reduce it?
5. When would you not use LangGraph for this?

## Read first

[18-langchain-and-langgraph](../18-langchain-and-langgraph/) · [17/04 Architectures](../17-agentic-engineering/04-architectures-planning-and-multi-agent.md) · [17/06 Reliability](../17-agentic-engineering/06-reliability-and-durable-execution.md) · [LangGraph](https://github.com/langchain-ai/langgraph) · Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
