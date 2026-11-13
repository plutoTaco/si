# Agent Patterns

## 1. The building block: the augmented LLM

An LLM enhanced with **retrieval**, **tools** and **memory**, where the model itself decides when to search, call a tool or store something.

```mermaid
flowchart LR
    IN["Input"] --> LLM["LLM"]
    LLM <--> R["Retrieval"]
    LLM <--> T["Tools"]
    LLM <--> M["Memory"]
    LLM --> OUT["Output"]
```

## 2. Five workflow patterns

From Anthropic's [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents). Each is a small amount of orchestration code around LLM calls.

### 2a. Prompt chaining
Decompose into fixed sequential steps, with programmatic **gates** between them.

```mermaid
flowchart LR
    I["Input"] --> L1["LLM: outline"]
    L1 --> GATE{"Gate:<br/>checks pass?"}
    GATE -- yes --> L2["LLM: draft"]
    L2 --> L3["LLM: polish / translate"]
    L3 --> O["Output"]
    GATE -- no --> X["Stop / retry"]
```
Use when a task cleanly splits into steps; trades latency for accuracy per step.

### 2b. Routing
Classify the input, then send it to a specialized prompt, tool chain or model.

```mermaid
flowchart LR
    I["Input"] --> R["Router LLM / classifier"]
    R -->|"refund"| A["Refund flow"]
    R -->|"technical"| B["Tech support flow"]
    R -->|"simple FAQ"| C["Small fast model"]
```
Use when categories differ enough that one prompt can't serve them all well; also for cost (easy → cheap model).

### 2c. Parallelization
Run LLM calls simultaneously and aggregate.
- **Sectioning**: independent subtasks in parallel (e.g., one call answers, another screens for policy violations).
- **Voting**: same task several times for confidence (e.g., several reviewers flag vulnerabilities; majority or any-flag rules).

```mermaid
flowchart LR
    I["Input"] --> P1["LLM A"]
    I --> P2["LLM B"]
    I --> P3["LLM C"]
    P1 & P2 & P3 --> AGG["Aggregate (code)"] --> O["Output"]
```

### 2d. Orchestrator–workers
A central LLM **dynamically** decides the subtasks, delegates them to worker LLMs, and synthesizes the results. Unlike parallelization, the subtasks aren't predefined.

```mermaid
flowchart TB
    I["Task"] --> ORC["Orchestrator LLM<br/>plans subtasks"]
    ORC --> W1["Worker 1"]
    ORC --> W2["Worker 2"]
    ORC --> W3["Worker n"]
    W1 & W2 & W3 --> SYN["Orchestrator synthesizes"] --> O["Result"]
```
Use for tasks like multi-file code changes or research across many sources.

### 2e. Evaluator–optimizer
One LLM generates, another evaluates against criteria and gives feedback, looping until the bar is met.

```mermaid
flowchart LR
    I["Task"] --> GEN["Generator LLM"] --> CAND["Candidate"] --> EV["Evaluator LLM<br/>(or tests)"]
    EV -->|"feedback"| GEN
    EV -->|"accepted"| O["Output"]
```
Use when clear evaluation criteria exist and iteration measurably helps (translation nuance, code that must pass tests, writing against a rubric).

## 3. Autonomous agent patterns

### 3a. ReAct: reason + act

[Yao et al. (2022)](https://arxiv.org/abs/2210.03629) interleave **thoughts**, **actions** and **observations**:

```
Thought: I need the population of the capital of Australia.
Action: search("capital of Australia")
Observation: Canberra is the capital of Australia.
Thought: Now find Canberra's population.
Action: search("Canberra population 2025")
Observation: ~470,000 (illustrative)
Thought: I have the answer.
Final Answer: About 470,000 people live in Canberra.
```

Reasoning helps choose actions; observations ground reasoning in reality and reduce hallucination. Modern native tool calling + reasoning models implement ReAct implicitly: thinking blocks are the "thoughts," tool calls the "actions," tool results the "observations."

### 3b. Plan-and-execute
First produce an explicit plan (a todo list), then execute steps, re-planning when something fails. Explicit plans improve long tasks: they keep the goal salient, survive context compaction when written to a file, and give humans something to review.

```mermaid
flowchart LR
    T["Task"] --> PL["Planner: write todo list"] --> EX["Executor: do next item<br/>(ReAct loop)"]
    EX --> CHK{"Item done?<br/>Plan still valid?"}
    CHK -- "next item" --> EX
    CHK -- "plan broken" --> PL
    CHK -- "all done" --> D["Done"]
```

### 3c. Reflection
After a failure, the agent writes a lesson and retries with it in context ([Reflexion, Shinn et al., 2023](https://arxiv.org/abs/2303.11366)). This works best with an **external signal** (test failures, errors, a grader), not self-assessment alone.

### 3d. Code agents
The agent's actions are **code** executed in a sandbox (Python, shell), not single JSON tool calls ([CodeAct, Wang et al., 2024](https://arxiv.org/abs/2402.01030); Hugging Face smolagents). Loops, conditionals, data processing and many tool calls happen in one action, so there are fewer turns and fewer tokens. A sandbox is required.

### 3e. Computer-use / GUI agents
A VLM sees screenshots and outputs mouse and keyboard actions. This is a universal interface (any app, any website) but slower and more brittle than APIs. Use APIs or MCP tools when they exist; fall back to GUI control when they don't.

## 4. Human-in-the-loop

Patterns for keeping humans in control:
- **Approval gates** before irreversible actions (send, pay, delete, deploy)
- **Plan review**: a human approves the plan before execution
- **Escalation**: the agent hands off when confidence is low or a policy requires it
- **Async review**: the agent produces a PR or draft; a human merges or sends it

Design for **interruptibility**: a human should be able to pause, inspect state, correct and resume.

## 5. Choosing a pattern

```mermaid
flowchart TD
    A{"Can you write the steps down in advance?"} -- yes --> B{"One step or several?"}
    B -- one --> C["Single augmented LLM call"]
    B -- several --> D{"Do inputs vary a lot by type?"}
    D -- yes --> E["Routing (+ chains per route)"]
    D -- no --> F["Prompt chaining<br/>(+ parallelization where independent)"]
    A -- no --> G{"Can subtasks be determined and run independently?"}
    G -- yes --> H["Orchestrator–workers"]
    G -- no --> I["Single autonomous agent<br/>(ReAct + plan + verification)"]
    F & H & I --> J{"Clear quality criteria?"}
    J -- yes --> K["Add evaluator–optimizer loop"]
```

## Key resources

- ⭐ Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (2024) and the companion [cookbook code](https://github.com/anthropics/anthropic-cookbook/tree/main/patterns/agents)
- ⭐ Yao et al., [ReAct](https://arxiv.org/abs/2210.03629) (2022)
- Shinn et al., [Reflexion](https://arxiv.org/abs/2303.11366) (2023)
- Wang et al., [CodeAct](https://arxiv.org/abs/2402.01030) (2024)
- Wang et al., [Plan-and-Solve Prompting](https://arxiv.org/abs/2305.04091) (2023)
- LangChain, [LangGraph conceptual docs on agent architectures](https://langchain-ai.github.io/langgraph/concepts/agentic_concepts/)

## Check yourself

1. Explain the difference between parallelization and orchestrator–workers.
2. Write a ReAct trace for "What's the weather in the city where the Eiffel Tower is?"
3. Why do explicit plans help long-running agents?
4. When does reflection help, and when does it just waste tokens?
5. Pick the right pattern for: (a) invoice field extraction, (b) customer email triage, (c) fixing a failing CI build.
