# Industry Case Studies

> How companies actually use LangChain, LangGraph and LangSmith in production: what they built, how it's structured, and what they report it achieved. The goal isn't the numbers. It's the **recurring design decisions**, which section 5 pulls together and which you can reuse.

## 1. How to read these

- **Sources.** Most of these come from LangChain's customer stories and talks at its Interrupt conference, plus engineering blogs (LinkedIn) and conference talks (GitHub Universe). Metrics are **reported by the companies** and generally not independently audited.
- **Survivorship bias.** You hear about successes. Teams that dropped the framework write different posts ([01](01-the-ecosystem.md#5-criticisms-and-how-the-ecosystem-answered-them)).
- **Read for architecture.** Who decides the control flow, where humans step in, how quality is measured, and how many teams share the platform: these transfer to your work far better than "80% faster."

## 2. Overview

| Company | Industry | What they built | Architecture highlights | Reported results |
|---------|----------|-----------------|-------------------------|------------------|
| **Klarna** | Fintech | Customer-support assistant | Controllable LangGraph routing; test-driven development with LangSmith | 85M active users served; 2.5M conversations; work of ~700 FTEs; resolution time −80%; ~70% of repetitive tasks automated |
| **J.P. Morgan** (Private Bank) | Banking | "Ask David" investment research | Supervisor + specialized agents; personalization and reflection nodes; human-in-the-loop | Covers thousands of financial products |
| **BlackRock** | Asset management | Agents in the Aladdin platform | Plugin registry so 50+ teams contribute tools and agents; daily evals in CI/CD | Platform serves $11T in assets across 100+ applications |
| **LinkedIn** | Tech / HR | SQL Bot; Hiring Assistant | Multi-agent text-to-SQL; supervisor + sub-agents with a skill registry; a shared Python app framework | Framework used by 20+ teams, 30+ services |
| **Uber** | Tech | Developer tools: Validator, AutoCover | Sub-agents under a central agent; deterministic steps mixed in; internal LangFX framework | Test coverage +~10%, estimated at ~21,000 developer hours saved |
| **Cisco CX** | Networking | Support automation | Supervisor that decomposes queries; LLMs combined with ML prediction models | 60% of ~1.8M support cases touched by AI automation; >95% accuracy |
| **11x** | Sales tech | "Alice," an AI sales rep | Moved from ReAct → workflow → supervisor multi-agent | A rebuilt production agent |
| **Unify** | Sales tech | Research agents | Planner model + tool-use loop; model choice by evals | 36B tokens/month; cost per run ~35¢ → ~10¢ after a model swap |
| **Replit** | Dev tools | Replit Agent | Human-in-the-loop; multiple agents; deep tracing | Pushed LangSmith to add in-trace search and thread views |
| **AppFolio** | Property software | Realm-X assistant | Moved from LangChain to LangGraph; parallel branches; LangSmith monitoring | Users report 10+ hours saved per week |
| **Vodafone** | Telecom | Data-operations assistants | Multi-agent, one subgraph per agent | Multiple internal assistants in production |

## 3. Deep dives

### 3.1 Klarna: support at scale

Klarna's assistant handles payments, refunds and escalations for a user base of 85 million. LangChain's write-up stresses two things: a **controllable architecture** (requests routed to task-specific handling in LangGraph, rather than one free-form agent) and **test-driven development** in LangSmith (critical use cases tested, behavior inspected step by step, prompts refined with LLM evaluations). Reported over nine months: average resolution time down 80%, about 70% of repetitive support tasks automated, and work equivalent to about 700 full-time staff across 2.5 million conversations.

**Lesson:** at high volume, predictability beats autonomy. Route first, then let models work inside narrow, tested paths.

### 3.2 J.P. Morgan: "Ask David"

A multi-agent system for investment research over thousands of financial products, used by advisors and specialists in the Private Bank.

```mermaid
flowchart TB
    Q["Question"] --> S["Supervisor agent<br/>(short- and long-term memory)"]
    S -->|"general question"| G["General flow:<br/>supervisor + specialized agents"]
    S -->|"specific fund"| F["Fund flow:<br/>supervisor + specialized agents"]
    G & F --> P["Personalize<br/>by user role"]
    P --> R{"Reflection:<br/>LLM judge"}
    R -->|"doesn't make sense"| S
    R -->|"ok"| SUM["Summarize"]
    S -. "when needed" .-> H["Human in the loop"]
```

The specialized agents include a structured-data agent that turns questions into SQL or API calls. Two details are worth copying: a **personalization node** (an advisor needs a different answer from a specialist) and a **reflection node** that checks the answer with an LLM judge and retries if it fails.

### 3.3 BlackRock: an agent platform for many teams

BlackRock's Aladdin platform serves about $11 trillion in assets across 100+ applications. The team built an enterprise agent architecture on LangGraph around a **plugin registry**: more than 50 engineering teams contribute tools and agents without each building their own stack. Quality is managed by **evaluation-driven development**, with tests running in CI/CD every day.

**Lesson:** at enterprise scale, the hard problem is organizational. A registry, shared conventions and automated evals let many teams ship agents safely.

### 3.4 LinkedIn: SQL Bot and Hiring Assistant

- **SQL Bot**, described on LinkedIn's engineering blog, is an internal assistant in its data-science platform that turns questions into SQL: it finds the right tables, writes queries and fixes errors, within the user's permissions. It's "a multi-agent system built on top of LangChain and LangGraph." The post's main point is that the hard part isn't generating SQL. It's finding authoritative tables in a huge warehouse.
- **Hiring Assistant** (Interrupt talk): LinkedIn standardized on **Python** for generative AI (its apps were traditionally Java), built standard utilities on vetted open-source libraries including LangChain and LangGraph, and created an app framework used by 20+ teams and 30+ services. The agent follows an ambient pattern with a classic **supervisor** architecture. Sub-agents reach LinkedIn systems through tools, and discover capabilities through a central **skill registry**.

```mermaid
flowchart LR
    SUP["Supervisor agent"] -->|"find a mid-level engineer"| SRC["Sourcing agent"]
    SRC -->|"which skill fits?"| REG["Skill registry"]
    REG -->|"search skill"| SRC
    SRC -->|"tool calls"| SVC["Existing LinkedIn services"]
    SRC -->|"results"| SUP
```

### 3.5 Uber: agents in developer tools

Uber's Developer Platform team serves about 5,000 developers working with hundreds of millions of lines of code. Their talk shows two products:

- **Validator**: an IDE experience that flags best-practice violations and security issues. It's a LangGraph agent with **sub-agents under a central validator agent**, mixed with deterministic steps (for some issue types a fix is precomputed rather than generated).
- **AutoCover**: generates tests that build, pass, raise coverage and are mutation-tested. Uber reports it raised developer-platform coverage by about 10%, which they estimate at about 21,000 developer hours saved.

Reusable pieces went into **LangFX**, an internal framework that wraps LangGraph and LangChain for Uber's systems, so each new tool starts further along.

**Lesson:** combine LLM agents with deterministic tools you already trust (linters, builds, test runners), and turn what you learn from the first products into a shared internal framework.

### 3.6 Cisco CX: supervisors plus classic ML

Cisco reports that about 60% of almost 1.8 million support cases are touched by AI automation, with over 95% accuracy, much of it on LangGraph, LangSmith and LangChain. A single agent didn't reach their accuracy target, so they used a **supervisor** that decomposes a query and hands parts to specialized agents (for example, a renewals agent). They stress that LLMs are poor at predictions, so they **combine agents with trained ML models** for predictive signals and fine-tune LLMs where needed, including on-premises. Use cases are screened against three criteria before building. Cisco's Outshift group separately reports a 10x productivity gain from JARVIS, its AI platform engineer.

### 3.7 11x: three architectures in one product

11x rebuilt its AI sales rep, Alice, and tried three designs in turn:

```mermaid
flowchart LR
    A["1. ReAct agent<br/>flexible, but unreliable<br/>on a long task"] --> B["2. Workflow<br/>predefined code paths:<br/>reliable but rigid"]
    B --> C["3. Multi-agent<br/>supervisor + specialized<br/>sub-agents"]
```

The talk is the best concrete illustration of the workflow-versus-agent trade-off from [17/04](../17-agentic-engineering/04-architectures-planning-and-multi-agent.md). The final design is hierarchical: a supervisor talks to the user and delegates to specialized sub-agents. Their advice includes treating other agents as tools, and preferring a tool over making the model do the work itself (a calculator rather than mental arithmetic), which saves context and is more reliable.

### 3.8 Unify: cost at scale

Unify's research agents process about 36 billion tokens a month. Their first agents paired a **planning** step (one variant used a reasoning model) with a tool-use loop; evals showed that the reasoning model's plans improved downstream accuracy. They then swapped models based on **accuracy evals** rather than intuition. One swap kept similar performance while cutting an agent run from about 35 cents to about 10 cents.

**Lesson:** at tens of billions of tokens, model choice per step, driven by evals, is the biggest cost lever.

### 3.9 Replit: long, human-steered agent runs

Replit Agent builds apps from a description, with the user in the loop. Its long, multi-agent traces pushed LangSmith to add features: rendering very long traces, **searching within a trace**, and a **thread view** that shows a whole human-agent collaboration. The fireside chat covers why human-in-the-loop was central to the product.

### 3.10 AppFolio: from chains to graphs

AppFolio's Realm-X assistant for property managers started on LangChain (for easy model switching) and moved to LangGraph. That made the execution flow visible, let them design workflows that **reason before acting**, and let them run **independent branches in parallel**. In production they watch error rates, costs and latency in LangSmith. Early users reported saving over 10 hours a week.

## 4. More examples by industry

| Industry | Company | Use (source) |
|----------|---------|--------------|
| Telecom | Vodafone | Data-operations assistants; **modular agents as subgraphs**, each with its own tools; validation of states, node connections and latency ([story](https://blog.langchain.com/customers-vodafone/)) |
| Legal | Definely | Multi-agent system that mirrors how lawyers work, e.g. extracting definitions and clauses from contracts ([story](https://blog.langchain.com/customers-definely/)) |
| Venture capital | Harmonic | Investment research agent; prompts in LangSmith, workflows in LangGraph, Studio for debugging ([story](https://blog.langchain.com/customers-harmonic/)) |
| Enterprise services | Rakuten | Early LangChain adopter (January 2023); LangSmith for prompt sharing and experiments with custom metrics ([story](https://blog.langchain.com/customers-rakuten/), [video](https://www.youtube.com/watch?v=gD1LIjCkuA8)) |
| Investment research | Morningstar | "Mo" assistant; reports saving 30% of analysts' research time ([video](https://www.youtube.com/watch?v=6LidoFXCJPs)) |
| Financial services | Prosper | QA agents; reports QA costs cut by 90% ([video](https://www.youtube.com/watch?v=9RFNOYtkwsc)) |
| Payments | Modern Treasury | Agents for payment operations ([video](https://www.youtube.com/watch?v=AwAiffXqaCU)) |
| Business planning | Pigment | AI features in a planning platform ([video](https://www.youtube.com/watch?v=5JVSO2KYOmE)) |
| Healthcare | City of Hope | HopeLLM; reports 1000+ clinician hours saved ([video](https://www.youtube.com/watch?v=9ABwtK2gIZU)) |
| Healthcare | Vizient | Healthcare AI platform scaling LLM queries ([video](https://www.youtube.com/watch?v=vrjJ6NuyTWA)) |
| Networking | Cisco TAC | Enterprise support agents ([video](https://www.youtube.com/watch?v=EAj0HBDGqaE)) |

LangChain's [customer stories](https://www.langchain.com/customers) and the [LangGraph case-studies page](https://docs.langchain.com/oss/python/langgraph/case-studies) list many more, including GitLab, Elastic, C.H. Robinson and the Abu Dhabi Government.

## 5. Patterns that recur

| # | Pattern | Seen at |
|---|---------|---------|
| 1 | **Start with one high-volume, well-measured workflow** (support, research, QA, tests) | Klarna, Cisco, Prosper, Uber |
| 2 | **Controllable graphs over free-form agents**: deterministic routing and steps, with LLMs inside | Klarna, AppFolio, Uber, 11x (workflow phase) |
| 3 | **Supervisor + specialized sub-agents** once scope grows; often one subgraph per agent | J.P. Morgan, LinkedIn, Cisco, 11x, Vodafone |
| 4 | **Humans in the loop** for high-stakes or ambiguous steps | J.P. Morgan, Replit, LinkedIn |
| 5 | **A platform for many teams**: registries, shared frameworks, standards | BlackRock, LinkedIn, Uber |
| 6 | **Evaluation-driven development** and deep tracing, in CI and production | BlackRock, Klarna, Rakuten, Unify, AppFolio |
| 7 | **Mix LLMs with what already works**: ML models, linters, builds, SQL | Cisco, Uber, LinkedIn |
| 8 | **Model choice per step, decided by evals**, as the main cost lever | Unify |

```mermaid
flowchart TB
    subgraph REF["A composite reference architecture"]
        direction TB
        IN["Request or event"] --> RT["Deterministic router /<br/>supervisor"]
        RT --> AG1["Specialized agent<br/>(own tools, own prompt)"]
        RT --> AG2["Specialized agent"]
        RT --> WF["Deterministic workflow<br/>(ML model, SQL, tests)"]
        AG1 & AG2 & WF --> CHK["Reflection / validation"]
        CHK --> HUM{"High stakes?"}
        HUM -->|"yes"| HITL["Human approval"]
        HUM -->|"no"| OUT["Response or action"]
        HITL --> OUT
    end
    REG["Tool / skill registry"] -.-> AG1 & AG2
    OBS["Tracing + evals (LangSmith)"] -.-> REF
```

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| ⭐ [How BlackRock Built Production AI Agents for Asset Management with LangGraph](https://www.youtube.com/watch?v=oyqeCHFM5U4) | LangChain | 15:05 | A plugin registry and daily evals for 50+ teams |
| ⭐ [How JP Morgan Built An AI Agent for Investment Research with LangGraph](https://www.youtube.com/watch?v=yMalr0jiOAc) | LangChain | 14:11 | Supervisor, reflection and human-in-the-loop in banking |
| ⭐ [How LinkedIn Built Their First AI Agent for Hiring with LangGraph](https://www.youtube.com/watch?v=NmblVxyBhi8) | LangChain | 15:24 | Supervisor, skill registry, and a framework for 20+ teams |
| ⭐ [How Uber Built AI Agents That Save 21,000 Developer Hours with LangGraph](https://www.youtube.com/watch?v=Bugs0dVcNI8) | LangChain | 16:39 | Validator, AutoCover and the LangFX framework |
| [How Cisco Powers AI Automation with LangGraph, LangSmith, and LangChain](https://www.youtube.com/watch?v=gPhyPRtIMn0) | LangChain | 21:19 | Supervisors plus ML at enterprise scale |
| [How 11x Rebuilt Their Alice Agent: From ReAct to Multi-Agent with LangGraph](https://www.youtube.com/watch?v=fegwPmaAPQk) | LangChain | 20:28 | Three architectures compared in one product |
| [How Unify Built AI Research Agents at Scale with LangGraph and LangSmith](https://www.youtube.com/watch?v=pKk-LfhujwI) | LangChain | 15:06 | Evals, model choice and cost at 36B tokens/month |
| [How We Built It: Replit Agent, Fireside Chat with Harrison Chase & Michele Catasta](https://www.youtube.com/watch?v=ViykMqljjxU) | LangChain | 36:51 | Human-in-the-loop coding agents |
| [Building agentic systems with VS Code extensibility and GitHub Copilot at Uber](https://www.youtube.com/watch?v=8rkA5vWUE4Y) | GitHub | 35:51 | More on Uber's developer agents |
| [How Outshift by Cisco achieved a 10x productivity boost with JARVIS](https://www.youtube.com/watch?v=htcb-vGR_x0) | LangChain | 3:28 | An AI platform engineer |
| [LangChain Interrupt Agent Conference Recap 2025](https://www.youtube.com/watch?v=YBlFn8R5T9o) | Lawrence Wu | 55:13 | A community summary of many of these talks |

## Key resources

- Case studies: [Klarna](https://blog.langchain.dev/customers-klarna/), [AppFolio](https://blog.langchain.dev/customers-appfolio/), [Replit](https://blog.langchain.dev/customers-replit/), [Vodafone](https://blog.langchain.com/customers-vodafone/), [Definely](https://blog.langchain.com/customers-definely/), [Harmonic](https://blog.langchain.com/customers-harmonic/), [Rakuten](https://blog.langchain.com/customers-rakuten/)
- LinkedIn Engineering, [Practical text-to-SQL for data analytics](https://www.linkedin.com/blog/engineering/ai/practical-text-to-sql-for-data-analytics) (SQL Bot)
- [LangChain customer stories](https://www.langchain.com/customers), [LangGraph case studies](https://docs.langchain.com/oss/python/langgraph/case-studies), [Is LangGraph used in production?](https://www.langchain.com/blog/is-langgraph-used-in-production)

## Check yourself

1. Why did 11x leave a ReAct agent, and why didn't a plain workflow end the story?
2. What do BlackRock, LinkedIn and Uber have in common beyond using LangGraph?
3. Sketch J.P. Morgan's reflection loop. What stops it from looping forever?
4. Cisco says LLMs are "really bad for predictions." What do they do instead, and where would you apply that idea?
5. Pick one case study and list which of the eight recurring patterns it uses and which it lacks.
