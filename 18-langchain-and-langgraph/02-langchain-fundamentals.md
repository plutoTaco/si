# LangChain Fundamentals

> LangChain's core value is a **uniform interface** across model providers and a small set of composable building blocks: messages, prompts, runnables, tools, structured output and retrievers. Learn these well and every higher layer (agents, LangGraph, Deep Agents) reads naturally, because they're built from the same parts.

Run alongside: [`code/25_langchain_langgraph.py`](../code/25_langchain_langgraph.py), parts 1–3.

## 1. Chat models

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("anthropic:claude-opus-5-5", max_tokens=4000)   # provider:model
reply = model.invoke("Where should a ticket about a double charge go?")
print(reply.content, reply.usage_metadata)
```

- **`init_chat_model("provider:model")`** returns a provider's chat model class (here `ChatAnthropic` from `langchain-anthropic`). Switching providers is a string change, which is the main reason teams use LangChain for model access.
- Every chat model supports the same methods: `invoke`, `batch`, `stream`, their async versions `ainvoke`/`abatch`/`astream`, `bind_tools`, and `with_structured_output`.
- **Provider features still matter.** Thinking and effort settings, prompt caching, server-side tools and context management are provider-specific. Pass them as model parameters or use provider middleware (for example `AnthropicPromptCachingMiddleware` in `langchain_anthropic.middleware`). Abstraction doesn't remove the need to know your model's API ([17/02](../17-agentic-engineering/02-the-agent-loop-from-scratch.md)).

## 2. Messages and content blocks

| Class | Role | Notes |
|-------|------|-------|
| `SystemMessage` | Instructions | Or `system_prompt=` on agents |
| `HumanMessage` | User input | Text, images, files |
| `AIMessage` | Model output | `.content`, `.tool_calls`, `.usage_metadata`, `.response_metadata` |
| `ToolMessage` | A tool's result | Linked by `tool_call_id` |

Dicts work everywhere too: `{"role": "user", "content": "..."}`.

**Standard content blocks** (new in v1): `message.content_blocks` returns a provider-neutral list (`text`, `reasoning`, `tool_call`, `image`, citations and so on), so code that inspects reasoning or citations works across Anthropic, OpenAI and Google without special cases.

## 3. Prompts

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a support lead for {company}. Answer in one sentence."),
    MessagesPlaceholder("history"),           # earlier conversation goes here
    ("human", "{question}"),
])
messages = prompt.invoke({"company": "ACME", "history": [], "question": "Who handles refunds?"})
```

Templates are worth it when the same prompt is filled many ways, versioned, or managed in the LangSmith prompt hub. For one-off agents, a plain `system_prompt` string is clearer.

## 4. Runnables and LCEL

Everything above (prompts, models, parsers, retrievers, tools, even compiled graphs) implements the **`Runnable`** interface: `invoke`, `batch`, `stream`, async variants, plus composition. The **LangChain Expression Language (LCEL)** composes runnables with `|`:

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

chain = prompt | model | StrOutputParser()                 # sequence
both = RunnableParallel(answer=chain, length=RunnableLambda(lambda x: len(x["question"])))  # parallel
robust = chain.with_retry(stop_after_attempt=3).with_fallbacks([backup_chain])
results = chain.batch([{...}, {...}], config={"max_concurrency": 8})
```

```mermaid
flowchart TB
    I["input dict"] --> P["prompt"] --> M["chat model"] --> O["output parser"] --> R["string"]
    M -. "with_retry, with_fallbacks" .-> M
```

**When to use LCEL:** short, linear pipelines (prompt → model → parser, retrieval → prompt → model). **When not to:** anything with loops, branching on model output, human steps, or state that persists. Use LangGraph there ([04](04-langgraph-fundamentals.md)). Most new production code uses LCEL lightly and LangGraph for orchestration.

## 5. Tools

```python
from langchain.tools import tool

@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by its ID. Call this before discussing or refunding any order."""
    ...

lookup_order.name                                    # "lookup_order"
lookup_order.tool_call_schema.model_json_schema()    # JSON schema from the type hints
lookup_order.invoke({"order_id": "A1"})              # call it directly in tests
```

- **The docstring is the tool description** and the type hints are its schema, so write them for the model ([17/03](../17-agentic-engineering/03-tools-and-the-agent-computer-interface.md)).
- **`model.bind_tools([...])`** attaches tools to a model; its `AIMessage.tool_calls` then lists requested calls, and you answer with `ToolMessage`s. Agents do this loop for you.
- **`ToolRuntime`** (in `langchain.tools`) lets a tool read agent state, runtime context (user ID, permissions) and the long-term store *without* exposing those as model-visible arguments. Never make the model pass a user ID it could fake.
- **Return artifacts**: `@tool(response_format="content_and_artifact")` returns a short string for the model plus a full object (rows, files) kept out of context for your code or UI.
- **MCP**: load any MCP server's tools as LangChain tools with `langchain-mcp-adapters`; LangChain 1.4 also added FastMCP support under `langchain.mcp`.

## 6. Structured output

```python
from pydantic import BaseModel, Field
from typing import Literal

class Triage(BaseModel):
    category: Literal["billing", "technical", "other"]
    priority: int = Field(ge=1, le=3, description="1 = urgent")

triager = model.with_structured_output(Triage, method="json_schema")
result = triager.invoke("I was charged twice and need it fixed today")   # -> Triage(...)
```

Two methods exist, and the choice matters on current Claude models:

| `method` | How it works | Notes |
|----------|-------------|-------|
| `"json_schema"` | The provider's **native structured output** (`output_config.format` on Claude) | Guaranteed schema-valid JSON; **use this on Claude** |
| `"function_calling"` | Forces the model to call a tool shaped like your schema | **Default in `langchain-anthropic` 1.7**, but forced tool calls are rejected by Claude Opus 5.5 and unavailable with thinking on; the library warns you |

`code/25` part 3 shows both the agent-level `ToolStrategy` and the exact request `method="json_schema"` produces on Claude. Inside agents, use `response_format=` ([03](03-agents-and-middleware.md#5-structured-output-from-agents)).

## 7. Streaming, batching, caching, rate limits

- **Stream tokens** with `for chunk in model.stream(...)`: each chunk is an `AIMessageChunk`; chunks add together (`full = full + chunk`). Agents and graphs stream through LangGraph's stream modes ([04](04-langgraph-fundamentals.md#7-streaming)).
- **Batch** with `model.batch(inputs, config={"max_concurrency": n})`; for big offline jobs, prefer the provider's batch API (half price on Claude).
- **Cache** identical calls in development with `set_llm_cache(InMemoryCache())`; in production rely on the provider's prompt caching, which saves far more for agents.
- **Rate-limit** client-side with `InMemoryRateLimiter` passed as `rate_limiter=` to a model.

## 8. RAG building blocks

LangChain has hundreds of integrations for the retrieval pipeline described in [09-rag](../09-rag/):

```mermaid
flowchart TB
    subgraph IDX["Indexing"]
        direction LR
        L["Document loaders<br/>PDF, web, Notion, S3…"] --> S["Text splitters"] --> E["Embeddings<br/>init_embeddings()"] --> V["Vector store<br/>pgvector, Chroma…"]
    end
    subgraph QRY["Query time"]
        direction LR
        R["Retriever<br/>vector_store.as_retriever()"] --> T["Use in a chain,<br/>or wrap as an agent tool"]
    end
    IDX --> QRY
```

The modern pattern is **agentic retrieval**: give the agent a `search_docs` tool (built on a retriever) and let it decide when and how often to search, rather than always stuffing retrieved chunks into the prompt ([06](06-patterns-and-architectures.md#5-agentic-rag)). `InMemoryVectorStore` in `langchain_core.vectorstores` is handy for tests.

## Watch

| Video | Channel | Length | What you get |
|-------|---------|--------|--------------|
| [RAG From Scratch (playlist)](https://www.youtube.com/playlist?list=PLfaIDFEXuae2LXbO1_PKyVJiQ23ZztA0x) | LangChain | 15 videos | Retrieval techniques, built with LangChain |
| [Learn RAG From Scratch: Python AI Tutorial from a LangChain Engineer](https://www.youtube.com/watch?v=sVcwVQRHIc8) | freeCodeCamp.org | 2:33:11 | The same series as one video |
| [LangGraph For Beginners: Agents Finally Explained](https://www.youtube.com/watch?v=Bops_dWhhVE) | Thetips4you | 13:11 | A quick community intro bridging LangChain and LangGraph |

## Key resources

- [LangChain overview](https://docs.langchain.com/oss/python/langchain/overview), [structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
- [What's new in v1](https://docs.langchain.com/oss/python/releases/langchain-v1) (standard content blocks, simplified namespace)
- [LangChain GitHub](https://github.com/langchain-ai/langchain)

## Check yourself

1. What does `init_chat_model("anthropic:claude-opus-5-5")` give you, and what does it *not* abstract away?
2. Write an LCEL chain with retries and a fallback model. When would you replace it with a LangGraph graph?
3. Why should a user ID reach a tool through `ToolRuntime` rather than as a tool argument?
4. Which structured-output method should you use with Claude Opus 5.5, and why does the default fail?
5. Sketch a RAG pipeline with LangChain components, then redesign it as agentic retrieval.
