"""
LangChain + LangGraph, hands on: the APIs production teams actually use, runnable offline.

Pairs with 18-langchain-and-langgraph (chapters 02-08).

  1. Models, messages, prompts and LCEL pipes
  2. Tools: a typed Python function becomes a JSON-schema tool
  3. Structured output: ToolStrategy in an agent; native JSON-schema output on Claude
  4. create_agent + middleware: logging, auditing, call limits, human approval, thread memory
  5. A custom StateGraph: routing, Send fan-out, a review loop with Command, retries, streaming
  6. Persistence: SQLite checkpoints survive a "restart"; history and forking from the past
  7. Long-term memory with a Store, read from inside a node
  8. The functional API: @entrypoint and @task with an interrupt

Offline (default) uses scripted fake chat models: no network, no API key, deterministic.
    pip install "langchain>=1.5" "langgraph>=1.2" langgraph-checkpoint-sqlite
    python 25_langchain_langgraph.py

Live runs parts 1 and 4 on Claude and skips 5-8 (needs `pip install langchain-anthropic` and ANTHROPIC_API_KEY):
    python 25_langchain_langgraph.py --live
"""
import operator
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import (HumanInTheLoopMiddleware, ToolCallLimitMiddleware, before_model,
                                         wrap_tool_call)
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.func import entrypoint, task
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, RetryPolicy, Send, interrupt
from pydantic import BaseModel, Field

LIVE = "--live" in sys.argv
MODEL_ID = "anthropic:claude-opus-5-5"


def header(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


class ScriptedChatModel(GenericFakeChatModel):
    """A fake chat model that replays a script of AIMessages and accepts bind_tools (real agents need it)."""

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self


def scripted(*messages: AIMessage) -> ScriptedChatModel:
    return ScriptedChatModel(messages=iter(messages))


def call(name, args, i):
    return {"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}


def real_model():
    from langchain.chat_models import init_chat_model
    return init_chat_model(MODEL_ID, max_tokens=4000)


# --------------------------------------------------------------------------
# 1. Models, messages, prompts, LCEL
# --------------------------------------------------------------------------
def part1_models():
    header("1. Chat models, messages, prompts and an LCEL pipe")
    model = real_model() if LIVE else scripted(AIMessage("Tickets about double charges go to billing."))
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a support lead. Answer in one sentence."),
        ("human", "Where should a ticket about {issue} go?"),
    ])
    chain = prompt | model | StrOutputParser()          # Runnables compose with |
    print("  prompt renders to:", [type(m).__name__ for m in prompt.invoke({"issue": "a double charge"}).messages])
    print("  chain output:", chain.invoke({"issue": "a double charge"}))
    msgs = [SystemMessage("be brief"), HumanMessage("hi"), AIMessage("hello")]
    print("  message types:", [m.type for m in msgs])


# --------------------------------------------------------------------------
# 2. Tools
# --------------------------------------------------------------------------
ORDERS = {"A1": {"items": "2 keyboards", "total": 99.98, "status": "delivered"},
          "B7": {"items": "1 monitor", "total": 1249.00, "status": "delivered"}}
REFUNDS: list[str] = []


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by its ID. Call this before discussing or refunding any order."""
    o = ORDERS.get(order_id)
    return f"{order_id}: {o['items']}, ${o['total']:.2f}, {o['status']}" if o else f"No order {order_id}."


@tool
def issue_refund(order_id: str, amount: float) -> str:
    """Refund an order. Only call after looking the order up. Requires human approval."""
    REFUNDS.append(order_id)
    return f"Refunded ${amount:.2f} on {order_id}."


def part2_tools():
    header("2. Tools: docstring + type hints -> name, description, JSON schema")
    schema = lookup_order.tool_call_schema.model_json_schema()
    print("  name:", lookup_order.name)
    print("  description:", lookup_order.description)
    print("  args schema:", schema["properties"], "required:", schema.get("required"))
    print("  direct call:", lookup_order.invoke({"order_id": "A1"}))


# --------------------------------------------------------------------------
# 3. Structured output
# --------------------------------------------------------------------------
class Triage(BaseModel):
    category: Literal["billing", "technical", "other"]
    priority: int = Field(ge=1, le=3, description="1 = urgent")


def part3_structured():
    header("3. Structured output")
    model = scripted(AIMessage("", tool_calls=[call("Triage", {"category": "billing", "priority": 1}, 1)]))
    agent = create_agent(model, tools=[], response_format=ToolStrategy(Triage))
    out = agent.invoke({"messages": [{"role": "user", "content": "I was charged twice!"}]})
    print("  ToolStrategy result:", repr(out["structured_response"]))
    assert out["structured_response"].category == "billing"
    try:
        from langchain_anthropic import ChatAnthropic
        claude = ChatAnthropic(model="claude-opus-5-5", api_key="offline-placeholder", max_tokens=1000)
        bound = claude.with_structured_output(Triage, method="json_schema")
        kwargs = bound.first.kwargs if hasattr(bound, "first") else {}
        print("  Claude + method='json_schema' sends:", {k: v for k, v in kwargs.items() if k == "output_config"}
              .get("output_config", {}).get("format", {}).get("type"), "(native structured output, no request made)")
        print("  Note: the default method='function_calling' forces a tool call, which Claude Opus 5.5 rejects.")
    except ImportError:
        print("  (install langchain-anthropic to see the Claude structured-output request)")


# --------------------------------------------------------------------------
# 4. create_agent + middleware + human approval + memory
# --------------------------------------------------------------------------
AUDIT: list[str] = []


@before_model
def trace_model_calls(state, runtime):
    print(f"    [before_model] {len(state['messages'])} messages in context")
    return None


@wrap_tool_call
def audit_tools(request, handler):
    AUDIT.append(f"{request.tool_call['name']}({request.tool_call['args']})")
    return handler(request)


def build_support_agent(model):
    return create_agent(
        model,
        tools=[lookup_order, issue_refund],
        system_prompt="You are a careful support agent. Look orders up before refunding. Keep replies short.",
        middleware=[trace_model_calls, audit_tools,
                    ToolCallLimitMiddleware(run_limit=8),
                    HumanInTheLoopMiddleware(interrupt_on={"issue_refund": True})],
        checkpointer=InMemorySaver(),
    )


def part4_agent():
    header("4. create_agent with middleware, human approval and thread memory")
    model = real_model() if LIVE else scripted(
        AIMessage("", tool_calls=[call("lookup_order", {"order_id": "A1"}, 1)]),
        AIMessage("", tool_calls=[call("issue_refund", {"order_id": "A1", "amount": 99.98}, 2)]),
        AIMessage("Done: refunded $99.98 for order A1."),
        AIMessage("Your last refund was for order A1 ($99.98)."),
    )
    agent = build_support_agent(model)
    cfg = {"configurable": {"thread_id": "customer-42"}}
    out = agent.invoke({"messages": [{"role": "user", "content": "Please refund order A1, the keyboards broke."}]}, cfg)
    while "__interrupt__" in out:                   # the agent paused before a gated tool call
        req = out["__interrupt__"][0].value["action_requests"][0]
        print(f"  PAUSED for approval: {req['name']}({req['args']})  -> approving")
        out = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg)
    print("  agent:", out["messages"][-1].text)
    out = agent.invoke({"messages": [{"role": "user", "content": "Which order did you just refund?"}]}, cfg)
    print("  follow-up (same thread, remembered):", out["messages"][-1].text)
    print("  audit log:", AUDIT)
    if not LIVE:
        assert REFUNDS == ["A1"] and len(out["messages"]) == 8


# --------------------------------------------------------------------------
# 5. A custom StateGraph
# --------------------------------------------------------------------------
class Ticket(TypedDict):
    text: str
    category: str
    findings: Annotated[list[str], operator.add]     # parallel branches append here
    draft: str
    reviews: Annotated[int, operator.add]


FLAKY = {"calls": 0}


def classify(state: Ticket):
    return {"category": "billing" if "charge" in state["text"] else "technical"}


def route(state: Ticket):
    if state["category"] == "billing":
        return "billing_lookup"
    return [Send("search", {"source": s, "text": state["text"]}) for s in ["docs", "past_tickets", "status_page"]]


def billing_lookup(state: Ticket):
    FLAKY["calls"] += 1
    if FLAKY["calls"] < 3:
        raise ConnectionError("billing API unavailable")     # transient: retried by the node's RetryPolicy
    return {"findings": ["billing: duplicate charge found, auto-reversal eligible"]}


def search(arg: dict):
    get_stream_writer()({"progress": f"searched {arg['source']}"})
    return {"findings": [f"{arg['source']}: relevant hit"]}


def draft(state: Ticket):
    return {"draft": f"[{state['category']}] Based on {len(state['findings'])} findings: we're on it."}


def review(state: Ticket):
    if state["reviews"] < 1:                                  # first draft always gets one revision
        return Command(update={"reviews": 1, "draft": state["draft"] + " (revised: added next steps)"},
                       goto="review")
    return Command(update={"reviews": 1}, goto=END)


def build_triage_graph(checkpointer=None):
    g = StateGraph(Ticket)
    g.add_node("classify", classify)
    g.add_node("billing_lookup", billing_lookup, retry_policy=RetryPolicy(max_attempts=4, initial_interval=0.01))
    g.add_node("search", search)
    g.add_node("draft", draft)
    g.add_node("review", review, destinations=("review", END))
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", route, ["billing_lookup", "search"])
    g.add_edge("billing_lookup", "draft")
    g.add_edge("search", "draft")
    g.add_edge("draft", "review")
    return g.compile(checkpointer=checkpointer)


def part5_graph():
    header("5. A custom StateGraph: routing, Send fan-out, review loop, retries, streaming")
    app = build_triage_graph()
    print("  technical ticket, streamed:")
    for mode, chunk in app.stream({"text": "app crashes on login", "findings": [], "reviews": 0},
                                  stream_mode=["updates", "custom"]):
        print(f"    {mode:7} {chunk}")
    out = app.invoke({"text": "I see a double charge", "findings": [], "reviews": 0})
    print("  billing ticket:", out["draft"], f"(billing API attempts: {FLAKY['calls']})")
    assert FLAKY["calls"] == 3 and out["reviews"] == 2


# --------------------------------------------------------------------------
# 6. Persistence across restarts, history, forking
# --------------------------------------------------------------------------
class Approval(TypedDict):
    amount: float
    log: Annotated[list[str], operator.add]


def approval_graph(checkpointer):
    def propose(s: Approval):
        return {"log": [f"proposed ${s['amount']:.0f}"]}

    def human(s: Approval):
        return {"log": [f"human: {interrupt({'approve_refund': s['amount']})}"]}

    def act(s: Approval):
        return {"log": ["executed" if s["log"][-1] == "human: yes" else "cancelled"]}

    g = StateGraph(Approval)
    for name, fn in [("propose", propose), ("human", human), ("act", act)]:
        g.add_node(name, fn)
    g.add_edge(START, "propose")
    g.add_edge("propose", "human")
    g.add_edge("human", "act")
    g.add_edge("act", END)
    return g.compile(checkpointer=checkpointer)


def part6_persistence():
    header("6. Durable checkpoints (SQLite): pause, 'restart', resume, rewind")
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError:
        print("  (pip install langgraph-checkpoint-sqlite to run this part)")
        return
    db = Path(tempfile.mkdtemp()) / "checkpoints.sqlite"
    cfg = {"configurable": {"thread_id": "refund-9"}}
    conn = sqlite3.connect(db, check_same_thread=False)
    first = approval_graph(SqliteSaver(conn)).invoke({"amount": 500, "log": []}, cfg)
    print("  process 1 paused:", first["__interrupt__"][0].value)
    conn.close()                                              # the process "dies"

    conn = sqlite3.connect(db, check_same_thread=False)       # a new process, same database
    app = approval_graph(SqliteSaver(conn))
    print("  process 2 sees pending node:", app.get_state(cfg).next)
    done = app.invoke(Command(resume="yes"), cfg)
    print("  process 2 resumed ->", done["log"])
    hist = list(app.get_state_history(cfg))
    print("  checkpoints in history:", len(hist), [h.next for h in hist])
    before_human = next(h for h in hist if h.next == ("human",))
    app.invoke(None, before_human.config)                     # replay from the past: pauses again
    forked = app.invoke(Command(resume="no"), cfg)
    print("  forked from before approval ->", forked["log"])
    conn.close()
    assert done["log"][-1] == "executed" and forked["log"][-1] == "cancelled"


# --------------------------------------------------------------------------
# 7. Long-term memory with a Store
# --------------------------------------------------------------------------
def part7_store():
    header("7. Long-term memory: a Store shared across threads")
    store = InMemoryStore()
    store.put(("users", "u42"), "preferences", {"tone": "formal", "language": "en"})
    store.put(("users", "u42"), "history", {"last_issue": "double charge"})

    def personalize(state: MessagesState, runtime: Runtime):
        prefs = runtime.store.get(("users", "u42"), "preferences").value
        return {"messages": [AIMessage(f"(tone={prefs['tone']}) Good afternoon. How may I help?")]}

    g = StateGraph(MessagesState)
    g.add_node("personalize", personalize)
    g.add_edge(START, "personalize")
    app = g.compile(store=store)
    print("  ", app.invoke({"messages": [HumanMessage("hi")]})["messages"][-1].content)
    print("   items for u42:", [item.key for item in store.search(("users", "u42"))])


# --------------------------------------------------------------------------
# 8. Functional API
# --------------------------------------------------------------------------
@task
def estimate_refund(order_id: str) -> float:
    return ORDERS[order_id]["total"]


@entrypoint(checkpointer=InMemorySaver())
def refund_workflow(order_id: str) -> dict:
    amount = estimate_refund(order_id).result()             # tasks are checkpointed; not re-run on resume
    approved = interrupt(f"Refund ${amount:.2f} for {order_id}?")
    return {"order": order_id, "amount": amount, "approved": approved}


def part8_functional():
    header("8. The functional API: plain Python control flow, still checkpointed")
    cfg = {"configurable": {"thread_id": "fx-1"}}
    print("  first call:", refund_workflow.invoke("B7", cfg)["__interrupt__"][0].value)
    print("  resume:", refund_workflow.invoke(Command(resume=False), cfg))


if __name__ == "__main__":
    print(f"mode: {'LIVE on ' + MODEL_ID if LIVE else 'offline (scripted fake models)'}")
    part1_models()
    part2_tools()
    part3_structured()
    part4_agent()
    if not LIVE:
        part5_graph()
        part6_persistence()
        part7_store()
        part8_functional()
    print("\ndone.")
