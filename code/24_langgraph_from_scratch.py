"""
LangGraph's core ideas, rebuilt from scratch in ~250 lines of plain Python.

Pairs with 18-langchain-and-langgraph/04-langgraph-fundamentals.md and 05-persistence-hitl-and-memory.md.

LangGraph runs a graph the way Google's Pregel runs graph algorithms: in **super-steps**. In each step, every
node that was triggered runs against the *same* snapshot of state; their updates are merged through each
key's **reducer**; a **checkpoint** is saved; then edges decide which nodes run next. That one design gives
you parallel branches, map-reduce, interrupts, resumability and time travel. This file implements:

  StateGraph(schema)        state keys with reducers (Annotated[type, reducer]) or last-write-wins
  add_node / add_edge       static edges, plus conditional edges (a router function)
  Send(node, arg)           dynamic fan-out: run a node once per item, each with its own input
  Command(update, goto)     a node that updates state AND chooses where to go
  interrupt(value)          pause for a human; resume with Command(resume=...)
  checkpointer              one checkpoint per super-step; get_state_history(); fork from the past

Run:  python 24_langgraph_from_scratch.py      (standard library only, instant)
"""
import copy
import operator
import uuid
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, TypedDict, get_args, get_origin, get_type_hints

START, END = "__start__", "__end__"


@dataclass
class Send:
    node: str
    arg: dict


@dataclass
class Command:
    update: dict | None = None
    goto: str | list | None = None
    resume: Any = None


class GraphInterrupt(Exception):
    def __init__(self, value):
        self.value = value


_resume_value: dict = {}          # set by the runtime while re-running an interrupted node


def interrupt(value):
    """Pause the graph. On resume, the node re-runs from the top and interrupt() returns the human's answer."""
    if "value" in _resume_value:
        return _resume_value.pop("value")
    raise GraphInterrupt(value)


class InvalidUpdateError(Exception):
    pass


@dataclass
class Checkpoint:
    id: str
    parent: str | None
    values: dict
    next: list                  # tasks to run in the next super-step: (node, input or None)
    step: int
    interrupt: Any = None


class InMemorySaver:
    def __init__(self):
        self.threads: dict[str, list[Checkpoint]] = {}

    def put(self, thread_id, cp):
        self.threads.setdefault(thread_id, []).append(cp)

    def latest(self, thread_id):
        return self.threads.get(thread_id, [None])[-1]

    def get(self, thread_id, cp_id):
        return next(c for c in self.threads[thread_id] if c.id == cp_id)


class StateGraph:
    def __init__(self, schema: type):
        hints = get_type_hints(schema, include_extras=True)
        self.reducers: dict[str, Callable | None] = {}
        for key, hint in hints.items():
            self.reducers[key] = get_args(hint)[1] if get_origin(hint) is Annotated else None
        self.nodes: dict[str, Callable] = {}
        self.edges: dict[str, list[str]] = {}
        self.routers: dict[str, Callable] = {}

    def add_node(self, name, fn):
        self.nodes[name] = fn
        return self

    def add_edge(self, src, dst):
        self.edges.setdefault(src, []).append(dst)
        return self

    def add_conditional_edges(self, src, router):
        self.routers[src] = router
        return self

    def compile(self, checkpointer=None, recursion_limit=25):
        return CompiledGraph(self, checkpointer, recursion_limit)


class CompiledGraph:
    def __init__(self, g: StateGraph, saver, limit):
        self.g, self.saver, self.limit = g, saver, limit

    # --- state merging ----------------------------------------------------
    def _apply(self, values: dict, updates: list[dict]) -> dict:
        new = copy.deepcopy(values)
        written: dict[str, int] = {}
        for upd in updates:
            for key, val in (upd or {}).items():
                reducer = self.g.reducers.get(key)
                if reducer is None:
                    written[key] = written.get(key, 0) + 1
                    if written[key] > 1:
                        raise InvalidUpdateError(
                            f"Key '{key}' got several writes in one step. Give it a reducer, e.g. "
                            f"Annotated[list, operator.add].")
                    new[key] = val
                elif new.get(key) is None:                   # first write initializes the channel
                    new[key] = val
                else:
                    new[key] = reducer(new[key], val)
        return new

    def _next_tasks(self, node: str, values: dict, cmd_goto=None) -> list:
        if cmd_goto is not None:
            targets = cmd_goto if isinstance(cmd_goto, list) else [cmd_goto]
        elif node in self.g.routers:
            r = self.g.routers[node](values)
            targets = r if isinstance(r, list) else [r]
        else:
            targets = self.g.edges.get(node, [])
        tasks = []
        for t in targets:
            if isinstance(t, Send):
                tasks.append((t.node, t.arg))
            elif t != END:
                tasks.append((t, None))
        return tasks

    # --- the super-step loop ----------------------------------------------
    def invoke(self, inp, thread_id="default", from_checkpoint: str | None = None, trace=False):
        cp = None
        if self.saver:
            cp = self.saver.get(thread_id, from_checkpoint) if from_checkpoint else self.saver.latest(thread_id)
        if isinstance(inp, Command) and inp.resume is not None:
            assert cp is not None and cp.interrupt is not None, "nothing to resume"
            values, tasks, step, parent = cp.values, cp.next, cp.step, cp.id
            _resume_value["value"] = inp.resume
        elif from_checkpoint:
            values, tasks, step, parent = cp.values, cp.next, cp.step, cp.id
        else:
            values = self._apply({k: None for k in self.g.reducers}, [inp])
            tasks, step, parent = self._next_tasks(START, values), 0, None
            if self.saver:
                cp0 = Checkpoint(uuid.uuid4().hex[:8], None, values, tasks, 0)
                self.saver.put(thread_id, cp0)
                parent = cp0.id
        while tasks:
            step += 1
            if step > self.limit:
                raise RecursionError(f"Recursion limit {self.limit} reached without hitting END")
            snapshot = copy.deepcopy(values)              # every node in this step sees the same state
            updates, next_tasks = [], []
            for node, arg in tasks:
                try:
                    out = self.g.nodes[node](arg if arg is not None else snapshot)
                except GraphInterrupt as gi:
                    if self.saver:
                        self.saver.put(thread_id, Checkpoint(uuid.uuid4().hex[:8], parent, values, tasks, step - 1, gi.value))
                    return {"__interrupt__": gi.value, **values}
                goto = None
                if isinstance(out, Command):
                    goto, out = out.goto, out.update
                updates.append(out)
                next_tasks.append((node, goto))
            values = self._apply(values, updates)
            tasks = [t for node, goto in next_tasks for t in self._next_tasks(node, values, goto)]
            seen, deduped = set(), []
            for t in tasks:                              # several edges into one node -> run it once
                key = (t[0], repr(t[1]))
                if t[1] is not None or key not in seen:
                    deduped.append(t)
                    seen.add(key)
            tasks = deduped
            if trace:
                print(f"    step {step}: ran {[n for n, _ in next_tasks]} -> next {[n for n, _ in tasks] or 'END'}")
            if self.saver:
                cp = Checkpoint(uuid.uuid4().hex[:8], parent, values, tasks, step)
                self.saver.put(thread_id, cp)
                parent = cp.id
        return values

    def get_state_history(self, thread_id):
        return list(reversed(self.saver.threads.get(thread_id, [])))


# ==========================================================================
# Demos
# ==========================================================================
def header(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def demo_router_loop():
    header("1. State, nodes, conditional edges: a draft-review loop")

    class S(TypedDict):
        draft: str
        revisions: Annotated[int, operator.add]
        log: Annotated[list, operator.add]

    def write(s):
        return {"draft": s["draft"] + "+", "revisions": 1, "log": [f"write v{s['revisions'] + 1}"]}

    def review(s):
        return {"log": [f"review {len(s['draft'])} chars"]}

    def route(s):
        return END if len(s["draft"]) >= 3 else "write"

    g = StateGraph(S).add_node("write", write).add_node("review", review)
    g.add_edge(START, "write").add_edge("write", "review").add_conditional_edges("review", route)
    out = g.compile().invoke({"draft": "", "revisions": 0, "log": []}, trace=True)
    print("  final:", out)
    assert out["draft"] == "+++" and out["revisions"] == 3


def demo_super_steps():
    header("2. Super-steps and reducers: parallel branches need a merge rule")

    class Bad(TypedDict):
        notes: list                                   # no reducer: last write wins... if only one write

    class Good(TypedDict):
        notes: Annotated[list, operator.add]          # reducer: concatenate writes

    def build(schema):
        g = StateGraph(schema)
        for name in ["search_web", "search_docs", "search_tickets"]:
            g.add_node(name, lambda s, n=name: {"notes": [f"result from {n}"]})
            g.add_edge(START, name).add_edge(name, "combine")
        g.add_node("combine", lambda s: {"notes": [f"combined {len(s['notes'])} results"]})
        return g.compile()

    try:
        build(Bad).invoke({"notes": []})
    except InvalidUpdateError as e:
        print("  without a reducer:", e)
    out = build(Good).invoke({"notes": []}, trace=True)
    print("  with operator.add:", out["notes"])
    assert out["notes"][-1] == "combined 3 results"
    print("  The three searches ran in the SAME super-step (they all saw the same snapshot); combine ran once,")
    print("  in the next step, after their writes were merged.")


def demo_send_map_reduce():
    header("3. Send: map-reduce over a list whose length is only known at runtime")

    class S(TypedDict):
        topics: list
        summaries: Annotated[list, operator.add]
        report: str

    g = StateGraph(S)
    g.add_node("plan", lambda s: {"topics": ["pricing", "churn", "support load", "NPS"]})
    g.add_node("summarize", lambda arg: {"summaries": [f"{arg['topic']}: ok"]})   # gets ONLY its Send arg
    g.add_node("reduce", lambda s: {"report": " | ".join(sorted(s["summaries"]))})
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", lambda s: [Send("summarize", {"topic": t}) for t in s["topics"]])
    g.add_edge("summarize", "reduce")
    out = g.compile().invoke({"topics": [], "summaries": [], "report": ""}, trace=True)
    print("  report:", out["report"])
    assert len(out["summaries"]) == 4


def demo_command():
    header("4. Command: update state and choose the next node in one return value")

    class S(TypedDict):
        ticket: str
        handled_by: str

    def triage(s):
        dest = "billing" if "charge" in s["ticket"] else "tech"
        return Command(update={"handled_by": f"triage->{dest}"}, goto=dest)

    g = StateGraph(S).add_node("triage", triage)
    g.add_node("billing", lambda s: {"handled_by": s["handled_by"] + "->billing done"})
    g.add_node("tech", lambda s: {"handled_by": s["handled_by"] + "->tech done"})
    g.add_edge(START, "triage")
    out = g.compile().invoke({"ticket": "double charge on my card", "handled_by": ""})
    print("  ", out["handled_by"])
    assert out["handled_by"].endswith("billing done")
    print("  This is how LangGraph does handoffs between agents: the active agent returns Command(goto=...).")


def demo_interrupt_and_time_travel():
    header("5. Checkpoints, interrupt/resume, history and time travel")

    class S(TypedDict):
        amount: float
        status: Annotated[list, operator.add]

    def propose(s):
        return {"status": [f"proposed refund ${s['amount']:.2f}"]}

    def approve(s):
        decision = interrupt({"question": "Approve this refund?", "amount": s["amount"]})
        return {"status": [f"human said {decision}"]}

    def execute(s):
        ok = s["status"][-1] == "human said yes"
        return {"status": ["refund executed" if ok else "refund cancelled"]}

    saver = InMemorySaver()
    g = StateGraph(S).add_node("propose", propose).add_node("approve", approve).add_node("execute", execute)
    g.add_edge(START, "propose").add_edge("propose", "approve").add_edge("approve", "execute")
    app = g.compile(checkpointer=saver)

    first = app.invoke({"amount": 120.0, "status": []}, thread_id="t1")
    print("  paused with:", first["__interrupt__"])
    done = app.invoke(Command(resume="yes"), thread_id="t1")
    print("  resumed ->", done["status"])
    assert done["status"][-1] == "refund executed"

    hist = app.get_state_history("t1")
    print("  history (newest first):")
    for cp in hist:
        print(f"    step {cp.step} id={cp.id} next={[n for n, _ in cp.next]} interrupt={cp.interrupt is not None}")

    # time travel: go back to the checkpoint just before 'approve' and take the other branch
    before = next(c for c in hist if [n for n, _ in c.next] == ["approve"] and c.interrupt is None)
    replay = app.invoke(None, thread_id="t1", from_checkpoint=before.id)
    print("  replayed from", before.id, "-> paused again:", "__interrupt__" in replay)
    fork = app.invoke(Command(resume="no"), thread_id="t1")
    print("  forked branch ->", fork["status"])
    assert fork["status"][-1] == "refund cancelled"
    print("  Every super-step is a checkpoint, so you can pause for days, resume after a crash, inspect any step,")
    print("  or rewind and try a different decision. That is LangGraph's persistence layer in miniature.")


def demo_recursion_limit():
    header("6. The recursion limit: a cycle that never ends is stopped")

    class S(TypedDict):
        n: Annotated[int, operator.add]

    g = StateGraph(S).add_node("loop", lambda s: {"n": 1})
    g.add_edge(START, "loop").add_conditional_edges("loop", lambda s: "loop")
    try:
        g.compile(recursion_limit=10).invoke({"n": 0})
    except RecursionError as e:
        print("  ", e)


if __name__ == "__main__":
    demo_router_loop()
    demo_super_steps()
    demo_send_map_reduce()
    demo_command()
    demo_interrupt_and_time_travel()
    demo_recursion_limit()
    print("\ndone.")
