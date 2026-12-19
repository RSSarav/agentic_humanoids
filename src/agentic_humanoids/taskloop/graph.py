"""R1 GaP typed plan graph: before any motion Claude declares the subtask graph (``plan_graph`` tool); code checks it
statically; Claude then advances it node by node; a replan is a revised graph, checked again.

A node is one catalogue tool call with its inputs, the preconditions it needs, the postcondition gate that decides
it, the nodes it comes ``after`` (default: the previous main-path node) and bounded recovery edges (R2 BT / GaP split:
authored local recovery with ``max_times``; Claude is consulted when they are spent).

**Main path and recovery branches** (:meth:`TaskGraph.recovery_only`, :meth:`TaskGraph.main_order`). A node that is
only a recovery target never runs in order: it runs when a recovery edge to it fires, then the failed node is retried
(or counts as recovered when the branch node proves the same fact, :func:`same_check`). A node is a recovery branch
when it says ``"role": "recovery"``, or (no role given) when it is the ``goto`` of an edge from an earlier node (or
sits after ``done``) and no node lists it in ``after``; ``"role": "main"`` keeps such a node on the main path. The
goto of edges from LATER nodes only (``reach --C2--> find``) is a main node: that edge replays the path from it.
:meth:`TaskGraph.execution_text` is the order the loop will run, shown to Claude with every accepted plan.

:func:`static_check` rejects (each message says how to fix it): an empty graph, duplicate ids, unknown or non-node
tools, ``ask_user`` nodes while ``autonomy.ask_user`` is off (``ASK_USER_DISABLED``), bad inputs, a walk with no
object and no (or all-zero) numbers (``EMPTY_WALK``: perception-dependent inputs are filled by code from the located
target, never placeholder zeros), unknown gates / preconditions, dependencies on unknown nodes, dependency cycles, a
``ground_reach`` / ``rise`` without an earlier ``grasp_plan`` of its object (``GRASP_NOT_PLANNED``), a ``rise`` without
an earlier hand grasp (``RISE_WITHOUT_GRASP``), unbounded or over-cap recovery edges, recovery to unknown nodes, robot
motions without a postcondition gate, objects used before any ``locate`` / ``explore`` of them (unperceived), a place /
release without an earlier grasp of the same hand, preconditions no earlier node can make true, main-path nodes after
a terminal ``done``, a recovery edge to a terminal node (a failed gate must never become ``done``), a ``"role":
"recovery"`` node no edge goes to (``RECOVERY_NODE_UNUSED``), a main node ``after`` a recovery branch
(``AFTER_RECOVERY_NODE``) and a forward recovery edge to a later MAIN node that proves something else
(``FORWARD_EDGE_NO_PROOF``) or skips a robot motion or another gated node (``RECOVERY_SKIPS_GATE``).

Example:
    >>> g = TaskGraph.model_validate({"task": "pick up the red cup", "nodes": [
    ...     {"id": "find", "tool": "locate", "inputs": {"object": "red cup"}, "gate": "C0_target_fresh",
    ...      "recovery": [{"on": "NOT_FOUND", "goto": "search", "max_times": 1}]},
    ...     {"id": "search", "tool": "explore", "inputs": {"object": "red cup"}, "gate": "explore_found"},
    ...     {"id": "reach", "tool": "dc_motion", "inputs": {"text": "reach the cup", "kind": "reach", "object": "red cup",
    ...      "hand": "right"}, "preconditions": ["target_fresh"], "gate": "C2_pregrasp",
    ...      "recovery": [{"on": "C2_pregrasp", "goto": "find", "max_times": 2}]},
    ...     {"id": "grip", "tool": "hand", "inputs": {"hand": "right", "action": "grasp", "object": "red cup"}, "gate": "C4_closure"},
    ...     {"id": "end", "tool": "done", "inputs": {"summary": "holding the cup"}}]})
    >>> static_check(g), g.main_order(), sorted(g.recovery_only())
    ([], ['find', 'reach', 'grip', 'end'], ['search'])
    >>> print(g.execution_text())
    MAIN PATH (runs in this order): find:locate -> reach:dc_motion -> grip:hand -> end:done
    RECOVERY (runs only when the edge fires):
      find --NOT_FOUND x1--> search:explore [branch: then find counts as recovered (same fact proven)]
      reach --C2_pregrasp x2--> find:locate [replay the main path from find]
    >>> bad = g.model_copy(update={"nodes": [g.nodes[2]]})        # the reach alone: nothing located, recovery to nowhere
    >>> [i.code for i in static_check(bad)]
    ['BAD_RECOVERY', 'UNPERCEIVED_OBJECT', 'PRECONDITION_UNMET']
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import Field

from agentic_humanoids.schemas.base import AHModel
from agentic_humanoids.taskloop.catalogue import MOTION_TOOLS, TOOLS, ToolSpec, tool_names, validate_tool_call
from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.vocab import GATES, PRECONDITIONS

__all__ = ["RecoveryEdge", "SubtaskNode", "TaskGraph", "GraphIssue", "static_check", "OBJECT_PRODUCERS", "same_check"]

#: gates that establish the same fact: a forward recovery edge between them (e.g. locate C0 NOT_FOUND -> explore
#: explore_found) lets the later node stand in for the failed one
_GATE_FACT = {"C0_target_fresh": "located", "explore_found": "located"}


def same_check(a: SubtaskNode, b: SubtaskNode) -> bool:
    """Whether node ``b`` checks the same fact on the same object as ``a`` (so it may stand in for a failed ``a``).

    Example:
        >>> f = SubtaskNode(id="f", tool="locate", inputs={"object": "cup"}, gate="C0_target_fresh")
        >>> s = SubtaskNode(id="s", tool="explore", inputs={"object": "cup"}, gate="explore_found")
        >>> same_check(f, s), same_check(f, s.model_copy(update={"inputs": {"object": "mug"}}))
        (True, False)
    """
    if a.gate is None or b.gate is None or (a.obj or "").lower() != (b.obj or "").lower():
        return False
    return _GATE_FACT.get(a.gate, a.gate) == _GATE_FACT.get(b.gate, b.gate)

#: tools whose node makes its ``object`` perceived for the nodes after it
OBJECT_PRODUCERS = frozenset({"locate", "explore"})


class RecoveryEdge(AHModel):
    """On failure ``on`` (a gate id, a failure code, or ``any``) go to node ``goto``, at most ``max_times`` times.

    Example:
        >>> RecoveryEdge(on="C2_pregrasp", goto="find", max_times=2).max_times
        2
    """

    on: str
    goto: str
    max_times: int = Field(ge=1)


class SubtaskNode(AHModel):
    """One planned tool call (``id``, ``tool``, ``inputs``, ``preconditions``, ``gate``, ``after``, ``role``,
    ``recovery``). ``role``: ``recovery`` = runs only when a recovery edge to it fires; ``main`` = on the main path;
    None = decided by :meth:`TaskGraph.recovery_only`.

    Example:
        >>> SubtaskNode(id="find", tool="locate", inputs={"object": "cup"}).obj
        'cup'
    """

    id: str = Field(pattern=r"^[A-Za-z0-9_]{1,32}$")
    tool: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    preconditions: list[str] = Field(default_factory=list)
    gate: str | None = None
    after: list[str] | None = None
    role: Literal["main", "recovery"] | None = None
    recovery: list[RecoveryEdge] = Field(default_factory=list)

    @property
    def obj(self) -> str | None:
        """The object phrase the node acts on (``inputs.object``), if any.

        Example: see the class docstring.
        """
        o = self.inputs.get("object")
        return o if isinstance(o, str) and o else None


class GraphIssue(AHModel):
    """One static-check finding (returned to Claude as text; the graph is refused while any remains).

    Example:
        >>> str(GraphIssue(code="UNKNOWN_TOOL", node_id="n1", message="unknown tool 'fly'"))
        "UNKNOWN_TOOL n1: unknown tool 'fly'"
    """

    code: str
    node_id: str | None = None
    message: str

    def __str__(self) -> str:
        return f"{self.code}{' ' + self.node_id if self.node_id else ''}: {self.message}"


def _terminal(n: SubtaskNode) -> bool:
    return n.tool in TOOLS and TOOLS[n.tool].terminal


class TaskGraph(AHModel):
    """The declared subtask graph of one task; ``version`` grows with each accepted revision (``revised``) and keeps
    growing across strategies; ``strategy`` is the strategy the graph belongs to (1 = the first plan).

    Example:
        >>> g = TaskGraph(task="t", nodes=[SubtaskNode(id="a", tool="locate", inputs={"object": "cup"}),
        ...                                SubtaskNode(id="b", tool="done", inputs={"summary": "ok"})])
        >>> g.deps("b"), g.order(), g.revised(g.nodes[:1], "drop done").version
        (['a'], ['a', 'b'], 2)
    """

    task: str
    nodes: list[SubtaskNode] = Field(default_factory=list)
    version: int = 1
    revisions: list[str] = Field(default_factory=list)
    strategy: int = 1

    def node(self, node_id: str) -> SubtaskNode:
        """The node with ``node_id`` (``KeyError`` if none).

        Example: see the class docstring.
        """
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)

    def sources(self, node_id: str) -> list[str]:
        """Ids of the OTHER nodes with a recovery edge to ``node_id`` (a self edge is a retry, not a source).

        Example:
            >>> g = TaskGraph.model_validate({"task": "t", "nodes": [
            ...     {"id": "a", "tool": "locate", "recovery": [{"on": "any", "goto": "b", "max_times": 1}]},
            ...     {"id": "b", "tool": "explore", "recovery": [{"on": "any", "goto": "b", "max_times": 2}]}]})
            >>> g.sources("b"), g.sources("a")
            (['a'], [])
        """
        return [s.id for s in self.nodes if s.id != node_id and any(e.goto == node_id for e in s.recovery)]

    def recovery_only(self) -> set[str]:
        """Ids of the recovery-branch nodes: they never run in order, only when a recovery edge to them fires (module
        docstring: ``role``, else the goto of an edge from an earlier node / a node after ``done`` that no node lists
        in ``after``).

        Example:
            >>> nodes = [{"id": "find", "tool": "locate", "recovery": [{"on": "NOT_FOUND", "goto": "search", "max_times": 2}]},
            ...          {"id": "reach", "tool": "dc_motion", "recovery": [{"on": "any", "goto": "find", "max_times": 1},
            ...                                                            {"on": "any", "goto": "fix", "max_times": 1}]},
            ...          {"id": "end", "tool": "done"}, {"id": "search", "tool": "explore"}, {"id": "fix", "tool": "ik_correct"}]
            >>> sorted(TaskGraph.model_validate({"task": "t", "nodes": nodes}).recovery_only())   # find: replayed, a main node
            ['fix', 'search']
            >>> nodes[3]["role"] = "main"; sorted(TaskGraph.model_validate({"task": "t", "nodes": nodes}).recovery_only())
            ['fix']
        """
        pos = {n.id: k for k, n in enumerate(self.nodes)}
        listed = {a for n in self.nodes for a in (n.after or [])}
        done = min((k for k, n in enumerate(self.nodes) if _terminal(n)), default=None)
        out: set[str] = set()
        for n in self.nodes:
            if n.role == "recovery":
                out.add(n.id)
            if n.role is not None or _terminal(n) or n.id in listed:
                continue
            src = self.sources(n.id)
            if src and (any(pos[s] < pos[n.id] for s in src) or (done is not None and pos[n.id] > done)):
                out.add(n.id)
        return out

    def deps(self, node_id: str) -> list[str]:
        """What must finish before the node runs in order: its ``after`` (recovery branches dropped), or the previous
        MAIN node in the list when not given; a recovery branch has none (it runs through its edge).

        Example: see the class docstring.
        """
        rec = self.recovery_only()
        if node_id in rec:
            return []
        i = next(k for k, n in enumerate(self.nodes) if n.id == node_id)
        n = self.nodes[i]
        if n.after is not None:
            return [a for a in n.after if a not in rec]
        prev = [m.id for m in self.nodes[:i] if m.id not in rec]
        return prev[-1:]

    def main_order(self) -> list[str]:
        """The main path: a topological order of the nodes that run in order (``ValueError`` on a cycle or an unknown
        dependency).

        Example: see the module docstring.
        """
        rec = self.recovery_only()
        ids = [n.id for n in self.nodes if n.id not in rec]
        known = {n.id for n in self.nodes}
        deps = {i: self.deps(i) for i in ids}
        for i, ds in deps.items():
            for d in ds:
                if d not in known:
                    raise ValueError(f"{i} depends on unknown node {d}")
        out: list[str] = []
        state: dict[str, int] = {}

        def visit(i: str, stack: list[str]) -> None:
            if state.get(i) == 2:
                return
            if state.get(i) == 1:
                raise ValueError("cycle: " + " -> ".join([*stack, i]))
            state[i] = 1
            for d in deps[i]:
                visit(d, [*stack, i])
            state[i] = 2
            out.append(i)

        for i in ids:
            visit(i, [])
        return out

    def order(self) -> list[str]:
        """Every node id: the main path (:meth:`main_order`) first, then the recovery branches in list order.

        Example: see the class docstring.
        """
        rec = self.recovery_only()
        return self.main_order() + [n.id for n in self.nodes if n.id in rec]

    def ancestors(self, node_id: str) -> set[str]:
        """Every main node that runs before ``node_id`` (transitive ``after``); for a recovery branch: what has run
        before EVERY node whose failure leads to it (the common ancestors of its sources; the failed source itself is
        not counted: its gate did not pass).

        Example:
            >>> TaskGraph(task="t", nodes=[SubtaskNode(id="a", tool="locate"), SubtaskNode(id="b", tool="locate"),
            ...           SubtaskNode(id="c", tool="done")]).ancestors("c") == {"a", "b"}
            True
        """
        return self._ancestors(node_id, frozenset())

    def _ancestors(self, node_id: str, seen: frozenset[str]) -> set[str]:
        known = {n.id for n in self.nodes}
        if node_id in self.recovery_only():
            sets = [self._ancestors(s, seen | {node_id}) for s in self.sources(node_id) if s not in seen]
            return set.intersection(*sets) if sets else set()
        out: set[str] = set()
        todo = [d for d in self.deps(node_id) if d in known]
        while todo:
            d = todo.pop()
            if d not in out:
                out.add(d)
                todo.extend(x for x in self.deps(d) if x in known)
        return out

    def revised(self, nodes: list[SubtaskNode], reason: str, strategy: int | None = None) -> TaskGraph:
        """A replan: the new node list, ``version + 1``, the reason kept (check it again with :func:`static_check`);
        ``strategy`` when the revision starts a new strategy.

        Example: see the class docstring.
        """
        return TaskGraph(task=self.task, nodes=nodes, version=self.version + 1, revisions=[*self.revisions, reason],
                         strategy=self.strategy if strategy is None else strategy)  # fmt: skip

    def fingerprint(self) -> str:
        """R12 at the plan level: a stable hash of what the plan DOES (per node, in execution order: main / branch,
        tool, inputs without the free-text ``reason`` / ``summary`` / ``evidence``, gate, preconditions, recovery
        edges by ``on`` and target position). Node ids, ``max_times`` and wording do not count, so renaming or
        re-explaining a failed plan is not "a different strategy".

        Example:
            >>> a = TaskGraph.model_validate({"task": "t", "nodes": [{"id": "f", "tool": "locate", "inputs": {"object": "cup"}}]})
            >>> b = TaskGraph.model_validate({"task": "t", "nodes": [{"id": "find_it", "tool": "locate", "inputs": {"object": "Cup "}}]})
            >>> c = TaskGraph.model_validate({"task": "t", "nodes": [{"id": "f", "tool": "locate", "inputs": {"object": "cup", "method": "claude"}}]})
            >>> a.fingerprint() == b.fingerprint(), a.fingerprint() == c.fingerprint()
            (True, False)
        """
        try:
            order = self.order()
        except ValueError:
            order = [n.id for n in self.nodes]
        rec = self.recovery_only()
        idx = {i: k for k, i in enumerate(order)}

        def norm(v: Any) -> Any:
            if isinstance(v, bool) or v is None:
                return v
            if isinstance(v, (int, float)):
                return round(float(v), 2)
            if isinstance(v, str):
                return v.strip().lower()
            if isinstance(v, (list, tuple)):
                return [norm(x) for x in v]
            if isinstance(v, dict):
                return {str(k): norm(x) for k, x in sorted(v.items())}
            return str(v)

        rows = []
        for i in order:
            n = self.node(i)
            inputs = {} if _terminal(n) else {k: norm(v) for k, v in n.inputs.items() if k not in ("reason", "summary", "evidence")}
            rows.append([i in rec, n.tool, inputs, n.gate, sorted(n.preconditions),
                         sorted([e.on.lower(), idx.get(e.goto, -1)] for e in n.recovery)])  # fmt: skip
        return hashlib.sha1(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:12]

    def edge_kind(self, src: str, goto: str) -> str:
        """How the loop runs the recovery edge ``src -> goto``: ``retry`` (a self edge), ``branch`` (goto is a
        recovery branch: run it, then retry ``src``, or count ``src`` as recovered when goto proves the same fact),
        ``replay`` (goto is an earlier main node, or ``src`` is a branch: the main path is replayed from goto) or
        ``forward`` (goto is a later main node: ``src`` counts as recovered if goto proves the same fact, the ungated
        nodes between are skipped).

        Example: see the module docstring (``execution_text``).
        """
        rec = self.recovery_only()
        if src == goto:
            return "retry"
        if goto in rec:
            return "branch"
        main = self.main_order()
        if src in rec or main.index(goto) < main.index(src):
            return "replay"
        return "forward"

    def edge_lines(self, used: dict[tuple[str, str], int] | None = None) -> list[str]:
        """One line per recovery edge with what the loop does when it fires (``used``: how often each ``(node, goto)``
        edge fired so far, shown when given).

        Example: see the module docstring (``execution_text``).
        """
        by = {n.id: n for n in self.nodes}
        out = []
        for i in self.order():
            for e in by[i].recovery:
                if e.goto not in by:
                    continue
                kind = self.edge_kind(i, e.goto)
                what = {"retry": f"retry {i}",
                        "branch": f"branch: then {i} counts as recovered (same fact proven)" if same_check(by[i], by[e.goto])
                        else f"branch: then {i} is retried",
                        "replay": f"replay the main path from {e.goto}",
                        "forward": f"{e.goto} stands in for {i} (same fact), the nodes between are skipped"}[kind]  # fmt: skip
                n = "" if used is None else f" (used {used.get((i, e.goto), 0)}/{e.max_times})"
                out.append(f"  {i} --{e.on} x{e.max_times}--> {e.goto}:{by[e.goto].tool} [{what}]{n}")
        return out

    def execution_text(self) -> str:
        """The order the loop will run, as text for Claude (and the chat): the main path, then every recovery edge
        with what it does.

        Example: see the module docstring.
        """
        by = {n.id: n for n in self.nodes}
        main = self.main_order()
        lines = ["MAIN PATH (runs in this order): " + " -> ".join(f"{i}:{by[i].tool}" for i in main)]
        edges = self.edge_lines()
        if edges:
            lines += ["RECOVERY (runs only when the edge fires):", *edges]
        idle = sorted(self.recovery_only() - {e.goto for n in self.nodes for e in n.recovery})
        if idle:
            lines.append("NEVER RUNS (recovery role, no edge goes to it): " + ", ".join(idle))
        return "\n".join(lines)


def _gives(n: SubtaskNode) -> set[str]:
    """Preconditions a node makes true for the nodes after it."""
    if n.tool in OBJECT_PRODUCERS:
        return {"target_fresh"}
    if n.tool == "grasp_plan":
        return {"grasp_planned"}
    if n.tool == "hand" and n.inputs.get("action") in ("grasp", "close"):
        return {"holding"}
    if n.tool == "hand" and n.inputs.get("action") in ("open", "release"):
        return {"hand_empty"}
    if n.tool in ("walk",) or (n.tool == "dc_motion" and n.inputs.get("kind") in ("walk", "explore")):
        return {"stance_ok"}
    return set()


#: how to make a precondition true (static-check hint)
_PRODUCER_HINT = {"target_fresh": "a locate (or explore) node of the object", "grasp_planned": "a grasp_plan node of the object",
                  "holding": "a hand grasp node (gate C4_closure) of that hand", "hand_empty": "a hand open / release node",
                  "stance_ok": "a walk node"}  # fmt: skip
#: the gate a motion tool usually declares (static-check hint)
_GATE_HINT = ("walk: C1_stance (to an object) or motion_done; dc_motion reach / ground_reach: C2_pregrasp; hand grasp: "
              "C4_closure; hand release: C8_release; rise: C5_lift; explore: explore_found; ik_correct: C2_pregrasp")


def static_check(graph: TaskGraph, catalogue: dict[str, ToolSpec] | None = None, known_objects: set[str] | None = None,
                 cfg: TaskloopConfig | None = None, holding: set[str] | None = None) -> list[GraphIssue]:  # fmt: skip
    """Statically check a plan graph (see the module docstring); empty list = accepted. Every message says how to fix
    the issue.

    ``known_objects``: phrases already perceived in this strategy (they need no ``locate`` node). ``holding``: hands
    that hold an object right now (a plan made after a strategy reset may start from that state). ``hand_empty``,
    ``stance_ok`` and ``reachable`` hold at the start and are re-checked at run time; ``target_fresh`` and ``holding``
    need an earlier producing node.

    Example: see the module docstring.
        >>> g = TaskGraph.model_validate({"task": "t", "nodes": [
        ...     {"id": "find", "tool": "locate", "inputs": {"object": "box"}, "gate": "C0_target_fresh",
        ...      "recovery": [{"on": "AMBIGUOUS", "goto": "ask", "max_times": 1}]},
        ...     {"id": "ask", "tool": "ask_user", "inputs": {"question": "which box?"}},
        ...     {"id": "go", "tool": "walk", "inputs": {"dx_m": 0, "dy_m": 0, "dyaw_deg": 0}, "gate": "C1_stance"}]})
        >>> [i.code for i in static_check(g)]
        ['ASK_USER_DISABLED', 'EMPTY_WALK']
    """
    cat = TOOLS if catalogue is None else catalogue
    known = {o.lower() for o in (known_objects or set())}
    held = set(holding or set())
    tc = cfg or TaskloopConfig()
    cap = tc.retries.max_tries_per_gate
    ask_ok = tc.autonomy.ask_user
    issues: list[GraphIssue] = []

    def add(code: str, node: str | None, msg: str) -> None:
        issues.append(GraphIssue(code=code, node_id=node, message=msg))

    if not graph.nodes:
        add("EMPTY_GRAPH", None, "the graph has no nodes")
        return issues
    ids = [n.id for n in graph.nodes]
    for i in sorted({i for i in ids if ids.count(i) > 1}):
        add("DUPLICATE_ID", i, "node id used more than once: give every node its own id")
    idset = set(ids)
    rec = graph.recovery_only()
    offered = [k for k in cat if ask_ok or k != "ask_user"] if catalogue is not None else tool_names(ask_ok)
    seen_done = False
    for n in graph.nodes:
        t = cat.get(n.tool)
        if n.tool == "ask_user" and not ask_ok:
            add("ASK_USER_DISABLED", n.id, "ask_user is not available: the robot resolves doubt by sensing. Remove this node; for a "
                "not-found / ambiguous object use an explore recovery branch (another viewpoint, then it is re-located), for a "
                "failed reach / grasp an edge back to locate / grasp_plan / walk (a retry that changes something)")  # fmt: skip
        elif t is None:
            add("UNKNOWN_TOOL", n.id, f"unknown tool {n.tool!r} (catalogue: {', '.join(offered)})")
        elif not t.plan_node:
            add("NOT_A_NODE_TOOL", n.id, f"{n.tool} cannot be a plan node (call it directly when it is needed)")
        else:
            for m in validate_tool_call(n.tool, n.inputs, partial=True):
                add("BAD_INPUTS", n.id, m)
        if n.tool == "walk" and not n.obj:
            nums = [n.inputs.get(k) for k in ("dx_m", "dy_m", "dyaw_deg")]
            if all(v is None for v in nums) or all(not v for v in nums):
                add("EMPTY_WALK", n.id, "a walk with no object and no (or all-zero) dx_m / dy_m / dyaw_deg does nothing. To walk to "
                    "a located object give inputs {\"object\": ..., \"stance_for\": \"reach\" | \"ground_reach\"}: code computes "
                    "the walk from the perceived point at run time (never placeholder numbers)")  # fmt: skip
        if seen_done and n.id not in rec:
            add("AFTER_TERMINAL", n.id, "main-path node after 'done': move it before done, or give it \"role\": \"recovery\" if it "
                "should run only when a recovery edge fires")  # fmt: skip
        seen_done = seen_done or (t is not None and t.terminal)
        if n.gate is not None and n.gate not in GATES:
            add("UNKNOWN_GATE", n.id, f"unknown gate {n.gate!r} (gates: {', '.join(GATES)})")
        if n.tool in MOTION_TOOLS and n.gate is None:
            add("MOTION_WITHOUT_GATE", n.id, f"{n.tool} moves the robot: declare its postcondition gate ({_GATE_HINT})")
        for p in n.preconditions:
            if p not in PRECONDITIONS:
                add("UNKNOWN_PRECONDITION", n.id, f"unknown precondition {p!r} (known: {', '.join(PRECONDITIONS)})")
        if n.role == "recovery" and not graph.sources(n.id):
            add("RECOVERY_NODE_UNUSED", n.id, "role recovery but no recovery edge goes to it, so it would never run: add "
                f"{{\"on\": ..., \"goto\": \"{n.id}\", \"max_times\": ...}} to the node whose failure it handles, or drop the role")  # fmt: skip
        for a in n.after or []:
            if a in rec and n.id not in rec:
                add("AFTER_RECOVERY_NODE", n.id, f"'after' lists the recovery branch {a!r}, which does not run in order: list the "
                    f"main node before it instead (or give {a} \"role\": \"main\")")  # fmt: skip
        for e in n.recovery:
            if e.goto not in idset:
                add("BAD_RECOVERY", n.id, f"recovery goes to unknown node {e.goto!r}: goto must be the id of a node of this plan")
            if e.max_times > cap:
                add("UNBOUNDED_RECOVERY", n.id, f"recovery to {e.goto} max_times {e.max_times} > cap {cap} (retries.max_tries_per_gate): "
                    f"use max_times <= {cap}")  # fmt: skip
    try:
        main = graph.main_order()
    except ValueError as ex:
        add("CYCLE" if str(ex).startswith("cycle") else "UNKNOWN_NODE", None, f"{ex}: fix the 'after' lists")
        return issues
    by_id = {n.id: n for n in graph.nodes}
    pos = {i: k for k, i in enumerate(main)}
    for n in graph.nodes:
        for e in n.recovery:
            g = by_id.get(e.goto)
            if g is None:
                continue
            if g.tool in cat and cat[g.tool].terminal:
                add("BAD_RECOVERY", n.id, f"recovery to the terminal node {e.goto!r}: a failed gate cannot end the task. Point the "
                    "edge at a node that fixes the failure (re-locate, re-plan the grasp, walk, an explore branch)")  # fmt: skip
            elif e.goto in pos and n.id in pos and pos[e.goto] > pos[n.id]:  # a forward edge to a main node
                bad = [i for i in main[pos[n.id] + 1: pos[e.goto]] if by_id[i].tool in MOTION_TOOLS or by_id[i].gate is not None]
                if not same_check(n, g):
                    add("FORWARD_EDGE_NO_PROOF", n.id, f"recovery to the LATER main node {e.goto} would never fire: {e.goto} does not prove "
                        f"what {n.id} checks (another gate or object), so it cannot stand in for it. Fix: give {e.goto} \"role\": "
                        f"\"recovery\" (it runs when this edge fires, then {n.id} is retried), or point the edge at an EARLIER node")  # fmt: skip
                elif bad:
                    add("RECOVERY_SKIPS_GATE", n.id, f"forward recovery to the main node {e.goto} would skip the gated / motion "
                        f"node(s) {', '.join(bad)}. Fix: give {e.goto} \"role\": \"recovery\" (it then runs only when this edge "
                        f"fires and {n.id} is retried after it), or point the edge at an EARLIER node to replay from there")  # fmt: skip
    for n in graph.nodes:
        anc = [by_id[a] for a in graph.ancestors(n.id)]
        o = n.obj
        if o and n.tool not in OBJECT_PRODUCERS and o.lower() not in known and not any(
                a.tool in OBJECT_PRODUCERS and (a.obj or "").lower() == o.lower() for a in anc):  # fmt: skip
            add("UNPERCEIVED_OBJECT", n.id, f"{o!r} is used before any locate / explore of it: put a locate node of {o!r} before "
                "this node")  # fmt: skip
        hand = n.inputs.get("hand")
        hand_held = bool(held) if hand is None else hand in held
        placing = (n.tool == "hand" and n.inputs.get("action") == "release") or (n.tool == "dc_motion" and n.inputs.get("kind") == "place")
        if placing and not hand_held and not any(a.tool == "hand" and a.inputs.get("action") in ("grasp", "close")
                                                 and (hand is None or a.inputs.get("hand") == hand) for a in anc):  # fmt: skip
            add("PLACE_WITHOUT_PICK", n.id, f"place / release with the {hand or 'any'} hand and no earlier grasp: add the hand grasp "
                "node before it")  # fmt: skip
        if n.tool in ("ground_reach", "rise") and o and not any(a.tool == "grasp_plan" and (a.obj or "").lower() == o.lower() for a in anc):
            add("GRASP_NOT_PLANNED", n.id, f"{n.tool} of {o!r} needs an earlier grasp_plan of it (the grasp is planned from "
                "the perceived object, never assumed): add a grasp_plan node before it")  # fmt: skip
        if n.tool == "rise" and not hand_held and not any(a.tool == "hand" and a.inputs.get("action") in ("grasp", "close")
                                                          and (hand is None or a.inputs.get("hand") in (None, hand)) for a in anc):  # fmt: skip
            add("RISE_WITHOUT_GRASP", n.id, "rise (stand up holding the object) needs an earlier hand grasp node (gate C4_closure)")
        given = set().union(*(_gives(a) for a in anc)) if anc else set()
        given |= {"hand_empty", "stance_ok", "reachable"}  # true at the start, re-checked at run time
        if hand_held:
            given.add("holding")
        for p in n.preconditions:
            if p in PRECONDITIONS and p not in given:
                add("PRECONDITION_UNMET", n.id, f"precondition {p!r}: no earlier node makes it true (add {_PRODUCER_HINT.get(p, 'its producer')} "
                    "before this node)")  # fmt: skip
    return issues
