"""R1 GaP typed plan graph: before any motion Claude declares the subtask graph (``plan_graph`` tool); code checks it
statically; Claude then advances it node by node; a replan is a revised graph, checked again.

A node is one catalogue tool call with its inputs, the preconditions it needs, the postcondition gate that decides
it, the nodes it comes ``after`` (default: the previous node) and bounded recovery edges (R2 BT / GaP split: authored
local recovery with ``max_times``; Claude is consulted when they are spent).

:func:`static_check` rejects: an empty graph, duplicate ids, unknown or non-node tools, bad inputs, unknown gates /
preconditions, dependencies on unknown nodes, dependency cycles, a ``ground_reach`` / ``rise`` without an earlier
``grasp_plan`` of its object (``GRASP_NOT_PLANNED``), a ``rise`` without an earlier hand grasp (``RISE_WITHOUT_GRASP``), unbounded or over-cap recovery edges, recovery to
unknown nodes, robot motions without a postcondition gate, objects used before any ``locate`` / ``explore`` of them
(unperceived), a place / release without an earlier grasp of the same hand, preconditions no earlier node can make
true, nodes after a terminal ``done``, a recovery edge to a terminal node (a failed gate must never become ``done``)
and a forward recovery edge that skips a robot motion or another gated node (``RECOVERY_SKIPS_GATE``; an edge to an
``ask_user`` node is exempt: the loop asks, then returns to the failed node, skipping nothing).

Example:
    >>> g = TaskGraph.model_validate({"task": "pick up the red cup", "nodes": [
    ...     {"id": "find", "tool": "locate", "inputs": {"object": "red cup"}, "gate": "C0_target_fresh"},
    ...     {"id": "reach", "tool": "dc_motion", "inputs": {"text": "reach the cup", "kind": "reach", "object": "red cup",
    ...      "hand": "right"}, "preconditions": ["target_fresh"], "gate": "C2_pregrasp",
    ...      "recovery": [{"on": "C2_pregrasp", "goto": "find", "max_times": 2}]},
    ...     {"id": "grip", "tool": "hand", "inputs": {"hand": "right", "action": "grasp", "object": "red cup"}, "gate": "C4_closure"},
    ...     {"id": "end", "tool": "done", "inputs": {"summary": "holding the cup"}}]})
    >>> static_check(g)
    []
    >>> bad = g.model_copy(update={"nodes": [g.nodes[1]]})        # the reach alone: nothing located, recovery to nowhere
    >>> [i.code for i in static_check(bad)]
    ['BAD_RECOVERY', 'UNPERCEIVED_OBJECT', 'PRECONDITION_UNMET']
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from agentic_humanoids.schemas.base import AHModel
from agentic_humanoids.taskloop.catalogue import MOTION_TOOLS, TOOLS, ToolSpec, validate_tool_call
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
    """One planned tool call (``id``, ``tool``, ``inputs``, ``preconditions``, ``gate``, ``after``, ``recovery``).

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


class TaskGraph(AHModel):
    """The declared subtask graph of one task; ``version`` grows with each accepted revision (``revised``).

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

    def node(self, node_id: str) -> SubtaskNode:
        """The node with ``node_id`` (``KeyError`` if none).

        Example: see the class docstring.
        """
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)

    def deps(self, node_id: str) -> list[str]:
        """``after`` of the node, or the previous node in the list when not given.

        Example: see the class docstring.
        """
        i = next(k for k, n in enumerate(self.nodes) if n.id == node_id)
        n = self.nodes[i]
        return list(n.after) if n.after is not None else ([self.nodes[i - 1].id] if i else [])

    def order(self) -> list[str]:
        """A topological order of the node ids (``ValueError`` on a cycle or an unknown dependency).

        Example: see the class docstring.
        """
        ids = [n.id for n in self.nodes]
        known = set(ids)
        deps = {i: [d for d in self.deps(i)] for i in ids}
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

    def ancestors(self, node_id: str) -> set[str]:
        """Every node that must run before ``node_id`` (transitive ``after``).

        Example:
            >>> TaskGraph(task="t", nodes=[SubtaskNode(id="a", tool="locate"), SubtaskNode(id="b", tool="locate"),
            ...           SubtaskNode(id="c", tool="done")]).ancestors("c") == {"a", "b"}
            True
        """
        seen: set[str] = set()
        todo = [d for d in self.deps(node_id) if any(n.id == d for n in self.nodes)]
        while todo:
            d = todo.pop()
            if d not in seen:
                seen.add(d)
                todo.extend(x for x in self.deps(d) if any(n.id == x for n in self.nodes))
        return seen

    def revised(self, nodes: list[SubtaskNode], reason: str) -> TaskGraph:
        """A replan: the new node list, ``version + 1``, the reason kept (check it again with :func:`static_check`).

        Example: see the class docstring.
        """
        return TaskGraph(task=self.task, nodes=nodes, version=self.version + 1, revisions=[*self.revisions, reason])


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


def static_check(graph: TaskGraph, catalogue: dict[str, ToolSpec] | None = None, known_objects: set[str] | None = None,
                 cfg: TaskloopConfig | None = None) -> list[GraphIssue]:  # fmt: skip
    """Statically check a plan graph (see the module docstring); empty list = accepted.

    ``known_objects``: phrases already perceived in this task (they need no ``locate`` node). ``hand_empty``,
    ``stance_ok`` and ``reachable`` hold at the start and are re-checked at run time; ``target_fresh`` and ``holding``
    need an earlier producing node.

    Example: see the module docstring.
    """
    cat = TOOLS if catalogue is None else catalogue
    known = {o.lower() for o in (known_objects or set())}
    cap = (cfg or TaskloopConfig()).retries.max_tries_per_gate
    issues: list[GraphIssue] = []

    def add(code: str, node: str | None, msg: str) -> None:
        issues.append(GraphIssue(code=code, node_id=node, message=msg))

    if not graph.nodes:
        add("EMPTY_GRAPH", None, "the graph has no nodes")
        return issues
    ids = [n.id for n in graph.nodes]
    for i in sorted({i for i in ids if ids.count(i) > 1}):
        add("DUPLICATE_ID", i, "node id used more than once")
    idset = set(ids)
    seen_done = False
    for n in graph.nodes:
        t = cat.get(n.tool)
        if t is None:
            add("UNKNOWN_TOOL", n.id, f"unknown tool {n.tool!r} (catalogue: {', '.join(cat)})")
        elif not t.plan_node:
            add("NOT_A_NODE_TOOL", n.id, f"{n.tool} cannot be a plan node")
        else:
            for m in validate_tool_call(n.tool, n.inputs, partial=True):
                add("BAD_INPUTS", n.id, m)
        if seen_done:
            add("AFTER_TERMINAL", n.id, "node after 'done'")
        seen_done = seen_done or (t is not None and t.terminal)
        if n.gate is not None and n.gate not in GATES:
            add("UNKNOWN_GATE", n.id, f"unknown gate {n.gate!r} (gates: {', '.join(GATES)})")
        if n.tool in MOTION_TOOLS and n.gate is None:
            add("MOTION_WITHOUT_GATE", n.id, f"{n.tool} moves the robot: declare its postcondition gate")
        for p in n.preconditions:
            if p not in PRECONDITIONS:
                add("UNKNOWN_PRECONDITION", n.id, f"unknown precondition {p!r} (known: {', '.join(PRECONDITIONS)})")
        for e in n.recovery:
            if e.goto not in idset:
                add("BAD_RECOVERY", n.id, f"recovery goes to unknown node {e.goto!r}")
            if e.max_times > cap:
                add("UNBOUNDED_RECOVERY", n.id, f"recovery to {e.goto} max_times {e.max_times} > cap {cap} (retries.max_tries_per_gate)")
    try:
        graph.order()
    except ValueError as ex:
        add("CYCLE" if str(ex).startswith("cycle") else "UNKNOWN_NODE", None, str(ex))
        return issues
    by_id = {n.id: n for n in graph.nodes}
    order = graph.order()
    pos = {i: k for k, i in enumerate(order)}
    for n in graph.nodes:
        for e in n.recovery:
            g = by_id.get(e.goto)
            if g is None:
                continue
            if g.tool in cat and cat[g.tool].terminal:
                add("BAD_RECOVERY", n.id, f"recovery to the terminal node {e.goto!r}: a failed gate cannot end the task")
            elif pos[e.goto] > pos[n.id] and g.tool != "ask_user":  # ask_user: ask, then back to the failed node (loop)
                bad = [i for i in order[pos[n.id] + 1: pos[e.goto]] if by_id[i].tool in MOTION_TOOLS or by_id[i].gate is not None]
                if bad:
                    add("RECOVERY_SKIPS_GATE", n.id, f"forward recovery to {e.goto} skips gated / motion node(s) {', '.join(bad)}")
    for n in graph.nodes:
        anc = [by_id[a] for a in graph.ancestors(n.id)]
        o = n.obj
        if o and n.tool not in OBJECT_PRODUCERS and o.lower() not in known and not any(
                a.tool in OBJECT_PRODUCERS and (a.obj or "").lower() == o.lower() for a in anc):  # fmt: skip
            add("UNPERCEIVED_OBJECT", n.id, f"{o!r} is used before any locate / explore of it")
        hand = n.inputs.get("hand")
        placing = (n.tool == "hand" and n.inputs.get("action") == "release") or (n.tool == "dc_motion" and n.inputs.get("kind") == "place")
        if placing and not any(a.tool == "hand" and a.inputs.get("action") in ("grasp", "close") and (hand is None or a.inputs.get("hand") == hand)
                               for a in anc):  # fmt: skip
            add("PLACE_WITHOUT_PICK", n.id, f"place / release with the {hand or 'any'} hand and no earlier grasp")
        if n.tool in ("ground_reach", "rise") and o and not any(a.tool == "grasp_plan" and (a.obj or "").lower() == o.lower() for a in anc):
            add("GRASP_NOT_PLANNED", n.id, f"{n.tool} of {o!r} needs an earlier grasp_plan of it (the grasp is planned from "
                "the perceived object, never assumed)")
        if n.tool == "rise" and not any(a.tool == "hand" and a.inputs.get("action") in ("grasp", "close")
                                        and (hand is None or a.inputs.get("hand") in (None, hand)) for a in anc):  # fmt: skip
            add("RISE_WITHOUT_GRASP", n.id, "rise (stand up holding the object) needs an earlier hand grasp")
        given = set().union(*(_gives(a) for a in anc)) if anc else set()
        given |= {"hand_empty", "stance_ok", "reachable"}  # true at the start, re-checked at run time
        for p in n.preconditions:
            if p in PRECONDITIONS and p not in given:
                add("PRECONDITION_UNMET", n.id, f"precondition {p!r}: no earlier node makes it true")
    return issues
