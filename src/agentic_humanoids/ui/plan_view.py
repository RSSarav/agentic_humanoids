"""The Plan panel's data: one typed-task run (``taskloop``) as a row of **steps** (the plan-graph nodes, in order), each
with its **attempts** (every retry, with why it happened and what it changed), each attempt a stack of **stages**
(locate, explore move, reachable / stance, DreamControl generate, IK correct, export checks, approval, SONIC stream,
monitors, verify, ...) with a status colour, "uses" chips naming what did the work and the measured numbers.

:func:`reduce` is pure: ``events`` (the run's ``events.jsonl`` rows as dicts) and ``gate_verdicts`` (the rows of
``<run>/gate_verdicts.jsonl``, :class:`agentic_humanoids.taskloop.gates.GateLog`) in, a JSON-able dict out. It reads:

* ``plan_graph`` (the declared graph and each replan: steps, ``depends_on``, the version strip),
* ``plan_stage`` (one stage of one attempt of one node; the loop emits them with
  :mod:`agentic_humanoids.taskloop.trace`),
* ``tool_call_start`` / ``tool_call_result`` of the catalogue tools (an attempt per call when the loop emits no
  stages for it: the call's result becomes one stage; ``StepFeedback`` in ``data["feedback"]`` becomes its text),
  ``skill_stage`` inside such a call, ``approval_request`` / ``approval_result`` (the approval stage, linked to its card
  by ``approval_id``), ``task_complete`` / ``session_state`` (the run's status), ``user_message`` (the task text
  before any graph);
* every gate verdict (R13) is attached to the stage it judged (``C2_pregrasp`` -> verify, ``C0_target_fresh`` ->
  locate, ``motion_done`` -> monitors, ...): deciding sensor, measured vs threshold, overridden. Gate verdicts alone
  (no stage events) still give a view: one step per node, one attempt per attempt number, one stage per gate.

Unknown kinds and malformed rows are ignored (counted in ``ignored``), never raised; non-finite numbers become null; a
stage that never got an end status stays ``running`` (``skip`` once a newer attempt of its step started). Statuses: ``ok`` / ``warn`` / ``fail`` / ``skip`` / ``running`` / ``pending``.

The design follows ``real/plan_graph.py`` + ``plan_graph_html.py`` on ``feat/touch-harness-encoder-offsets``
(Shamak Gowda): steps left to right, stages stacked under each step, status colours, uses chips, click for numbers.

Example (a reach that needed an IK correction on its second attempt):
    >>> ev = [{"kind": "plan_graph", "seq": 0, "t_wall": 0.0, "version": 1, "graph": {"task": "touch the cup", "nodes": [
    ...         {"id": "find", "tool": "locate", "inputs": {"object": "cup"}, "gate": "C0_target_fresh"},
    ...         {"id": "reach", "tool": "dc_motion", "inputs": {"object": "cup", "hand": "right", "kind": "reach"},
    ...          "gate": "C2_pregrasp"}]}},
    ...       {"kind": "plan_stage", "seq": 1, "t_wall": 1.0, "node_id": "find", "attempt": 1, "stage": "locate", "status": "ok"},
    ...       {"kind": "plan_stage", "seq": 2, "t_wall": 2.0, "node_id": "reach", "attempt": 1, "stage": "verify",
    ...        "status": "warn", "numbers": {"norm_m": 0.061, "decision": "ik_correct"}},
    ...       {"kind": "plan_stage", "seq": 3, "t_wall": 3.0, "node_id": "reach", "attempt": 2, "stage": "ik", "status": "ok",
    ...        "numbers": {"shift_m": 0.061}},
    ...       {"kind": "plan_stage", "seq": 4, "t_wall": 4.0, "node_id": "reach", "attempt": 2, "stage": "verify",
    ...        "status": "ok", "numbers": {"norm_m": 0.012, "decision": "pass"}}]
    >>> v = reduce(ev)
    >>> v["task"], [s["id"] for s in v["steps"]], v["steps"][1]["depends_on"]
    ('touch the cup', ['find', 'reach'], ['find'])
    >>> a1, a2 = v["steps"][1]["attempts"]
    >>> a1["status"], a1["failure"], a2["why"]
    ('warn', 'verify: palm error 61 mm · HERO ik_correct', 'ik_correct -> IK correction 6.1 cm')
    >>> v["steps"][1]["status"], a2["stages"][-1]["sub"]
    ('ok', 'palm error 12 mm · HERO pass')
"""

from __future__ import annotations

import json
import math
import re
from collections import deque
from pathlib import Path
from typing import Any

from agentic_humanoids.common.events import jsonable

__all__ = ["PLAN_VIEW_VERSION", "PLAN_STAGES", "GATE_STAGE", "CODE_STAGE", "PLAN_EVENT_KINDS", "PLAN_KEEP_ALL", "STATUSES", "reduce", "read_jsonl_rows",
           "load_plan_inputs", "gate_brief", "harness_summary"]  # fmt: skip

#: bump on a breaking change of the view's shape (plan.js checks it)
PLAN_VIEW_VERSION = 1

#: stage name -> (label, default uses [(component, how)]). A ``plan_stage`` with another name is shown as named.
PLAN_STAGES: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "locate": ("perceive / locate", [("perc", "head RGB-D: detect, segment, deproject in robot_base (Perceiver.locate_rb)")]),
    "explore": ("explore move", [("agent", "Claude ranks where the object may be (explore step 1)"),
                                 ("dc", "DreamControl generates the small explore motion"), ("sonic", "SONIC policy plays it")]),
    "feasibility": ("reachable / stance", [("ours", "stance band (C1, Being-0) + pre-execution feasibility: reach, IK, joint limits (R7)")]),
    "generate": ("DreamControl generate", [("dc", "DreamControl: OmniControl diffusion + PyRoki retarget (API-1)")]),
    "ik": ("IK correct", [("ours", "own IK at the Inspire palm point (motiongen/ik PyRoki), goal shifted by the HERO gain")]),
    "export": ("export checks", [("ours", "adapter export: joint limits + joint speed (a failure is a refusal)")]),
    "approval": ("approval", [("user", "approval card: always asked before a robot motion")]),
    "stream": ("SONIC stream", [("sonic", "SONIC whole-body policy tracks the reference on the robot")]),
    "hand": ("Inspire hand", [("hand", "Inspire hand action behind an approval card")]),
    "monitor": ("monitors", [("ours", "runtime monitors while SONIC plays: IMU tilt, hand force, tracking error (R8)")]),
    "verify": ("verify", [("perc", "re-locate the target"), ("ours", "FK palm vs target, HERO window decision (R4)")]),
    "ask": ("ask the user", [("user", "question card (R9 KnowNo)")]),
    "gate": ("gate", [("ours", "gate verdict (R11)")]),
    "result": ("tool result", []),
}  # fmt: skip

#: gate id -> the stage its verdict judges
GATE_STAGE = {"C0_target_fresh": "locate", "C1_stance": "feasibility", "C2_pregrasp": "verify", "C3_contact": "hand",
              "C4_closure": "hand", "C5_lift": "hand", "C7_place": "verify", "C8_release": "hand", "motion_done": "monitor",
              "explore_found": "explore"}  # fmt: skip
#: failure code -> the stage it judged, before :data:`GATE_STAGE` (the loop files these under the node's gate, but they
#: come from feasibility / generation / export / the hand / its own limits, not from the gate's usual check)
CODE_STAGE = {"INFEASIBLE": "feasibility", "OUT_OF_STANCE_BAND": "feasibility", "GENERATION_FAILED": "generate",
              "EXPORT_REFUSED": "generate", "HAND_FAILED": "hand", "PRECONDITION_UNMET": "gate", "IDENTICAL_RETRY": "gate",
              "GATE_BUDGET_SPENT": "gate", "ESCALATE": "gate"}  # fmt: skip
#: deciding source -> stage (a refusal by the loop's own limits: walk / explore bounds, no earlier reach, ...)
_SOURCE_STAGE = {"task_loop_limits": "gate", "task_loop_state": "gate"}
#: catalogue tool -> the stage a bare tool result stands for
_TOOL_STAGE = {"locate": "locate", "explore": "explore", "dc_motion": "generate", "ik_correct": "ik", "hand": "hand",
               "walk": "stream", "ask_user": "ask"}  # fmt: skip
#: ``skill_stage.stage`` -> plan stage
_SKILL_STAGE = {"perceive": "locate", "segment": "locate", "localize": "locate", "plan": "feasibility", "generate": "generate",
                "refine": "ik", "track": "stream", "execute": "stream", "grasp": "hand", "release": "hand", "verify": "verify"}  # fmt: skip
_NOT_NODES = frozenset({"plan_graph"})

#: the event kinds the reducer reads (the server drops the others before reducing)
PLAN_EVENT_KINDS = frozenset({"plan_graph", "plan_stage", "tool_call_start", "tool_call_result", "skill_stage", "approval_request",
                              "approval_result", "detector_status", "task_complete", "session_state", "user_message"})  # fmt: skip
#: kinds kept whole when a run's events are bounded (few per run; the graph and the task text)
PLAN_KEEP_ALL = frozenset({"plan_graph", "user_message"})
STATUSES = ("running", "pending", "ok", "warn", "fail", "skip")
_NORM = {"ok": "ok", "passed": "ok", "done": "ok", "succeeded": "ok", "approved": "ok", "warn": "warn", "warning": "warn",
         "fail": "fail", "failed": "fail", "rejected": "fail", "error": "fail", "skip": "skip", "skipped": "skip",
         "running": "running", "pending": "pending"}  # fmt: skip
_OPEN = ("running", "pending")
_MAX_STR = 300
_DECISION_RE = re.compile(r"->\s*(pass|ik_correct|regenerate|reapproach)\b")
_EXPLORE_WORDS = {"back": "step back {m:g} m", "forward": "step forward {m:g} m", "sidestep": "sidestep {m:g} m",
                  "turn": "turn {m:g} deg", "look_lower": "look lower {m:g} m", "stand_tall": "stand tall", "walk": "walk {m:g} m"}  # fmt: skip


# ------------------------------------------------------------------------------------------------ small helpers
def _status(s: Any) -> str:
    return _NORM.get(str(s).lower(), "running") if s is not None else "running"


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _norm3(v: Any) -> float | None:
    if isinstance(v, (list, tuple)) and v and all(_num(x) is not None for x in v):
        return math.sqrt(sum(float(x) ** 2 for x in v))
    return None


def _short(v: Any) -> Any:
    """A detail value small enough for the page: floats to 4 digits, long strings / lists / dicts cut."""
    if isinstance(v, float):
        return round(v, 4) if math.isfinite(v) else str(v)
    if isinstance(v, str):
        return v if len(v) <= _MAX_STR else v[: _MAX_STR - 3] + "..."
    if isinstance(v, (list, tuple)):
        if len(v) <= 12 and all(isinstance(x, (int, float, str, bool)) or x is None for x in v):
            return [_short(x) for x in v]
        s = json.dumps(v, default=str)
        return s if len(s) <= _MAX_STR else s[: _MAX_STR - 3] + "..."
    if isinstance(v, dict):
        s = json.dumps(v, default=str, sort_keys=True)
        return v if len(s) <= _MAX_STR else s[: _MAX_STR - 3] + "..."
    return v


def _rows(d: Any) -> list[list[Any]]:
    return [[str(k), _short(v)] for k, v in d.items() if v not in (None, [], {}, "")] if isinstance(d, dict) else []


def _uses(us: Any) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for u in us or []:
        if isinstance(u, dict) and isinstance(u.get("k"), str):
            out.append({"k": u["k"], "t": str(u.get("t") or "")})
        elif isinstance(u, (list, tuple)) and len(u) == 2:
            out.append({"k": str(u[0]), "t": str(u[1])})
    return out


def _union(lists: list[list[dict[str, str]]]) -> list[dict[str, str]]:
    seen, out = set(), []
    for us in lists:
        for u in us:
            if (u["k"], u["t"]) not in seen:
                seen.add((u["k"], u["t"]))
                out.append(u)
    return out


def _mm(m: float) -> str:
    return f"{m * 1000:.1f} mm" if abs(m) < 0.01 else f"{m * 1000:.0f} mm"


def _inputs_line(inputs: dict[str, Any]) -> str:
    parts = []
    for k in ("object", "hand", "kind", "action", "grasp_type", "question"):
        v = inputs.get(k)
        if isinstance(v, (str, int, float)) and v != "":
            parts.append(str(v))
    mv = inputs.get("move")
    if isinstance(mv, dict) and mv.get("kind"):
        parts.append(_explore_words(mv) or str(mv["kind"]))
    for k in ("dx_m", "dy_m", "dyaw_deg"):
        if _num(inputs.get(k)):
            parts.append(f"{k} {inputs[k]:g}")
    t = inputs.get("text")
    if isinstance(t, str) and t:
        parts.append(f'"{t[:60]}{"..." if len(t) > 60 else ""}"')
    return " · ".join(parts)


def _explore_words(n: dict[str, Any]) -> str | None:
    k = n.get("kind") or n.get("move_kind")
    if not isinstance(k, str) or k not in _EXPLORE_WORDS:
        return None
    m = _num(n.get("magnitude"))
    return _EXPLORE_WORDS[k].format(m=abs(m) if m is not None else 0.0) if "{m" in _EXPLORE_WORDS[k] else _EXPLORE_WORDS[k]


def _gen_kind(n: dict[str, Any]) -> str | None:
    s = str(n.get("source") or n.get("gen") or "").lower()
    return {"live": "new", "new": "new", "dreamcontrol": "new", "cache": "cached", "cached": "cached", "bank": "saved",
            "saved": "saved"}.get(s)  # fmt: skip


def _err_m(n: dict[str, Any]) -> float | None:
    """The palm-to-target error of a verify stage, metres (``norm_m``, ``error_rb``, or the loop's ``error_cm``)."""
    for v in (_num(n.get("norm_m")), _norm3(n.get("error_rb")), _num(n.get("error_m"))):
        if v is not None:
            return v
    c = _num(n.get("error_cm"))
    return None if c is None else c / 100


def _shift_m(n: dict[str, Any]) -> float | None:
    """The goal shift a verify asked for, metres (``shift_rb`` or the loop's ``shift_{x,y,z}_cm``)."""
    v = _norm3(n.get("shift_rb"))
    if v is None and all(_num(n.get(f"shift_{a}_cm")) is not None for a in "xyz"):
        v = _norm3([n[f"shift_{a}_cm"] / 100 for a in "xyz"])
    return v


def _decision(n: dict[str, Any], sub: str = "") -> str | None:
    """The HERO decision of a verify stage (``numbers.decision``, else ``-> <decision>`` in its summary)."""
    d = n.get("decision")
    if isinstance(d, str) and d:
        return d
    m = _DECISION_RE.search(sub or "")
    return m.group(1) if m else None


def _auto_sub(key: str, n: dict[str, Any]) -> str:
    """The one-line summary a known stage gets from its numbers (when the event gave no ``sub``)."""
    p: list[str] = []
    if key == "verify":
        e = _err_m(n)
        if e is not None:
            p.append(f"palm error {_mm(e)}")
        if n.get("decision"):
            p.append(f"HERO {n['decision']}")
    elif key == "generate":
        g = _gen_kind(n)
        if g:
            p.append(g)
        if _num(n.get("candidates")) is not None:
            p.append(f"{n['candidates']:g} candidates")
        if _num(n.get("gen_s")) is not None:
            p.append(f"{n['gen_s']:.0f} s")
    elif key == "ik":
        x = next((y for y in (_num(n.get("shift_m")), _num(n.get("correction_m")), _norm3(n.get("shift_rb")),
                              _norm3(n.get("error_rb"))) if y is not None), None)  # fmt: skip
        if x is not None:
            p.append(f"correction {x * 100:.1f} cm")
        if _num(n.get("residual_m")) is not None:
            p.append(f"residual {_mm(n['residual_m'])}")
    elif key == "export":
        if _num(n.get("joint_limit_violations")) is not None:
            p.append(f"{n['joint_limit_violations']:g} joint-limit violations")
        if _num(n.get("peak_joint_speed_rad_s")) is not None:
            mx = _num(n.get("max_joint_speed_rad_s"))
            p.append(f"peak {n['peak_joint_speed_rad_s']:.2f} rad/s" + (f" (max {mx:g})" if mx is not None else ""))
    elif key == "monitor":
        if n.get("monitor") and _num(n.get("value")) is not None:
            th = _num(n.get("threshold"))
            if th is not None and n["value"] > th:
                p.append(f"{n['monitor']} {n['value']:g} > {th:g} · soft stop")
            else:
                p.append(f"{n['monitor']} {n['value']:g}" + (f" (limit {th:g})" if th is not None else ""))
    elif key == "locate":
        if n.get("phrase"):
            p.append(str(n["phrase"]))
        if _num(n.get("confidence")) is not None:
            p.append(f"conf {n['confidence']:.2f}")
        if n.get("reason"):
            p.append(str(n["reason"]))
    elif key == "explore":
        w = _explore_words(n)
        if w:
            p.append(w)
        if "found" in n:
            p.append("found" if n["found"] else "not found")
    elif key == "stream":
        if _num(n.get("duration_s")) is not None:
            p.append(f"{n['duration_s']:.1f} s")
        if n.get("stop") and n.get("stop") != "none":
            p.append(f"stop: {n['stop']}")
    return " · ".join(p)


# ------------------------------------------------------------------------------------------------ the reducer
class _Build:
    """Mutable state of one :func:`reduce` pass (internal)."""

    def __init__(self) -> None:
        self.steps: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []
        self.versions: list[dict[str, Any]] = []
        self.graph_version: int | None = None
        self.current_ids: list[str] | None = None
        self.explicit_graph = False
        self.task: str | None = None
        self.calls: dict[str, dict[str, Any]] = {}
        self.open_calls: dict[str, str] = {}  # call id -> tool, every call started and not returned yet (in start order)
        self.gate_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.approvals: dict[str, tuple[str, int]] = {}
        self.current: tuple[str, int] | None = None
        self.final: dict[str, Any] | None = None
        self.session: str | None = None
        self.last_seq: int | None = None
        self.ignored = 0
        self.unattached = 0

    # -------------------------------------------------------------------------------------------- structure
    def step(self, node_id: str, tool: str | None = None) -> dict[str, Any]:
        s = self.steps.get(node_id)
        if s is None:
            s = {"id": node_id, "tool": tool, "label": tool or node_id, "sub": "", "inputs": {}, "depends_on": [],
                 "gate": None, "recovery": [], "in_versions": [], "dropped": False, "planned": False, "attempts": {}}  # fmt: skip
            self.steps[node_id] = s
            self.order.append(node_id)
        elif tool and not s["tool"]:
            s["tool"], s["label"] = tool, tool
        return s

    def attempt(self, s: dict[str, Any], n: int, stamp: Any = None) -> dict[str, Any]:
        a = s["attempts"].get(n)
        if a is None:
            a = {"n": n, "stages": [], "gates": [], "call_id": None, "why_explicit": None, "changed": None, "feedback": None,
                 "stopped": None, "result": None, "stamp": stamp}  # fmt: skip
            s["attempts"][n] = a
        self.current = (s["id"], n)
        return a

    def put_stage(self, a: dict[str, Any], key: str, status: str, *, label: str = "", sub: str = "", uses: Any = None,
                  numbers: dict[str, Any] | None = None, stamp: Any = None, seq: Any = None,
                  approval_id: str | None = None) -> dict[str, Any]:  # fmt: skip
        """Update the newest open stage named ``key`` of attempt ``a``, else append one."""
        numbers = numbers if isinstance(numbers, dict) else {}
        st = next((x for x in reversed(a["stages"]) if x["key"] == key and x["status"] in _OPEN
                   and (approval_id is None or x.get("approval_id") in (None, approval_id))), None)  # fmt: skip
        if st is None:  # a stage closed by a gate verdict / a rejection before its own end event: that end event closes it
            st = next((x for x in reversed(a["stages"]) if x["key"] == key and x.get("auto_closed")), None)
            if st is not None:
                del st["auto_closed"]
        if st is None:
            st = {"key": key, "status": status, "label": "", "sub": "", "uses": [], "numbers": {}, "stamp": stamp, "seq": seq}
            a["stages"].append(st)
        if status == "skip" and st["status"] == "fail":  # a soft-stopped / refused stage stays failed
            status = "fail"
        st["status"] = status
        st["numbers"].update(numbers)
        if label:
            st["label"] = label
        if sub:
            st["sub"] = sub
        u = _uses(uses)
        if u:
            st["uses"] = u
        if approval_id:
            st["approval_id"] = approval_id
        if status not in _OPEN:
            st["t_end"] = stamp
        if st.get("stamp") is None:
            st["stamp"] = stamp
        return st

    # -------------------------------------------------------------------------------------------- graph
    def graph(self, g: Any, version: int | None, reason: str = "", accepted: bool = True, issues: Any = None,
              source: str = "plan_graph", stamp: Any = None) -> None:  # fmt: skip
        if not isinstance(g, dict):
            self.ignored += 1
            return
        v = int(version or g.get("version") or max((x["version"] for x in self.versions if x["accepted"]), default=0) + 1)
        nodes = [n for n in g.get("nodes") or [] if isinstance(n, dict) and isinstance(n.get("id"), str)]
        revs = g.get("revisions") if isinstance(g.get("revisions"), list) and g.get("revisions") else [""]
        entry = {"version": v, "reason": reason or (str(revs[-1]) if v > 1 else ""), "n_steps": len(nodes), "accepted": bool(accepted),
                 "issues": [str(i) for i in issues or []][:20], "source": source, "stamp": stamp}  # fmt: skip
        if accepted:  # a version is accepted once (the loop's own event replaces one guessed from its tool call)
            self.versions = [x for x in self.versions if not (x["accepted"] and x["version"] == v)]
        self.versions.append(entry)
        if not accepted:
            return
        if isinstance(g.get("task"), str) and g["task"]:
            self.task = g["task"]
        self.graph_version = v
        ids = [n["id"] for n in nodes]
        for i, n in enumerate(nodes):
            nid = n["id"]
            if nid not in self.steps:  # a new node: before the next node of the new graph already shown, else at the end
                self.step(nid, n.get("tool"))
                self.order.remove(nid)
                nxt = next((x for x in ids[i + 1 :] if x in self.order), None)
                self.order.insert(self.order.index(nxt) if nxt is not None else len(self.order), nid)
            s = self.steps[nid]
            inputs = n.get("inputs") if isinstance(n.get("inputs"), dict) else {}
            after = n.get("after")
            s.update({"tool": n.get("tool") or s["tool"], "label": n.get("tool") or s["label"], "inputs": inputs,
                      "sub": _inputs_line(inputs), "gate": n.get("gate"), "planned": True,
                      "depends_on": [str(x) for x in after] if isinstance(after, list) else ([ids[i - 1]] if i else []),
                      "recovery": [r for r in n.get("recovery") or [] if isinstance(r, dict)],
                      "preconditions": [str(p) for p in n.get("preconditions") or []]})  # fmt: skip
            if v not in s["in_versions"]:
                s["in_versions"].append(v)
        self.current_ids = ids

    # -------------------------------------------------------------------------------------------- tool calls
    def node_for_call(self, tool: str, args: dict[str, Any]) -> str | None:
        nid = args.get("node_id") or args.get("node")
        if isinstance(nid, str) and nid:
            return nid
        if self.current_ids is None:
            return None
        cands = [i for i in self.current_ids if self.steps[i]["tool"] == tool]
        if not cands:
            return None
        obj = args.get("object")
        if isinstance(obj, str):
            same = [i for i in cands if self.steps[i]["inputs"].get("object") == obj]
            cands = same or cands
        for i in cands:  # the first one not done yet
            if _attempts_status(self.steps[i]) != "ok":
                return i
        return cands[-1]

    def call_attempt(self, cid: str, stamp: Any = None) -> dict[str, Any] | None:
        """The attempt a tool call opened (created on first use: stage events of the call may name its number)."""
        c = self.calls.get(cid)
        if c is None:
            return None
        s = self.steps[c["node"]]
        n = c.get("n")
        if n is None or (n in s["attempts"] and s["attempts"][n]["call_id"] not in (None, cid)):  # taken by another call
            n = len(s["attempts"]) + 1
            while n in s["attempts"]:
                n += 1
            c["n"] = n
        a = self.attempt(s, c["n"], stamp or c.get("stamp"))
        a["call_id"] = cid
        if isinstance(c.get("args"), dict):
            a["args"] = c["args"]
        c["mat"] = True
        return a

    def why_of(self, a: dict[str, Any], why: Any, changed: Any) -> None:
        if isinstance(why, str) and why:
            a["why_explicit"] = why
        if isinstance(changed, str) and changed:
            a["changed"] = changed

    # -------------------------------------------------------------------------------------------- events
    def event(self, ev: dict[str, Any]) -> None:
        k = ev.get("kind")
        if isinstance(ev.get("seq"), int):
            self.last_seq = ev["seq"] if self.last_seq is None else max(self.last_seq, ev["seq"])
        t, seq = ev.get("t_wall"), ev.get("seq")
        if k == "plan_graph":
            if not self.explicit_graph:  # the loop's own events replace versions guessed from plan_graph tool calls
                self.versions = [x for x in self.versions if x["source"] != "tool_call"]
            self.explicit_graph = True
            self.graph(ev.get("graph"), ev.get("version"), str(ev.get("reason") or ""), ev.get("accepted", True) is not False,
                       ev.get("issues"), stamp=t)  # fmt: skip
        elif k == "plan_stage":
            nid, stage = ev.get("node_id"), ev.get("stage")
            if not isinstance(nid, str) or not isinstance(stage, str):
                self.ignored += 1
                return
            n = ev.get("attempt") if isinstance(ev.get("attempt"), int) and ev["attempt"] >= 1 else 1
            cid = ev.get("call_id")
            c = self.calls.get(cid) if isinstance(cid, str) else None
            if c is not None and c["node"] == nid:  # the stage names the attempt: the call's result belongs to it
                c["n"] = n
            a = self.attempt(self.step(nid, ev.get("tool")), n, t)
            if c is not None and c["node"] == nid:
                a["call_id"] = cid
                if isinstance(c.get("args"), dict):
                    a["args"] = c["args"]
                c["mat"] = True
            self.why_of(a, ev.get("why"), ev.get("changed"))
            self.put_stage(a, stage, _status(ev.get("status")), label=str(ev.get("label") or ""), sub=str(ev.get("sub") or ""),
                           uses=ev.get("uses"), numbers=ev.get("numbers"), stamp=t, seq=seq,
                           approval_id=ev.get("approval_id") if isinstance(ev.get("approval_id"), str) else None)  # fmt: skip
            if isinstance(ev.get("approval_id"), str):
                self.approvals[ev["approval_id"]] = (nid, n)
        elif k == "tool_call_start":
            tool, args, cid = ev.get("skill"), ev.get("args") if isinstance(ev.get("args"), dict) else {}, ev.get("call_id")
            if not isinstance(tool, str) or not isinstance(cid, str):
                self.ignored += 1
                return
            self.open_calls.pop(cid, None)
            self.open_calls[cid] = tool
            if tool in _NOT_NODES:
                self.calls[cid] = {"node": None, "plan_args": args, "stamp": t}
                return
            nid = self.node_for_call(tool, args)
            if nid is None:  # not a plan node (or no graph yet): not part of the plan view
                return
            s = self.step(nid, tool)
            n = next((x for x in (args.get("attempt"), ev.get("attempt")) if isinstance(x, int) and not isinstance(x, bool) and x >= 1), None)
            self.calls[cid] = {"node": nid, "n": n, "tool": tool, "stamp": t, "args": args}
            self.current = (s["id"], n or len(s["attempts"]) + 1)
        elif k == "tool_call_result":
            if isinstance(ev.get("call_id"), str):
                self.open_calls.pop(ev["call_id"], None)
            c = self.calls.get(ev.get("call_id")) if isinstance(ev.get("call_id"), str) else None
            if c is None:
                return
            ok = ev.get("status") == "ok"
            data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
            if c["node"] is None:  # a plan_graph call: its graph (result data, else its arguments) when no plan_graph event came
                if not self.explicit_graph:
                    pa = c.get("plan_args") or {}
                    g = data.get("graph") if isinstance(data.get("graph"), dict) else (pa if isinstance(pa.get("nodes"), list) else None)
                    if ok and g is not None:
                        self.graph(g, g.get("version"), source="tool_call", stamp=t)
                    elif not ok:
                        self.versions.append({"version": (self.graph_version or 0) + 1, "reason": str(ev.get("error_code") or ""),
                                              "n_steps": pa.get("nodes") if isinstance(pa.get("nodes"), int) else None, "accepted": False,
                                              "issues": [str(ev.get("summary") or "")][:1], "source": "tool_call", "stamp": t})  # fmt: skip
                return
            a = self.call_attempt(ev["call_id"], t)
            if a is None:
                return
            fb = data.get("feedback") if isinstance(data.get("feedback"), dict) else (data if "node_id" in data and "ok" in data else None)
            a["result"] = {"status": ev.get("status"), "error_code": ev.get("error_code"), "summary": str(ev.get("summary") or ""),
                           "duration_s": ev.get("duration_s")}  # fmt: skip
            if fb is not None:
                a["feedback"] = fb
            if ev.get("status") == "rejected" and not a.get("stopped"):
                a["stopped"] = str(ev.get("summary") or "rejected")
            st = "ok" if ok else "fail"
            if not a["stages"]:  # the loop emitted no stages for this call: its result is the stage
                key = _TOOL_STAGE.get(c["tool"], "result")
                nums = {k2: v for k2, v in data.items() if k2 != "feedback" and isinstance(v, (int, float, str, bool))}
                if ev.get("error_code"):
                    nums["error_code"] = ev["error_code"]
                sub = str((fb or {}).get("text") or ev.get("summary") or "")
                self.put_stage(a, key, st, label="" if key != "result" else c["tool"], sub=sub, numbers=nums, stamp=t, seq=seq)
            else:  # close what is still running (an approval still pending stays pending)
                for x in a["stages"]:
                    if x["status"] == "running":
                        x["status"] = st
        elif k == "skill_stage":
            cid = ev.get("call_id")
            if not isinstance(cid, str) or cid not in self.calls or self.calls[cid]["node"] is None:
                return
            a = self.call_attempt(cid, t)
            if a is None:
                return
            stage, title, c = str(ev.get("stage") or ""), str(ev.get("title") or ""), self.calls[cid]
            if stage == "approach":
                key = "explore" if c["tool"] == "explore" else "stream"
            elif stage == "generate" and title.startswith("IK"):
                key = "ik"
            else:
                key = _SKILL_STAGE.get(stage, stage or "result")
            if key != "verify" and any(x["key"] == "verify" and x["status"] in ("fail", "warn") for x in a["stages"]):
                c["n"] = None  # the loop's local recovery inside one call (IK correction / regenerate): a new attempt
                a = self.call_attempt(cid, t)
            self.put_stage(a, key, _status(ev.get("status")), label=str(ev.get("title") or ""), sub=str(ev.get("summary") or ""),
                           numbers=ev.get("numbers"), stamp=t, seq=seq)  # fmt: skip
        elif k == "approval_request":
            aid = ev.get("approval_id")
            if not isinstance(aid, str):
                self.ignored += 1
                return
            a = self._approval_target(ev)
            if a is None:
                self.unattached += 1
                return
            det = ev.get("details") if isinstance(ev.get("details"), dict) else {}
            nums = {"tool": ev.get("tool"), **{k2: v for k2, v in det.items() if k2 not in ("node_id", "attempt")}}
            self.put_stage(a, "ask" if ev.get("tool") == "ask_user" else "approval", "pending", sub=str(ev.get("summary") or "waiting for Approve / Reject"), numbers=nums,
                           stamp=t, seq=seq, approval_id=aid)  # fmt: skip
        elif k == "approval_result":
            aid = ev.get("approval_id")
            where = self.approvals.get(aid) if isinstance(aid, str) else None
            if where is None:
                self.unattached += 1
                return
            s = self.steps[where[0]]
            a = s["attempts"][where[1]]
            ok = ev.get("decision") == "approved"
            note = ev.get("note")
            sub = f"{ev.get('decision')} by {ev.get('by') or 'user'}" + (f": {note}" if note else "")
            st = next((x for x in a["stages"] if x.get("approval_id") == aid), None)
            nums = {"decision": ev.get("decision"), "by": ev.get("by"), "note": note, "wait_s": ev.get("wait_s")}
            if st is None:
                self.put_stage(a, "approval", "ok" if ok else "fail", sub=sub, numbers=nums, stamp=t, seq=seq, approval_id=aid)
            else:
                st.update({"status": "ok" if ok else "fail", "sub": sub, "t_end": t})
                st["numbers"].update(nums)
            if not ok:
                a["stopped"] = "approval rejected" + (f": {note}" if note else "")
                for x in a["stages"]:
                    if x["status"] == "running":
                        x["status"], x["auto_closed"] = "skip", True
        elif k == "detector_status":
            val = ev.get("value") if isinstance(ev.get("value"), dict) else {}
            name, subj = ev.get("name"), ev.get("subject")
            if not (isinstance(name, str) and isinstance(subj, str) and (name in GATE_STAGE or "deciding" in val)):
                self.ignored += 1  # a skill's success detector (sort runs), not a plan gate
                return
            row = {"gate_id": name, "node_id": subj, "attempt": val.get("attempt"), "passed": ev.get("passed") is True,
                   "failure_code": val.get("failure_code"), "overridden": bool(val.get("overridden")),
                   "deciding_source": val.get("deciding"),
                   "deciding": {"source": val.get("deciding"), "sensor_kind": val.get("sensor_kind")},
                   "measured": {k2: v for k2, v in val.items() if k2 not in ("deciding", "failure_code", "attempt", "overridden", "sensor_kind")},
                   "threshold": ev.get("thresholds") or {}, "stamp": t}  # fmt: skip
            cid = ev.get("call_id")
            c = self.calls.get(cid) if isinstance(cid, str) else None
            g = self.gate(row, self.call_attempt(cid, t) if c is not None and c["node"] == subj else None)
            if g is not None:
                self.gate_by_key.setdefault(_gate_key(row), g)
        elif k == "task_complete":
            self.final = ev
        elif k == "session_state":
            self.session = ev.get("state")
        elif k == "user_message":
            if self.task is None and isinstance(ev.get("text"), str):
                self.task = ev["text"]
        else:
            self.ignored += 1

    def _approval_target(self, ev: dict[str, Any]) -> dict[str, Any] | None:
        """The attempt an approval card belongs to: the node its details name, else the call it was asked in (its
        ``call_id``, else the newest call still open), else the stage that announced it; None (unattached) when the card
        belongs to no plan node: an ``ask_user`` question between nodes, a card after its call returned."""
        aid = ev["approval_id"]
        det = ev.get("details") if isinstance(ev.get("details"), dict) else {}
        nid = det.get("node_id") or det.get("node")
        if isinstance(nid, str) and nid:
            n = det.get("attempt") if isinstance(det.get("attempt"), int) and det["attempt"] >= 1 else None
            s = self.step(nid)
            n = n or (max(s["attempts"]) if s["attempts"] else 1)
            self.approvals[aid] = (nid, n)
            return self.attempt(s, n, ev.get("t_wall"))
        if aid in self.approvals:  # a plan_stage already named it
            nid, n = self.approvals[aid]
            if n in self.steps[nid]["attempts"]:
                return self.steps[nid]["attempts"][n]
        cid = ev.get("call_id")
        if not (isinstance(cid, str) and cid in self.calls):
            cid = next(reversed(self.open_calls), None)  # the card was asked outside the call scope: the call still open
        c = self.calls.get(cid) if isinstance(cid, str) else None
        if c is None or c["node"] is None or (ev.get("tool") == "ask_user" and c["tool"] != "ask_user"):
            return None
        a = self.call_attempt(cid, ev.get("t_wall"))
        if a is not None:
            self.approvals[aid] = (c["node"], a["n"])
        return a

    # -------------------------------------------------------------------------------------------- gates
    def gate(self, row: Any, att: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """Attach one verdict to the stage it judged: the stage of its failure code (:data:`CODE_STAGE`), else of a
        refusal by the loop's limits, else of its gate (:data:`GATE_STAGE`); a failed verdict with no such stage goes
        to the attempt's newest failed / running stage not judged yet; only then is a stage made for it."""
        if not isinstance(row, dict) or not isinstance(row.get("node_id"), str) or not isinstance(row.get("gate_id"), str):
            self.ignored += 1
            return None
        gid, passed = row["gate_id"], bool(row.get("passed"))
        n = row.get("attempt") if isinstance(row.get("attempt"), int) and row["attempt"] >= 1 else 1
        s = self.step(row["node_id"], row.get("tool") if isinstance(row.get("tool"), str) else None)
        if s["gate"] is None and not s["planned"]:
            s["gate"] = gid
        if self.task is None and isinstance(row.get("task"), str):
            self.task = row["task"]
        a = att or s["attempts"].get(n) or self.attempt(s, n, row.get("stamp"))
        g = _gate_dict(row)
        a["gates"].append(g)
        src = row.get("deciding_source") or (row["deciding"].get("source") if isinstance(row.get("deciding"), dict) else None)
        code = g["failure_code"]
        if isinstance(row.get("stage"), str):
            key = row["stage"]
        elif not passed and code in CODE_STAGE:
            key = CODE_STAGE[code]
        elif not passed and isinstance(code, str) and code.startswith("STREAM_"):
            key = "stream"
        elif not passed and isinstance(src, str) and src in _SOURCE_STAGE:
            key = _SOURCE_STAGE[src]
        else:
            key = GATE_STAGE.get(gid, "gate")
        st = next((x for x in reversed(a["stages"]) if x["key"] == key), None)
        if st is None and not passed and key != "gate":
            st = next((x for x in reversed(a["stages"]) if x["status"] in ("fail", "running") and not x.get("gate")), None)
        if st is None:
            ms = ", ".join(f"{k2} {_short(v)}" for k2, v in list(g["measured"].items())[:3])
            st = {"key": key, "status": "ok" if passed else "fail", "label": "", "sub": f"{gid} {'pass' if passed else 'FAIL'}"
                  + (f" [{code}]" if code and key == "gate" else "") + (f" · {ms}" if ms else ""), "uses": [], "numbers": {},
                  "stamp": row.get("stamp"), "seq": None}  # fmt: skip
            ts = _num(row.get("stamp"))
            i = next((j for j, x in enumerate(a["stages"]) if ts is not None and _num(x.get("stamp")) is not None and x["stamp"] > ts),
                     len(a["stages"]))  # fmt: skip
            a["stages"].insert(i, st)
        elif not passed and st["status"] in ("ok", "running", "pending", "warn"):
            if st["status"] in _OPEN:  # its own end event (if it comes) closes it again
                st["auto_closed"] = True
            st["status"] = "fail"
        st["gate"] = g
        return g

    def merge_gate(self, g: dict[str, Any], row: dict[str, Any]) -> None:
        """Fill what a verdict's ``detector_status`` event lacks from its gate-log row (sensor kind, explanation,
        secondary votes, threshold, stamp)."""
        full = _gate_dict(row)
        for k2 in ("sensor_kind", "explanation", "secondary", "threshold", "stamp", "deciding", "measured"):
            if g.get(k2) in (None, "", [], {}) and full.get(k2) not in (None, "", [], {}):
                g[k2] = full[k2]


def _as_dict(v: Any) -> dict[str, Any]:
    return {str(k): x for k, x in v.items()} if isinstance(v, dict) else ({} if v is None else {"value": v})


def _gate_dict(row: dict[str, Any]) -> dict[str, Any]:
    """The view of one verdict (a gate-log row or one built from its ``detector_status`` event)."""
    dec = row.get("deciding") if isinstance(row.get("deciding"), dict) else {}
    sec = row.get("secondary") if isinstance(row.get("secondary"), list) else []
    fc = row.get("failure_code")
    return {"gate_id": str(row.get("gate_id")), "passed": bool(row.get("passed")), "failure_code": None if fc is None else str(fc),
            "overridden": bool(row.get("overridden")), "deciding": dec.get("source") or row.get("deciding_source"),
            "sensor_kind": dec.get("sensor_kind"), "measured": _as_dict(row.get("measured")), "threshold": _as_dict(row.get("threshold")),
            "explanation": str(row.get("explanation") or dec.get("note") or ""), "stamp": row.get("stamp"),
            "secondary": [f"{v.get('source')} ({v.get('sensor_kind')}): {'pass' if v.get('passed') else 'fail' if v.get('passed') is False else 'abstain'}"
                          for v in sec if isinstance(v, dict)]}  # fmt: skip


def _gate_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """One verdict's identity (the gate log and its ``detector_status`` event carry the same verdict); hashable
    whatever the row holds."""
    return tuple(json.dumps(row.get(k), sort_keys=True, default=str) for k in ("gate_id", "node_id", "attempt", "failure_code")) + (
        bool(row.get("passed")),)


def _attempt_status(a: dict[str, Any]) -> str:
    ss = [x["status"] for x in a["stages"]]
    if a.get("stopped") or (a.get("result") or {}).get("status") in ("failed", "rejected"):
        return "fail"
    for s in ("running", "pending", "fail", "warn"):
        if s in ss:
            return s
    if any(not g["passed"] for g in a["gates"]):
        return "fail"
    if ss and all(s == "skip" for s in ss):
        return "skip"
    return "ok" if ss else "running"


def _attempts_status(s: dict[str, Any]) -> str:
    if not s["attempts"]:
        return "pending"
    return _attempt_status(s["attempts"][max(s["attempts"])])


def _failure(a: dict[str, Any]) -> tuple[str | None, str | None]:
    """(failure code, one line of at most 240 characters) of an attempt that did not pass; (None, None) when it passed."""
    code, line = _failure_full(a)
    return code, None if line is None else (line if len(line) <= 240 else line[:237] + "...")


def _failure_full(a: dict[str, Any]) -> tuple[str | None, str | None]:
    if a.get("stopped"):
        return "REJECTED", a["stopped"]
    for g in a["gates"]:
        if not g["passed"]:
            m = ", ".join(f"{k}={_short(v)}" for k, v in _as_dict(g.get("measured")).items())
            th = ", ".join(f"{k}={_short(v)}" for k, v in _as_dict(g.get("threshold")).items())
            code = g["failure_code"] or "GATE_FAILED"
            return code, f"{g['gate_id']} [{code}]" + (f": {m}" if m else "") + (f" vs {th}" if th else "") + (" (overridden)" if g["overridden"] else "")
    for x in a["stages"]:
        if x["status"] in ("fail", "warn"):
            nm = x["numbers"]
            code = (nm.get("failure_code") or (_decision(nm, x["sub"]) if x["key"] == "verify" else None)
                    or (f"MONITOR_{str(nm['monitor']).upper()}" if x["key"] == "monitor" and nm.get("monitor") else None)
                    or (nm.get("error_code")) or f"{x['key'].upper()}_FAILED")  # fmt: skip
            label = x["label"] or PLAN_STAGES.get(x["key"], (x["key"],))[0]
            sub = x["sub"] or _auto_sub(x["key"], nm)
            return str(code), f"{label}: {sub}" if sub else label
    r = a.get("result") or {}
    if r.get("status") not in (None, "ok"):
        return str(r.get("error_code") or "TOOL_FAILED"), r.get("summary") or r.get("error_code") or "tool failed"
    return None, None


def _changed(a: dict[str, Any], prev: dict[str, Any] | None) -> str | None:
    """What this attempt changed compared with the previous one, from its own stages (R12)."""
    keys = {x["key"]: x for x in a["stages"]}
    pv = next((x for x in reversed((prev or {}).get("stages", [])) if x["key"] == "verify"), None)
    if "explore" in keys:
        mv = (a.get("args") or {}).get("move")
        w = _explore_words(keys["explore"]["numbers"]) or _explore_words(mv if isinstance(mv, dict) else {}) or keys["explore"]["sub"][:80]
        if w:
            return f"explore: {w}"
    if "ik" in keys:
        n = keys["ik"]["numbers"]
        x = next((y for y in (_num(n.get("shift_m")), _num(n.get("correction_m")), _norm3(n.get("shift_rb")), _norm3(n.get("error_rb")),
                              _shift_m(pv["numbers"]) if pv is not None else None) if y is not None), None)  # fmt: skip
        return f"IK correction {x * 100:.1f} cm" if x is not None else "IK correction"
    if "generate" in keys and (pv is not None and _decision(pv["numbers"], pv["sub"]) in ("regenerate", "reapproach")
                               or keys["generate"]["numbers"].get("goal_shift_rb") is not None):  # fmt: skip
        n = keys["generate"]["numbers"]
        gain = _num(n.get("shift_gain")) or (_num(pv["numbers"].get("shift_gain")) if pv is not None else None)
        sh = _norm3(n.get("goal_shift_rb")) or (_shift_m(pv["numbers"]) if pv is not None else None)
        return ("regenerate DreamControl, goal shifted" + (f" {gain:g}x" if gain is not None else "")
                + (f" ({sh * 100:.1f} cm)" if sh is not None else ""))  # fmt: skip
    return None


def _brief_val(v: Any) -> str | None:
    if isinstance(v, bool):
        return "yes" if v else "no"
    n = _num(v)
    if n is not None:
        return f"{n:.3g}"
    if isinstance(v, (list, tuple)) and 0 < len(v) <= 3 and all(_num(x) is not None for x in v):
        return "[" + ", ".join(f"{float(x):.3g}" for x in v) + "]"
    return None


def gate_brief(measured: Any, threshold: Any) -> str:
    """One line of a gate verdict for its chip: the first scalar measured value vs the first threshold.

    Example:
        >>> gate_brief({"error_m": 0.0123, "error_rb": [0.01, 0.0, 0.007]}, {"pass_m": 0.02})
        'error_m 0.0123 vs pass_m 0.02'
        >>> gate_brief({"score": 0.2, "tried": "owlv2"}, {}), gate_brief({}, {"min_confidence": 0.35}), gate_brief({}, {})
        ('score 0.2', 'limit min_confidence 0.35', '')
    """
    m = next(((k, t) for k, v in _as_dict(measured).items() if (t := _brief_val(v)) is not None), None)
    th = next(((k, t) for k, v in _as_dict(threshold).items() if (t := _brief_val(v)) is not None), None)
    if m and th:
        return f"{m[0]} {m[1]} vs {th[0]} {th[1]}"
    if m:
        return f"{m[0]} {m[1]}"
    return f"limit {th[0]} {th[1]}" if th else ""


def harness_summary(steps: list[dict[str, Any]], versions: list[dict[str, Any]]) -> dict[str, Any]:
    """What the agent harness is doing now and how it got here, for the Plan panel's top line: ``now`` (the newest
    running / waiting stage, else the newest stage: step, tool, attempt, stage label, status, ``since`` stamp) and
    ``counts`` (explore moves, retries = attempts after the first, replans = accepted graph versions after the first,
    refused graph versions, gate verdicts passed / failed).

    Example:
        >>> st = [{"id": "find", "tool": "locate", "label": "locate box", "attempts": [
        ...         {"n": 1, "gates": [{"passed": False}], "stages": [{"key": "locate", "label": "perceive / locate", "status": "fail", "seq": 3}]},
        ...         {"n": 2, "gates": [], "stages": [{"key": "explore", "label": "explore move", "status": "running", "seq": 5,
        ...                                           "sub": "turn 30 deg", "stamp": 12.0}]}]}]
        >>> h = harness_summary(st, [{"accepted": True}, {"accepted": False}])
        >>> h["now"]["step"], h["now"]["attempt"], h["now"]["stage"], h["now"]["status"], h["now"]["sub"]
        ('find', 2, 'explore move', 'running', 'turn 30 deg')
        >>> h["counts"]
        {'explore': 1, 'retries': 1, 'replans': 0, 'refused': 1, 'gates_pass': 0, 'gates_fail': 1}
    """
    best: tuple[Any, ...] | None = None
    counts = {"explore": 0, "retries": 0, "replans": max(0, sum(1 for v in versions if v.get("accepted")) - 1),
              "refused": sum(1 for v in versions if not v.get("accepted")), "gates_pass": 0, "gates_fail": 0}  # fmt: skip
    k = 0
    for s in steps:
        atts = s.get("attempts") or []
        counts["retries"] += max(0, len(atts) - 1)
        for a in atts:
            for g in a.get("gates") or []:
                counts["gates_pass" if g.get("passed") else "gates_fail"] += 1
            for t in a.get("stages") or []:
                k += 1
                counts["explore"] += t.get("key") == "explore"
                seq = _num(t.get("seq"))
                rank = (t.get("status") in _OPEN, seq if seq is not None else -1.0, k)
                if best is None or rank > best[0]:
                    best = (rank, s, a, t)
    if best is None:
        return {"now": None, "counts": counts}
    _, s, a, t = best
    return {"now": {"step": s.get("id"), "tool": s.get("tool"), "step_label": s.get("label"), "attempt": a.get("n"),
                    "n_attempts": len(s.get("attempts") or []), "stage": t.get("label"), "key": t.get("key"),
                    "status": t.get("status"), "sub": t.get("sub") or "", "since": t.get("stamp")},
            "counts": counts}  # fmt: skip


def _stage_out(x: dict[str, Any]) -> dict[str, Any]:
    label, uses = PLAN_STAGES.get(x["key"], (x["key"].replace("_", " "), []))
    u = x["uses"] or [{"k": k, "t": t} for k, t in uses]
    if x["key"] == "generate" and not x["uses"]:
        g = _gen_kind(x["numbers"])
        if g:
            u = [{"k": "dc", "t": {"new": "NEW: DreamControl diffusion sampled now for this target (API-1 live)",
                                   "cached": "CACHED: an earlier DreamControl generation reused",
                                   "saved": "SAVED: a stored DreamControl clip from the bank"}[g]}]  # fmt: skip
    out = {"key": x["key"], "status": x["status"], "label": x["label"] or label, "sub": x["sub"] or _auto_sub(x["key"], x["numbers"]),
           "uses": u, "detail": _rows(x["numbers"]), "stamp": x.get("stamp"), "t_end": x.get("t_end"), "seq": x.get("seq")}  # fmt: skip
    if x["key"] == "generate" and _gen_kind(x["numbers"]):
        out["gen"] = _gen_kind(x["numbers"])
    if x["key"] == "verify":
        n = x["numbers"]
        e = _err_m(n)
        tol = _num(n.get("tol_m")) if _num(n.get("tol_m")) is not None else (None if _num(n.get("tol_cm")) is None else n["tol_cm"] / 100)
        out["hero"] = {"error_mm": None if e is None else round(e * 1000, 1), "decision": _decision(n, x["sub"]),
                       "tol_mm": None if tol is None else round(tol * 1000, 1)}  # fmt: skip
    if x.get("approval_id"):
        out["approval_id"] = x["approval_id"]
    if x.get("gate"):
        g = x["gate"]
        g["brief"] = gate_brief(g.get("measured"), g.get("threshold"))
        out["gate"] = g
        out["detail"] += [["gate", f"{g['gate_id']} {'pass' if g['passed'] else 'FAIL'}" + (f" [{g['failure_code']}]" if g["failure_code"] else "")],
                          ["deciding sensor", f"{g['deciding']}" + (f" ({g['sensor_kind']})" if g["sensor_kind"] else "")], ["measured", _short(g["measured"])],
                          ["threshold", _short(g["threshold"])]] + ([["overridden", "yes: a primary sensor failed (R11)"]] if g["overridden"] else []) \
            + ([["secondary votes", g["secondary"]]] if g["secondary"] else []) + ([["explanation", g["explanation"]]] if g["explanation"] else [])  # fmt: skip
    return out


def reduce(events: list[dict[str, Any]], gate_verdicts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The Plan panel's view of one run (see the module docstring for what is read and the example).

    Returns ``{"version", "task", "status", "graph_version", "versions": [{version, reason, n_steps, accepted, issues,
    source, stamp}], "steps": [step], "last_seq", "now", "counts", "n_gate_verdicts", "ignored", "unattached", "final"}``
    (``now`` / ``counts``: :func:`harness_summary`; a stage's ``gate`` carries ``brief``: :func:`gate_brief`); a step is
    ``{id, tool, label, sub, inputs, depends_on, gate, recovery, preconditions, in_versions, dropped, planned, status,
    uses, detail, attempts: [attempt]}``; an attempt ``{n, status, why, retry: {after, why, changed}, failure,
    failure_code, feedback, call_id, stamp, uses, gates, stages: [stage]}``; a stage ``{key, status, label, sub, uses:
    [{k, t}], detail: [[name, value]], stamp, t_end, seq}`` plus ``gate`` (the verdict that judged it), ``hero``
    (verify: ``error_mm``, ``decision``, ``tol_mm``), ``gen`` (generate: ``new`` / ``cached`` / ``saved``),
    ``approval_id`` (approval) when they apply.

    Example: see the module docstring. Gate verdicts alone:
        >>> v = reduce([], [{"gate_id": "C0_target_fresh", "node_id": "find", "attempt": 1, "passed": False,
        ...                  "failure_code": "LOW_CONFIDENCE", "measured": {"score": 0.2}, "threshold": {"min_confidence": 0.35},
        ...                  "deciding": {"source": "head_rgbd_locate", "sensor_kind": "geometric"}},
        ...                 {"gate_id": "C0_target_fresh", "node_id": "find", "attempt": 2, "passed": True}])
        >>> s = v["steps"][0]; s["id"], s["status"], [a["status"] for a in s["attempts"]]
        ('find', 'ok', ['fail', 'ok'])
        >>> s["attempts"][0]["failure"], s["attempts"][1]["why"]
        ('C0_target_fresh [LOW_CONFIDENCE]: score=0.2 vs min_confidence=0.35', 'LOW_CONFIDENCE')
    """
    b = _Build()
    for ev in events or []:
        if isinstance(ev, dict):
            try:
                b.event(ev)
            except Exception:  # noqa: BLE001 - a malformed row must never break the panel
                b.ignored += 1
        else:
            b.ignored += 1
    gates = [g for g in gate_verdicts or []]
    for row in gates:
        try:
            g = b.gate_by_key.get(_gate_key(row)) if isinstance(row, dict) else None
            if g is not None:  # already attached from its detector_status event: add what only the gate log has
                b.merge_gate(g, row)
            else:
                b.gate(row)
        except Exception:  # noqa: BLE001
            b.ignored += 1
    for cid, c in b.calls.items():  # a call still running with no stage yet: show it running
        if c["node"] is not None and not c.get("mat"):
            a = b.call_attempt(cid)
            if a is not None and not a["stages"]:
                b.put_stage(a, _TOOL_STAGE.get(c["tool"], "result"), "running", label="" if c["tool"] in _TOOL_STAGE else c["tool"],
                            stamp=c.get("stamp"))  # fmt: skip
    for s in b.steps.values():  # an attempt a newer one superseded never ends: what it left running was skipped
        for n in sorted(s["attempts"])[:-1]:
            for x in s["attempts"][n]["stages"]:
                if x["status"] in _OPEN:
                    x["status"] = "skip"
    steps = []
    cur = set(b.current_ids or [])
    for sid in b.order:
        s = b.steps[sid]
        atts, prev = [], None
        for n in sorted(s["attempts"]):
            a = s["attempts"][n]
            code, line = _failure(a)
            st = _attempt_status(a)
            if st == "ok" and a["call_id"] and a["result"] is None and b.final is None:
                st = "running"  # every stage so far passed, but its tool call has not returned yet
            out = {"n": n, "status": st, "failure_code": code if st in ("fail", "warn") else None,
                   "failure": line if st in ("fail", "warn") else None, "call_id": a["call_id"], "stamp": a["stamp"],
                   "feedback": _short(a["feedback"].get("text")) if isinstance(a["feedback"], dict) else None,
                   "gates": a["gates"], "stages": [_stage_out(x) for x in a["stages"]], "why": None, "retry": None}  # fmt: skip
            if prev is not None or a["why_explicit"] or a["changed"]:
                after = prev["failure_code"] if prev is not None else None
                why = a["why_explicit"] or after
                ch = a["changed"] or _changed(a, s["attempts"][prev["n"]] if prev is not None else None)
                out["retry"] = {"after": after, "why": why, "changed": ch}
                out["why"] = " -> ".join(str(x) for x in (why, ch) if x) or None
            out["uses"] = _union([x["uses"] for x in out["stages"]])
            atts.append(out)
            prev = out
        status = atts[-1]["status"] if atts else ("skip" if (b.current_ids is not None and sid not in cur) or b.final else "pending")
        dropped = b.current_ids is not None and sid not in cur
        tool = s["tool"] or ""
        default_uses = [{"k": k, "t": t} for k, t in PLAN_STAGES.get(_TOOL_STAGE.get(tool, ""), ("", []))[1]]
        detail = [["node", sid], ["tool", tool], ["inputs", _short(s["inputs"])] if s["inputs"] else None,
                  ["gate", s["gate"]] if s["gate"] else None, ["after", s["depends_on"]] if s["depends_on"] else None,
                  ["preconditions", s.get("preconditions")] if s.get("preconditions") else None,
                  ["recovery", [f"on {r.get('on')} -> {r.get('goto')} (max {r.get('max_times')})" for r in s["recovery"]]] if s["recovery"] else None,
                  ["in versions", s["in_versions"]] if s["in_versions"] else None, ["attempts", len(atts)]]  # fmt: skip
        steps.append({"id": sid, "tool": s["tool"], "label": s["label"], "sub": s["sub"], "inputs": _short(s["inputs"]),
                      "depends_on": s["depends_on"], "gate": s["gate"], "recovery": s["recovery"],
                      "preconditions": s.get("preconditions", []), "in_versions": s["in_versions"], "dropped": dropped,
                      "planned": s["planned"], "status": status, "uses": _union([a["uses"] for a in atts]) or default_uses,
                      "detail": [r for r in detail if r is not None], "attempts": atts})  # fmt: skip
    versions = sorted(b.versions, key=lambda x: x["version"])
    return jsonable({"version": PLAN_VIEW_VERSION, "task": b.task, "status": _view_status(b, steps), "graph_version": b.graph_version,
            "versions": versions, "steps": steps, "last_seq": b.last_seq, **harness_summary(steps, versions),
            "n_gate_verdicts": len(gates), "ignored": b.ignored, "unattached": b.unattached,
            "final": None if b.final is None else {"status": b.final.get("status"), "success": b.final.get("success"),
                                                    "summary": b.final.get("summary"), "stop_reason": b.final.get("stop_reason")}})  # fmt: skip


def _view_status(b: _Build, steps: list[dict[str, Any]]) -> str:
    if b.final is not None:
        if b.final.get("success") is True or (b.final.get("success") is None and b.final.get("status") == "done"):
            return "ok"
        return "fail"
    if b.session in ("failed", "stopped"):
        return "fail"
    if not steps:
        return "pending"
    return "running"


# ------------------------------------------------------------------------------------------------ reading a run folder
def read_jsonl_rows(path: str | Path, max_rows: int, kinds: frozenset[str] | None = None,
                    keep_all: frozenset[str] = frozenset()) -> list[dict[str, Any]]:  # fmt: skip
    """JSON-object lines of ``path`` (streamed: memory stays bounded by ``max_rows``): only ``kinds`` when given, the
    newest ``max_rows`` of them, plus every row of the ``keep_all`` kinds (at most ``max_rows`` of those too). Bad
    lines and a missing file give nothing.

    Example:
        >>> import tempfile
        >>> p = Path(tempfile.mkdtemp()) / "e.jsonl"
        >>> _ = p.write_text('{"kind": "plan_graph", "seq": 0}\\n{"kind": "x", "seq": 1}\\nnot json\\n'
        ...                  '{"kind": "plan_stage", "seq": 2}\\n{"kind": "plan_stage", "seq": 3}\\n')
        >>> [r["seq"] for r in read_jsonl_rows(p, 1, PLAN_EVENT_KINDS, frozenset({"plan_graph"}))]
        [0, 3]
        >>> read_jsonl_rows(p.with_name("none.jsonl"), 10)
        []
    """
    p = Path(path)
    if not p.is_file():
        return []
    tail: deque[tuple[int, dict[str, Any]]] = deque(maxlen=max_rows)
    kept: deque[tuple[int, dict[str, Any]]] = deque(maxlen=max_rows)
    with p.open("rb") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue
            if not isinstance(r, dict):
                continue
            k = r.get("kind")
            if k in keep_all:
                kept.append((i, r))
            elif kinds is None or k in kinds:
                tail.append((i, r))
    return [r for _, r in sorted([*kept, *tail], key=lambda x: x[0])]


def load_plan_inputs(run_dir: str | Path, events_file: str, gate_file: str, max_events: int,
                     max_gate_rows: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:  # fmt: skip
    """(plan-relevant events, gate verdicts) of a run folder, bounded (``plan_graph`` / ``user_message`` always kept).

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp())
        >>> _ = (d / "gate_verdicts.jsonl").write_text('{"gate_id": "C0_target_fresh", "node_id": "find", "passed": true}\\n')
        >>> ev, g = load_plan_inputs(d, "events.jsonl", "gate_verdicts.jsonl", 100, 100); ev, len(g)
        ([], 1)
    """
    d = Path(run_dir)
    ev = read_jsonl_rows(d / events_file, max_events, PLAN_EVENT_KINDS, PLAN_KEEP_ALL)
    return ev, read_jsonl_rows(d / gate_file, max_gate_rows)
