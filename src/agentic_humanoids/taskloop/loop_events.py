"""Live-UI cards of the task loop: every stage of every tool call reaches the chat page as it happens, with the
existing event kinds of :mod:`agentic_humanoids.schemas.ui_events` (nothing task-loop specific in the schema).

* Claude: ``agent_prompt`` (the per-turn text it was shown) and ``agent_text`` (its reasoning + the call);
* each tool call: ``tool_call_start`` -> ``skill_stage`` per pipeline stage (``perceive`` / ``localize`` /
  ``plan`` (feasibility, standoff, static check) / ``generate`` (DreamControl or IK: text, frames, export checks) /
  ``execute`` (approval + SONIC) / ``verify`` (HERO error numbers) / ``grasp`` / ``release`` / ``approach``) ->
  ``tool_call_result``;
* perception: ``perception_result`` + a ``sensor_call`` with the located point (and the image with its box / point
  overlays when the perceiver put ``image`` / ``box`` / ``uv`` in ``TargetObs.evidence``);
* every gate verdict: ``detector_status`` (measured vs thresholds, R13 also in the gate log);
* the approval cards themselves come from ``real.approval.ApprovalGate`` inside the Executor / HandActuator.

With ``em=None`` every method is a no-op (tests, headless runs).

Example:
    >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
    >>> s = MemorySink(); ev = LoopEvents(EventEmitter(s, "r"))
    >>> cid = ev.tool_start(1, "locate", {"object": "cup"})
    >>> ev.stage(cid, "locate", "localize", "ok", "cup at (0.40, 0.00, 0.80)", numbers={"confidence": 0.9})
    >>> ev.tool_result(cid, 1, "locate", True, "found")
    >>> [e.kind for e in s.events], s.events[0].tool_kind
    (['tool_call_start', 'skill_stage', 'tool_call_result'], 'perception')
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from agentic_humanoids.taskloop.gates import GateResult
from agentic_humanoids.taskloop.interfaces import DCMotionSpec, GeneratedMotion, NotFound, TargetObs, VerifyResult

__all__ = ["LoopEvents", "TOOL_KINDS", "CLAUDE_BOX_COLOR"]

#: overlay colour of Claude's own box (locate method ``claude``); detector boxes keep theirs (chosen green, dropped grey)
CLAUDE_BOX_COLOR = "#d946ef"

#: ``tool_call_start.tool_kind`` per catalogue tool
TOOL_KINDS = {"locate": "perception", "explore": "skill", "dc_motion": "skill", "ik_correct": "skill", "hand": "skill",
              "walk": "skill", "ground_reach": "skill", "rise": "skill", "ask_user": "state", "plan_graph": "state",
              "reflect": "state", "done": "terminal"}  # fmt: skip


def _r(v: Any, n: int = 3) -> Any:
    if isinstance(v, float):
        return round(v, n)
    if isinstance(v, (list, tuple)):
        return [_r(x, n) for x in v]
    return v


class LoopEvents:
    """See the module docstring. ``run_dir`` resolves image paths in ``TargetObs.evidence`` (relative to it).

    Example: see the module docstring.
    """

    def __init__(self, em: Any = None, run_dir: str | Path | None = None) -> None:
        self.em, self.run_dir = em, Path(run_dir) if run_dir else None
        self.n = 0
        self.t0: dict[str, float] = {}

    def _emit(self, kind: str, **f: Any) -> None:
        if self.em is not None:
            self.em.emit(kind, **f)

    # ------------------------------------------------------------------ session / Claude
    def state(self, state: str, detail: str) -> None:
        """``session_state``.

        Example:
            >>> LoopEvents().state("running", "x")
        """
        self._emit("session_state", state=state, detail=detail[:300])

    def prompt(self, turn: int, user: str, system: str | None, tool_names: list[str], provider: str | None,
               model: str | None) -> None:  # fmt: skip
        """``agent_prompt`` (the system prompt only on the first turn).

        Example:
            >>> LoopEvents().prompt(0, "Task: t", "sys", ["locate"], "stub", None)
        """
        msgs = ([{"role": "system", "content": system, "chars": len(system)}] if system else []) + [
            {"role": "user", "content": user, "chars": len(user)}]
        self._emit("agent_prompt", turn=turn, messages=msgs, n_messages=len(msgs), tool_names=tool_names,
                   chars=sum(m["chars"] for m in msgs), provider=provider, model=model)  # fmt: skip

    def said(self, turn: int, text: str, thinking: str | None = None) -> None:
        """``agent_text``.

        Example:
            >>> LoopEvents().said(0, "locate the cup")
        """
        self._emit("agent_text", turn=turn, text=text[:4000], thinking=thinking)

    def note(self, turn: int, text: str) -> None:
        """A loop message in the chat (refusals, escalations, recovery jumps) as ``agent_text`` with ``thinking``
        saying it came from the loop, not Claude.

        Example:
            >>> LoopEvents().note(0, "identical retry refused")
        """
        self._emit("agent_text", turn=turn, text=text[:4000], thinking="task loop (code), not Claude")

    # ------------------------------------------------------------------ tool cards
    def tool_start(self, turn: int, tool: str, args: dict[str, Any], attempt: int = 1, by: str = "claude") -> str:
        """``tool_call_start``; returns the call id (``t<n>_<tool>``).

        Example:
            >>> LoopEvents().tool_start(0, "walk", {})
            't0_walk'
        """
        cid = f"t{self.n}_{tool}"
        self.n += 1
        self.t0[cid] = time.time()
        self._emit("tool_call_start", call_id=cid, turn=turn, skill=tool, args={**args, **({"by": by} if by != "claude" else {})},
                   tool_kind=TOOL_KINDS.get(tool, "unknown"), attempt=max(1, attempt), catalogue_ref=f"taskloop:{tool}")  # fmt: skip
        return cid

    def tool_result(self, cid: str, turn: int, tool: str, ok: bool, summary: str, error_code: str | None = None,
                    data: dict[str, Any] | None = None, rejected: bool = False) -> None:  # fmt: skip
        """``tool_call_result``.

        Example: see the module docstring.
        """
        dur = max(0.0, time.time() - self.t0.pop(cid, time.time()))
        self._emit("tool_call_result", call_id=cid, turn=turn, skill=tool, status="rejected" if rejected else ("ok" if ok else "failed"),
                   error_code=None if ok else (error_code or "FAILED"), summary=summary[:600], duration_s=dur, data=data or {})  # fmt: skip

    def stage(self, cid: str | None, tool: str, stage: str, status: str, summary: str, title: str = "",
              numbers: dict[str, Any] | None = None) -> None:  # fmt: skip
        """``skill_stage`` of the call ``cid``.

        Example: see the module docstring.
        """
        if self.em is None:
            return
        with self.em.call_scope(cid) if cid else _null():
            self._emit("skill_stage", skill=tool, stage=stage, status=status, title=title or stage, summary=summary[:600],
                       numbers={k: _r(v) for k, v in (numbers or {}).items() if v is not None})  # fmt: skip

    # ------------------------------------------------------------------ specific cards
    def perception(self, cid: str | None, tool: str, t: TargetObs, stance_ok: bool | None) -> None:
        """``perception_result`` + ``sensor_call`` (point, extents, scores; image + overlays when in the evidence).

        Example:
            >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
            >>> s = MemorySink(); ev = LoopEvents(EventEmitter(s, "r"))
            >>> ev.perception("c", "locate", TargetObs(phrase="cup", point_rb=(0.4, 0, 0.8), confidence=0.9, frame_id="f", stamp=0), True)
            >>> [e.kind for e in s.events], s.events[0].objects[0].xyz
            (['perception_result', 'sensor_call'], [0.4, 0.0, 0.8])
        """
        if self.em is None:
            return
        ev = t.evidence or {}
        img = ev.get("image")
        media = _media(t.phrase, ev, f"{t.phrase} ({t.method}); chosen box: score {t.confidence:.2f}" + _claude_note(ev), t.point_rb)
        with self.em.call_scope(cid) if cid else _null():
            self._emit("perception_result", backend=t.method, perceiver="taskloop", source=t.depth_source, frame=t.frame_id,
                       objects=[{"id": t.phrase, "class": t.phrase, "xyz": [float(x) for x in t.point_rb], "reachable": stance_ok}],
                       n_objects=1, image=img if isinstance(img, str) else None)  # fmt: skip
            vals = {"point_rb": _r(list(t.point_rb)), "extents_m": _r(list(t.extents_m)) if t.extents_m else None,
                    "confidence": _r(t.confidence), "second_score": _r(t.second_score), "n_candidates": t.n_candidates,
                    "frame_id": t.frame_id, **_claude_values(ev)}  # fmt: skip
            self._emit("sensor_call", tool=tool, sensor=t.depth_source, sensor_kind="rgbd", backend=t.method,
                       request={"phrase": t.phrase}, summary=f"{t.phrase} at {_fmt(t.point_rb)} conf {t.confidence:.2f}",
                       media=media, values={k: v for k, v in vals.items() if v is not None})  # fmt: skip

    def not_found(self, cid: str | None, tool: str, nf: NotFound) -> None:
        """A failed ``sensor_call``: the frame with every detection box (score, why it was dropped) and the reason.

        Example:
            >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
            >>> s = MemorySink(); ev = LoopEvents(EventEmitter(s, "r"))
            >>> ev.not_found("c", "locate", NotFound(phrase="cup", reason="best candidate score 0.20 < 0.35", evidence={
            ...     "image": "perception/f1.jpg", "detections": [{"box": [1, 2, 30, 40], "score": 0.2, "kept": True, "why": ""}]}))
            >>> e = s.events[0]; e.kind, e.status, len(e.media[0].overlays), e.values.get("best_score")
            ('sensor_call', 'failed', 1, None)
        """
        if self.em is None:
            return
        ev = nf.evidence or {}
        dets = ev.get("detections") or []
        vals = {"reason": nf.reason, "best_score": nf.best_score, "threshold": ev.get("threshold"), "n_detections": len(dets),
                "frame_id": nf.frame_id, **_claude_values(ev)}  # fmt: skip
        with self.em.call_scope(cid) if cid else _null():
            self._emit("sensor_call", tool=tool, sensor="head_rgbd", sensor_kind="rgbd", status="failed", request={"phrase": nf.phrase},
                       summary=f"{nf.phrase}: not found: {nf.reason}"[:300],
                       media=_media(nf.phrase, ev, f"{nf.phrase}: {len(dets)} detection(s)" + _claude_note(ev)),
                       values={k: v for k, v in vals.items() if v is not None})  # fmt: skip

    def motion(self, cid: str | None, tool: str, m: GeneratedMotion) -> None:
        """``generate`` stage: the motion summary (source, text, frames, duration, host, export checks; a trimmed
        walk says so: frames kept / generated, displacement before -> after).

        Example:
            >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
            >>> from agentic_humanoids.taskloop.interfaces import DCMotionSpec, ExportChecks
            >>> s = MemorySink()
            >>> LoopEvents(EventEmitter(s, "r")).motion(None, "walk", GeneratedMotion(motion_id="m", spec=DCMotionSpec(text="x"),
            ...     npz_path="a.npz", fps=50, n_frames=50, checks=ExportChecks(ok=True), trim={"ok": True, "n_kept": 18,
            ...     "n_original": 195, "cut_frame": 17, "before": [3.7, -0.2, -5, 0], "after": [0.27, 0.0, 19, 0]}))
            >>> s.events[-1].summary.split("; ")[1]
            'TRIMMED: kept 18/195 generated frames (cut at double support, frame 17, then blend to standing + hold), displacement (+3.70, -0.20) m -5 deg -> (+0.27, +0.00) m +19 deg'
        """
        s = m.spec
        nums = {"frames": m.n_frames, "duration_s": m.duration_s, "gen_s": m.gen_s, "joint_limit_violations": m.checks.joint_limit_violations,
                "peak_joint_speed_rad_s": m.checks.peak_joint_speed_rad_s, "max_joint_speed_rad_s": m.checks.max_joint_speed_rad_s,
                "standoff_m": s.standoff_m}  # fmt: skip
        nums.update(self.goal_numbers(s))
        goal = s.goal_rb()
        what = f"{m.source} '{s.text}'" + (f" goal {_fmt(goal)}" if goal else "") + f", {m.n_frames} frames ({m.duration_s:.1f} s) on {m.host}"
        checks = "export checks PASS" if m.ok else "export checks FAIL (refused): " + "; ".join(m.checks.messages)
        t = m.trim
        if t and t.get("ok"):  # an overshooting DreamControl walk cut to the asked displacement (taskloop.motion.trim)
            b, a = t["before"], t["after"]
            what += (f"; TRIMMED: kept {t['n_kept']}/{t['n_original']} generated frames (cut at double support, frame "
                     f"{t['cut_frame']}, then blend to standing + hold), displacement ({b[0]:+.2f}, {b[1]:+.2f}) m "
                     f"{b[2]:+.0f} deg -> ({a[0]:+.2f}, {a[1]:+.2f}) m {a[2]:+.0f} deg")  # fmt: skip
            nums.update({"trim_kept_frames": t["n_kept"], "trim_original_frames": t["n_original"], "trim_dx_m": a[0],
                         "trim_dy_m": a[1], "trim_dyaw_deg": a[2]})  # fmt: skip
        self.stage(cid, tool, "generate", "ok" if m.ok else "failed", f"{what}; {checks}", {"dreamcontrol": "DreamControl", "sonic_planner": "SONIC planner", "ik_correction": "IK correction"}.get(m.source, m.source),
                   nums)  # fmt: skip

    def verify(self, cid: str | None, tool: str, v: VerifyResult) -> None:
        """``verify`` stage with the HERO numbers (error vector, norm, decision, goal shift).

        Example:
            >>> from agentic_humanoids.taskloop.interfaces import verify_palm
            >>> from agentic_humanoids.taskloop.config import TaskloopConfig
            >>> LoopEvents().verify(None, "dc_motion", verify_palm((0.4, 0, 0.8), (0.43, 0, 0.8), "right", TaskloopConfig()))
        """
        ok = v.within_tol
        self.stage(cid, tool, "verify", "ok" if ok else "failed",
                   f"palm {_fmt(v.palm_rb)} vs target {_fmt(v.target_rb)}: error {v.norm_m * 100:.1f} cm (tol {v.tol_m * 100:.1f} cm) -> {v.decision}",
                   "HERO error (FK palm vs re-perceived target)",
                   {"error_cm": v.norm_m * 100, "error_x_cm": v.error_rb[0] * 100, "error_y_cm": v.error_rb[1] * 100,
                    "error_z_cm": v.error_rb[2] * 100, "tol_cm": v.tol_m * 100, "shift_x_cm": v.shift_rb[0] * 100,
                    "shift_y_cm": v.shift_rb[1] * 100, "shift_z_cm": v.shift_rb[2] * 100, "hand": v.hand,
                    "palm_rb": list(v.palm_rb), "target_rb": list(v.target_rb)})  # fmt: skip

    @staticmethod
    def goal_numbers(spec: DCMotionSpec) -> dict[str, Any]:
        """Where a motion is going, for the page's 3D view (``plan`` / ``generate`` stage numbers): ``kind``, ``hand``,
        ``target_rb`` (perceived object point), ``goal_rb`` (target + HERO goal shift) and, for a walk or a planar
        explore move, ``walk_rb = [dx_m, dy_m, dyaw_deg]``; ``explore`` names the explore move. All ``robot_base`` at
        request time; an absent key is unknown (a retract without a target has no ``goal_rb``).

        Example:
            >>> from agentic_humanoids.taskloop.interfaces import ExploreMove, WalkSpec
            >>> LoopEvents.goal_numbers(DCMotionSpec(text="r", kind="reach", target_rb=(0.4, -0.1, 0.8), hand="right",
            ...                                      goal_shift_rb=(0.02, 0.0, 0.0)))
            {'kind': 'reach', 'hand': 'right', 'target_rb': [0.4, -0.1, 0.8], 'goal_rb': [0.42, -0.1, 0.8]}
            >>> LoopEvents.goal_numbers(DCMotionSpec(text="w", kind="walk", walk=WalkSpec(dx_m=0.2, dyaw_deg=10)))
            {'kind': 'walk', 'walk_rb': [0.2, 0.0, 10.0]}
            >>> LoopEvents.goal_numbers(DCMotionSpec(text="t", kind="explore", explore=ExploreMove(kind="sidestep", magnitude=-0.2)))
            {'kind': 'explore', 'walk_rb': [0.0, -0.2, 0.0], 'explore': 'sidestep'}
        """
        d: dict[str, Any] = {"kind": spec.kind}
        if spec.hand:
            d["hand"] = spec.hand
        goal = spec.goal_rb()
        if spec.target_rb is not None and goal is not None:
            d["target_rb"] = [round(float(x), 4) for x in spec.target_rb]
            d["goal_rb"] = [round(float(x), 4) for x in goal]
        w, e = spec.walk, spec.explore
        if w is not None:
            d["walk_rb"] = [w.dx_m, w.dy_m, w.dyaw_deg]
        elif e is not None and e.kind in ("back", "forward", "sidestep", "turn"):
            m = float(e.magnitude)
            d["walk_rb"] = {"back": [-m, 0.0, 0.0], "forward": [m, 0.0, 0.0], "sidestep": [0.0, m, 0.0], "turn": [0.0, 0.0, m]}[e.kind]
        if e is not None:
            d["explore"] = e.kind
        return d

    def gate(self, cid: str | None, g: GateResult) -> None:
        """``detector_status`` for one gate verdict.

        Example:
            >>> from agentic_humanoids.taskloop.gates import Vote, decide
            >>> LoopEvents().gate(None, decide("C0_target_fresh", "n", 1, Vote(source="s", sensor_kind="geometric", passed=True)))
        """
        if self.em is None:
            return
        with self.em.call_scope(cid) if cid else _null():
            self._emit("detector_status", name=g.gate_id, subject=g.node_id, passed=g.passed,
                       value={**g.measured, "deciding": g.deciding.source, "failure_code": g.failure_code, "attempt": g.attempt,
                              **({"overridden": True} if g.overridden else {})},
                       thresholds=g.threshold or None)  # fmt: skip

    def finish(self, status: str, success: bool, summary: str, metrics: dict[str, Any]) -> None:
        """``session_state`` + ``task_complete`` (the last event of the run).

        Example:
            >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
            >>> s = MemorySink(); LoopEvents(EventEmitter(s, "r")).finish("done", True, "ok", {"turns": 3})
            >>> [e.kind for e in s.events]
            ['session_state', 'task_complete']
        """
        if self.em is None or getattr(self.em, "finished", False):
            return
        self._emit("session_state", state="finished" if success else "failed", detail=f"{status}: {summary}"[:300])
        self._emit("task_complete", status=status, stop_reason=status, success=success, summary=summary[:500], metrics=metrics)


def _media(phrase: str, ev: dict[str, Any], caption: str, point_rb: Any = None) -> list[dict[str, Any]]:
    """The chat picture of a locate: the saved frame (``evidence.image``) with EVERY detection box labelled with its score
    (and, if dropped, why), the chosen box first; [] without a saved frame. A box with ``source`` ``claude`` (locate
    method ``claude``) is drawn in :data:`CLAUDE_BOX_COLOR` with Claude's label; the detector's boxes on that frame
    (``source`` ``detector``) are marked "detector, not used".

    Example:
        >>> m = _media("cup", {"image": "perception/f.jpg", "box": [0, 0, 9, 9], "detections": [
        ...     {"box": [0, 0, 9, 9], "score": 0.4, "kept": True, "why": ""},
        ...     {"box": [5, 5, 20, 20], "score": 0.2, "kept": False, "why": "d1 score 0.20: no depth point"}]}, "c")
        >>> [o["label"] for o in m[0]["overlays"]]
        ['cup 0.40 (chosen)', 'cup 0.20 (dropped: no depth point)']
        >>> m = _media("cup", {"image": "perception/f.jpg", "box": [0, 0, 9, 9], "claude": {"confidence": "likely"}, "detections": [
        ...     {"box": [0, 0, 9, 9], "score": 0.3, "kept": True, "why": "", "source": "claude"},
        ...     {"box": [30, 5, 40, 20], "score": 0.12, "kept": False, "why": "compared", "source": "detector"}]}, "c")
        >>> [(o["label"], o["source"]) for o in m[0]["overlays"]]
        [('cup claude likely 0.30 (chosen)', 'claude'), ('cup 0.12 (detector, not used)', 'detector')]
    """
    img = ev.get("image")
    if not (isinstance(img, str) and img):
        return []
    chosen = [float(x) for x in ev["box"]] if isinstance(ev.get("box"), (list, tuple)) and len(ev["box"]) == 4 else None
    ov: list[dict[str, Any]] = []
    claude = ev.get("claude") or {}
    for d in ev.get("detections") or []:
        box = [float(x) for x in d["box"]]
        if d.get("kept"):
            tag = "chosen" if chosen is not None and box == chosen else "candidate"
        elif d.get("source") == "detector":
            tag = "detector, not used"
        else:
            tag = "dropped: " + str(d.get("why", "")).split(": ", 1)[-1][:60]
        if d.get("source") == "claude":  # Claude's own box: its colour, its label (certain / likely / unsure)
            ov.append({"type": "box", "box": box, "label": f"{phrase} claude {claude.get('confidence', '')} {float(d['score']):.2f} ({tag})",
                       "score": d["score"], "source": "claude", "color": CLAUDE_BOX_COLOR})  # fmt: skip
            continue
        ov.append({"type": "box", "box": box, "label": f"{phrase} {float(d['score']):.2f} ({tag})", "score": d["score"],
                   **({"source": "detector"} if d.get("source") == "detector" else {}),
                   **({"color": "#16a34a"} if tag == "chosen" else {} if tag == "candidate" else {"color": "#9ca3af"})})
    if isinstance(claude.get("box"), (list, tuple)) and not any(o.get("source") == "claude" for o in ov):  # not visible / dropped
        ov.insert(0, {"type": "box", "box": [float(x) for x in claude["box"]], "label": f"{phrase} claude {claude.get('confidence', '')}",
                      "source": "claude", "color": CLAUDE_BOX_COLOR})  # fmt: skip
    if chosen is not None and not any(o["box"] == chosen for o in ov):
        ov.insert(0, {"type": "box", "box": chosen, "label": f"{phrase} (chosen)", "color": "#16a34a"})
    if isinstance(ev.get("uv"), (list, tuple)) and len(ev["uv"]) == 2 and point_rb is not None:
        ov.append({"type": "point", "uv": [float(x) for x in ev["uv"]], "xyz": [float(x) for x in point_rb], "label": phrase})
    ov.sort(key=lambda o: 0 if "(chosen)" in o.get("label", "") else 1)
    return [{"kind": "image", "path": img, "camera": "head", "caption": caption, "overlays": ov}]


def _claude_note(ev: dict[str, Any]) -> str:
    """Caption suffix of a locate Claude answered (method ``claude``): its label, reason and the detector agreement.

    Example:
        >>> _claude_note({"claude": {"confidence": "likely", "reason": "orange cap on the desk"}, "vlm_iou": 0.12, "vlm_disagree": True})
        '; Claude (likely): orange cap on the desk; IoU with the detector 0.12 (disagree)'
        >>> _claude_note({})
        ''
    """
    c = ev.get("claude") or {}
    if not c:
        return ""
    out = f"; Claude ({c.get('confidence') or '?'}): {c.get('reason') or c.get('error') or 'no reason'}"
    if ev.get("vlm_iou") is not None:
        out += f"; IoU with the detector {ev['vlm_iou']:.2f}" + (" (disagree)" if ev.get("vlm_disagree") else "")
    return out


def _claude_values(ev: dict[str, Any]) -> dict[str, Any]:
    """``sensor_call.values`` of Claude's box (empty when Claude was not asked).

    Example:
        >>> _claude_values({"claude": {"confidence": "unsure", "reason": "r", "latency_s": 9.1}, "vlm_iou": None})
        {'claude_confidence': 'unsure', 'claude_reason': 'r', 'claude_latency_s': 9.1}
    """
    c = ev.get("claude") or {}
    out = {"claude_confidence": c.get("confidence"), "claude_reason": c.get("reason") or c.get("error"),
           "claude_box": c.get("box"), "claude_latency_s": c.get("latency_s"), "vlm_iou": ev.get("vlm_iou")}  # fmt: skip
    return {k: v for k, v in out.items() if v is not None} if c else {}


def _fmt(p: Any) -> str:
    return "(" + ", ".join(f"{x:.2f}" for x in p) + ")"


class _null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *a: Any) -> None:
        return None
