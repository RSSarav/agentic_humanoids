"""Perception gates of the task loop, each a :class:`GateResult` logged with its measured values and thresholds (R13):

* **C0 target fresh** (:func:`check_target`): located, fresh (``perception.max_age_s``), confident
  (``min_confidence``) and unique. **R9 self-verification** (KnowNo's "know when you do not know", resolved by
  sensing instead of asking): detections of the SAME physical object (their ``robot_base`` boxes overlap,
  :func:`same_object`) are merged first (:func:`distinct_candidates`), so a box and one of its faces are one
  candidate; only a second DISTINCT object within ``ambiguity_margin``, or a low score, fails with ``AMBIGUOUS`` /
  ``LOW_CONFIDENCE``, and the task loop then disambiguates by itself (a fresh frame, the Claude-vision locate, a
  bounded explore move). :func:`ambiguity_question` (the ``ask_user`` wording) is used only when
  ``autonomy.ask_user`` is switched on.
* **C1 stance** (:func:`check_stance`, R5 Being-0): the target inside the stance band from the measured stance.
* **C2 pre-grasp** (:class:`PalmVerifier`, R4 HERO): palm by FK on the MEASURED joints + the Inspire palm offset vs
  the intended PALM GOAL = RE-PERCEIVED object centre - ``standoff_m`` x approach direction (the palm is meant to stop
  at the standoff, not at the centre); ``error = palm - palm goal``, HERO decision (pass / ik_correct / regenerate /
  reapproach) and goal shift ``-gain x error``. Fallback when the hand hides the object: the pre-motion target, only
  if it is at most ``verify.fallback_target_max_age_s`` old AND the base has not moved since (``pre_state`` vs the
  current state, ``fallback_max_base_move_m`` / ``fallback_max_base_yaw_deg``); a fallback target may only PASS the
  gate, never drive a correction (otherwise ``TARGET_NOT_REPERCEIVED``: step back and look again). **R11**: the
  geometric FK vote decides; a visual / VLM vote is secondary only and cannot override a geometric FAIL.
* **R6 REFLECT** (:func:`explain`): the failure as gate, measured value, threshold, what was tried, likely cause.

Example (C2 on a fake state and a fake re-located target):
    >>> import asyncio
    >>> from agentic_humanoids.taskloop.fakes import FakePerceiver, FakeStateReader
    >>> t = TargetObs(phrase="cup", point_rb=(0.41, -0.2, 0.9), confidence=0.9, frame_id="f2", stamp=0.0)
    >>> v = PalmVerifier(FakeStateReader(), FakePerceiver(script={"cup": [t]}), clock=lambda: 0.5)
    >>> g, r = asyncio.run(v.verify("right", phrase="cup", node_id="reach", standoff_m=0.07))
    >>> g.passed, g.failure_code, r.decision, [round(x, 3) for x in r.shift_rb], g.measured["target_source"]
    (False, 'HERO_IK_CORRECT', 'ik_correct', [0.064, 0.0, 0.0], 'reperceived')
    >>> g.measured["centre_rb"], g.measured["goal_rb"]
    ((0.41, -0.2, 0.9), (0.34, -0.2, 0.9))
    >>> explain(g, ["dc_motion x1"]).to_text()[:62]
    'FAIL C2_pregrasp [HERO_IK_CORRECT]: error_m=0.04, error_rb=(-0'
    >>> explain(g, ["dc_motion x1"]).suggestion
    'ik_correct (goal shifted by -gain x error)'
"""

from __future__ import annotations

import time
from collections.abc import Callable
import math
from typing import Any

from agentic_humanoids.schemas.base import AHModel
from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.interfaces import (GATES, FailureExplanation, GateLog, GateResult, Hand, NotFound, TargetObs,
                                                   RobotStateObs, VerifyResult, Vote, decide, stance_check, verify_palm)  # fmt: skip
from agentic_humanoids.taskloop.perceive.config import PerceiveConfig

__all__ = ["check_target", "check_stance", "PalmVerifier", "explain", "ambiguity_question", "LIKELY_CAUSE", "LiftCheck", "check_lift",
           "same_object", "distinct_candidates"]  # fmt: skip

#: R6 likely causes per failure code (the suggestion Claude gets with the measured values)
LIKELY_CAUSE: dict[str, tuple[str, str]] = {
    "NOT_FOUND": ("object not in view or not detected", "explore: retry the frame, then ranked hypotheses + small moves"),
    "STALE_TARGET": ("the target was seen before the last motion / too long ago", "locate again"),
    "LOW_CONFIDENCE": ("weak detection", "retry with colour / lower threshold / Claude vision, then a closer viewpoint (explore)"),
    "AMBIGUOUS": ("two DISTINCT objects score alike", "a fresh frame, the Claude-vision locate, then another viewpoint (explore)"),
    "OUTSIDE_STANCE_BAND": ("the object is not within reach from this stance", "walk / step to bring it into the band"),
    "HERO_IK_CORRECT": ("tracking / FK error inside the IK window", "ik_correct (goal shifted by -gain x error)"),
    "HERO_REGENERATE": ("the motion ended 10-15 cm off", "regenerate DreamControl with the shifted target"),
    "HERO_REAPPROACH": ("error above the abort window: stance or perception wrong", "re-perceive and re-approach"),
    "TARGET_NOT_REPERCEIVED": ("the hand hides the object, or it moved", "step back / look again, then verify"),
    "STATE_UNAVAILABLE": ("the joint state read failed or timed out", "check the lowstate link, then verify again"),
    "FALLBACK_TARGET_ONLY": ("the object was not re-perceived; the pre-motion target may only confirm a pass",
                             "step back / look again, then verify (no correction from a stale target)"),
}


def _box(c: dict[str, Any], margin: float) -> tuple[list[float], list[float]] | None:
    pt, ext = c.get("point_rb"), c.get("extents_m")
    if pt is None or ext is None or len(pt) != 3 or len(ext) != 3:
        return None
    return [float(p) - float(e) / 2 - margin for p, e in zip(pt, ext)], [float(p) + float(e) / 2 + margin for p, e in zip(pt, ext)]


def same_object(a: dict[str, Any], b: dict[str, Any], overlap: float, margin_m: float) -> bool:
    """Are two located candidates (``{"point_rb": centre, "extents_m": size}`` in ``robot_base``) the SAME physical
    object? Yes when their boxes (each grown by ``margin_m``) intersect by at least ``overlap`` of the smaller box's
    volume, or when one centre lies inside the other's box. A candidate without measured extents is never merged
    (not provable, so it stays a distinct candidate).

    Example (a 5.5 cm box and a detection of its front face; then a second box 30 cm away):
        >>> box = {"point_rb": [0.90, 0.00, 0.03], "extents_m": [0.055, 0.055, 0.055]}
        >>> face = {"point_rb": [0.885, 0.005, 0.03], "extents_m": [0.02, 0.05, 0.05]}
        >>> other = {"point_rb": [0.90, 0.30, 0.03], "extents_m": [0.055, 0.055, 0.055]}
        >>> same_object(box, face, 0.25, 0.02), same_object(box, other, 0.25, 0.02), same_object(box, {"point_rb": [0.9, 0, 0.03]}, 0.25, 0.02)
        (True, False, False)
    """
    ba, bb = _box(a, margin_m), _box(b, margin_m)
    if ba is None or bb is None:
        return False
    for (lo, hi), c in ((ba, b["point_rb"]), (bb, a["point_rb"])):
        if all(l <= float(x) <= h for l, x, h in zip(lo, c, hi)):
            return True
    inter, va, vb = 1.0, 1.0, 1.0
    for k in range(3):
        inter *= max(0.0, min(ba[1][k], bb[1][k]) - max(ba[0][k], bb[0][k]))
        va *= ba[1][k] - ba[0][k]
        vb *= bb[1][k] - bb[0][k]
    small = min(va, vb)
    return small > 0 and inter / small >= overlap


def distinct_candidates(obs: TargetObs, overlap: float, margin_m: float) -> tuple[float | None, int, int]:
    """The best candidate's DISTINCT rivals after merging detections of the same physical object
    (:func:`same_object` against the chosen candidate and against each other): ``(runner-up score or None, number of
    distinct candidates, detections merged away)``. Without a candidate list in ``evidence`` (or without extents)
    nothing can be merged: the observation's own ``second_score`` / ``n_candidates`` are returned.

    Example (the failed sim run's situation made worse: the box at 0.58 and a 0.56 detection of the same box):
        >>> t = TargetObs(phrase="box", point_rb=(0.9, 0.0, 0.03), extents_m=(0.055, 0.055, 0.055), confidence=0.58, second_score=0.56,
        ...               n_candidates=2, frame_id="f", stamp=0.0, evidence={"candidates": [
        ...                   {"score": 0.58, "point_rb": [0.9, 0.0, 0.03], "extents_m": [0.055, 0.055, 0.055]},
        ...                   {"score": 0.56, "point_rb": [0.885, 0.005, 0.03], "extents_m": [0.02, 0.05, 0.05]}]})
        >>> t.is_ambiguous(0.15, 0.1), distinct_candidates(t, 0.25, 0.02)
        (True, (None, 1, 1))
        >>> distinct_candidates(t.model_copy(update={"evidence": {}}), 0.25, 0.02)
        (0.56, 2, 0)
    """
    cands = [c for c in (obs.evidence or {}).get("candidates") or [] if isinstance(c, dict) and c.get("point_rb") is not None]
    if len(cands) < 2:
        return obs.second_score, obs.n_candidates, 0
    kept: list[dict[str, Any]] = [{"point_rb": list(obs.point_rb), "extents_m": list(obs.extents_m) if obs.extents_m else cands[0].get("extents_m"),
                                   "score": obs.confidence}]  # fmt: skip
    merged = 0
    for c in sorted(cands[1:], key=lambda c: -float(c.get("score", 0))):
        if any(same_object(k, c, overlap, margin_m) for k in kept):
            merged += 1
        else:
            kept.append(c)
    unseen = max(0, obs.n_candidates - len(cands))  # candidates beyond the evidence list: not provably the same -> distinct
    second = max((float(c.get("score", 0)) for c in kept[1:]), default=None)
    if unseen and obs.second_score is not None and second is None:
        second = obs.second_score
    return (None if second is None else round(second, 3)), len(kept) + unseen, merged


def _log(log: GateLog | None, g: GateResult, **extra: Any) -> GateResult:
    if log is not None:
        log.write(g, **extra)
    return g


def check_target(obs: TargetObs | NotFound, cfg: TaskloopConfig, node_id: str = "locate", attempt: int = 1, now: float | None = None,
                 log: GateLog | None = None) -> GateResult:  # fmt: skip
    """C0: located, fresh, confident, unambiguous (R9; detections of the same physical object are merged first:
    :func:`distinct_candidates`). Codes NOT_FOUND / STALE_TARGET / LOW_CONFIDENCE / AMBIGUOUS.

    Example:
        >>> c = TaskloopConfig()
        >>> t = TargetObs(phrase="cup", point_rb=(0.4, 0, 0.8), confidence=0.6, second_score=0.55, n_candidates=2, frame_id="f", stamp=0.0)
        >>> g = check_target(t, c, now=0.5); g.passed, g.failure_code, g.measured["second_score"]
        (False, 'AMBIGUOUS', 0.55)
        >>> check_target(t.model_copy(update={"second_score": None, "n_candidates": 1}), c, now=0.5).passed
        True
        >>> check_target(t.model_copy(update={"second_score": None}), c, now=9.0).failure_code
        'STALE_TARGET'
    """
    gd, p = GATES["C0_target_fresh"], cfg.perception
    now = time.time() if now is None else now
    thr = {"min_confidence": p.min_confidence, "ambiguity_margin": p.ambiguity_margin, "max_age_s": p.max_age_s}
    if isinstance(obs, NotFound):
        v = Vote(source=gd.deciding_sensor, sensor_kind=gd.sensor_kind, passed=False, value=obs.best_score, note=obs.reason[:120])
        g = decide(gd.gate_id, node_id, attempt, v, measured={"best_score": obs.best_score, "reason": obs.reason, "tried": obs.tried},
                   threshold=thr, failure_code="NOT_FOUND", explanation=obs.reason)  # fmt: skip
        return _log(log, g, phrase=obs.phrase)
    age = obs.age_s(now)
    second, n, merged = distinct_candidates(obs, p.same_object_overlap, p.same_object_margin_m)
    m = {"score": obs.confidence, "second_score": second, "n_candidates": n, "age_s": round(age, 2),
         "point_rb": [round(x, 3) for x in obs.point_rb]}  # fmt: skip
    if merged:
        m["merged_same_object"] = merged
    code = None
    if age > p.max_age_s:
        code = "STALE_TARGET"
    elif obs.confidence < p.min_confidence:
        code = "LOW_CONFIDENCE"
    elif second is not None and obs.confidence - second < p.ambiguity_margin:
        code = "AMBIGUOUS"
    v = Vote(source=gd.deciding_sensor, sensor_kind=gd.sensor_kind, passed=code is None, value=obs.confidence)
    g = decide(gd.gate_id, node_id, attempt, v, measured=m, threshold=thr, failure_code=code,
               explanation=LIKELY_CAUSE[code][0] if code else "")  # fmt: skip
    return _log(log, g, phrase=obs.phrase, frame_id=obs.frame_id)


def check_stance(obs: TargetObs, cfg: TaskloopConfig, node_id: str = "approach", attempt: int = 1, log: GateLog | None = None) -> GateResult:
    """C1 (R5 Being-0): the target inside ``stance`` bands (``robot_base``); code OUTSIDE_STANCE_BAND.

    Example:
        >>> t = TargetObs(phrase="cup", point_rb=(0.8, 0, 0.8), confidence=0.9, frame_id="f", stamp=0.0)
        >>> g = check_stance(t, TaskloopConfig()); g.passed, g.explanation
        (False, 'x 0.8 m outside [0.25, 0.55]')
    """
    gd, s = GATES["C1_stance"], cfg.stance
    bad = stance_check(obs.point_rb, cfg)
    v = Vote(source=gd.deciding_sensor, sensor_kind=gd.sensor_kind, passed=not bad, value=[round(x, 3) for x in obs.point_rb])
    g = decide(gd.gate_id, node_id, attempt, v, measured={"point_rb": [round(x, 3) for x in obs.point_rb]},
               threshold={"band_x_m": s.band_x_m, "band_y_m": s.band_y_m, "band_z_m": s.band_z_m},
               failure_code=None if not bad else "OUTSIDE_STANCE_BAND", explanation="; ".join(bad))  # fmt: skip
    return _log(log, g, phrase=obs.phrase)


def ambiguity_question(obs: TargetObs) -> tuple[str, list[str]]:
    """The ``ask_user`` question and options for an ambiguous target (candidates from ``evidence``). Only used when
    ``autonomy.ask_user`` is switched on: by default the loop disambiguates by sensing and never asks.

    Example:
        >>> t = TargetObs(phrase="cup", point_rb=(0.4, 0.1, 0.8), confidence=0.6, second_score=0.55, n_candidates=2, frame_id="f", stamp=0.0,
        ...               evidence={"candidates": [{"score": 0.6, "point_rb": [0.4, 0.1, 0.8]}, {"score": 0.55, "point_rb": [0.5, -0.3, 0.8]}]})
        >>> q, opts = ambiguity_question(t); q
        "I see 2 possible 'cup' (scores 0.60, 0.55). Which one do you mean?"
        >>> opts
        ['A: 0.40 m ahead, 0.10 m left, 0.80 m high (score 0.60)', 'B: 0.50 m ahead, 0.30 m right, 0.80 m high (score 0.55)', 'none of these']
    """
    cands = obs.evidence.get("candidates") or [{"score": obs.confidence, "point_rb": list(obs.point_rb)}]
    opts = []
    for i, c in enumerate(cands[:4]):
        x, y, z = c["point_rb"]
        opts.append(f"{chr(65 + i)}: {x:.2f} m ahead, {abs(y):.2f} m {'left' if y >= 0 else 'right'}, {z:.2f} m high (score {c['score']:.2f})")
    scores = ", ".join(f"{c['score']:.2f}" for c in cands[:4])
    return f"I see {len(cands)} possible {obs.phrase!r} (scores {scores}). Which one do you mean?", [*opts, "none of these"]


def explain(g: GateResult, tried: list[str]) -> FailureExplanation:
    """R6 REFLECT of a failed perception gate, with the likely cause and next step of its code.

    Example: see the module docstring.
    """
    cause, nxt = LIKELY_CAUSE.get(g.failure_code or "", (g.explanation, ""))
    likely = cause + (f" ({g.explanation})" if g.explanation and g.explanation != cause else "")
    return FailureExplanation.from_gate(g, tried, likely_cause=likely, suggestion=nxt)


class PalmVerifier:
    """C2 pre-grasp gate (R4 HERO + R11 + R13; module docstring). ``state``: a StateReader whose states carry
    ``palm_rb`` (:class:`.state.LowstateReader`); ``perceiver``: re-locates the target.

    Example: see the module docstring.
    """

    def __init__(self, state: Any, perceiver: Any, cfg: TaskloopConfig | None = None, pcfg: PerceiveConfig | None = None,
                 log: GateLog | None = None, clock: Callable[[], float] = time.time) -> None:  # fmt: skip
        self.state, self.perceiver, self.log, self.clock = state, perceiver, log, clock
        self.cfg, self.pcfg = cfg or TaskloopConfig(), pcfg or PerceiveConfig()

    def _base_moved(self, pre: RobotStateObs | None, now: RobotStateObs) -> str:
        """Why the pre-motion target's ``robot_base`` is no longer valid ("" = the base did not move)."""
        vc = self.pcfg.verify
        if pre is None:
            return "no pre-motion state to prove the base did not move"
        d = math.dist(pre.base_pos_w[:2], now.base_pos_w[:2])
        dyaw = abs(math.degrees(math.atan2(math.sin(now.base_yaw_rad - pre.base_yaw_rad), math.cos(now.base_yaw_rad - pre.base_yaw_rad))))
        if d > vc.fallback_max_base_move_m or dyaw > vc.fallback_max_base_yaw_deg:
            return f"base moved {d:.3f} m / {dyaw:.1f} deg since the target's frame"
        return ""

    async def verify(self, hand: Hand, phrase: str | None = None, target: TargetObs | None = None, node_id: str = "reach",
                     attempt: int = 1, secondary: list[Vote] | None = None, standoff_m: float = 0.0,
                     approach_rb: tuple[float, float, float] = (1.0, 0.0, 0.0), pre_state: RobotStateObs | None = None,
                     ) -> tuple[GateResult, VerifyResult | None]:  # fmt: skip
        """Measure the palm, re-perceive ``phrase`` (or fall back to ``target``, see the module docstring), and compare
        it with the palm goal ``centre - standoff_m x approach_rb`` (unit-normalised; default +x of ``robot_base``).
        ``pre_state`` is the state read before the motion (needed for the fallback's base-moved check).

        Example: see the module docstring, and (nothing to compare against):
            >>> import asyncio
            >>> from agentic_humanoids.taskloop.fakes import FakePerceiver, FakeStateReader
            >>> g, r = asyncio.run(PalmVerifier(FakeStateReader(), FakePerceiver()).verify("left", phrase="cup"))
            >>> g.failure_code, g.deciding.passed, r
            ('TARGET_NOT_REPERCEIVED', None, None)
        """
        gd = GATES["C2_pregrasp"]
        thr0 = {"position_m": self.cfg.tolerances.position_m}
        try:
            s = await self.state.read()
        except Exception as ex:  # noqa: BLE001 - no measured palm: the gate cannot pass and nothing is corrected
            why = f"state unavailable: {type(ex).__name__}: {ex}"[:200]
            v = Vote(source=gd.deciding_sensor, sensor_kind=gd.sensor_kind, passed=None, note=why[:120])
            g = decide(gd.gate_id, node_id, attempt, v, secondary, measured={"reason": why}, threshold=thr0,
                       failure_code="STATE_UNAVAILABLE", explanation=why)  # fmt: skip
            return _log(self.log, g, hand=hand, phrase=phrase), None
        palm = s.palm_rb.get(hand)
        thr = {"position_m": self.cfg.tolerances.position_m, "pass_m": self.cfg.hero.pass_m, "ik_max_m": self.cfg.hero.ik_max_m,
               "abort_m": self.cfg.hero.abort_m, "shift_gain": self.cfg.hero.shift_gain}  # fmt: skip
        src, tgt, note, fallback = "", None, "", False
        if phrase and self.pcfg.verify.relocate:
            obs = await self.perceiver.locate_rb(phrase)
            if isinstance(obs, TargetObs) and not obs.is_ambiguous(self.cfg.perception.min_confidence, self.cfg.perception.ambiguity_margin):
                src, tgt = "reperceived", obs.point_rb
            else:
                note = obs.reason if isinstance(obs, NotFound) else "re-perceived target ambiguous"
        if tgt is None and target is not None:
            age = target.age_s(self.clock())
            moved = self._base_moved(pre_state, s)
            if age > self.pcfg.verify.fallback_target_max_age_s:
                note = (note + "; " if note else "") + f"pre-motion target {age:.0f} s old > {self.pcfg.verify.fallback_target_max_age_s:g} s"
            elif moved:
                note = (note + "; " if note else "") + f"pre-motion target unusable: {moved}"
            else:
                src, tgt, fallback = f"pre-motion target ({age:.0f} s old; not re-perceived: {note or 'relocate off'})"[:160], target.point_rb, True
        if palm is None or tgt is None:
            why = "no palm point by FK" if palm is None else f"target not re-perceived: {note}"
            v = Vote(source=gd.deciding_sensor, sensor_kind=gd.sensor_kind, passed=None, note=why[:120])
            g = decide(gd.gate_id, node_id, attempt, v, secondary, measured={"palm_rb": palm, "reason": why}, threshold=thr,
                       failure_code="TARGET_NOT_REPERCEIVED", explanation=why[:200])  # fmt: skip
            return _log(self.log, g, hand=hand, phrase=phrase), None
        an = math.sqrt(sum(a * a for a in approach_rb)) or 1.0
        goal = tuple(c - standoff_m * a / an for c, a in zip(tgt, approach_rb))
        r = verify_palm(palm, goal, hand, self.cfg)  # type: ignore[arg-type]
        rd = lambda v: tuple(round(x, 3) + 0.0 for x in v)  # noqa: E731
        m = {"error_m": round(r.norm_m, 3), "error_rb": rd(r.error_rb), "decision": r.decision, "shift_rb": rd(r.shift_rb),
             "palm_rb": rd(r.palm_rb), "centre_rb": rd(tgt), "goal_rb": rd(goal), "target_rb": rd(r.target_rb),
             "standoff_m": round(standoff_m, 3), "target_source": src, "state_source": s.source}  # fmt: skip
        v = Vote(source=gd.deciding_sensor, sensor_kind=gd.sensor_kind, passed=r.within_tol, value=round(r.norm_m, 4))
        code = None if r.within_tol else f"HERO_{r.decision.upper()}"
        if code == "HERO_PASS":  # inside the HERO pass window but over the gate tolerance (only if they differ)
            code = "HERO_IK_CORRECT"
        if fallback and code is not None:  # a stale target may confirm a pass, never drive ik_correct / regenerate
            g = decide(gd.gate_id, node_id, attempt, v, secondary, measured=m, threshold=thr, failure_code="FALLBACK_TARGET_ONLY",
                       explanation=LIKELY_CAUSE["FALLBACK_TARGET_ONLY"][0])  # fmt: skip
            return _log(self.log, g, hand=hand, phrase=phrase), None
        g = decide(gd.gate_id, node_id, attempt, v, secondary, measured=m, threshold=thr, failure_code=code,
                   explanation="" if code is None else LIKELY_CAUSE.get(code, ("", ""))[0])  # fmt: skip
        return _log(self.log, g, hand=hand, phrase=phrase), r


class LiftCheck(AHModel):
    """C5's visual half (the head camera's re-located object after the lift, R11 geometric vote).

    ``passed``: the object was re-located after the lift, its centre rose at least ``min_rise_m`` above where it was
    seen before the grasp (``rise_m``; works on the floor and on a table: the reference is the object's own pre-grasp
    height in robot_base, z up from the foot soles), and - when the palm point is known - it is at most
    ``max_palm_dist_m`` from the palm (it rose WITH the hand, not something else). ``bottom_m`` is the object's lowest
    point (centre z - half its height), its clearance above the floor. ``code``: None / ``LIFT_NOT_SEEN`` /
    ``NOT_LIFTED`` / ``NOT_IN_HAND``.

    Example: see :func:`check_lift`.
    """

    passed: bool
    code: str | None = None
    rise_m: float | None = None
    bottom_m: float | None = None
    palm_dist_m: float | None = None
    note: str = ""

    def measured(self) -> dict[str, Any]:
        """The numbers for the gate log (rounded to 1 mm).

        Example:
            >>> LiftCheck(passed=True, rise_m=0.0812, bottom_m=0.054).measured()
            {'rise_m': 0.081, 'bottom_m': 0.054}
        """
        return {k: round(v, 3) for k, v in (("rise_m", self.rise_m), ("bottom_m", self.bottom_m), ("palm_dist_m", self.palm_dist_m))
                if v is not None}


def check_lift(before: TargetObs, after: TargetObs | NotFound | None, min_rise_m: float, max_palm_dist_m: float | None = None,
               palm_rb: tuple[float, float, float] | None = None) -> LiftCheck:  # fmt: skip
    """Did the head camera see the object leave its support with the hand? (C5 secondary geometric vote; the finger
    force sustained over the lift is the deciding tactile vote, ``steps.Steps``.) Never guesses: an object not
    re-located is ``LIFT_NOT_SEEN`` (a fail).

    Example:
        >>> b = TargetObs(phrase="box", point_rb=(0.40, -0.15, 0.028), extents_m=(0.055, 0.055, 0.055), confidence=0.8, frame_id="a", stamp=0)
        >>> a = b.model_copy(update={"point_rb": (0.30, -0.17, 0.62), "frame_id": "b"})
        >>> r = check_lift(b, a, 0.05, 0.15, palm_rb=(0.30, -0.17, 0.66)); r.passed, r.measured()
        (True, {'rise_m': 0.592, 'bottom_m': 0.593, 'palm_dist_m': 0.04})
        >>> check_lift(b, b.model_copy(update={"point_rb": (0.40, -0.15, 0.04)}), 0.05).code
        'NOT_LIFTED'
        >>> check_lift(b, NotFound(phrase="box", reason="hand hides it"), 0.05).code
        'LIFT_NOT_SEEN'
        >>> check_lift(b, a, 0.05, 0.15, palm_rb=(0.30, 0.20, 0.62)).code
        'NOT_IN_HAND'
    """
    if not isinstance(after, TargetObs):
        why = after.reason if isinstance(after, NotFound) else "no re-locate"
        return LiftCheck(passed=False, code="LIFT_NOT_SEEN", note=f"'{before.phrase}' not re-located after the lift ({why}): not confirmed")
    rise = after.point_rb[2] - before.point_rb[2]
    h = (after.extents_m or before.extents_m or (0.0, 0.0, 0.0))[2]
    bottom = after.point_rb[2] - h / 2.0
    pd = math.dist(after.point_rb, palm_rb) if palm_rb is not None else None
    if rise < min_rise_m:
        return LiftCheck(passed=False, code="NOT_LIFTED", rise_m=rise, bottom_m=bottom, palm_dist_m=pd,
                         note=f"rose {rise * 100:.1f} cm < {min_rise_m * 100:.1f} cm: still on its support (slipped or not held)")
    if pd is not None and max_palm_dist_m is not None and pd > max_palm_dist_m:
        return LiftCheck(passed=False, code="NOT_IN_HAND", rise_m=rise, bottom_m=bottom, palm_dist_m=pd,
                         note=f"re-located {pd * 100:.1f} cm from the palm > {max_palm_dist_m * 100:.1f} cm: not the held object")
    return LiftCheck(passed=True, rise_m=rise, bottom_m=bottom, palm_dist_m=pd,
                     note=f"rose {rise * 100:.1f} cm, bottom {bottom * 100:.1f} cm above the floor")
