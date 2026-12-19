"""What each catalogue tool does inside the task loop: perceive (+ explore), feasibility, generate, approve + stream,
verify, correct; every gate verdict decided by the cheapest correct sensor and logged.

One :class:`Steps` object per task holds the task's world state (located targets and whether they are fresh, hand
occupancy, explore history and budget, the last reach per hand) and runs one tool call at a time for
:class:`~agentic_humanoids.taskloop.loop.TaskLoop`, returning a :class:`StepResult`. Patterns built in:

* R2 BT / GaP authored local recovery, without Claude: locate step 0 retries (lower threshold, colour method);
  re-locate a stale target before a targeted motion; the C2 verify -> correct loop below.
* R4 HERO: after a reach, palm by FK on the measured joints (+ Inspire palm offset, the StateReader's ``palm_rb``) vs
  the RE-PERCEIVED target's pre-grasp point (target minus the standoff along robot_base +x): < ``hero.pass_m`` pass;
  < ``hero.ik_max_m`` our own IK correction (``MotionGenerator.ik_correct``, goal shifted by ``-shift_gain x error``);
  <= ``hero.abort_m`` regenerate DreamControl with the shifted goal; above: fail -> re-approach (recovery / Claude).
* R5 Being-0: a reach whose target is outside the stance band fails C1 before generating, with a suggested walk.
* R6 REFLECT: every failure carries a :class:`FailureExplanation` (gate, measured vs threshold, tried, likely cause).
* R7 Text2Motion / AutoTAMP: ``MotionGenerator.feasibility`` before every generation.
* R8 DoReMi / Code-as-Monitor: the Monitor runs inside the Executor; a breach (the Executor soft-stops) becomes a
  ``motion_done`` failure ``MONITOR_<KIND>`` for Claude, or a SAFETY STOP (``StepResult.stop == "safety"``, the run
  ends) when the robot cannot continue from it: the soft stop was the controller's exit
  (``safety.soft_stop_ends_run``), the IMU says the robot fell (``safety.fall_tilt_deg``), or
  ``safety.max_executor_errors`` motions in a row could not be sent (controller fault).
* R9 self-verification (KnowNo's doubt, resolved by SENSING, never by asking): detections of the same physical
  object are merged (3D box overlap, ``perceive.verify.distinct_candidates``); two DISTINCT candidates within the
  margin, a low score or a detector / Claude-vision disagreement are settled by code (:meth:`Steps._settle`: a
  second look on a fresh frame, then the Claude-vision locate whose box must coincide with one detector candidate);
  still unresolved = C0 fails ``AMBIGUOUS`` / ``LOW_CONFIDENCE`` and the plan's recovery makes a bounded explore move
  (another viewpoint). After a reach the re-perceived object is the candidate within ``perception.track_radius_m``
  of where it was; a doubtful re-perception may only confirm a pass, never drive a correction.
* R11 verifier rule: C3 / C4 / C5 / C8 decided by Inspire finger force, C0 / C1 / C2 / C7 by geometry.
* R12: :class:`~agentic_humanoids.taskloop.gates.RetryGuard` before every generated motion (identical retry
  refused, per-gate cap; identical failures / a spent gate budget set ``StepResult.replan``: Claude must change the
  plan); explore moves are bounded by the explore caps instead (each move changes the viewpoint, so a repeated move
  is progress, not an identical retry).
* R13: every verdict goes to the gate log (``GateLog``) and to a ``detector_status`` card.

Example (scripted fakes: a reach 5 cm short is corrected once by IK and then passes):
    >>> import asyncio
    >>> from agentic_humanoids.taskloop import fakes
    >>> from agentic_humanoids.taskloop.interfaces import TargetObs, RobotStateObs
    >>> t = TargetObs(phrase="cup", point_rb=(0.42, -0.1, 0.8), extents_m=(0.07, 0.07, 0.12), confidence=0.9, frame_id="f", stamp=0)
    >>> ex = fakes.FakeExecutor()
    >>> class S:
    ...     async def read(self):
    ...         x = 0.305 if len(ex.calls) < 2 else 0.352      # palm by FK: short after the reach, close after the IK fix
    ...         return RobotStateObs(stamp=0, q=[0.0] * 29, palm_rb={"right": (x, -0.1, 0.8)})
    >>> st = Steps(fakes.FakePerceiver({"cup": [t]}), S(), fakes.FakeMotionGenerator(), ex, fakes.FakeHandActuator())
    >>> node = SubtaskNode(id="reach", tool="dc_motion", gate="C2_pregrasp")
    >>> r = asyncio.run(st.dc_motion(None, node, {"text": "reach the cup", "kind": "reach", "object": "cup", "hand": "right"}))
    >>> r.ok, r.text[:40], [c["tool"] for c in st.d.generator.calls]
    (True, 'palm 0.3 cm from the pre-grasp point of ', ['feasibility', 'generate', 'ik_correct'])
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.interfaces import (GATES, DCMotionSpec, ExecutionResult, ExploreMove, ExploreStep,
                                                   FailureExplanation, GateLog, GateResult, GeneratedMotion, HandCommand,
                                                   LocationHypothesis, NotFound, RetryGuard, SubtaskNode, TargetObs, Vec3,
                                                   VerifyResult, Vote, WalkSpec, decide, stance_check, standoff_m,
                                                   verify_palm)  # fmt: skip
from agentic_humanoids.taskloop.loop_config import LoopConfig
from agentic_humanoids.taskloop.loop_events import LoopEvents

log = logging.getLogger(__name__)

__all__ = ["Steps", "StepResult", "Deps", "pregrasp_point", "suggest_walk", "default_grasp_planner", "pick_stance", "plan_numbers"]


@dataclass
class Deps:
    """The Protocol implementations one task runs on (fakes in tests, live tracks on the robot).

    Example:
        >>> from agentic_humanoids.taskloop import fakes
        >>> Deps(fakes.FakePerceiver(), fakes.FakeStateReader(), fakes.FakeMotionGenerator(), fakes.FakeExecutor(),
        ...      fakes.FakeHandActuator()).monitor is None
        True
    """

    perceiver: Any
    state: Any
    generator: Any
    executor: Any
    hands: Any
    monitor: Any = None


@dataclass
class StepResult:
    """One tool call's outcome for the loop: ok, a short text for Claude (R3), the deciding gate verdict, the R6
    explanation of a failure, ``stop`` (``"rejected"``: the user rejected a motion card; ``"safety"``: a state the
    robot cannot continue from; either ends the run), ``replan`` (R12: the local retries of this step are over, the
    loop demands a changed plan from Claude; never a question to the user), ``skipped`` (the node's postcondition
    already held: nothing done).

    Example:
        >>> StepResult(ok=False, text="x", stop="rejected").stop
        'rejected'
    """

    ok: bool
    text: str
    gate: GateResult | None = None
    failure: FailureExplanation | None = None
    stop: str | None = None
    replan: bool = False
    skipped: bool = False
    motions: int = 0


@dataclass
class _Reach:
    spec: DCMotionSpec
    motion: GeneratedMotion
    phrase: str
    standoff: float
    #: a pick's palm goal from a RE-PERCEIVED object: ``t -> (spec target, palm goal)`` (the re-planned grasp point);
    #: None = the reach's pre-grasp point (target minus standoff along the approach)
    goal_of: Callable[[TargetObs], tuple[Vec3, Vec3]] | None = None


@dataclass
class _Flow:
    """Mutable per-call bookkeeping (which gate attempt we are on)."""

    attempts: dict[tuple[str, str], int] = field(default_factory=dict)


def pregrasp_point(target_rb: Vec3, standoff: float | None, approach: Vec3 = (1.0, 0.0, 0.0)) -> Vec3:
    """The point the palm should reach: the target minus the standoff along the approach (unit vector; default
    robot_base +x; a reach's own approach is in its ``meta.json`` ``approach``, e.g. downward for a top grasp).

    Example:
        >>> pregrasp_point((0.42, -0.1, 0.8), 0.065), pregrasp_point((0.42, -0.1, 0.8), 0.05, (0.0, 0.0, -1.0))
        ((0.355, -0.1, 0.8), (0.42, -0.1, 0.85))
    """
    s = standoff or 0.0
    n = math.sqrt(sum(a * a for a in approach)) or 1.0
    return tuple(round(t - s * a / n, 6) + 0.0 for t, a in zip(target_rb, approach))  # type: ignore[return-value]


def _approach_of(motion: Any) -> Vec3:
    """The approach direction a generated reach used (``meta.json`` ``approach``), else robot_base +x.

    Example:
        >>> _approach_of(None)
        (1.0, 0.0, 0.0)
    """
    try:
        a = json.loads(Path(motion.meta_path).read_text()).get("approach")
        return (float(a[0]), float(a[1]), float(a[2])) if a else (1.0, 0.0, 0.0)
    except (AttributeError, TypeError, OSError, ValueError, IndexError):
        return (1.0, 0.0, 0.0)


def suggest_walk(target_rb: Vec3, cfg: TaskloopConfig, margin_m: float) -> tuple[float, float]:
    """A corrective walk ``(dx, dy)`` that brings ``target_rb`` inside the stance band (``margin_m`` inside it).

    Example:
        >>> suggest_walk((0.9, 0.0, 0.8), TaskloopConfig(), 0.05)
        (0.4, 0.0)
    """
    out = []
    for v, (lo, hi) in zip(target_rb[:2], (cfg.stance.band_x_m, cfg.stance.band_y_m)):
        out.append(round(v - (hi - margin_m), 3) if v > hi else round(v - (lo + margin_m), 3) if v < lo else 0.0)
    return out[0], out[1]


def default_grasp_planner() -> Callable[..., Any]:
    """The grasp track's planner as ``planner(target, hand=None) -> GraspPlan``: the perceived ``TargetObs`` becomes
    the planner's box (``grasp_plan.box_target_from_obs``: centre, extents, yaw when perception gives it, support =
    the height under the box), planned with the MEASURED Inspire hand model (``grasp_plan.hand_model()``) and
    ``configs/taskloop_grasp.yaml`` (``GraspPlanConfig.from_yaml()``); ``hand`` pins the hand (None: the planner
    picks the hand on the box's side). Imported lazily: a build without the grasp track raises ``ImportError`` at the
    first ``grasp_plan`` call (a ``GRASP_PLAN_ERROR`` failure, never an assumed grasp).

    Example:
        >>> callable(default_grasp_planner) and default_grasp_planner.__name__
        'default_grasp_planner'
    """
    from agentic_humanoids.taskloop import grasp_plan as gp  # type: ignore[attr-defined]

    hm = gp.hand_model()
    gc = gp.GraspPlanConfig.from_yaml()

    def plan(target: TargetObs, hand: str | None = None) -> Any:
        return gp.plan_grasp(gp.box_target_from_obs(target), hm, gc, hand=hand)

    return plan


def plan_numbers(plan: Any) -> dict[str, Any]:
    """The numbers of a ``GraspPlan`` for the UI / gate log (duck-typed: any object with the plan's fields).

    Example:
        >>> from types import SimpleNamespace as N
        >>> plan_numbers(N(feasible=True, hand="right", grasp_type="top", approach="top", grasp_point_rb=(0.4, -0.15, 0.05),
        ...                palm_yaw_rad=0.5, standoff_m=0.03, aperture_needed_m=0.065, aperture_max_m=0.09,
        ...                expected_contacts=["thumb", "index"]))["palm_yaw_deg"]
        28.6
    """
    g = lambda k: getattr(plan, k, None)  # noqa: E731
    gp = g("grasp_point_rb")
    yaw = g("palm_yaw_rad")
    return {"feasible": bool(g("feasible")), "hand": g("hand"), "grasp_type": g("grasp_type"), "approach": g("approach"),
            "grasp_point_rb": [round(float(x), 4) for x in gp] if gp is not None else None,
            "palm_yaw_deg": round(math.degrees(float(yaw)), 1) if yaw is not None else None, "standoff_m": g("standoff_m"),
            "aperture_needed_m": g("aperture_needed_m"), "aperture_max_m": g("aperture_max_m"),
            "expected_contacts": list(g("expected_contacts") or [])}  # fmt: skip


def palm_goal_rb(plan: Any, grasp_point: Vec3, palm_offset: Vec3 | None) -> Vec3:
    """Where the Inspire PALM CENTRE is when the plan's hand point (its measured pinch centre) sits on ``grasp_point``:
    ``grasp_point + R palm_offset - (plan.grasp_point_rb - plan.wrist_pos_rb)`` with ``R`` = the planned wrist
    orientation (``wrist_rot_rb``, columns = wrist axes in robot_base) and ``palm_offset`` = the palm centre in the
    wrist frame. C2 measures the palm centre by FK, and a planned grasp puts the PINCH CENTRE (several cm from the palm
    centre) on the grasp point, so the palm is compared with this point, never with the grasp point itself. A plan
    without a wrist pose (or no palm offset): the grasp point (the palm centre is the hand point).

    Example (the reach track's side pinch: fingers forward, palm y to the right; pinch centre 5.7 cm from the palm centre):
        >>> from types import SimpleNamespace as N
        >>> plan = N(grasp_point_rb=(0.45, -0.12, 0.33), wrist_pos_rb=(0.2547, -0.0714, 0.358),
        ...          wrist_rot_rb=[[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        >>> g = palm_goal_rb(plan, (0.45, -0.12, 0.33), (0.1611, 0.012296, 0.000368)); [round(x, 4) for x in g]
        [0.4158, -0.0837, 0.3576]
        >>> round(math.dist(g, (0.45, -0.12, 0.33)), 3), palm_goal_rb(N(), (0.4, 0.0, 0.3), None)
        (0.057, (0.4, 0.0, 0.3))
    """
    R, wp, gp = getattr(plan, "wrist_rot_rb", None), getattr(plan, "wrist_pos_rb", None), getattr(plan, "grasp_point_rb", None)
    if R is None or wp is None or gp is None or palm_offset is None:
        return grasp_point
    rp = [sum(float(R[i][j]) * float(palm_offset[j]) for j in range(3)) for i in range(3)]
    return tuple(float(grasp_point[i]) + rp[i] - (float(gp[i]) - float(wp[i])) for i in range(3))  # type: ignore[return-value]


def pick_stance(aim_rb: Vec3, stance_for: str, hand: str, lcfg: LoopConfig) -> tuple[bool, tuple[float, float], float, tuple[float, float]]:
    """C1 for a pick: is the grasp point ``aim_rb`` within ``pick.stance_tol_m`` (planar) of where the reach kind
    ``stance_for`` needs it for ``hand`` (``pick.stance_rb``)? Returns ``(ok, (x, y) wanted, distance, walk (dx, dy))``.

    Example:
        >>> pick_stance((1.6, -0.1, 0.03), "ground_reach", "right", LoopConfig())
        (False, (0.35, -0.15), 1.251, (1.25, 0.05))
        >>> pick_stance((0.40, -0.12, 0.03), "ground_reach", "right", LoopConfig())[0]
        True
    """
    pc = lcfg.pick
    want = tuple(pc.stance_rb.get(stance_for, pc.stance_rb["reach"])[hand])
    dx, dy = aim_rb[0] - want[0], aim_rb[1] - want[1]
    d = math.hypot(dx, dy)
    return d <= pc.stance_tol_m, (float(want[0]), float(want[1])), round(d, 3), (round(dx, 3), round(dy, 3))


def _k(phrase: str) -> str:
    return phrase.strip().lower()


def _cm(v: Vec3) -> str:
    return "(" + ", ".join(f"{x * 100:+.1f}" for x in v) + ") cm"


def _p(v: Vec3) -> str:
    return "(" + ", ".join(f"{x:.2f}" for x in v) + ")"


class Steps:
    """Runs the catalogue tools for one task (see the module docstring). ``wall`` is the clock of ``TargetObs.stamp``
    (freshness); ``gate_log`` the R13 log; ``guard`` the task's R12 retry guard.

    Example: see the module docstring.
    """

    def __init__(self, perceiver: Any, state: Any, generator: Any, executor: Any, hands: Any, monitor: Any = None, *,
                 cfg: TaskloopConfig | None = None, lcfg: LoopConfig | None = None, events: LoopEvents | None = None,
                 gate_log: GateLog | None = None, guard: RetryGuard | None = None, wall: Callable[[], float] = time.time,
                 task: str = "", lidar: Any = None, grasp_planner: Callable[..., Any] | None = None) -> None:  # fmt: skip
        self.d = Deps(perceiver, state, generator, executor, hands, monitor)
        self._grasp_planner = grasp_planner  # (target, hand=None) -> GraspPlan (default: default_grasp_planner(), on first use)
        self.grasp: dict[str, Any] = {}  # object -> its last feasible GraspPlan
        self.grasp_hand: dict[str, str] = {}  # object -> the hand its plan is pinned to (re-plans on fresh views keep it)
        self.grasp_frame: dict[str, str] = {}  # object -> frame_id of the view the plan was made from
        self.pick_ref: dict[str, TargetObs] = {}  # object -> where it was seen before the reach (C5: did it rise?)
        self.pick_retries: dict[str, int] = {}  # object -> grasp misses so far (R12: each retry changes the grasp)
        self.crouched: dict[str, bool] = {"left": False, "right": False}  # hand -> after a ground_reach, before a rise
        self.lidar = lidar  # taskloop.lidar.LidarCorridor (real runs): a walk's measured displacement; None = not read
        self.cfg, self.lcfg = cfg or TaskloopConfig(), lcfg or LoopConfig()
        self.ev = events or LoopEvents()
        self.gate_log = gate_log or GateLog(Path(tempfile.mkdtemp()) / self.cfg.logging.gate_log)
        self.guard = guard or RetryGuard(self.cfg)
        self.wall, self.task = wall, task
        self.graph_version = 0
        self.targets: dict[str, TargetObs] = {}
        self.fresh: set[str] = set()
        self.frames: dict[str, str | None] = {}
        self.explore_steps: dict[str, list[ExploreStep]] = {}
        self.explore_disp: dict[str, float] = {}
        self.holding: dict[str, bool] = {"left": False, "right": False}
        self.reach: dict[str, _Reach] = {}
        self.place_goal: dict[str, Vec3] = {}
        self.last_spec: dict[str, DCMotionSpec] = {}
        self.tried: dict[str, list[str]] = {}
        self.n_motions = 0
        self.last_motion_text = ""
        self.strategy = 1  # the strategy the verdicts belong to (gate log); the loop bumps it at a strategy reset
        self.exec_errors = 0  # motions in a row the executor could not send (safety.max_executor_errors)
        self._palm_offsets: dict[str, Vec3] | None = None  # hand -> palm centre in its wrist frame (lazy)
        self._f = _Flow()

    def new_strategy(self, guard: RetryGuard, strategy: int) -> None:
        """A strategy reset (the loop, after a spent budget): forget everything PERCEIVED and PLANNED (targets, grasp
        plans, explore history and budgets, reach contexts, what was tried, the pick-retry counts) so the new
        strategy starts from a fresh look; the PHYSICAL state (what the hands hold, crouched, the motion count) stays.

        Example:
            >>> st = Steps(None, None, None, None, None); st.holding["right"] = True; st.tried["reach"] = ["x"]
            >>> st.new_strategy(RetryGuard(TaskloopConfig()), 2); st.tried, st.holding["right"], st.strategy
            ({}, True, 2)
        """
        self.guard, self.strategy = guard, strategy
        for d in (self.targets, self.frames, self.grasp, self.grasp_hand, self.grasp_frame, self.pick_ref, self.pick_retries,
                  self.explore_steps, self.explore_disp, self.reach, self.place_goal, self.last_spec, self.tried):  # fmt: skip
            d.clear()
        self.fresh.clear()
        self._f = _Flow()

    # ------------------------------------------------------------------ shared helpers
    def scene(self) -> dict[str, str]:
        """Short text per known object (R3 scene state).

        Example:
            >>> Steps(None, None, None, None, None).scene()
            {}
        """
        out = {}
        for k, t in self.targets.items():
            out[k] = (f"{_p(t.point_rb)} m, score {t.confidence:.2f} (C0 PASS: min {self.cfg.perception.min_confidence:g}), "
                      f"{'fresh' if k in self.fresh else 'stale (robot moved): re-located automatically when needed'}")  # fmt: skip
        held = [h for h, v in self.holding.items() if v]
        if held:
            out["hands"] = "holding: " + ", ".join(held)
        low = [h for h, v in self.crouched.items() if v]
        if low:
            out["posture"] = "crouched after a ground reach (" + ", ".join(low) + " hand down): code stands up before any walk / new reach"
        return out

    def _moved(self) -> None:
        self.fresh.clear()
        self.n_motions += 1

    def _attempt(self, node_id: str, gate_id: str) -> int:
        k = (node_id, gate_id)
        self._f.attempts[k] = self._f.attempts.get(k, 0) + 1
        return self._f.attempts[k]

    def _verdict(self, cid: str | None, gate_id: str, node_id: str, passed: bool | None, *, value: Any = None,
                 measured: dict[str, Any] | None = None, threshold: dict[str, Any] | None = None, code: str | None = None,
                 note: str = "", secondary: list[Vote] | None = None, source: str | None = None,
                 override_code: str | None = None) -> GateResult:  # fmt: skip
        gd = GATES.get(gate_id)
        vote = Vote(source=source or (gd.deciding_sensor if gd else "task_loop"), sensor_kind=gd.sensor_kind if gd else "geometric",
                    passed=passed, value=value, note=note)  # fmt: skip
        g = decide(gate_id, node_id, self._attempt(node_id, gate_id), vote, secondary, measured, threshold,
                   override_code if passed else (code or "GATE_FAILED"), note)  # fmt: skip
        self.gate_log.write(g, task=self.task, graph_version=self.graph_version, strategy=self.strategy)
        self.ev.gate(cid, g)
        return g

    def _fail(self, g: GateResult, text: str, likely: str = "", suggestion: str = "", **kw: Any) -> StepResult:
        f = FailureExplanation.from_gate(g, list(self.tried.get(g.node_id, [])), likely, suggestion)
        return StepResult(ok=False, text=text, gate=g, failure=f, **kw)

    def _refused(self, cid: str | None, node_id: str, gate_id: str, code: str, text: str, measured: dict[str, Any] | None = None,
                 threshold: dict[str, Any] | None = None, suggestion: str = "", replan: bool = False) -> StepResult:  # fmt: skip
        g = self._verdict(cid, gate_id, node_id, False, measured=measured or {}, threshold=threshold or {}, code=code,
                          source="task_loop_limits", note=text)  # fmt: skip
        return self._fail(g, text, text, suggestion, replan=replan)

    def _guard_refusal(self, cid: str | None, node_id: str, gate_id: str, reason: str) -> StepResult:
        """An R12 refusal as a failure for Claude. An identical retry: change the request. Identical failures, a spent
        gate budget or the strategy clock: the local retries are over (``replan``: Claude must change the plan)."""
        if reason.startswith("identical retry"):
            code, replan, sug = "IDENTICAL_RETRY", False, "change something (re-locate, another stance, hand, grasp type or standoff)"
        elif "identical failures" in reason:
            code, replan, sug = "IDENTICAL_FAILURES", True, "the same failure repeats: send a new plan_graph that does this step differently"
        elif "wall clock" in reason:
            code, replan, sug = "STRATEGY_CLOCK", True, "this strategy's time is spent: a new strategy starts from a fresh look"
        else:
            code, replan, sug = "GATE_BUDGET_SPENT", True, "this gate's tries are spent: send a new plan_graph with a different approach"
        self.ev.note(0, f"retry refused on {node_id}/{gate_id}: {reason}")
        return self._refused(cid, node_id, gate_id, code, f"refused: {reason}", suggestion=sug, replan=replan)

    # ------------------------------------------------------------------ perception
    async def _locate_once(self, cid: str | None, phrase: str, method: str | None = None, depth_source: str | None = None,
                           min_score: float | None = None) -> TargetObs | NotFound:  # fmt: skip
        r = await self.d.perceiver.locate_rb(phrase, method=method, depth_source=depth_source, min_score=min_score)
        if isinstance(r, NotFound):
            self.frames[_k(phrase)] = r.frame_id or self.frames.get(_k(phrase))
        else:
            self.frames[_k(phrase)] = r.frame_id
        return r

    async def _locate_retries(self, cid: str | None, tool: str, phrase: str, method: str | None = None,
                              depth_source: str | None = None, min_score: float | None = None) -> tuple[TargetObs | NotFound, list[str]]:  # fmt: skip
        """Explore step 0 (R2, no motion): the frame as asked, then a lower threshold, then the retry methods; last, the
        VLM fallback (``perception.vlm_fallback`` and ``claude`` in ``explore.retry_methods``): when the detector found
        nothing, or only a candidate below ``min_confidence``, ONE Claude box call (``method="claude"``) on a fresh
        frame. Claude's result replaces the detector's unless Claude saw nothing while the detector had a (weak)
        candidate. An explicit ``method="claude"`` is one call, no retries."""
        p, e = self.cfg.perception, self.cfg.explore
        tried = [f"{method or 'detect'}@{min_score if min_score is not None else p.min_confidence:g}"]
        self.ev.stage(cid, tool, "perceive", "running", f"head camera: locate '{phrase}'" + (" (Claude's box)" if method == "claude" else ""))
        r = await self._locate_once(cid, phrase, method, depth_source, min_score)
        if isinstance(r, NotFound) and method != "claude":
            low = round((min_score if min_score is not None else p.min_confidence) * e.retry_score_scale, 4)
            tried.append(f"{method or 'detect'}@{low:g}")
            r = await self._locate_once(cid, phrase, method, depth_source, low)
            for m in e.retry_methods:
                if not isinstance(r, NotFound) or m == method or m == "claude":  # claude: the VLM fallback below
                    continue
                tried.append(f"{m}@{low:g}")
                r = await self._locate_once(cid, phrase, m, depth_source, low)
        if (p.vlm_fallback and "claude" in e.retry_methods and method != "claude"
                and (isinstance(r, NotFound) or r.confidence < p.min_confidence)):  # fmt: skip
            tried.append("claude")
            weak = "found nothing" if isinstance(r, NotFound) else f"best candidate {r.confidence:.2f} < {p.min_confidence:g}"
            self.ev.stage(cid, tool, "perceive", "running", f"detector {weak}: asking Claude for a box of '{phrase}' on the frame")
            c = await self._locate_once(cid, phrase, "claude", depth_source)
            if isinstance(c, TargetObs):
                r = c
            elif isinstance(r, NotFound):
                r = c.model_copy(update={"reason": f"{c.reason}; detector: {r.reason}"[:400], "tried": tried})
            else:  # Claude saw nothing, the detector had a weak candidate: keep it (C0 fails LOW_CONFIDENCE: explore closer)
                r.evidence["claude_not_found"] = c.reason[:200]
        if isinstance(r, NotFound):
            self.ev.not_found(cid, tool, r)
            self.ev.stage(cid, tool, "localize", "failed", f"'{phrase}' not found ({r.reason}); tried {', '.join(tried)}",
                          numbers={"best_score": r.best_score})  # fmt: skip
        else:
            stance = not stance_check(r.point_rb, self.cfg)
            self.ev.perception(cid, tool, r, stance)
            self.ev.stage(cid, tool, "localize", "ok", f"'{phrase}' at {_p(r.point_rb)} m (robot_base) by {r.method}, conf {r.confidence:.2f}"
                          + (f", second {r.second_score:.2f}" if r.second_score is not None else "") + f", {r.n_candidates} candidate(s)",
                          numbers={"confidence": r.confidence, "second_score": r.second_score, "n_candidates": r.n_candidates})  # fmt: skip
        return r, tried

    def _doubt(self, r: TargetObs) -> tuple[str | None, float | None, int, int]:
        """R9: is the located target doubtful? ``(code or None, distinct runner-up score, distinct candidates,
        duplicate detections merged)`` after merging detections of the same physical object."""
        from agentic_humanoids.taskloop.perceive.verify import distinct_candidates

        p = self.cfg.perception
        second, n, merged = distinct_candidates(r, p.same_object_overlap, p.same_object_margin_m)
        code = None
        if r.confidence < p.min_confidence:
            code = "LOW_CONFIDENCE"
        elif (second is not None and r.confidence - second < p.ambiguity_margin) or (r.evidence or {}).get("vlm_disagree"):
            code = "AMBIGUOUS"
        return code, second, n, merged

    async def _settle(self, cid: str | None, tool: str, phrase: str, r: TargetObs, tried: list[str]) -> tuple[TargetObs, str | None]:
        """R9 self-verification: settle a doubtful detection by SENSING (``perception.disambiguate``), never by asking
        and never by guessing. ``fresh_frame``: locate once more on a new frame (the detector); a result without doubt
        is taken. ``claude``: the Claude-vision locate on a new frame; its object is taken only when it coincides in 3D
        with one candidate of the doubtful detection (two sensors agree on that candidate) or, with no candidate
        geometry to compare, when its box agrees with the detector's best box (``vlm_disagree`` false). A detector /
        Claude-vision DISAGREEMENT is settled only by a second Claude look that agrees with the detector (the
        detector alone would just repeat its side). Returns ``(target, how it was settled or None)``; None = still
        doubtful (C0 fails, the plan's recovery changes the viewpoint)."""
        from agentic_humanoids.taskloop.perceive.verify import same_object

        p = self.cfg.perception
        code, second, _, _ = self._doubt(r)
        if code is None:
            return r, None
        disagree = code == "AMBIGUOUS" and not (second is not None and r.confidence - second < p.ambiguity_margin)
        cands = [c for c in (r.evidence or {}).get("candidates") or [] if isinstance(c, dict)]
        for how in p.disambiguate:
            if how == "fresh_frame" and not disagree:
                tried.append("second look")
                self.ev.stage(cid, tool, "perceive", "running", f"'{phrase}' {code.lower().replace('_', ' ')}: looking again on a fresh frame")
                r2 = await self._locate_once(cid, phrase)
                if isinstance(r2, TargetObs):
                    if self._doubt(r2)[0] is None:
                        return r2, "a second look on a fresh frame"
                    r, cands = r2, [c for c in (r2.evidence or {}).get("candidates") or [] if isinstance(c, dict)]
            elif how == "claude" and (disagree or "claude" not in tried):
                tried.append("claude (second look)" if disagree else "claude")
                self.ev.stage(cid, tool, "perceive", "running", f"'{phrase}' still {code.lower().replace('_', ' ')}: Claude vision picks "
                              "the object on a fresh frame; its box must coincide with a detector candidate")  # fmt: skip
                c = await self._locate_once(cid, phrase, "claude")
                if not isinstance(c, TargetObs) or c.confidence < p.min_confidence:
                    continue
                if disagree:
                    if (c.evidence or {}).get("vlm_disagree") is False:
                        return c, "a second Claude-vision look that agrees with the detector"
                    continue
                me = {"point_rb": list(c.point_rb), "extents_m": list(c.extents_m) if c.extents_m else None}
                hit = next((k for k in cands if same_object(k, me, p.same_object_overlap, p.same_object_margin_m)), None)
                agree = (c.evidence or {}).get("vlm_disagree") is False
                if hit is not None or (agree and not any(k.get("extents_m") for k in cands)):
                    c = c.model_copy(update={"second_score": None, "n_candidates": 1,
                                             "evidence": {**c.evidence, "vlm_disagree": False, "detector_candidates": len(cands) or r.n_candidates}})  # fmt: skip
                    return c, "Claude vision (its box coincides with one detector candidate)"
        return r, None

    async def _c0(self, cid: str | None, node_id: str, gate_id: str, phrase: str, r: TargetObs | NotFound, tried: list[str],
                  tool: str = "locate") -> StepResult:  # fmt: skip
        """C0 / explore_found verdict of a locate result (R9: duplicates of one object merged, doubt settled by
        sensing in :meth:`_settle`); a good target is stored as fresh."""
        p = self.cfg.perception
        thr = {"min_confidence": p.min_confidence, "ambiguity_margin": p.ambiguity_margin}
        if isinstance(r, NotFound):
            g = self._verdict(cid, gate_id, node_id, False, value=r.best_score, measured={"best_score": r.best_score, "tried": "/".join(tried)},
                              threshold=thr, code="NOT_FOUND", note=r.reason)  # fmt: skip
            return self._fail(g, f"'{phrase}' not found ({r.reason})", "not in the head camera's view",
                              "explore: rank where it most likely is and make one small bounded move")  # fmt: skip
        r, how = await self._settle(cid, tool, phrase, r, tried)
        code, second, n, merged = self._doubt(r)
        ev = r.evidence or {}
        measured: dict[str, Any] = {"confidence": round(r.confidence, 3), "second_score": second, "n_candidates": n, "method": r.method}
        if merged:
            measured["merged_same_object"] = merged
        if how:
            measured["resolved_by"] = how
        if code is not None:
            low = code == "LOW_CONFIDENCE"
            if ev.get("vlm_iou") is not None:
                measured["vlm_iou"] = ev["vlm_iou"]
            measured["tried"] = "/".join(tried)
            g = self._verdict(cid, gate_id, node_id, False, value=r.confidence, measured=measured,
                              threshold=thr | ({"vlm_disagree_iou": p.vlm_disagree_iou} if ev.get("vlm_disagree") else {}), code=code)  # fmt: skip
            claude = ev.get("claude") or {}
            if low:
                why = f"best score {r.confidence:.2f} below {p.min_confidence:g}" + (
                    f" (Claude: {claude.get('confidence')}: {claude.get('reason', '')})"[:200] if claude else "")
            elif ev.get("vlm_disagree"):
                why = (f"Claude's box and the detector's best box (score {ev.get('detector_score')}) disagree: IoU "
                       f"{ev.get('vlm_iou')} < {p.vlm_disagree_iou:g}")  # fmt: skip
            else:
                why = (f"{n} DISTINCT objects match, scores {r.confidence:.2f} vs {second:.2f} (margin {p.ambiguity_margin:g}); a second "
                       "look and Claude vision did not settle it")  # fmt: skip
            self.ev.stage(cid, tool, "localize", "failed", f"seen at {_p(r.point_rb)} m but gate {gate_id} {code}: {why}; "
                          "the robot looks from another viewpoint instead of guessing", f"gate {gate_id}",
                          numbers={"confidence": r.confidence, "min_confidence": p.min_confidence, "second_score": second,
                                   "n_candidates": n})  # fmt: skip
            return self._fail(g, f"'{phrase}' {code.lower().replace('_', ' ')}: {why}", why,
                              "explore: one bounded move to another viewpoint (a step closer / to the side), then it is re-located")  # fmt: skip
        k = _k(phrase)
        self.targets[k] = r
        self.fresh.add(k)
        measured["point_rb"] = [round(x, 3) for x in r.point_rb]
        g = self._verdict(cid, gate_id, node_id, True, value=round(r.confidence, 3), measured=measured, threshold=thr)
        if merged or how:
            self.ev.stage(cid, tool, "localize", "ok", f"'{phrase}': " + "; ".join(
                ([f"{merged} more detection(s) overlap the same object in 3D: merged, one object"] if merged else [])
                + ([f"doubt settled by {how}"] if how else [])), f"gate {gate_id}",
                numbers={"confidence": r.confidence, "second_score": second, "n_candidates": n})  # fmt: skip
        ext = f", extents {_p(r.extents_m)} m" if r.extents_m else ""
        return StepResult(ok=True, text=f"'{phrase}' at {_p(r.point_rb)} m, score {r.confidence:.2f}{ext}"
                          + (f" ({merged} duplicate detection(s) of it merged)" if merged else "") + (f" (settled by {how})" if how else ""), gate=g)  # fmt: skip

    async def fresh_target(self, cid: str | None, tool: str, node_id: str, phrase: str) -> TargetObs | StepResult:
        """The target, re-located first when stale (seen before the last motion, or older than ``max_age_s``).

        Example: see the module docstring (the reach re-uses the located cup).
        """
        k = _k(phrase)
        t = self.targets.get(k)
        if t is not None and k in self.fresh and t.age_s(self.wall()) <= self.cfg.perception.max_age_s:
            return t
        r, tried = await self._locate_retries(cid, tool, phrase)
        res = await self._c0(cid, node_id, "C0_target_fresh", phrase, r, tried, tool)
        return self.targets[k] if res.ok else res

    async def locate(self, cid: str | None, node: SubtaskNode, args: dict[str, Any]) -> StepResult:
        """The ``locate`` tool: step-0 retries, C0 (R9: duplicates merged, doubt settled by sensing), then the node's
        own gate if another.

        Example:
            >>> import asyncio
            >>> from agentic_humanoids.taskloop import fakes
            >>> st = Steps(fakes.FakePerceiver(), None, None, None, None)
            >>> r = asyncio.run(st.locate(None, SubtaskNode(id="f", tool="locate"), {"object": "cup"})); r.ok, r.failure.failure_code
            (False, 'NOT_FOUND')
            >>> [(c["method"], c["min_score"]) for c in st.d.perceiver.calls if c["tool"] == "locate_rb"]
            [(None, None), (None, 0.09), ('colour', 0.09), ('claude', None)]
        """
        phrase = args["object"]
        r, tried = await self._locate_retries(cid, "locate", phrase, args.get("method"), args.get("depth_source"), args.get("min_score"))
        res = await self._c0(cid, node.id, "C0_target_fresh", phrase, r, tried)
        if not res.ok and res.failure is not None and res.failure.failure_code == "NOT_FOUND":
            hyps = await self.d.perceiver.hypotheses(phrase, self.explore_steps.get(_k(phrase), []))
            if hyps:
                res.text += "; camera suggests: " + "; ".join(f"{h.where} ({h.likelihood:.1f}, {h.reason})" for h in hyps[:4])
        if res.ok and node.gate and node.gate not in ("C0_target_fresh", "explore_found"):
            return await self.eval_gate(cid, "locate", node, node.gate, phrase, None, res.text)
        return res

    # ------------------------------------------------------------------ motions
    async def _execute(self, cid: str | None, tool: str, node_id: str, motion: GeneratedMotion, summary: str,
                       expect_contact: bool = False) -> tuple[StepResult | None, ExecutionResult | None]:  # fmt: skip
        """Approval card + SONIC (the Executor); export refusal, rejection, monitor breach -> a failure / stop."""
        self.ev.motion(cid, tool, motion)
        if not motion.ok:
            g = self._verdict(cid, "motion_done", node_id, False, measured={"joint_limit_violations": motion.checks.joint_limit_violations,
                              "peak_joint_speed_rad_s": motion.checks.peak_joint_speed_rad_s},
                              threshold={"max_joint_speed_rad_s": motion.checks.max_joint_speed_rad_s}, code="EXPORT_REFUSED",
                              source="adapter_export_checks", note="; ".join(motion.checks.messages))  # fmt: skip
            return self._fail(g, "motion refused by the export checks: " + "; ".join(motion.checks.messages)[:200],
                              "joint limit / speed violation in the generated motion",
                              "change the request (smaller move, other text or standoff)"), None  # fmt: skip
        s = motion.spec
        details = {"moves_robot": True, "task": self.task, "node": node_id, "motion_id": motion.motion_id, "source": motion.source,
                   "dreamcontrol_text": s.text, "kind": s.kind, "hand": s.hand,
                   "target_rb": [round(x, 3) for x in s.target_rb] if s.target_rb else None,
                   "goal_shift_rb": [round(x, 3) for x in s.goal_shift_rb] if any(s.goal_shift_rb) else None,
                   "standoff_m": s.standoff_m, "frames": motion.n_frames, "duration_s": round(motion.duration_s, 2),
                   "host": motion.host, "export_checks": "PASS", "expect_contact": expect_contact, "npz": motion.npz_path}  # fmt: skip
        self.ev.stage(cid, tool, "execute", "running", f"approval card: {summary}", "approve + SONIC")
        res = await self.d.executor.approve_and_stream(motion, summary, {k: v for k, v in details.items() if v is not None},
                                                       monitor=self.d.monitor)  # fmt: skip
        if res.approved:  # approved = it may have moved (even if it stopped early / errored): targets are stale
            self._moved()
            self.last_motion_text = s.text
        if not res.approved:
            if res.stop == "export_refused":
                g = self._verdict(cid, "motion_done", node_id, False, code="EXPORT_REFUSED", source="executor", note=res.note or "")
                return self._fail(g, f"executor refused the motion: {res.note}", "export checks"), res
            self.ev.stage(cid, tool, "execute", "skipped", f"rejected by the user{': ' + res.note if res.note else ''}")
            return StepResult(ok=False, text=f"the user rejected '{s.text}'{': ' + res.note if res.note else ''}", stop="rejected"), res
        fell = await self._fell(cid, tool, node_id) if res.streamed else None
        if fell is not None:
            return fell, res
        if res.breach is not None:
            b, m = res.breach, self.cfg.monitors
            thr = {"tilt": m.tilt_deg, "force": m.unexpected_force_n, "tracking": m.tracking_error_rad}.get(b.monitor, b.threshold)
            ends = self._soft_stop_ends()
            self.ev.stage(cid, tool, "execute", "failed", f"soft stop: {b.monitor} {b.value:.2f} > {b.threshold:.2f} at {b.t_s:.2f} s"
                          + (" (the controller exited: safety stop, the run ends)" if ends else ""))  # fmt: skip
            g = self._verdict(cid, "motion_done", node_id, False, value=b.value, measured={b.monitor: round(b.value, 3), "t_s": round(b.t_s, 2)},
                              threshold={b.monitor: thr}, code=f"MONITOR_{b.monitor.upper()}", note=b.detail)  # fmt: skip
            cause = {"tilt": "balance disturbed (IMU tilt)", "force": "unexpected hand contact (collision?)",
                     "tracking": "SONIC could not track the reference (joint error)"}.get(b.monitor, "the monitor could not read the robot state")  # fmt: skip
            if ends:
                return self._fail(g, f"SAFETY STOP: motion soft-stopped by the {b.monitor} monitor and the controller exited (Init is needed "
                                  "again)", cause, "check the robot, Init, then start the task again", stop="safety"), res  # fmt: skip
            return self._fail(g, f"motion soft-stopped by the {b.monitor} monitor (the robot stands)", cause,
                              "re-locate, then a gentler / different motion (another stance, a smaller move)"), res  # fmt: skip
        if not res.completed:
            g = self._verdict(cid, "motion_done", node_id, False, code=f"STREAM_{res.stop.upper()}", source="executor", note=res.note or "")
            txt = f"motion did not complete ({res.stop}{': ' + res.note if res.note else ''})"
            if res.streamed and self._soft_stop_ends():  # sent, then soft-stopped on a link / stream error: the controller exited
                return self._fail(g, f"SAFETY STOP: {txt}; the controller was soft-stopped", res.note or res.stop,
                                  "check the robot and the link, Init, then start the task again", stop="safety"), res  # fmt: skip
            if not res.streamed:
                self.exec_errors += 1
                if self.exec_errors >= self.lcfg.safety.max_executor_errors:
                    return self._fail(g, f"SAFETY STOP: {self.exec_errors} motions in a row could not be sent ({txt}): controller fault",
                                      res.note or res.stop, "check the controller (walk mode) and the link", stop="safety"), res  # fmt: skip
            return self._fail(g, txt, res.note or res.stop, "nothing was sent: retry once, else a different motion"), res
        self.exec_errors = 0
        self.ev.stage(cid, tool, "execute", "ok", f"played on the robot ({res.duration_s or motion.duration_s:.1f} s)")
        return None, res

    def _soft_stop_ends(self) -> bool:
        """``safety.soft_stop_ends_run``: does a soft stop end the run? ``auto`` = the executor's breach stop is the
        controller's exit (its motion config ``stream.stop_on_breach == "ctrl_c"``; an executor without that config,
        e.g. a dry run or a test fake, did not stop a controller)."""
        mode = self.lcfg.safety.soft_stop_ends_run
        if mode != "auto":
            return mode == "always"
        stream = getattr(getattr(self.d.executor, "mc", None), "stream", None)
        return getattr(stream, "stop_on_breach", None) == "ctrl_c"

    async def _fell(self, cid: str | None, tool: str, node_id: str) -> StepResult | None:
        """After a streamed motion: IMU roll / pitch beyond ``safety.fall_tilt_deg`` = the robot fell (safety stop)."""
        if self.d.state is None:
            return None
        try:
            tilt = float((await self.d.state.read()).tilt_deg())
        except Exception:  # noqa: BLE001 - no state: the fall check cannot run; the motion's own verdict goes on
            return None
        lim = self.lcfg.safety.fall_tilt_deg
        if tilt <= lim:
            return None
        self.ev.stage(cid, tool, "execute", "failed", f"IMU tilt {tilt:.0f} deg > {lim:g} deg after the motion: the robot fell")
        g = self._verdict(cid, "motion_done", node_id, False, value=round(tilt, 1), measured={"tilt_deg": round(tilt, 1)},
                          threshold={"fall_tilt_deg": lim}, code="FALL", source="imu_tilt", note="fell during / after the motion")  # fmt: skip
        return self._fail(g, f"SAFETY STOP: the robot fell (IMU tilt {tilt:.0f} deg > {lim:g} deg)", "lost balance",
                          "stand the robot up, Init, then start the task again", stop="safety")  # fmt: skip

    async def _run_motion(self, cid: str | None, tool: str, node_id: str, gate_id: str, spec: DCMotionSpec, summary: str,
                          expect_contact: bool = False) -> tuple[StepResult | None, GeneratedMotion | None, ExecutionResult | None]:  # fmt: skip
        """R7 feasibility -> DreamControl generation -> execute."""
        state = await self.d.state.read()
        feas = await self.d.generator.feasibility(spec, state)
        if not feas.ok:
            self.ev.stage(cid, tool, "plan", "failed", "not feasible: " + "; ".join(feas.reasons), "feasibility (before generating)",
                          self.ev.goal_numbers(spec))  # fmt: skip
            g = self._verdict(cid, gate_id, node_id, False, measured={"reachable": feas.reachable, "ik_solvable": feas.ik_solvable,
                              "joint_limits_ok": feas.joint_limits_ok, "stance_ok": feas.stance_ok}, code="INFEASIBLE",
                              source="feasibility_check", note="; ".join(feas.reasons))  # fmt: skip
            sug = ("walk closer / change stance" if not (feas.reachable and feas.stance_ok) else
                   "change the motion (another hand, grasp or stance), or reflect + replan if this approach cannot work")  # fmt: skip
            return self._fail(g, "infeasible before generating: " + "; ".join(feas.reasons)[:250], "; ".join(feas.reasons), sug), None, None
        self.ev.stage(cid, tool, "plan", "ok", "feasible: reachable, IK solvable, joint limits ok", "feasibility (before generating)",
                      {"standoff_m": spec.standoff_m, **self.ev.goal_numbers(spec)})  # fmt: skip
        self.ev.stage(cid, tool, "generate", "running", f"DreamControl: '{spec.text}'")
        t0 = time.monotonic()
        try:
            motion = await self.d.generator.generate(spec)
        except NotImplementedError:
            raise
        except Exception as e:  # noqa: BLE001 - generation errors go to Claude as a failure
            g = self._verdict(cid, gate_id, node_id, False, code="GENERATION_FAILED", source="motion_generator", note=f"{type(e).__name__}: {e}"[:200])
            return self._fail(g, f"generation failed: {type(e).__name__}: {e}"[:250], "generator error"), None, None
        if motion.gen_s is None:
            motion = motion.model_copy(update={"gen_s": round(time.monotonic() - t0, 2)})
        fail, res = await self._execute(cid, tool, node_id, motion, summary, expect_contact)
        return fail, motion, res

    async def dc_motion(self, cid: str | None, node: SubtaskNode, args: dict[str, Any]) -> StepResult:
        """The ``dc_motion`` tool: fresh target -> stance (C1, R5) -> standoff -> R12 guard -> R7 -> generate ->
        approve + stream -> the node's gate (C2: verify + correct, R4).

        Example: see the module docstring.
        """
        gate_id = node.gate or "motion_done"
        kind, text, phrase, hand = args["kind"], args["text"], args.get("object"), args.get("hand")
        grasp = args.get("grasp_type") or "power"
        if kind in ("walk", "explore"):  # their caps live in the walk / explore tools: never bypassed through free text
            return self._refused(cid, node.id, gate_id, "USE_WALK_OR_EXPLORE_TOOL", f"dc_motion kind {kind!r} is not allowed: use the "
                                 f"{kind} tool (its distance / turn / explore caps are enforced there)", suggestion=f"call {kind}")  # fmt: skip
        if kind in ("reach", "place") and not phrase:  # perception is the only source of manipulation targets
            return self._refused(cid, node.id, gate_id, "NEEDS_PERCEIVED_OBJECT", f"dc_motion kind {kind!r} needs 'object' (a located "
                                 "object); a bare target_rb is refused", suggestion="locate the object, then dc_motion with object")  # fmt: skip
        target, standoff = None, None
        t = None
        n_up, stop = await self._stand_up(cid, "dc_motion", node.id, f"before the {kind}")
        if stop is not None:
            return stop
        if phrase:
            t = await self.fresh_target(cid, "dc_motion", node.id, phrase)
            if isinstance(t, StepResult):
                t.motions += n_up
                return t
            target = t.point_rb
            if kind == "reach":
                issues = stance_check(target, self.cfg)
                if issues:
                    dx, dy = suggest_walk(target, self.cfg, self.lcfg.stance.walk_margin_m)
                    g = self._verdict(cid, "C1_stance", node.id, False, measured={"target_rb": [round(x, 3) for x in target]},
                                      threshold={"band_x_m": self.cfg.stance.band_x_m, "band_y_m": self.cfg.stance.band_y_m,
                                                 "band_z_m": self.cfg.stance.band_z_m}, code="OUT_OF_STANCE_BAND", note="; ".join(issues))  # fmt: skip
                    return self._fail(g, f"'{phrase}' outside the stance band: {'; '.join(issues)}", "standing too far / off to the side",
                                      f"walk dx_m={dx:g} dy_m={dy:g} first (R5), then re-locate")  # fmt: skip
        elif args.get("target_rb") is not None:  # only for non-manipulation kinds (posture / retract / free): stance-checked
            target = tuple(float(x) for x in args["target_rb"])  # type: ignore[assignment]
            issues = stance_check(target, self.cfg)  # type: ignore[arg-type]
            if issues:
                return self._refused(cid, node.id, gate_id, "OUT_OF_STANCE_BAND", f"target_rb {_p(target)} outside the stance band: "
                                     + "; ".join(issues), suggestion="a target inside the band, or walk first")  # fmt: skip
        if kind in ("reach", "place") and target is not None:
            depth = t.extents_m[0] if t is not None and t.extents_m else None
            standoff = standoff_m(depth, grasp, self.cfg, float(args.get("standoff_adjust_m") or 0.0)) if kind == "reach" else None
        spec = DCMotionSpec(text=text, kind=kind, target_rb=target, hand=hand, standoff_m=standoff)
        prev = self.last_spec.get(node.id)
        if prev is not None:
            spec = spec.model_copy(update={"attempt_of": prev.fingerprint()})
        dec = self.guard.check(node.id, gate_id, spec.fingerprint())
        if not dec.allowed:
            return self._guard_refusal(cid, node.id, gate_id, dec.reason)
        self.tried.setdefault(node.id, []).append(f"{kind} '{text[:40]}'" + (f" standoff {standoff:.3f}" if standoff else ""))
        summary = f"{kind}: {text}" + (f" -> {phrase} at {_p(target)}" if phrase and target else "")
        fail, motion, res = await self._run_motion(cid, "dc_motion", node.id, gate_id, spec, summary, expect_contact=kind in ("place",))
        self.last_spec[node.id] = spec
        if fail is not None:
            if fail.gate is not None:
                self.guard.record(node.id, gate_id, spec.fingerprint(), False, fail.gate.failure_code)
            return fail
        n_before = 1 + n_up
        if kind == "place" and target is not None:
            self.place_goal[_k(phrase or "_place")] = spec.goal_rb()  # type: ignore[assignment]
        if gate_id == "C2_pregrasp" and hand and phrase and motion is not None:
            if t is not None:
                self.pick_ref[_k(phrase)] = t  # C5: the object's height before the grasp
            self.reach[hand] = _Reach(spec, motion, phrase, standoff or 0.0)
            r = await self._correct_loop(cid, "dc_motion", node.id, hand, None)
            r.motions += n_before
            return r
        r = await self.eval_gate(cid, "dc_motion", node, gate_id, phrase, res, f"played '{text}'")
        self.guard.record(node.id, gate_id, spec.fingerprint(), r.ok, r.gate.failure_code if r.gate else None)
        r.motions += n_before
        return r

    async def _verify(self, cid: str | None, tool: str, node_id: str, hand: str, ctx: _Reach) -> tuple[VerifyResult | None, GateResult, Vec3]:
        """C2 (R4 HERO): palm by FK vs the pre-grasp point of the RE-PERCEIVED object. A re-locate with several
        candidates is associated with the object by position (:meth:`_track`: the one candidate within
        ``perception.track_radius_m`` of where the object was before the motion; never asked, never guessed). A
        NotFound, low-confidence or unassociated re-locate (the hand may hide the object) scores the palm against the
        pre-motion point but may only PASS: otherwise ``TARGET_NOT_REPERCEIVED`` and ``v`` is None, so no correction
        is ever commanded from a stale or doubtful target."""
        state = await self.d.state.read()
        r = await self._locate_once(cid, ctx.phrase)
        h = self.cfg.hero
        thr = {"tol_m": self.cfg.tolerances.position_m, "pass_m": h.pass_m, "ik_max_m": h.ik_max_m, "abort_m": h.abort_m}
        stale = False
        goal: Vec3 | None = None
        r = self._track(ctx.phrase, r) if isinstance(r, TargetObs) else r
        if isinstance(r, TargetObs):
            obj, src = r.point_rb, "re-perceived"
            self.targets[_k(ctx.phrase)] = r
            self.fresh.add(_k(ctx.phrase))
            if ctx.goal_of is not None:  # a pick: the grasp re-planned on the re-perceived object
                obj, goal = ctx.goal_of(r)
                src = "re-perceived, grasp re-planned"
        else:
            obj, src, stale = ctx.spec.target_rb or (0.0, 0.0, 0.0), "pre-motion point (not re-perceived for sure; may only confirm a pass)", True
        pre = goal if goal is not None else pregrasp_point(obj, ctx.standoff, _approach_of(ctx.motion))
        palm = state.palm_rb.get(hand)  # type: ignore[call-overload]
        if palm is None:
            g = self._verdict(cid, "C2_pregrasp", node_id, None, threshold=thr, code="NO_PALM_FK", note=f"no FK palm point for the {hand} hand")
            return None, g, obj
        v = verify_palm(palm, pre, hand, self.cfg)  # type: ignore[arg-type]
        self.ev.verify(cid, tool, v)
        if stale and not v.within_tol:
            g = self._verdict(cid, "C2_pregrasp", node_id, False, value=round(v.norm_m, 4), threshold=thr, code="TARGET_NOT_REPERCEIVED",
                              measured={"error_m_vs_pre_motion_point": round(v.norm_m, 4), "palm_rb": [round(x, 3) for x in v.palm_rb],
                                        "target": src}, note=f"'{ctx.phrase}' not re-perceived: no correction from a stale target")  # fmt: skip
            return None, g, obj
        code = None if v.within_tol else {"pass": "ERROR_IK_WINDOW", "ik_correct": "ERROR_IK_WINDOW", "regenerate": "ERROR_REGENERATE_WINDOW",
                                          "reapproach": "ERROR_ABOVE_WINDOW"}[v.decision]  # fmt: skip
        g = self._verdict(cid, "C2_pregrasp", node_id, v.within_tol, value=round(v.norm_m, 4),
                          measured={"error_m": round(v.norm_m, 4), "error_rb": [round(x, 4) for x in v.error_rb],
                                    "palm_rb": [round(x, 3) for x in v.palm_rb], "pregrasp_rb": [round(x, 3) for x in pre],
                                    "decision": v.decision, "target": src},
                          threshold=thr, code=code)  # fmt: skip
        return v, g, obj

    def _track(self, phrase: str, r: TargetObs) -> TargetObs | None:
        """The re-perceived object after a motion of the ARM (the base did not move): ``r`` when it is not doubtful;
        with several distinct candidates, the ONE within ``perception.track_radius_m`` of where the object was (its
        last accepted point); None when the score is low, nothing or more than one candidate is that close (the caller
        then treats the object as not re-perceived: a pass may be confirmed, no correction is driven).

        Example:
            >>> st = Steps(None, None, None, None, None)
            >>> a = TargetObs(phrase="box", point_rb=(0.4, -0.15, 0.3), extents_m=(0.05, 0.05, 0.05), confidence=0.5, frame_id="a", stamp=0)
            >>> st.targets["box"] = a
            >>> two = a.model_copy(update={"point_rb": (0.4, 0.3, 0.3), "confidence": 0.52, "second_score": 0.5, "n_candidates": 2,
            ...     "evidence": {"candidates": [{"score": 0.52, "point_rb": [0.4, 0.3, 0.3], "extents_m": [0.05, 0.05, 0.05]},
            ...                                 {"score": 0.5, "point_rb": [0.41, -0.14, 0.3], "extents_m": [0.05, 0.05, 0.05]}]}})
            >>> st._track("box", two).point_rb, st._track("box", two.model_copy(update={"confidence": 0.05}))
            ((0.41, -0.14, 0.3), None)
        """
        from agentic_humanoids.taskloop.perceive.verify import same_object

        p = self.cfg.perception
        code = self._doubt(r)[0]
        if code is None:
            return r
        prev = self.targets.get(_k(phrase))
        if code == "LOW_CONFIDENCE" or prev is None:
            return None
        cands = [c for c in (r.evidence or {}).get("candidates") or [] if isinstance(c, dict) and c.get("point_rb") is not None]
        near = [c for c in cands if math.dist(c["point_rb"], prev.point_rb) <= p.track_radius_m and float(c.get("score", 0)) >= p.min_confidence]
        if not near or any(not same_object(near[0], c, p.same_object_overlap, p.same_object_margin_m) for c in near[1:]):
            return None
        c = max(near, key=lambda c: float(c.get("score", 0)))
        ext = c.get("extents_m")
        return r.model_copy(update={"point_rb": tuple(float(x) for x in c["point_rb"]), "extents_m": tuple(ext) if ext else r.extents_m,
                                    "confidence": float(c.get("score", r.confidence)), "second_score": None, "n_candidates": 1,
                                    "evidence": {**r.evidence, "tracked_from": [round(x, 3) for x in prev.point_rb]}})  # fmt: skip

    async def _correct_loop(self, cid: str | None, tool: str, node_id: str, hand: str, max_corrections: int | None) -> StepResult:
        """R4 HERO + R2: verify; inside the window correct (own IK below ``ik_max_m``, else regenerate with the shifted
        goal) and verify again, bounded by the retry guard (and ``max_corrections`` when given)."""
        ctx = self.reach[hand]
        n = 0
        motions = 0
        while True:
            v, g, obj = await self._verify(cid, tool, node_id, hand, ctx)
            self.guard.record(node_id, "C2_pregrasp", ctx.spec.fingerprint(), g.passed, g.failure_code)
            if g.passed and v is not None:
                return StepResult(ok=True, text=f"palm {v.norm_m * 100:.1f} cm from the pre-grasp point of '{ctx.phrase}' "
                                  f"(tol {v.tol_m * 100:.1f} cm) after {n} correction(s)", gate=g, motions=motions)  # fmt: skip
            if v is None:
                if g.failure_code == "TARGET_NOT_REPERCEIVED":
                    return self._fail(g, f"'{ctx.phrase}' not re-perceived after the reach (palm {g.measured.get('error_m_vs_pre_motion_point', 0) * 100:.1f} "
                                      "cm from the pre-motion pre-grasp point): no correction from a stale target",
                                      "the hand hides the object, or it moved", "retract / step back, locate again, then verify",
                                      motions=motions)  # fmt: skip
                return self._fail(g, f"no palm point for the {hand} hand", "state reader without FK",
                                  "the palm cannot be measured for this hand: use the other hand", motions=motions)  # fmt: skip
            if v.decision == "reapproach":
                return self._fail(g, f"palm {v.norm_m * 100:.1f} cm off (error {_cm(v.error_rb)}): above the correction window",
                                  "stance / perception error too large for a correction",
                                  "re-locate and re-approach: walk / new stance, or a regenerated reach", motions=motions)  # fmt: skip
            if max_corrections is not None and n >= max_corrections:
                return self._fail(g, f"palm still {v.norm_m * 100:.1f} cm off after {n} correction(s)", "", "ik_correct again, or re-locate "
                                  "and reach again", motions=motions)  # fmt: skip
            mode = "regenerate" if v.decision == "regenerate" else "ik_correct"
            s0 = ctx.spec.goal_shift_rb
            shift = (s0[0] + v.shift_rb[0], s0[1] + v.shift_rb[1], s0[2] + v.shift_rb[2])
            new = ctx.spec.model_copy(update={"target_rb": obj, "goal_shift_rb": shift, "attempt_of": ctx.spec.fingerprint()})
            dec = self.guard.check(node_id, "C2_pregrasp", new.fingerprint())
            if not dec.allowed:
                r = self._guard_refusal(cid, node_id, "C2_pregrasp", dec.reason)
                r.motions = motions
                return r
            self.tried.setdefault(node_id, []).append(f"{mode} shift {_cm(shift)}")
            self.ev.note(0, f"{node_id}: palm {v.norm_m * 100:.1f} cm off -> {mode} (goal shift {_cm(shift)}, gain {self.cfg.hero.shift_gain:g})")
            summary = f"{'IK correction' if mode == 'ik_correct' else 'regenerated reach'} of the {hand} hand toward '{ctx.phrase}' (error {v.norm_m * 100:.1f} cm)"
            if mode == "ik_correct":
                self.ev.stage(cid, tool, "refine", "running", f"own IK at the Inspire palm point, goal shift {_cm(v.shift_rb)}")
                state = await self.d.state.read()
                motion = await self.d.generator.ik_correct(v.error_rb, hand, base=ctx.motion, state=state)
                fail, _ = await self._execute(cid, tool, node_id, motion, summary)
            else:
                fail, motion, _ = await self._run_motion(cid, tool, node_id, "C2_pregrasp", new, summary)
            if fail is not None:
                if fail.gate is not None:
                    self.guard.record(node_id, "C2_pregrasp", new.fingerprint(), False, fail.gate.failure_code)
                fail.motions = motions + (0 if fail.stop else 1)
                return fail
            motions += 1
            n += 1
            ctx = _Reach(new, motion, ctx.phrase, ctx.standoff, ctx.goal_of)  # type: ignore[arg-type]
            self.reach[hand] = ctx

    async def ik_correct(self, cid: str | None, node: SubtaskNode, args: dict[str, Any]) -> StepResult:
        """The ``ik_correct`` tool: one verify -> correct -> verify round on the hand's last reach.

        Example:
            >>> import asyncio
            >>> st = Steps(None, None, None, None, None)
            >>> asyncio.run(st.ik_correct(None, SubtaskNode(id="fix", tool="ik_correct", gate="C2_pregrasp"),
            ...                           {"hand": "right", "object": "cup"})).failure.failure_code
            'NO_REACH'
        """
        hand = args["hand"]
        if hand not in self.reach or _k(self.reach[hand].phrase) != _k(args["object"]):
            return self._refused(cid, node.id, "C2_pregrasp", "NO_REACH", f"no earlier reach of the {hand} hand toward '{args['object']}'",
                                 suggestion="dc_motion reach first")  # fmt: skip
        return await self._correct_loop(cid, "ik_correct", node.id, hand, 1)

    async def walk(self, cid: str | None, node: SubtaskNode, args: dict[str, Any]) -> StepResult:
        """The ``walk`` tool (bounded by ``walk`` of the loop config), generated + approved + streamed.

        Example:
            >>> import asyncio
            >>> st = Steps(None, None, None, None, None)
            >>> asyncio.run(st.walk(None, SubtaskNode(id="w", tool="walk", gate="motion_done"),
            ...                     {"dx_m": 3.0, "dy_m": 0, "dyaw_deg": 0})).failure.failure_code
            'OUT_OF_BOUNDS'
        """
        nums = [args.get(a) for a in ("dx_m", "dy_m", "dyaw_deg")]
        empty = all(v is None for v in nums) or all(not v for v in nums)  # no numbers, or placeholder zeros
        n_up, stop = await self._stand_up(cid, "walk", node.id, "before walking")
        if stop is not None:
            return stop
        if args.get("object") and (empty or any(v is None for v in nums)):  # the walk is computed from the perceived point
            r = await self._walk_to(cid, node, args)
            r.motions += n_up
            return r
        if empty:
            return self._refused(cid, node.id, node.gate or "motion_done", "EMPTY_WALK", "a walk with no object and no (or all-zero) "
                                 "dx_m / dy_m / dyaw_deg moves nothing", suggestion="walk with object + stance_for (code computes the "
                                 "walk from the located object), or real numbers")  # fmt: skip
        w = WalkSpec(dx_m=float(nums[0] or 0.0), dy_m=float(nums[1] or 0.0), dyaw_deg=float(nums[2] or 0.0))
        gate_id = node.gate or "motion_done"
        fail, res, extra, fp = await self._walk_motion(cid, node, gate_id, w)
        if fail is not None:
            fail.motions += n_up
            return fail
        done = f"walked ({w.dx_m:g}, {w.dy_m:g}) m, {w.dyaw_deg:g} deg"
        if extra is not None and extra.get("measured_dx_m") is not None:
            done += f"; LiDAR: {extra['lidar_ref'][:-2].replace('_', ' ')} {extra['before_m']} -> {extra['after_m']} m = moved {extra['measured_dx_m']:g} m"
        r = await self.eval_gate(cid, "walk", node, gate_id, args.get("object"), res, done, measured_extra=extra,
                                 stance=(args["stance_for"], args.get("hand")) if args.get("stance_for") else None)  # fmt: skip
        self.guard.record(node.id, gate_id, fp, r.ok, r.gate.failure_code if r.gate else None)
        r.motions += 1 + n_up
        return r

    async def explore(self, cid: str | None, node: SubtaskNode, args: dict[str, Any]) -> StepResult:
        """The ``explore`` tool: Claude's ranked hypotheses + ONE small bounded move (a generated motion with a card),
        then re-locate and a text visual diff (R10). Caps per strategy: moves, displacement, per-move size; a spent
        budget sets ``replan`` (Claude changes the search; a strategy reset restores the budget). Skipped (no move)
        when the object is already located and fresh.

        Example:
            >>> import asyncio
            >>> st = Steps(None, None, None, None, None)
            >>> args = {"object": "cup", "hypotheses": [{"where": "behind me", "reason": "x", "likelihood": 0.5}],
            ...         "move": {"kind": "turn", "magnitude": 170}}
            >>> asyncio.run(st.explore(None, SubtaskNode(id="e", tool="explore", gate="explore_found"), args)).failure.failure_code
            'MOVE_OUT_OF_BOUNDS'
        """
        phrase, e = args["object"], self.cfg.explore
        k = _k(phrase)
        gate_id = node.gate or "explore_found"
        if k in self.fresh and k in self.targets:
            g = self._verdict(cid, gate_id, node.id, True, measured={"already_located": True}, source="task_loop_state")
            return StepResult(ok=True, text=f"'{phrase}' already located after the last motion: no explore move", gate=g, skipped=True)
        hyps = [LocationHypothesis.model_validate(h) for h in args["hypotheses"]][: e.max_hypotheses]
        hyps.sort(key=lambda h: -h.likelihood)
        mv = args["move"]
        move = ExploreMove(kind=mv["kind"], magnitude=float(mv["magnitude"]), reason=args.get("reason") or hyps[0].where)
        steps = self.explore_steps.setdefault(k, [])
        disp = self.explore_disp.get(k, 0.0)
        if len(steps) >= e.max_moves or disp + move.displacement_m() > e.max_displacement_m:
            return self._refused(cid, node.id, gate_id, "EXPLORE_BUDGET_SPENT",
                                 f"explore budget spent for '{phrase}': {len(steps)} moves, {disp:.2f} m (+{move.displacement_m():.2f})",
                                 {"moves": len(steps), "displacement_m": round(disp, 3)},
                                 {"max_moves": e.max_moves, "max_displacement_m": e.max_displacement_m},
                                 "this search is spent: replan a different one (other directions, a walk to a new viewpoint)",
                                 replan=True)  # fmt: skip
        issues = move.check(self.cfg)
        if issues:
            return self._refused(cid, node.id, gate_id, "MOVE_OUT_OF_BOUNDS", "; ".join(issues), {"magnitude": move.magnitude},
                                 suggestion="a smaller move within the explore caps")  # fmt: skip
        walk = move.kind == "walk"
        spec = DCMotionSpec(text=self.lcfg.texts.render(move.kind, move.magnitude), kind="walk" if walk else "explore", explore=move,
                            walk=WalkSpec(dx_m=move.magnitude) if walk else None)  # fmt: skip
        before = self.frames.get(k)
        # R12 on explore: failed MOTIONS (breach, stream error, refusal) count per node; an identical move from the same
        # view after a failure is refused and repeated identical failure codes escalate (a NOT_FOUND after a completed
        # move is progress, not a failure of the move)
        fp = f"{spec.fingerprint()}@{before or '-'}"
        dec = self.guard.check(node.id, "explore_motion", fp)
        if not dec.allowed:
            return self._guard_refusal(cid, node.id, gate_id, dec.reason)
        n_up, stop = await self._stand_up(cid, "explore", node.id, "before the explore move")
        if stop is not None:
            return stop
        self.tried.setdefault(node.id, []).append(f"{move.kind} {move.magnitude:g}")
        self.ev.stage(cid, "explore", "approach", "running", f"best guess: {hyps[0].where} ({hyps[0].reason}); move: {spec.text}")
        fail, _, res = await self._run_motion(cid, "explore", node.id, gate_id, spec, f"explore for '{phrase}': {spec.text} (toward: {hyps[0].where})")
        if fail is not None:
            if res is not None and res.approved:  # it may have moved: the move counts against the explore caps
                self.explore_disp[k] = disp + move.displacement_m()
                steps.append(ExploreStep(index=len(steps), level=3 if walk else 2, hypotheses=hyps, move=move, result=None,
                                         visual_diff=f"motion not completed: {fail.text}"[:300]))  # fmt: skip
            if fail.stop != "rejected":
                self.guard.record(node.id, "explore_motion", fp, False, fail.gate.failure_code if fail.gate else "EXPLORE_MOTION_FAILED")
            return fail
        self.explore_disp[k] = disp + move.displacement_m()
        r, tried = await self._locate_retries(cid, "explore", phrase)
        after = r.frame_id if isinstance(r, TargetObs) else r.frame_id
        diff = await self.d.perceiver.visual_diff(before, after) if after else "no new frame"
        steps.append(ExploreStep(index=len(steps), level=3 if walk else 2, hypotheses=hyps, move=move, result=r, visual_diff=diff))
        res = await self._c0(cid, node.id, gate_id, phrase, r, tried, "explore")
        res.text = f"after {spec.text}: {res.text}; view: {diff}"[:600]
        res.motions = 1 + n_up
        return res

    # ------------------------------------------------------------------ pick: grasp plan, ground reach, rise
    def _palm_offset(self, hand: str) -> Vec3 | None:
        """The Inspire palm centre in the hand's wrist frame (the offset the state reader's FK palm uses), or None when
        the hand model cannot be read (C2 then compares with the grasp point itself)."""
        if self._palm_offsets is None:
            try:
                from agentic_humanoids.taskloop.perceive.kinematics import palm_offsets

                self._palm_offsets = dict(palm_offsets())
            except Exception as e:  # noqa: BLE001
                log.warning("no palm offsets (%s): C2 of a planned grasp compares the palm with the grasp point", e)
                self._palm_offsets = {}
        return self._palm_offsets.get(hand)

    def _planner(self) -> Callable[..., Any]:
        if self._grasp_planner is None:
            self._grasp_planner = default_grasp_planner()
        return self._grasp_planner

    @staticmethod
    def _plan_spec_fields(plan: Any, state: Any = None) -> dict[str, Any]:
        """The ``DCMotionSpec`` fields the reach track added for a planned grasp (``palm_yaw_rad``, ``approach_yaw_rad``,
        ``approach``, ``wrist_rot_rb`` = the planned wrist orientation, ``grasp_tip_m`` = the hand point that goes to
        the grasp point, in the wrist frame: ``wrist_rot_rb^T (grasp_point_rb - wrist_pos_rb)``, the plan's measured
        pinch centre; without it the generator would put the PALM CENTRE on the grasp point) and for a rise
        (``start_q_mj`` = the MEASURED joints); only those this build's spec has (backward compatible). The same
        fields as the reach track's ``motion.ground.ground_spec_fields``.

        Example (no plan, no state: nothing to add):
            >>> Steps._plan_spec_fields(None)
            {}
        """
        f = DCMotionSpec.model_fields
        out: dict[str, Any] = {}
        if plan is not None and "palm_yaw_rad" in f and getattr(plan, "palm_yaw_rad", None) is not None:
            out["palm_yaw_rad"] = float(plan.palm_yaw_rad)
        if plan is not None and "approach_yaw_rad" in f and getattr(plan, "approach_yaw_rad", None) is not None:
            out["approach_yaw_rad"] = float(plan.approach_yaw_rad)
        if plan is not None and "approach" in f and getattr(plan, "approach", None) in ("top", "side"):
            out["approach"] = str(plan.approach)
        R, wp, gp = (getattr(plan, k2, None) for k2 in ("wrist_rot_rb", "wrist_pos_rb", "grasp_point_rb"))
        if R is not None and "wrist_rot_rb" in f:
            out["wrist_rot_rb"] = tuple(tuple(float(v) for v in row) for row in R)
        if R is not None and wp is not None and gp is not None and "grasp_tip_m" in f:
            d = [float(gp[i]) - float(wp[i]) for i in range(3)]
            out["grasp_tip_m"] = tuple(round(sum(float(R[i][j]) * d[i] for i in range(3)), 5) for j in range(3))  # R^T d
        if state is not None and "start_q_mj" in f and getattr(state, "q", None) is not None:
            out["start_q_mj"] = tuple(float(x) for x in state.q)
        return out

    def _plan_at_stance(self, plan: Any, t: TargetObs, st: tuple[float, float], hand: str) -> Any | None:
        """The grasp plan of the same object as it will be seen from the pick stance: the object moved (in
        robot_base) so that its grasp point sits on ``st``, planned again for ``hand``. Its wrist orientation and
        hand point are what the ground reach will be asked for there (the plan from the far view has the yaw of the far
        view). None when that plan is infeasible or the planner fails (the caller then probes with the far plan)."""
        gp = tuple(plan.grasp_point_rb)
        moved = t.model_copy(update={"point_rb": (t.point_rb[0] + st[0] - gp[0], t.point_rb[1] + st[1] - gp[1], t.point_rb[2])})
        try:
            p2 = self._planner()(moved, hand=hand)
        except Exception:  # noqa: BLE001 - a probe only: the far plan is used instead
            return None
        return p2 if getattr(p2, "feasible", False) and str(getattr(p2, "hand", "")) == hand else None

    async def _reach_probe(self, cid: str | None, tool: str, phrase: str, plan: Any,
                           t: TargetObs | None = None) -> tuple[list[str] | None, Vec3 | None]:  # fmt: skip
        """R7 before walking: would a ``ground_reach`` of the planned grasp HEIGHT with the planned hand be feasible
        once the robot stands at the pick stance (``pick.stance_rb.ground_reach[hand]``)? The motion generator's own
        feasibility check (the reach track's MEASURED limits) on a probe spec at the stance, with the wrist
        orientation / hand point of the grasp planned for the object AT that stance (:meth:`_plan_at_stance`, when
        ``t`` is given); nothing is generated or moved. Returns ``(reasons, probe point)``: ``[]`` feasible, None not
        checked (no generator / no such motion kind in this build / no stance for the hand)."""
        hand = str(getattr(plan, "hand", "") or "")
        st = self.lcfg.pick.stance_rb.get("ground_reach", {}).get(hand)
        if self.d.generator is None or st is None:
            return None, None
        gz = float(tuple(plan.grasp_point_rb)[2])
        probe: Vec3 = (float(st[0]), float(st[1]), gz)
        at = self._plan_at_stance(plan, t, st, hand) if t is not None else None  # the grasp as it will be planned there
        src = at if at is not None else plan
        try:
            spec = DCMotionSpec(text=self.lcfg.pick.ground_reach_text.format(obj=phrase, hand=hand, grasp=plan.grasp_type),
                                kind="ground_reach", target_rb=probe, hand=hand, grasp_type=plan.grasp_type,  # type: ignore[arg-type]
                                standoff_m=getattr(src, "standoff_m", None), **self._plan_spec_fields(src))  # fmt: skip
        except ValidationError:
            self.ev.stage(cid, tool, "plan", "skipped", "ground_reach is not a motion kind of this build: reach not checked",
                          "reach check (R7)")  # fmt: skip
            return None, None
        state = await self.d.state.read() if self.d.state is not None else None
        feas = await self.d.generator.feasibility(spec, state)
        reasons = [] if feas.ok else (list(feas.reasons) or ["infeasible"])
        self.ev.stage(cid, tool, "plan", "ok" if feas.ok else "failed",
                      f"ground reach of the grasp height {gz:.3f} m with the {hand} hand from the pick stance {_p(probe)}: "
                      + ("feasible" if feas.ok else "NOT feasible: " + "; ".join(reasons)), "reach check (R7)",
                      {"kind": "ground_reach", "hand": hand, "goal_rb": probe})  # fmt: skip
        return reasons, probe

    async def _plan_grasp(self, cid: str | None, tool: str, node_id: str, gate_id: str, phrase: str, t: TargetObs,
                          why: str = "", hand: str | None = None, probe: bool = False) -> tuple[Any, StepResult | None]:  # fmt: skip
        """Plan the grasp of ``t`` (the grasp track's ``plan_grasp``; the hand pinned to ``hand``, else to the hand of
        the object's earlier plan, else the planner's choice), with ``probe`` also the ground reach's R7 check of
        the grasp height (:meth:`_reach_probe`); log the ``grasp_planned`` verdict, show the plan; returns ``(plan,
        result)``: a passing result when feasible, else a failure for Claude (infeasible / unreachable: the reason and
        what would change it; a grasp the plan refuses is never forced, and the user is never asked)."""
        k = _k(phrase)
        pin = hand or self.grasp_hand.get(k)
        ext = [round(x, 3) for x in t.extents_m] if t.extents_m else None
        self.ev.stage(cid, tool, "plan", "running", f"grasp plan for '{phrase}' from its perceived size {ext} m at {_p(t.point_rb)}"
                      + (f", {pin} hand" if pin else "") + (f" ({why})" if why else ""), "grasp plan")  # fmt: skip
        try:
            plan = self._planner()(t, hand=pin)
        except Exception as e:  # noqa: BLE001 - a planner error is a failure for Claude, never an assumed grasp
            g = self._verdict(cid, gate_id, node_id, False, code="GRASP_PLAN_ERROR", source="grasp_plan", note=f"{type(e).__name__}: {e}"[:200])
            self.ev.stage(cid, tool, "plan", "failed", f"grasp planner error: {type(e).__name__}: {e}"[:300], "grasp plan")
            return None, self._fail(g, f"grasp planner error: {type(e).__name__}: {e}"[:250], "grasp planner unavailable",
                                    "re-locate the object (a fresh measured size / pose) and plan again")  # fmt: skip
        nums = plan_numbers(plan)
        thr: dict[str, Any] = {"aperture_max_m": nums["aperture_max_m"]}
        meas = {**{k2: v for k2, v in nums.items() if k2 != "aperture_max_m"}, "target_rb": [round(x, 3) for x in t.point_rb], "extents_m": ext}
        if not nums["feasible"]:
            reason = str(getattr(plan, "reason", "") or "infeasible")
            g = self._verdict(cid, gate_id, node_id, False, measured=meas, threshold=thr, code="GRASP_INFEASIBLE", source="grasp_plan", note=reason)
            self.ev.stage(cid, tool, "plan", "failed", f"no feasible grasp of '{phrase}': {reason}", "grasp plan",
                          {**nums, "target_rb": t.point_rb})  # fmt: skip
            self.grasp.pop(k, None)
            return plan, self._fail(g, f"no feasible grasp of '{phrase}': {reason}"[:300], reason,
                                    "the size comes from the view: re-locate from a closer / other viewpoint and plan again, or the "
                                    "other hand; never force a grasp")  # fmt: skip
        gp = nums["grasp_point_rb"]
        desc = (f"{nums['hand']} hand, {nums['grasp_type']} grasp from the {nums['approach']}, grasp point {_p(tuple(gp))} m, palm yaw "
                f"{nums['palm_yaw_deg']} deg, aperture {nums['aperture_needed_m']} of {nums['aperture_max_m']} m, contacts "
                f"{', '.join(nums['expected_contacts']) or '-'}")  # fmt: skip
        if probe:
            reasons, at = await self._reach_probe(cid, tool, phrase, plan, t)
            if reasons:
                meas["probe_rb"] = [round(x, 3) for x in at] if at else None
                note = "; ".join(reasons)
                g = self._verdict(cid, gate_id, node_id, False, measured=meas, threshold={**thr, "reach": "motion generator feasibility (R7)"},
                                  code="GRASP_UNREACHABLE", source="grasp_plan+feasibility", note=note[:300])  # fmt: skip
                self.ev.stage(cid, tool, "plan", "failed", f"grasp fits ({desc}) but the ground reach cannot get there: {note}"[:400],
                              "grasp plan", {**nums, "target_rb": t.point_rb})  # fmt: skip
                self.grasp.pop(k, None)
                return plan, self._fail(g, f"grasp of '{phrase}' is NOT reachable by the ground reach: {note} (the grasp itself fits "
                                        f"the hand: {desc})"[:500], note[:200],
                                        "reach that height another way (reach_with dc_motion = a standing reach, another stance); "
                                        "never force a reach")  # fmt: skip
        self.grasp[k], self.grasp_frame[k], self.grasp_hand[k] = plan, t.frame_id, str(nums["hand"])
        g = self._verdict(cid, gate_id, node_id, True, measured=meas, threshold=thr, source="grasp_plan",
                          note=str(getattr(plan, "reason", "") or ""))  # fmt: skip
        self.ev.stage(cid, tool, "plan", "ok", desc, "grasp plan", {**nums, "kind": "grasp", "target_rb": t.point_rb, "goal_rb": gp})
        return plan, StepResult(ok=True, text=f"grasp of '{phrase}': {desc}", gate=g)

    async def grasp_plan(self, cid: str | None, node: SubtaskNode, args: dict[str, Any]) -> StepResult:
        """The ``grasp_plan`` tool: fresh target -> ``plan_grasp`` -> (``reach_with`` ground_reach, the default: the
        ground reach's R7 check of the grasp height from the pick stance) -> gate ``grasp_planned`` (no motion). With
        no ``hand`` asked, a plan whose ground reach is infeasible for its hand is re-planned once for the other hand
        (a search over both hands, each checked; never an assumed grasp). Infeasible / unreachable is a failure with
        its measured reason for Claude (never a question to the user).

        Example:
            >>> import asyncio
            >>> from types import SimpleNamespace as N
            >>> from agentic_humanoids.taskloop import fakes
            >>> t = TargetObs(phrase="box", point_rb=(1.2, -0.2, 0.03), extents_m=(0.055, 0.055, 0.055), confidence=0.8, frame_id="f", stamp=0)
            >>> big = N(feasible=False, reason="aperture 0.30 m > 0.09 m", hand="right", grasp_type="top", approach="top",
            ...         grasp_point_rb=None, palm_yaw_rad=None, standoff_m=None, aperture_needed_m=0.3, aperture_max_m=0.09,
            ...         close_targets={}, expected_contacts=[])
            >>> st = Steps(fakes.FakePerceiver({"box": [t]}), None, None, None, None, grasp_planner=lambda t, hand=None: big)
            >>> r = asyncio.run(st.grasp_plan(None, SubtaskNode(id="g", tool="grasp_plan", gate="grasp_planned"), {"object": "box"}))
            >>> r.ok, r.failure.failure_code, r.replan, "ask" in r.failure.suggestion
            (False, 'GRASP_INFEASIBLE', False, False)
        """
        phrase = args["object"]
        k = _k(phrase)
        gate_id = node.gate or "grasp_planned"
        t = await self.fresh_target(cid, "grasp_plan", node.id, phrase)
        if isinstance(t, StepResult):
            return t
        self.grasp_hand.pop(k, None)  # a new plan decides the hand again
        want = args.get("hand")
        probe = (args.get("reach_with") or "ground_reach") == "ground_reach" and self.lcfg.pick.probe_reach
        plan, res = await self._plan_grasp(cid, "grasp_plan", node.id, gate_id, phrase, t, hand=want, probe=probe)
        assert res is not None
        if res.ok or want or plan is None or res.gate is None or res.gate.failure_code != "GRASP_UNREACHABLE":
            return res
        first = str(plan.hand)
        other = "left" if first == "right" else "right"
        why = f"the {first} hand's ground reach is not feasible"
        plan2, res2 = await self._plan_grasp(cid, "grasp_plan", node.id, gate_id, phrase, t, why=why, hand=other, probe=True)
        assert res2 is not None
        if res2.ok:
            res2.text = f"{res2.text} ({why}: {res.gate.deciding.note})"[:600]
            return res2
        n1 = res.gate.deciding.note
        n2 = res2.gate.deciding.note if res2.gate is not None else res2.text
        res.text = f"grasp of '{phrase}' is NOT reachable by the ground reach with either hand. {first}: {n1}; {other}: {n2}"[:600]
        if res.failure is not None:
            res.failure = res.failure.model_copy(update={"likely_cause": f"{first}: {n1}; {other}: {n2}"[:300], "tried": [f"{first} hand", f"{other} hand"]})
        return res

    async def _fresh_plan(self, cid: str | None, tool: str, node_id: str, phrase: str) -> tuple[TargetObs, Any] | StepResult:
        """The fresh target and a grasp plan made on THAT view (re-planned, same hand, when the plan is from an older
        view: the robot moved, the plan's robot_base numbers are stale)."""
        k = _k(phrase)
        if k not in self.grasp:
            return self._refused(cid, node_id, "grasp_planned", "GRASP_NOT_PLANNED", f"no grasp plan for '{phrase}'",
                                 suggestion="grasp_plan the object first (the grasp is planned from perception, never assumed)")  # fmt: skip
        t = await self.fresh_target(cid, tool, node_id, phrase)
        if isinstance(t, StepResult):
            return t
        if self.grasp_frame.get(k) != t.frame_id:
            plan, fail = await self._plan_grasp(cid, tool, node_id, "grasp_planned", phrase, t, "re-planned on the fresh view: the robot moved")
            if fail is not None and not fail.ok:
                return fail
        return t, self.grasp[k]

    async def _walk_motion(self, cid: str | None, node: SubtaskNode, gate_id: str, w: WalkSpec,
                           guard_gate: str | None = None) -> tuple[StepResult | None, ExecutionResult | None, dict[str, Any] | None, str]:  # fmt: skip
        """One bounded walk (caps, R12 guard on ``guard_gate`` (default the gate), generate, card, stream, LiDAR before /
        after); returns ``(failure, result, lidar numbers, fingerprint)``. A completed walk is recorded in the guard by
        the caller after its gate."""
        gg = guard_gate or gate_id
        lim = self.lcfg.walk
        if w.distance_m() > lim.max_distance_m or abs(w.dyaw_deg) > lim.max_turn_deg:
            return self._refused(cid, node.id, gate_id, "OUT_OF_BOUNDS", f"walk {w.distance_m():.2f} m / {w.dyaw_deg:g} deg exceeds "
                                 f"{lim.max_distance_m:g} m / {lim.max_turn_deg:g} deg", {"distance_m": round(w.distance_m(), 3), "dyaw_deg": w.dyaw_deg},
                                 {"max_distance_m": lim.max_distance_m, "max_turn_deg": lim.max_turn_deg}, "a smaller walk"), None, None, ""  # fmt: skip
        if w.dyaw_deg and not w.dx_m and not w.dy_m:  # a turn in place: the explore turn (SONIC planner turn, closed loop
            # on the IMU yaw); the planner walk backend's feasibility refuses a walk with a turn in it
            spec = DCMotionSpec(text=self.lcfg.texts.render("turn", w.dyaw_deg), kind="explore",
                                explore=ExploreMove(kind="turn", magnitude=w.dyaw_deg, reason="turn in place (walk)"))  # fmt: skip
        else:
            spec = DCMotionSpec(text=self.lcfg.texts.render_walk(w.dx_m, w.dy_m, w.dyaw_deg), kind="walk", walk=w)
        fp = spec.fingerprint()
        dec = self.guard.check(node.id, gg, fp)
        if not dec.allowed:
            return self._guard_refusal(cid, node.id, gate_id, dec.reason), None, None, fp
        self.tried.setdefault(node.id, []).append(f"walk ({w.dx_m:g}, {w.dy_m:g}, {w.dyaw_deg:g})")
        self.ev.stage(cid, "walk", "approach", "running", f"walk dx {w.dx_m:g} m, dy {w.dy_m:g} m, turn {w.dyaw_deg:g} deg")
        before = await self.lidar.read() if self.lidar is not None else None
        fail, _, res = await self._run_motion(cid, "walk", node.id, gate_id, spec, f"walk: {spec.text}")
        if fail is not None:
            if fail.gate is not None:
                self.guard.record(node.id, gg, fp, False, fail.gate.failure_code)
            return fail, res, None, fp
        extra = None
        if self.lidar is not None:  # LiDAR: distance to the surface ahead before / after = the measured forward displacement
            from agentic_humanoids.taskloop.lidar import walk_displacement

            extra = walk_displacement(before, await self.lidar.read()) | {"commanded_dx_m": w.dx_m}
        return None, res, extra, fp

    async def _walk_to(self, cid: str | None, node: SubtaskNode, args: dict[str, Any]) -> StepResult:
        """``walk`` with ``object``: turn to face it when its bearing exceeds ``pick.face_turn_deg``, re-locate, then
        walk so the grasp point (re-planned on the fresh view when a grasp plan exists, else the object point) lands
        at ``pick.stance_rb[stance_for][hand]``; the node's gate (C1) re-locates and checks it."""
        phrase, pc = args["object"], self.lcfg.pick
        k = _k(phrase)
        gate_id = node.gate or "C1_stance"
        stance_for = args.get("stance_for") or ("ground_reach" if k in self.grasp else "reach")
        motions, res, extra, done, fp = 0, None, None, [], ""
        for _ in range(pc.max_walk_legs):  # a turn to face it (once), then translations of at most walk.max_distance_m
            t = await self.fresh_target(cid, "walk", node.id, phrase)
            if isinstance(t, StepResult):
                t.motions += motions
                return t
            aim = t.point_rb
            if k in self.grasp:
                fp = await self._fresh_plan(cid, "walk", node.id, phrase)
                if isinstance(fp, StepResult):
                    fp.motions += motions
                    return fp
                aim = tuple(fp[1].grasp_point_rb)  # type: ignore[assignment]
            hand = args.get("hand") or (getattr(self.grasp[k], "hand", None) if k in self.grasp else None) or "right"
            ok, want, dist, (dx, dy) = pick_stance(aim, stance_for, hand, self.lcfg)
            bearing = math.degrees(math.atan2(aim[1] - want[1], aim[0]))
            if ok:
                break
            if abs(bearing) > pc.face_turn_deg and not done:
                w = WalkSpec(dyaw_deg=round(max(-self.lcfg.walk.max_turn_deg, min(self.lcfg.walk.max_turn_deg, bearing)), 1))
                self.ev.note(0, f"{node.id}: '{phrase}' at bearing {bearing:.0f} deg: turn to face it first")
            else:
                scale = min(1.0, (self.lcfg.walk.max_distance_m - 0.005) / max(math.hypot(dx, dy), 1e-9))  # long way: legs under the cap
                w = WalkSpec(dx_m=round(dx * scale, 3), dy_m=round(dy * scale, 3))
            turn = w.dyaw_deg != 0
            fail, res, extra, fpw = await self._walk_motion(cid, node, gate_id, w, "walk_turn" if turn else None)
            if fail is not None:
                fail.motions += motions
                return fail
            if turn:
                self.guard.record(node.id, "walk_turn", fpw, True)
            else:
                fp = fpw
            motions += 1
            done.append(f"walked ({w.dx_m:g}, {w.dy_m:g}) m, {w.dyaw_deg:g} deg")
        txt = "; ".join(done) or f"'{phrase}' already at the {stance_for} stance: no walk"
        r = await self.eval_gate(cid, "walk", node, gate_id, phrase, res, txt, measured_extra=extra,
                                 stance=(stance_for, args.get("hand")))  # fmt: skip
        if fp:
            self.guard.record(node.id, gate_id, fp, r.ok, r.gate.failure_code if r.gate else None)
        r.motions += motions
        return r

    async def ground_reach(self, cid: str | None, node: SubtaskNode, args: dict[str, Any]) -> StepResult:
        """The ``ground_reach`` tool: fresh target + grasp re-planned on that view -> pick stance (C1) -> R12 guard
        (a retry after a miss lowers the grasp point by ``pick.retry_lower_m`` per miss and uses a new seed) -> R7 ->
        DreamControl ``ground_reach`` to the planned grasp point -> card + SONIC -> C2 (HERO: palm by FK vs the grasp
        re-planned on the RE-PERCEIVED object; own IK / regenerate inside the window).

        Example: ``tests/unit/test_taskloop_pick.py`` (fakes for the grasp planner and the motion generator).
        """
        phrase = args["object"]
        k = _k(phrase)
        gate_id = node.gate or "C2_pregrasp"
        n_up, stop = await self._stand_up(cid, "ground_reach", node.id, "the ground reach starts from standing")
        if stop is not None:
            return stop
        fp = await self._fresh_plan(cid, "ground_reach", node.id, phrase)
        if isinstance(fp, StepResult):
            fp.motions += n_up
            return fp
        t, plan = fp
        hand = str(plan.hand)
        ok, want, dist, (dx, dy) = pick_stance(tuple(plan.grasp_point_rb), "ground_reach", hand, self.lcfg)  # type: ignore[arg-type]
        if not ok:
            g = self._verdict(cid, "C1_stance", node.id, False, value=dist, measured={"grasp_point_rb": [round(x, 3) for x in plan.grasp_point_rb],
                              "distance_m": dist}, threshold={"stance_rb": list(want), "stance_tol_m": self.lcfg.pick.stance_tol_m},
                              code="OUT_OF_STANCE_BAND", note=f"grasp point {dist:.2f} m from the ground-reach stance")  # fmt: skip
            return self._fail(g, f"grasp point of '{phrase}' {dist:.2f} m from where the ground reach needs it", "standing too far / off to the side",
                              f"walk object='{phrase}' stance_for=ground_reach (about dx {dx:g}, dy {dy:g} m), then ground_reach")  # fmt: skip
        n = self.pick_retries.get(k, 0)
        lower = n * self.lcfg.pick.retry_lower_m
        h = (t.extents_m or (0.0, 0.0, 0.0))[2]
        floor_z = t.point_rb[2] - h / 2.0

        def lowered(p: Vec3, pl: Any = plan) -> Vec3:
            """R12 change of a retry: lower, but never below the plan's own minimum grasp height (its hand would be in
            the floor / table: ``checks.grasp_z_min_m`` = support + clearance + how far the hand reaches below its
            pinch centre), nor below the box bottom."""
            if not lower:
                return p
            zmin = (getattr(pl, "checks", None) or {}).get("grasp_z_min_m")
            lo = max(floor_z, float(zmin)) if zmin is not None else floor_z
            return (p[0], p[1], max(p[2] - lower, min(lo, p[2])))

        target = lowered(tuple(plan.grasp_point_rb))  # type: ignore[arg-type]
        lowered_m = float(tuple(plan.grasp_point_rb)[2]) - target[2]
        upd = self._plan_spec_fields(plan)
        text = self.lcfg.pick.ground_reach_text.format(obj=phrase, hand=hand, grasp=plan.grasp_type)
        try:
            spec = DCMotionSpec(text=text, kind="ground_reach", target_rb=target, hand=hand, grasp_type=plan.grasp_type,  # type: ignore[arg-type]
                                standoff_m=getattr(plan, "standoff_m", None), seed=n or None, **upd)  # fmt: skip
        except ValidationError as e:
            return self._refused(cid, node.id, gate_id, "MOTION_KIND_MISSING", f"ground_reach motion spec refused: {e.errors()[0]['msg']}"[:250],
                                 suggestion="the ground_reach motion kind is not in this build: reach another way (dc_motion reach)")  # fmt: skip
        prev = self.last_spec.get(node.id)
        if prev is not None:
            spec = spec.model_copy(update={"attempt_of": prev.fingerprint()})
        dec = self.guard.check(node.id, gate_id, spec.fingerprint())
        if not dec.allowed:
            return self._guard_refusal(cid, node.id, gate_id, dec.reason)
        at_min = ", the plan's minimum grasp height" if lowered_m < lower - 1e-6 else ""
        self.tried.setdefault(node.id, []).append(f"ground_reach {hand} -> {_p(target)}" + (f" (lowered {lowered_m * 100:.1f} cm{at_min}, seed {n})" if n else ""))
        self.pick_ref[k] = t
        pre = getattr(plan, "preshape_registers", None)
        if pre and len(pre) == 6 and self.d.hands is not None:  # the opening the plan checked against the box and its support
            reg = [int(v) for v in pre]
            self.ev.stage(cid, "ground_reach", "grasp", "running", f"pre-shape the {hand} hand for the planned {plan.grasp_type} grasp before "
                          f"the reach: finger registers {reg} (0 closed .. 1000 open)", "hand pre-shape")  # fmt: skip
            hres = await self.d.hands.approve_and_act(HandCommand(hand=hand, action="open", grasp_type=plan.grasp_type, registers=reg),  # type: ignore[arg-type]
                                                      f"pre-shape the {hand} Inspire hand for the {plan.grasp_type} grasp of '{phrase}'")  # fmt: skip
            if hres.stop == "rejected":
                return StepResult(ok=False, text=f"the user rejected the {hand} hand's pre-shape", stop="rejected", motions=n_up)
            if not hres.completed:
                g = self._verdict(cid, "motion_done", node.id, False, code="HAND_FAILED", source="inspire_hand", note=hres.note or hres.stop)
                self.ev.stage(cid, "ground_reach", "grasp", "failed", f"pre-shape failed: {hres.note or hres.stop}", "hand pre-shape")
                return self._fail(g, f"the {hand} hand did not pre-shape ({hres.stop}): no reach with a hand in an unknown shape",
                                  hres.note or hres.stop, "retry, or the other hand", motions=n_up)  # fmt: skip
            self.holding[hand] = False
            n_up += 1
            self.ev.stage(cid, "ground_reach", "grasp", "ok", f"{hand} hand pre-shaped: {hres.note or reg}"[:300], "hand pre-shape")
        summary = f"ground reach: crouch, {hand} hand open to the {plan.grasp_type} grasp of '{phrase}' at {_p(target)}"
        fail, motion, res = await self._run_motion(cid, "ground_reach", node.id, gate_id, spec, summary)
        self.last_spec[node.id] = spec
        if res is not None and res.approved:
            self.crouched[hand] = True
        if fail is not None:
            if fail.gate is not None:
                self.guard.record(node.id, gate_id, spec.fingerprint(), False, fail.gate.failure_code)
            return fail
        planner = self._planner()

        palm_off = self._palm_offset(hand)

        def goal_of(r: TargetObs) -> tuple[Vec3, Vec3]:
            """``(grasp point, palm goal)`` of the grasp re-planned on the re-perceived object (same hand), else the
            old grasp point moved with it. The palm goal is where the FK palm centre must be when the plan's hand
            point (its pinch centre) is on the grasp point (:func:`palm_goal_rb`)."""
            try:
                p2 = planner(r, hand=hand)
            except Exception:  # noqa: BLE001
                p2 = None
            if p2 is not None and getattr(p2, "feasible", False) and str(p2.hand) == hand:
                gp, src = lowered(tuple(p2.grasp_point_rb), p2), p2  # type: ignore[arg-type]
            else:
                d = tuple(a - b for a, b in zip(r.point_rb, t.point_rb))
                gp, src = tuple(a + b for a, b in zip(target, d)), plan  # type: ignore[assignment]
            return gp, palm_goal_rb(src, gp, palm_off)

        self.reach[hand] = _Reach(spec, motion, phrase, 0.0, goal_of)  # type: ignore[arg-type]
        r = await self._correct_loop(cid, "ground_reach", node.id, hand, None)
        r.motions += 1 + n_up
        return r

    async def _back_off(self, cid: str | None, tool: str, node_id: str, hand: str, phrase: str | None, why: str,
                        open_hand: bool = True) -> tuple[int, StepResult | None]:  # fmt: skip
        """Authored recovery after a missed / slipped grasp (R2, ``pick.back_off_on_miss``): open the hand (card) and,
        when crouched, stand up empty (DreamControl ``rise`` from the measured pose), so the recovery edge re-locates
        from a standing view. Returns ``(motions, stop)`` (``stop``: a rejection / safety stop = the run ends)."""
        if not self.lcfg.pick.back_off_on_miss:
            return 0, None
        n = 0
        if open_hand:
            self.ev.stage(cid, tool, "release", "running", f"{why}: open the {hand} hand before retrying")
            res = await self.d.hands.approve_and_act(HandCommand(hand=hand, action="open"), f"open the {hand} Inspire hand ({why})")  # type: ignore[arg-type]
            if res.stop == "rejected":
                return n, StepResult(ok=False, text=f"the user rejected 'open {hand}'", stop="rejected")
            n += 1
            self.holding[hand] = False
            self.ev.stage(cid, tool, "release", "ok" if res.completed else "failed", f"{hand} hand opened" if res.completed else f"open failed: {res.note}")
        m, stop = await self._rise_from_crouch(cid, tool, node_id, hand, why)
        return n + m, stop

    async def _rise_from_crouch(self, cid: str | None, tool: str, node_id: str, hand: str, why: str) -> tuple[int, StepResult | None]:
        """Stand up from the crouch of ``hand``'s ground reach (DreamControl ``rise`` from the MEASURED joints; the
        hand keeps what it holds). Returns ``(motions, stop)``; ``stop`` = a rejection / safety stop."""
        if not self.crouched.get(hand):
            return 0, None
        try:
            st = await self.d.state.read()
            text = (self.lcfg.pick.rise_text.format(obj="object", hand=hand) if self.holding.get(hand)
                    else self.lcfg.pick.rise_empty_text.format(hand=hand))  # fmt: skip
            spec = DCMotionSpec(text=text, kind="rise", hand=hand, **self._plan_spec_fields(None, st))  # type: ignore[arg-type]
        except ValidationError:
            return 0, None
        fail, _, res2 = await self._run_motion(cid, tool, node_id, "motion_done", spec, f"stand up ({why})", expect_contact=bool(self.holding.get(hand)))
        n = 0
        if res2 is not None and res2.approved:
            self.crouched[hand] = False
            n = 1
        if fail is not None and fail.stop:
            return n, fail
        return n, None

    async def _stand_up(self, cid: str | None, tool: str, node_id: str, why: str) -> tuple[int, StepResult | None]:
        """Authored (R2): a walk, an explore move, a standing reach and a new ground reach all start from standing;
        when the robot is still crouched after a ground reach, stand up first. Returns ``(motions, stop)``.

        Example:
            >>> import asyncio
            >>> asyncio.run(Steps(None, None, None, None, None)._stand_up(None, "walk", "w", "before walking"))
            (0, None)
        """
        n = 0
        for hand in [h for h, v in self.crouched.items() if v]:
            m, stop = await self._rise_from_crouch(cid, tool, node_id, hand, why)
            n += m
            if stop is not None:
                return n, stop
        return n, None

    async def reset_posture(self, cid: str | None) -> tuple[int, StepResult | None]:
        """Authored posture reset at a strategy reset: a hand that is down in a crouch opens (whatever it holds is
        set down where it is, on its support, never dropped from height) and the robot stands up, so the new strategy
        starts standing with a free view. A hand that holds something while STANDING keeps it (the new plan may start
        from ``holding``). Returns ``(motions, stop)`` (``stop``: a rejection / safety stop ends the run).

        Example:
            >>> import asyncio
            >>> asyncio.run(Steps(None, None, None, None, None).reset_posture(None))
            (0, None)
        """
        n = 0
        for hand in [h for h, v in self.crouched.items() if v]:
            if self.holding.get(hand):
                self.ev.stage(cid, "reflect", "release", "running", f"strategy reset: open the {hand} hand (crouched, the object stays on its support)")
                res = await self.d.hands.approve_and_act(HandCommand(hand=hand, action="open"), f"open the {hand} Inspire hand (strategy reset)")  # type: ignore[arg-type]
                if res.stop == "rejected":
                    return n, StepResult(ok=False, text=f"the user rejected 'open {hand}'", stop="rejected")
                n += 1
                self.holding[hand] = False
            m, stop = await self._rise_from_crouch(cid, "reflect", "strategy_reset", hand, "strategy reset")
            n += m
            if stop is not None:
                return n, stop
        return n, None

    async def rise(self, cid: str | None, node: SubtaskNode, args: dict[str, Any]) -> StepResult:
        """The ``rise`` tool: stand up holding the object (DreamControl ``rise`` from the measured crouched pose) ->
        card + SONIC -> C5 (finger force sustained AND the head camera sees the object risen, near the palm). A slip
        (force lost) opens the hand; a held object that is not seen risen is NOT dropped (Claude / recovery decide).

        Example: ``tests/unit/test_taskloop_pick.py``.
        """
        phrase = args["object"]
        k = _k(phrase)
        gate_id = node.gate or "C5_lift"
        hand = args.get("hand") or (getattr(self.grasp.get(k), "hand", None)) or next((h for h, v in self.holding.items() if v), None)
        if hand is None or not self.holding.get(hand):
            return self._refused(cid, node.id, gate_id, "NOT_HOLDING", f"rise refused: the {hand or 'no'} hand holds nothing (no passed grasp)",
                                 suggestion="hand grasp (gate C4_closure) first")  # fmt: skip
        st = await self.d.state.read()  # the stand-up starts from the MEASURED crouched joints
        try:
            spec = DCMotionSpec(text=self.lcfg.pick.rise_text.format(obj=phrase, hand=hand), kind="rise", hand=hand,  # type: ignore[arg-type]
                                **self._plan_spec_fields(None, st))  # fmt: skip
        except ValidationError as e:
            return self._refused(cid, node.id, gate_id, "MOTION_KIND_MISSING", f"rise motion spec refused: {e.errors()[0]['msg']}"[:250],
                                 suggestion="the rise motion kind is not in this build: lift with dc_motion kind retract instead")  # fmt: skip
        reach = self.reach.get(hand)
        spec = spec.model_copy(update={"attempt_of": reach.spec.fingerprint() if reach else None})
        # R12 key: the rise request + the reach it stands up from (not the measured start joints, which differ every read)
        bare = spec.model_copy(update={"start_q_mj": None}) if "start_q_mj" in DCMotionSpec.model_fields else spec
        gkey = bare.fingerprint() + (reach.spec.fingerprint() if reach else "")
        dec = self.guard.check(node.id, gate_id, gkey)
        if not dec.allowed:
            return self._guard_refusal(cid, node.id, gate_id, dec.reason)
        self.tried.setdefault(node.id, []).append(f"rise {hand}")
        fail, _, res = await self._run_motion(cid, "rise", node.id, gate_id, spec, f"rise: stand up holding '{phrase}' in the {hand} hand",
                                              expect_contact=True)  # fmt: skip
        if res is not None and res.approved:
            self.crouched[hand] = False
        if fail is not None:
            if fail.gate is not None:
                self.guard.record(node.id, gate_id, gkey, False, fail.gate.failure_code)
            return fail
        r = await self.eval_gate(cid, "rise", node, gate_id, phrase, res, f"stood up holding '{phrase}'", hand=hand)
        self.guard.record(node.id, gate_id, gkey, r.ok, r.gate.failure_code if r.gate else None)
        r.motions += 1
        return r

    # ------------------------------------------------------------------ hands + gates
    async def hand(self, cid: str | None, node: SubtaskNode, args: dict[str, Any]) -> StepResult:
        """The ``hand`` tool: approval card + Inspire action, then the node's tactile gate (R11).

        Example:
            >>> import asyncio
            >>> from agentic_humanoids.taskloop import fakes
            >>> from agentic_humanoids.taskloop.interfaces import RobotStateObs
            >>> s = fakes.FakeStateReader([RobotStateObs(stamp=0, q=[0.0] * 29, hand_force_n={"right": [0, 0, 2.0, 2.2, 3.0, 0]})])
            >>> st = Steps(None, s, None, None, fakes.FakeHandActuator())
            >>> r = asyncio.run(st.hand(None, SubtaskNode(id="g", tool="hand", gate="C4_closure"), {"hand": "right", "action": "grasp"}))
            >>> r.ok, st.holding["right"]
            (True, True)
        """
        cmd = HandCommand(hand=args["hand"], action=args["action"], grasp_type=args.get("grasp_type"), closing=float(args.get("closing", 1.0)))
        stage = "release" if cmd.action in ("open", "release") else "grasp"
        gate_id = node.gate or "motion_done"
        last = self.reach.get(cmd.hand)
        phrase = args.get("object") or (last.phrase if last else None)
        plan = self.grasp.get(_k(phrase)) if phrase and cmd.action in ("grasp", "close") else None
        if plan is not None and str(getattr(plan, "hand", "")) != cmd.hand:
            plan = None  # the plan is for the other hand: a plain jaw command, and the plan's contacts are not expected
        al = self.lcfg.pick.finger_aliases
        if plan is not None:
            ct = {al.get(str(k2), str(k2)): int(v) for k2, v in (getattr(plan, "close_targets", None) or {}).items()}
            upd: dict[str, Any] = {"close_targets": ct or None, "grasp_type": cmd.grasp_type or plan.grasp_type}
            sq, fs = getattr(plan, "squeeze_registers", None), getattr(plan, "force_set_registers", None)
            if sq and len(sq) == 6:  # the measured close: contact stop, then the squeeze from where the fingers met the box
                upd["squeeze_registers"] = [int(v) for v in sq]
                if fs and len(fs) == 6:
                    upd["force_set_registers"] = [int(v) for v in fs]
            cmd = cmd.model_copy(update=upd)
        fp = hashlib.sha1(json.dumps([cmd.model_dump(mode="json"), last.spec.fingerprint() if last else None], sort_keys=True).encode()).hexdigest()[:12]
        dec = self.guard.check(node.id, gate_id, fp)  # R12: an identical grasp after a failed one is refused
        if not dec.allowed:
            return self._guard_refusal(cid, node.id, gate_id, dec.reason)
        self.tried.setdefault(node.id, []).append(f"{cmd.action} {cmd.hand}")
        self.ev.stage(cid, "hand", stage, "running", f"approval card: {cmd.action} the {cmd.hand} hand")
        res = await self.d.hands.approve_and_act(cmd, f"{cmd.action} the {cmd.hand} Inspire hand" + (f" ({cmd.grasp_type})" if cmd.grasp_type else ""))
        if not res.approved:
            if res.stop == "rejected":
                return StepResult(ok=False, text=f"the user rejected '{cmd.action} {cmd.hand}'", stop="rejected")
        if not res.completed:
            g = self._verdict(cid, "motion_done", node.id, False, code="HAND_FAILED", source="inspire_hand", note=res.note or res.stop)
            self.guard.record(node.id, gate_id, fp, False, "HAND_FAILED")
            return self._fail(g, f"hand action did not complete ({res.stop})", res.note or res.stop)
        how = ("contact stop, then a squeeze from the measured contact" if cmd.squeeze_registers else f"finger targets {cmd.close_targets}")
        done = f"{cmd.action} {cmd.hand} done" + (f" (planned {cmd.grasp_type} grasp: {how})" if plan is not None else "")
        if plan is not None and gate_id in ("C3_contact", "C4_closure"):
            expected = [al.get(str(x), str(x)) for x in (getattr(plan, "expected_contacts", None) or [])]
            r = await self.eval_gate(cid, "hand", node, "C3_contact", phrase, res, done, hand=cmd.hand, expected=expected)
            if r.ok and gate_id == "C4_closure":
                r = await self.eval_gate(cid, "hand", node, "C4_closure", phrase, res, r.text, hand=cmd.hand, close_targets=cmd.close_targets)
        else:
            r = await self.eval_gate(cid, "hand", node, gate_id, args.get("object"), res, done, hand=cmd.hand)
        self.guard.record(node.id, gate_id, fp, r.ok, r.gate.failure_code if r.gate else None)
        if r.ok:
            self.holding[cmd.hand] = cmd.action in ("grasp", "close")
        self.ev.stage(cid, "hand", stage, "ok" if r.ok else "failed", r.text)
        r.motions += 1
        if not r.ok and plan is not None and phrase:  # missed grasp: open + stand up, then the next try changes the grasp
            k = _k(phrase)
            self.pick_retries[k] = self.pick_retries.get(k, 0) + 1
            n, stop = await self._back_off(cid, "hand", node.id, cmd.hand, phrase, f"grasp missed ({r.gate.failure_code if r.gate else 'fail'})")
            r.motions += n
            if stop is not None:
                return stop
            r.text += (f"; backed off (hand opened{', stood up' if n > 1 else ''}); the next ground_reach lowers the grasp point "
                       f"{self.pick_retries[k] * self.lcfg.pick.retry_lower_m * 100:.0f} cm with a new seed (R12)")
        return r

    async def _pick_c1(self, cid: str | None, tool: str, node: SubtaskNode, phrase: str, t: TargetObs, stance: tuple[str, str | None],
                       done_text: str) -> StepResult:  # fmt: skip
        """C1 of a pick: the grasp point (re-planned on this fresh view when a plan exists) vs ``pick.stance_rb``."""
        k = _k(phrase)
        stance_for, hand = stance
        aim, src = t.point_rb, "object point"
        if k in self.grasp:
            if self.grasp_frame.get(k) != t.frame_id:
                _, fail = await self._plan_grasp(cid, tool, node.id, "grasp_planned", phrase, t, "re-planned on the fresh view: the robot moved")
                if fail is not None and not fail.ok:
                    return fail
            aim, src = tuple(self.grasp[k].grasp_point_rb), "planned grasp point"  # type: ignore[assignment]
            hand = hand or str(self.grasp[k].hand)
        ok, want, dist, (dx, dy) = pick_stance(aim, stance_for, hand or "right", self.lcfg)  # type: ignore[arg-type]
        g = self._verdict(cid, "C1_stance", node.id, ok, value=dist, measured={"aim_rb": [round(x, 3) for x in aim], "aim": src, "distance_m": dist},
                          threshold={"stance_rb": list(want), "stance_tol_m": self.lcfg.pick.stance_tol_m, "for": stance_for},
                          code="OUT_OF_STANCE_BAND", note=f"{src} {dist:.2f} m from the {stance_for} stance")  # fmt: skip
        self.ev.stage(cid, tool, "plan", "ok" if ok else "failed", f"{src} of '{phrase}' at {_p(aim)} m: {dist * 100:.0f} cm from the "
                      f"{stance_for} stance {_p(want)} (tol {self.lcfg.pick.stance_tol_m * 100:.0f} cm)", "stance (C1)",
                      {"target_rb": aim, "goal_rb": [want[0], want[1], aim[2]], "distance_m": dist})  # fmt: skip
        txt = f"{done_text}; {src} of '{phrase}' {dist * 100:.0f} cm from the {stance_for} stance"
        if ok:
            return StepResult(ok=True, text=txt, gate=g)
        return self._fail(g, txt, "the walk ended off the stance (odometry / perception)", f"walk object='{phrase}' stance_for={stance_for} again "
                          f"(about dx {dx:g}, dy {dy:g} m)")  # fmt: skip

    async def _lift(self, cid: str | None, tool: str, node: SubtaskNode, phrase: str | None, hand: str | None, done_text: str) -> StepResult:
        """C5: finger force sustained (``pick.lift_sustain_reads`` reads, each at least ``gates.lift_min_fingers``
        fingers at ``gates.lift_force_n``) decides (tactile); the head camera's re-located object must have risen
        ``pick.lift_min_rise_m`` above its pre-grasp height and sit within ``pick.lift_max_palm_dist_m`` of the FK palm
        (geometric vote; its FAIL overrides, R11). A slip (force lost) opens the hand; a held object not seen risen
        stays held (never dropped from height)."""
        import asyncio

        from agentic_humanoids.taskloop.perceive.verify import check_lift

        gt, pc = self.lcfg.gates, self.lcfg.pick
        if hand is None:  # a C5 node without a hand: the hand of the object's grasp plan, else the hand that holds
            hand = (getattr(self.grasp.get(_k(phrase)), "hand", None) if phrase else None) or next((h for h, v in self.holding.items() if v), None)
            hand = str(hand) if hand else None
        reads: list[list[float]] = []
        state = None
        for i in range(pc.lift_sustain_reads):
            if i:
                await asyncio.sleep(pc.lift_sustain_interval_s)
            state = await self.d.state.read()
            f = self._forces(state, hand)
            if f is None:
                g = self._verdict(cid, "C5_lift", node.id, None, code="NO_TACTILE", note=f"no force reading for the {hand} hand")
                return self._fail(g, f"{done_text}; no Inspire force reading", "hand state not read", "check the hand connection")
            reads.append(f)
        per = [sum(1 for x in f if x >= gt.lift_force_n) for f in reads]
        force_ok = all(n >= gt.lift_min_fingers for n in per)
        k = _k(phrase) if phrase else None
        ref = self.pick_ref.get(k) if k else None
        palm = state.palm_rb.get(hand) if state is not None and hand else None  # type: ignore[call-overload]
        if ref is None or phrase is None:
            lc = None
            vis = Vote(source="head_rgbd_lift", sensor_kind="geometric", passed=False, note="no pre-grasp view of the object to compare")
        else:
            r, _tried = await self._locate_retries(cid, tool, phrase)
            if isinstance(r, TargetObs):
                self.targets[k] = r  # type: ignore[index]
                self.fresh.add(k)  # type: ignore[arg-type]
            lc = check_lift(ref, r, pc.lift_min_rise_m, pc.lift_max_palm_dist_m, palm)
            vis = Vote(source="head_rgbd_lift", sensor_kind="geometric", passed=lc.passed, value=lc.rise_m, note=lc.note)
            self.ev.stage(cid, tool, "verify", "ok" if lc.passed else "failed", f"head camera: {lc.note}", "lift (C5)",
                          {"kind": "lift", **lc.measured(), "target_rb": r.point_rb if isinstance(r, TargetObs) else None,
                           "palm_rb": palm, "min_rise_m": pc.lift_min_rise_m})  # fmt: skip
        meas = {"fingers_loaded_per_read": per, "forces_n_last": [round(x, 2) for x in reads[-1]], **(lc.measured() if lc else {})}
        thr = {"force_n": gt.lift_force_n, "min_fingers": gt.lift_min_fingers, "reads": pc.lift_sustain_reads,
               "min_rise_m": pc.lift_min_rise_m, "max_palm_dist_m": pc.lift_max_palm_dist_m}  # fmt: skip
        vcode = (lc.code if lc else "NO_LIFT_REFERENCE") or "NOT_LIFTED"
        g = self._verdict(cid, "C5_lift", node.id, force_ok, value=min(per), measured=meas, threshold=thr, code="LOST_AFTER_LIFT",
                          secondary=[vis], override_code=vcode)  # fmt: skip
        txt = (f"{done_text}; force held on {min(per)}+ finger(s) over {len(per)} reads" if force_ok else
               f"{done_text}; force lost: fingers loaded per read {per}") + (f"; camera: {lc.note}" if lc else "; camera: no pre-grasp view")  # fmt: skip
        if g.passed:
            return StepResult(ok=True, text=txt, gate=g)
        motions = 0
        if not force_ok and hand:  # slipped: the hand holds nothing; open it (and stand up if still crouched)
            motions, stop = await self._back_off(cid, tool, node.id, hand, phrase, "lost the object in the lift")
            if stop is not None:
                return stop
            if k:
                self.pick_retries[k] = self.pick_retries.get(k, 0) + 1
        res = self._fail(g, txt, "slipped out of the hand" if not force_ok else "held, but the camera does not confirm it left its support",
                         "re-locate, re-plan the grasp, retry with a change" if not force_ok else
                         "keep holding; look again (locate, then the C5 check); never open the hand at height")  # fmt: skip
        res.motions = motions
        return res

    def _forces(self, state: Any, hand: str | None) -> list[float] | None:
        if hand is None:
            return None
        f = state.hand_force_n.get(hand)
        return [float(x) for x in f] if f else None

    async def eval_gate(self, cid: str | None, tool: str, node: SubtaskNode, gate_id: str, phrase: str | None,
                        res: ExecutionResult | None, done_text: str, hand: str | None = None,
                        measured_extra: dict[str, Any] | None = None, stance: tuple[str, str | None] | None = None,
                        expected: list[str] | None = None, close_targets: dict[str, int] | None = None) -> StepResult:  # fmt: skip
        """Evaluate a postcondition gate after a step (C2 is the reach's own loop). ``measured_extra``: more measured
        numbers for a ``motion_done`` verdict (a walk's LiDAR displacement). ``stance``: ``(reach kind, hand)`` of a
        pick's C1 (the grasp point vs ``pick.stance_rb``, :func:`pick_stance`). ``expected``: the finger names a grasp
        plan expects in contact (C3); ``close_targets``: its finger targets (C4 stalled-short check). C5 is the force
        sustained over ``pick.lift_sustain_reads`` reads AND the head camera's lift check (``perceive.verify.check_lift``).

        Example:
            >>> import asyncio
            >>> st = Steps(None, None, None, None, None)
            >>> asyncio.run(st.eval_gate(None, "walk", SubtaskNode(id="w", tool="walk"), "motion_done", None, None, "walked")).ok
            True
        """
        gt = self.lcfg.gates
        hand = hand or node.inputs.get("hand")
        if gate_id in ("motion_done",):
            g = self._verdict(cid, gate_id, node.id, True, measured={"completed": True, **(measured_extra or {})})
            return StepResult(ok=True, text=done_text, gate=g)
        if gate_id in ("C0_target_fresh", "explore_found", "C1_stance", "C7_place"):
            ph = phrase or next(iter(self.targets), None)
            if ph is None:
                g = self._verdict(cid, gate_id, node.id, None, code="NO_OBJECT", note="no object to check")
                return self._fail(g, f"{gate_id}: no object to check", "the node names no object", "add an object input")
            r, tried = await self._locate_retries(cid, tool, ph)
            c0 = await self._c0(cid, node.id, "C0_target_fresh", ph, r, tried, tool)
            if not c0.ok or gate_id in ("C0_target_fresh", "explore_found"):
                c0.text = f"{done_text}; {c0.text}"
                return c0
            t = self.targets[_k(ph)]
            if gate_id == "C1_stance" and stance is not None:
                return await self._pick_c1(cid, tool, node, ph, t, stance, done_text)
            if gate_id == "C1_stance":
                issues = stance_check(t.point_rb, self.cfg)
                g = self._verdict(cid, gate_id, node.id, not issues, measured={"target_rb": [round(x, 3) for x in t.point_rb]},
                                  threshold={"band_x_m": self.cfg.stance.band_x_m, "band_y_m": self.cfg.stance.band_y_m,
                                             "band_z_m": self.cfg.stance.band_z_m}, code="OUT_OF_STANCE_BAND", note="; ".join(issues))  # fmt: skip
                if issues:
                    dx, dy = suggest_walk(t.point_rb, self.cfg, self.lcfg.stance.walk_margin_m)
                    return self._fail(g, f"{done_text}; still outside the stance band: {'; '.join(issues)}", "stance",
                                      f"walk dx_m={dx:g} dy_m={dy:g}")  # fmt: skip
                return StepResult(ok=True, text=f"{done_text}; '{ph}' inside the stance band at {_p(t.point_rb)}", gate=g)
            goal = self.place_goal.get(_k(ph)) or self.place_goal.get("_place")
            if goal is None:
                g = self._verdict(cid, gate_id, node.id, None, code="NO_PLACE_GOAL", note="no place motion before")
                return self._fail(g, "C7: no place goal", "no place motion before this gate", "dc_motion kind place first")
            d = math.dist(t.point_rb, goal)
            g = self._verdict(cid, gate_id, node.id, d <= gt.place_tol_m, value=round(d, 4), measured={"place_error_m": round(d, 4)},
                              threshold={"place_tol_m": gt.place_tol_m}, code="NOT_AT_PLACE")  # fmt: skip
            if g.passed:
                return StepResult(ok=True, text=f"{done_text}; '{ph}' {d * 100:.1f} cm from the place goal", gate=g)
            return self._fail(g, f"{done_text}; '{ph}' {d * 100:.1f} cm from the place goal", "place missed", "re-place")
        if gate_id == "C5_lift":
            return await self._lift(cid, tool, node, phrase, hand, done_text)
        if gate_id in ("C3_contact", "C4_closure", "C8_release"):
            state = await self.d.state.read()
            f = self._forces(state, hand)
            if f is None:
                g = self._verdict(cid, gate_id, node.id, None, code="NO_TACTILE", note=f"no force reading for the {hand} hand")
                return self._fail(g, f"{done_text}; no Inspire force reading", "hand state not read", "check the hand connection")
            if gate_id == "C8_release":
                mx = max(f)
                g = self._verdict(cid, gate_id, node.id, mx <= gt.release_max_force_n, value=round(mx, 3), measured={"max_force_n": round(mx, 3)},
                                  threshold={"release_max_force_n": gt.release_max_force_n}, code="STILL_HOLDING")  # fmt: skip
                txt = f"{done_text}; max finger force {mx:.2f} N"
                return StepResult(ok=True, text=txt, gate=g) if g.passed else self._fail(g, txt, "object stuck in the hand", "open again")
            thr_n, min_n = {"C3_contact": (gt.contact_force_n, gt.contact_min_fingers), "C4_closure": (gt.closure_force_n, gt.closure_min_fingers)}[gate_id]
            loaded = [i for i, x in enumerate(f) if x >= thr_n]
            thumb = gt.thumb_index in loaded
            ok = len(loaded) >= min_n and (thumb or gate_id != "C3_contact")
            code = {"C3_contact": "NO_CONTACT", "C4_closure": "NO_CLOSURE_FORCE"}[gate_id]
            meas: dict[str, Any] = {"fingers_loaded": len(loaded), "thumb_loaded": thumb, "forces_n": [round(x, 2) for x in f]}
            thr: dict[str, Any] = {"force_n": thr_n, "min_fingers": min_n}
            names = self.lcfg.pick.finger_names
            sec: list[Vote] = []
            if gate_id == "C3_contact" and expected and self.lcfg.pick.require_expected_contacts:
                want = [names.index(n) for n in expected if n in names]
                missing = [names[i] for i in want if i not in loaded]
                meas["expected_contacts"], meas["missing_contacts"] = list(expected), missing
                ok = ok and not missing
                code = "MISSING_CONTACTS" if missing and len(loaded) >= min_n else code
            ang = (state.hand_angles or {}).get(hand) if hand else None
            if gate_id == "C4_closure" and close_targets and ang:  # angles = closing 0..1; registers 0 = closed, 1000 = open
                stalled = [n for n, reg in close_targets.items() if n in names and float(ang[names.index(n)])
                           < (1000 - int(reg)) / 1000.0 - gt.closure_stall_margin]  # fmt: skip
                meas["stalled_short"] = stalled
                sec.append(Vote(source="inspire_finger_angles_vs_plan", sensor_kind="tactile", passed=len(stalled) >= min_n,
                                value=len(stalled), note="fingers stopped short of their planned targets = something is between them"))  # fmt: skip
            g = self._verdict(cid, gate_id, node.id, ok, value=len(loaded), measured=meas, threshold=thr, code=code, secondary=sec,
                              override_code="CLOSED_PAST_OBJECT")  # fmt: skip
            txt = f"{done_text}; {len(loaded)} finger(s) at >= {thr_n:g} N" + (" incl. thumb" if thumb else "")
            if meas.get("missing_contacts"):
                txt += f"; planned contacts missing: {', '.join(meas['missing_contacts'])}"
            if "stalled_short" in meas:
                txt += f"; {len(meas['stalled_short'])} finger(s) stalled short of the planned targets"
            if g.passed:
                return StepResult(ok=True, text=txt, gate=g)
            return self._fail(g, txt, "no load on the fingers: missed or slipped", "open, re-perceive, re-plan the grasp, re-approach (a change)")
        if gate_id == "C2_pregrasp":
            obj = phrase or node.obj
            if hand and hand in self.reach and obj and _k(self.reach[hand].phrase) == _k(obj):
                return await self._correct_loop(cid, tool, node.id, hand, 0)
            g = self._verdict(cid, gate_id, node.id, None, code="NO_REACH", note="C2 needs a reach toward an object with a hand")
            return self._fail(g, "C2 needs a reach toward an object with a hand", "", "dc_motion kind reach with object and hand")
        g = self._verdict(cid, gate_id, node.id, None, code="UNKNOWN_GATE")
        return self._fail(g, f"gate {gate_id} cannot be evaluated here", "", "replan with another gate", replan=True)
