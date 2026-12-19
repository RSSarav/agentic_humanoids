"""Interfaces of the generic task loop: the data types every track exchanges and the Protocols they implement.

One import point for the tracks: everything of :mod:`.vocab`, :mod:`.graph`, :mod:`.gates` and :mod:`.catalogue` is
re-exported here. Frames: ``*_rb`` = ``robot_base`` (yaw-only base frame captured at the observation, x forward, y left,
z up from the foot soles), metres. Robot I/O is ``async`` (the run's one :class:`~agentic_humanoids.real.robot_link.RobotLink`
ssh master + :mod:`~agentic_humanoids.real.run_log`, never a subprocess per call); pure checks are synchronous.

Research patterns (``internal/reports`` harness report) by where they live:
R1 GaP typed plan graph -> :mod:`.graph`; R2 BT/GaP authored local recovery -> :class:`RecoveryEdge` + :class:`RetryGuard`;
R3 Inner Monologue -> :class:`StepFeedback`; R4 HERO error estimation -> :func:`hero_decision` / :class:`VerifyResult`;
R5 Being-0 stance -> :func:`stance_check`, explore moves; R6 REFLECT -> :class:`FailureExplanation`; R7 Text2Motion /
AutoTAMP feasibility -> :class:`FeasibilityReport` / :meth:`MotionGenerator.feasibility`; R8 DoReMi / Code-as-Monitor ->
:class:`Monitor` / :class:`MonitorBreach`; R9 self-verification (KnowNo's doubt test, settled by sensing) -> :meth:`TargetObs.is_ambiguous`; R10 CaP-X ->
:mod:`.catalogue`, :meth:`Perceiver.visual_diff`; R11 verifier rule -> :func:`decide`; R12 retry must change something ->
:class:`RetryGuard`, :meth:`DCMotionSpec.fingerprint`; R13 gate log -> :class:`GateLog`.

Example (a located target, the standoff it implies, and the HERO decision on a measured error):
    >>> from agentic_humanoids.taskloop.config import TaskloopConfig
    >>> cfg = TaskloopConfig()
    >>> t = TargetObs(phrase="red cup", point_rb=(0.42, -0.1, 0.8), extents_m=(0.08, 0.08, 0.12), confidence=0.9,
    ...               frame_id="f12", stamp=10.0, method="detect+segment+deproject")
    >>> round(standoff_m(t.extents_m[0], "power", cfg), 3)
    0.07
    >>> v = verify_palm((0.39, -0.10, 0.80), t.point_rb, "right", cfg); v.decision, round(v.norm_m, 3), v.within_tol
    ('ik_correct', 0.03, False)
    >>> [round(x, 3) for x in v.shift_rb]          # goal shift = -1.6 x (palm - target): aim 4.8 cm further
    [0.048, 0.0, 0.0]
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field

from agentic_humanoids.schemas.base import AHModel
from agentic_humanoids.taskloop.catalogue import TOOLS, ToolSpec, claude_tools, validate_tool_call
from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.gates import (FailureExplanation, GateLog, GateResult, RetryDecision, RetryGuard, StepFeedback,
                                              Vote, decide, summarize_history)  # fmt: skip
from agentic_humanoids.taskloop.graph import GraphIssue, RecoveryEdge, SubtaskNode, TaskGraph, static_check
from agentic_humanoids.taskloop.vocab import (EXPLORE_KINDS, GATES, HANDS, PRECONDITIONS, Decision, ExploreKind, GateDef,
                                              GraspType, Hand, HandAction, MotionKind, SensorKind, StopReason)  # fmt: skip

__all__ = [
    # vocabulary / graph / gates / catalogue (re-exported)
    "Hand", "ExploreKind", "HandAction", "GraspType", "MotionKind", "SensorKind", "Decision", "StopReason", "HANDS",
    "EXPLORE_KINDS", "PRECONDITIONS", "GATES", "GateDef", "TaskGraph", "SubtaskNode", "RecoveryEdge", "GraphIssue",
    "static_check", "GateResult", "Vote", "decide", "FailureExplanation", "RetryGuard", "RetryDecision", "GateLog",
    "StepFeedback", "summarize_history", "ToolSpec", "TOOLS", "claude_tools", "validate_tool_call",
    # observations
    "Vec3", "TargetObs", "NotFound", "RobotStateObs",
    # explore
    "ExploreMove", "LocationHypothesis", "ExploreStep",
    # motion
    "WalkSpec", "DCMotionSpec", "HandCommand", "ExportChecks", "FeasibilityReport", "GeneratedMotion",
    # execution / verification
    "MonitorBreach", "ExecutionResult", "VerifyResult",
    # pure helpers
    "standoff_m", "hero_decision", "verify_palm", "stance_check",
    # protocols
    "Perceiver", "StateReader", "MotionGenerator", "Executor", "HandActuator", "Monitor", "UserAsker",
]  # fmt: skip

Vec3 = tuple[float, float, float]


def _norm(v: Vec3) -> float:
    return math.sqrt(sum(x * x for x in v))


# ------------------------------------------------------------------------------------------------ observations
class TargetObs(AHModel):
    """A located object in ``robot_base`` (``Perceiver.locate_rb``).

    ``extents_m`` = (depth along x / approach, width along y, height along z) of the object's measured points;
    ``confidence`` the detector score of the chosen candidate, ``second_score`` the next candidate's (R9);
    ``evidence`` short facts for the cards / log (mask pixels, valid depth fraction, image path), never raw images.

    Example:
        >>> t = TargetObs(phrase="cup", point_rb=(0.4, 0, 0.8), confidence=0.6, second_score=0.55, frame_id="f1", stamp=1.0)
        >>> t.is_ambiguous(min_confidence=0.35, margin=0.1), t.age_s(3.5)
        (True, 2.5)
    """

    kind: Literal["target"] = "target"
    phrase: str
    point_rb: Vec3
    extents_m: Vec3 | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    second_score: float | None = Field(default=None, ge=0.0, le=1.0)
    n_candidates: int = Field(default=1, ge=1)
    frame_id: str
    stamp: float
    method: str = "detect+segment+deproject"
    depth_source: str = "head_rgbd"
    evidence: dict[str, Any] = Field(default_factory=dict)

    def is_ambiguous(self, min_confidence: float, margin: float) -> bool:
        """R9: low confidence, or a second candidate within ``margin`` of the best (raw detector candidates; the C0
        gate first merges detections of the same physical object, ``perceive.verify.distinct_candidates``, and the
        task loop resolves real doubt by sensing: never by guessing, never by asking).

        Example: see the class docstring.
        """
        return self.confidence < min_confidence or (self.second_score is not None and self.confidence - self.second_score < margin)

    def age_s(self, now: float) -> float:
        """Seconds since the frame (C0 freshness).

        Example: see the class docstring.
        """
        return max(0.0, now - self.stamp)


class NotFound(AHModel):
    """``locate_rb`` found nothing usable: why, what was tried, the best rejected score.

    Example:
        >>> NotFound(phrase="cup", reason="no detection above 0.35", tried=["detect"], best_score=0.2).kind
        'not_found'
    """

    kind: Literal["not_found"] = "not_found"
    phrase: str
    reason: str
    tried: list[str] = Field(default_factory=list)
    best_score: float | None = None
    frame_id: str | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)  # frame picture + every detection box (chat), as TargetObs


class RobotStateObs(AHModel):
    """One proprioceptive snapshot (``rt/lowstate`` + Inspire hand state), with the palm points by FK.

    ``q`` 29 body joints (MuJoCo/SDK order, rad); ``base_pos_w`` / ``base_yaw_rad`` the base estimate;
    ``imu_rpy_rad`` pelvis IMU roll / pitch / yaw; ``palm_rb`` per hand: FK on ``q`` + the Inspire palm offset
    (``palm_centre_m`` of ``configs/real/inspire_hand_model.yaml``); ``hand_force_n`` / ``hand_angles`` per hand
    (Inspire order: little, ring, middle, index, thumb bend, thumb rotation), absent when not read.

    Example:
        >>> s = RobotStateObs(stamp=0.0, q=[0.0] * 29, palm_rb={"right": (0.3, -0.2, 0.9)})
        >>> s.palm("right"), round(s.tilt_deg(), 1)
        ((0.3, -0.2, 0.9), 0.0)
    """

    stamp: float
    q: list[float] = Field(min_length=29, max_length=29)
    dq: list[float] | None = None
    base_pos_w: Vec3 = (0.0, 0.0, 0.0)
    base_yaw_rad: float = 0.0
    imu_rpy_rad: Vec3 = (0.0, 0.0, 0.0)
    palm_rb: dict[Hand, Vec3] = Field(default_factory=dict)
    hand_force_n: dict[Hand, list[float]] = Field(default_factory=dict)
    hand_angles: dict[Hand, list[float]] = Field(default_factory=dict)
    source: str = "lowstate"

    def palm(self, hand: Hand) -> Vec3:
        """The palm point of ``hand`` (``KeyError`` when FK was not computed for it).

        Example: see the class docstring.
        """
        return self.palm_rb[hand]

    def tilt_deg(self) -> float:
        """IMU tilt magnitude (roll, pitch), degrees (R8 monitor input).

        Example: see the class docstring.
        """
        return math.degrees(math.hypot(self.imu_rpy_rad[0], self.imu_rpy_rad[1]))


# ------------------------------------------------------------------------------------------------ explore
class ExploreMove(AHModel):
    """One small bounded explore move, each behind an approval card. With the default ``walk.explore_*: planner``
    (``configs/taskloop_motion.yaml``) steps are SONIC planner walks, turns planner turns in place, look lower a held
    SONIC squat and stand tall a stand; with ``dreamcontrol`` each is a live DreamControl clip.

    ``magnitude``: metres for ``back`` / ``forward`` / ``walk`` (> 0), signed metres for ``sidestep`` (+ left), signed
    degrees for ``turn`` (+ left, any angle), pelvis drop in metres for ``look_lower`` (squat-and-lean with knees / hips;
    the adapter rejects waist roll / pitch), 0 for ``stand_tall``.

    Example:
        >>> from agentic_humanoids.taskloop.config import TaskloopConfig
        >>> cfg = TaskloopConfig()
        >>> ExploreMove(kind="turn", magnitude=-30, reason="cup likely on the right table").check(cfg)
        []
        >>> ExploreMove(kind="back", magnitude=0.8).check(cfg)
        ['back 0.8 m exceeds max_step_m 0.5']
        >>> ExploreMove(kind="sidestep", magnitude=0.2).displacement_m(), ExploreMove(kind="turn", magnitude=45).displacement_m()
        (0.2, 0.0)
    """

    kind: ExploreKind
    magnitude: float = 0.0
    reason: str = ""

    def displacement_m(self) -> float:
        """Base displacement this move adds to the explore budget (turns and postures add none).

        Example: see the class docstring.
        """
        return abs(self.magnitude) if self.kind in ("back", "forward", "sidestep", "walk") else 0.0

    def check(self, cfg: TaskloopConfig) -> list[str]:
        """Bound violations against ``cfg.explore`` (empty = within bounds).

        Example: see the class docstring.
        """
        e, m, k = cfg.explore, self.magnitude, self.kind
        lim = {"back": e.max_step_m, "forward": e.max_step_m, "walk": e.max_walk_m, "look_lower": e.max_look_lower_m}
        if k in lim:
            if m <= 0:
                return [f"{k} magnitude must be > 0, got {m:g}"]
            name = {"back": "max_step_m", "forward": "max_step_m", "walk": "max_walk_m", "look_lower": "max_look_lower_m"}[k]
            return [f"{k} {m:g} m exceeds {name} {lim[k]:g}"] if m > lim[k] else []
        if k == "sidestep":
            return [] if 0 < abs(m) <= e.max_sidestep_m else [f"sidestep |{m:g}| m outside (0, {e.max_sidestep_m:g}]"]
        if k == "turn":
            return [] if 0 < abs(m) <= e.max_turn_deg else [f"turn |{m:g}| deg outside (0, {e.max_turn_deg:g}]"]
        return [] if m == 0 else [f"stand_tall takes no magnitude, got {m:g}"]


class LocationHypothesis(AHModel):
    """Claude's ranked guess of where a not-found object is (explore step 1), with the small move toward it.

    Example:
        >>> h = LocationHypothesis(where="on the table to my left", reason="the other cups are there", likelihood=0.6,
        ...                        suggested=ExploreMove(kind="turn", magnitude=40))
        >>> h.suggested.kind
        'turn'
    """

    where: str
    reason: str
    likelihood: float = Field(ge=0.0, le=1.0)
    suggested: ExploreMove | None = None


class ExploreStep(AHModel):
    """One explore iteration: the hypotheses, the move made, what the re-locate gave, the text visual diff (R10).

    Example:
        >>> ExploreStep(index=0, level=0, result=NotFound(phrase="cup", reason="none")).result.kind
        'not_found'
    """

    index: int = Field(ge=0)
    level: Literal[0, 1, 2, 3, 4] = 2  # 0 retry frame, 1 hypotheses, 2 small move, 3 walk, 4 escalate
    hypotheses: list[LocationHypothesis] = Field(default_factory=list)
    move: ExploreMove | None = None
    result: TargetObs | NotFound | None = None
    visual_diff: str = ""


# ------------------------------------------------------------------------------------------------ motion
class WalkSpec(AHModel):
    """A walk in the current ``robot_base``: forward ``dx_m``, left ``dy_m``, turn ``dyaw_deg`` (+ left).

    Example:
        >>> round(WalkSpec(dx_m=0.3, dy_m=0.4).distance_m(), 2)
        0.5
    """

    dx_m: float = 0.0
    dy_m: float = 0.0
    dyaw_deg: float = 0.0

    def distance_m(self) -> float:
        """Planar distance.

        Example: see the class docstring.
        """
        return math.hypot(self.dx_m, self.dy_m)


class DCMotionSpec(AHModel):
    """What to generate with DreamControl (live, every motion): text + optional target and hand.

    ``target_rb`` the object point (``robot_base``); ``goal_shift_rb`` the HERO shift added to it (R4);
    ``standoff_m`` stop distance before the target along the approach (:func:`standoff_m`); ``walk`` for walks;
    ``attempt_of`` the spec this one retries (R12: :meth:`fingerprint` must differ from it).

    Example:
        >>> a = DCMotionSpec(text="reach the red cup with the right hand", kind="reach", target_rb=(0.4, -0.1, 0.8),
        ...                  hand="right", standoff_m=0.07)
        >>> b = a.model_copy(update={"goal_shift_rb": (0.03, 0.0, 0.0)})
        >>> a.fingerprint() == b.fingerprint(), [round(x, 2) for x in b.goal_rb()]
        (False, [0.43, -0.1, 0.8])
    """

    text: str = Field(min_length=1, max_length=300)
    kind: MotionKind = "reach"
    target_rb: Vec3 | None = None
    goal_shift_rb: Vec3 = (0.0, 0.0, 0.0)
    hand: Hand | None = None
    standoff_m: float | None = Field(default=None, ge=0.0)
    walk: WalkSpec | None = None
    explore: ExploreMove | None = None
    seed: int | None = None
    attempt_of: str | None = None
    # [track M addition, backward compatible] the grasp type of a reach (``dc_motion`` tool argument): picks the API-1
    # skill and the approach direction of the standoff (configs/taskloop_motion.yaml skills.reach / reach.approach)
    grasp_type: GraspType | None = None

    def goal_rb(self) -> Vec3 | None:
        """``target_rb + goal_shift_rb`` (None without a target).

        Example: see the class docstring.
        """
        if self.target_rb is None:
            return None
        t, s = self.target_rb, self.goal_shift_rb
        return (t[0] + s[0], t[1] + s[1], t[2] + s[2])

    def fingerprint(self) -> str:
        """Stable hash of every input that changes the motion (R12: an identical retry is refused). Floats are
        rounded to 1 mm / 0.1 deg so noise alone is not "a change".

        Example: see the class docstring.
        """
        d = self.model_dump(exclude={"attempt_of"})

        def r(x: Any) -> Any:
            if isinstance(x, float):
                return round(x, 3)
            if isinstance(x, (list, tuple)):
                return [r(y) for y in x]
            if isinstance(x, dict):
                return {k: r(v) for k, v in sorted(x.items())}
            return x

        return hashlib.sha1(json.dumps(r(d), sort_keys=True).encode()).hexdigest()[:12]


class HandCommand(AHModel):
    """An Inspire hand action (``hand`` tool); always an approval card (it moves the robot).

    Example:
        >>> HandCommand(hand="right", action="grasp", grasp_type="power").closing
        1.0
        >>> HandCommand(hand="right", action="grasp", squeeze_registers=[180, 180, 180, 180, 144, 0]).squeeze_registers[4]
        144
    """

    hand: Hand
    action: HandAction
    grasp_type: GraspType | None = None
    closing: float = Field(default=1.0, ge=0.0, le=1.0)  # fraction of the joint ranges (configs/real/hand_grasps.yaml)
    # [loop track addition, backward compatible] per-finger close targets of a planned grasp (``GraspPlan.close_targets``:
    # finger name of ``perceive.state.INSPIRE_ORDER`` -> Inspire angle register, 0 = closed, 1000 = open); None = jaw
    # command from ``closing``
    close_targets: dict[str, int] | None = None
    # [loop track addition, backward compatible] the MEASURED close of a planned grasp (``taskloop.grasp_plan``; the
    # sequence the grasp rig ran, ``sim.grasp_rig`` close mode ``driver_squeeze``). All in Inspire register order
    # (little, ring, middle, index, thumb bend, thumb rotation), angle registers 0 = closed .. 1000 = open:
    # ``registers`` with ``open``: the hand goes to this PRE-SHAPE (``GraspPlan.preshape_registers``) instead of fully
    # open; ``squeeze_registers`` with ``grasp`` / ``close``: after the jaw close and its contact stop, every finger that
    # stopped on the object is commanded this much further closed than where it met it (``GraspPlan.squeeze_registers``);
    # ``force_set_registers``: FORCE_SET written before that squeeze (the hand stops pressing there)
    registers: list[int] | None = Field(default=None, min_length=6, max_length=6)
    squeeze_registers: list[int] | None = Field(default=None, min_length=6, max_length=6)
    force_set_registers: list[int] | None = Field(default=None, min_length=6, max_length=6)


class ExportChecks(AHModel):
    """The adapter export's hard checks (a failure is a refusal, never a warning).

    Example:
        >>> ExportChecks(ok=False, joint_limit_violations=2, messages=["l_knee over limit"]).ok
        False
    """

    ok: bool
    joint_limit_violations: int = Field(default=0, ge=0)
    peak_joint_speed_rad_s: float | None = None
    max_joint_speed_rad_s: float | None = None
    messages: list[str] = Field(default_factory=list)


class FeasibilityReport(AHModel):
    """R7 Text2Motion / AutoTAMP pre-execution feasibility, BEFORE generating or executing.

    Example:
        >>> FeasibilityReport(ok=False, reachable=False, reasons=["target 0.9 m away > reach 0.6 m"]).ok
        False
    """

    ok: bool
    reachable: bool = True
    ik_solvable: bool = True
    joint_limits_ok: bool = True
    stance_ok: bool = True
    reasons: list[str] = Field(default_factory=list)


class GeneratedMotion(AHModel):
    """A generated, exported motion: a ``CanonicalMotion`` ``.npz`` (+ JSON meta) and its export checks.

    Example:
        >>> m = GeneratedMotion(motion_id="m1", spec=DCMotionSpec(text="stand tall", kind="posture"), npz_path="runs/x/m1.npz",
        ...                     fps=50.0, n_frames=100, checks=ExportChecks(ok=True))
        >>> m.ok, m.duration_s
        (True, 2.0)
    """

    motion_id: str
    spec: DCMotionSpec
    # [track M addition, backward compatible] "sonic_planner": a walk sent to the controller's planner (walk.backend
    # planner); its ``npz_path`` is then the walk plan JSON (orchestrator.walk.plan_walk), not a CanonicalMotion
    source: Literal["dreamcontrol", "ik_correction", "sonic_planner"] = "dreamcontrol"
    npz_path: str
    meta_path: str | None = None
    fps: float = Field(gt=0.0)
    n_frames: int = Field(ge=1)
    checks: ExportChecks
    host: str = "local"
    gen_s: float | None = None
    # [track M addition, backward compatible] a DreamControl walk that overshot and was cut to the asked displacement
    # (taskloop.motion.trim.TrimResult.summary(): cut_frame, n_kept / n_original frames, before / after displacement)
    trim: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        """Export checks passed (else the motion is refused, never streamed).

        Example: see the class docstring.
        """
        return self.checks.ok

    @property
    def duration_s(self) -> float:
        """Frames / fps.

        Example: see the class docstring.
        """
        return self.n_frames / self.fps


# ------------------------------------------------------------------------------------------------ execution / verify
class MonitorBreach(AHModel):
    """R8: a runtime monitor tripped while SONIC played a motion (-> soft stop + structured failure).

    Example:
        >>> MonitorBreach(monitor="tilt", value=15.2, threshold=12.0, t_s=1.4).monitor
        'tilt'
    """

    # [track M addition] "stale_state": the monitor's state read hung or returned an old snapshot (blind monitor = stop)
    monitor: Literal["tilt", "force", "tracking", "stale_state"]
    value: float
    threshold: float
    t_s: float
    detail: str = ""


class ExecutionResult(AHModel):
    """What happened to one approved-and-streamed motion or hand action (task-loop type, not API-2's
    :class:`agentic_humanoids.schemas.api.ExecutionResult`).

    Example:
        >>> ExecutionResult(motion_id="m1", approved=False, note="too close", stop="rejected").completed
        False
    """

    motion_id: str
    approved: bool
    note: str | None = None
    streamed: bool = False
    completed: bool = False
    stop: StopReason = "none"
    breach: MonitorBreach | None = None
    duration_s: float | None = None
    logs: dict[str, str] = Field(default_factory=dict)


class VerifyResult(AHModel):
    """R4 HERO: palm (FK on measured joints + Inspire palm offset) vs the re-perceived target.

    ``error_rb = palm - target``; ``shift_rb = -shift_gain * error_rb`` (the goal shift for the next motion).

    Example: see the module docstring.
    """

    hand: Hand
    palm_rb: Vec3
    target_rb: Vec3
    error_rb: Vec3
    norm_m: float
    tol_m: float
    within_tol: bool
    decision: Decision
    shift_rb: Vec3


def standoff_m(depth_along_approach_m: float | None, grasp: GraspType, cfg: TaskloopConfig, claude_adjust_m: float = 0.0) -> float:
    """Stop distance before the object: half its depth along the approach + palm clearance + the grasp's extra, then
    Claude's adjustment (clipped to +-``claude_adjust_max_m``), clamped to ``[min_m, max_m]``.

    Example:
        >>> cfg = TaskloopConfig()
        >>> standoff_m(0.10, "pinch", cfg), standoff_m(None, "power", cfg), standoff_m(0.10, "power", cfg, claude_adjust_m=1.0)
        (0.09, 0.06, 0.13)
    """
    s = cfg.standoff
    depth = s.default_depth_m if depth_along_approach_m is None else depth_along_approach_m
    adj = max(-s.claude_adjust_max_m, min(s.claude_adjust_max_m, claude_adjust_m))
    v = depth / 2 + s.palm_clearance_m + s.grasp_extra_m.get(grasp, 0.0) + adj
    return round(min(s.max_m, max(s.min_m, v)), 6)


def hero_decision(norm_m: float, cfg: TaskloopConfig) -> Decision:
    """R4 HERO window combined with the user's rule: < pass_m pass; < ik_max_m own IK correction (goal-shifted);
    <= abort_m regenerate DreamControl with the shifted target; above: re-approach (re-perceive, new stance / motion).

    Example:
        >>> cfg = TaskloopConfig()
        >>> [hero_decision(e, cfg) for e in (0.01, 0.05, 0.12, 0.2)]
        ['pass', 'ik_correct', 'regenerate', 'reapproach']
    """
    h = cfg.hero
    if norm_m < h.pass_m:
        return "pass"
    if norm_m < h.ik_max_m:
        return "ik_correct"
    if norm_m <= h.abort_m:
        return "regenerate"
    return "reapproach"


def verify_palm(palm_rb: Vec3, target_rb: Vec3, hand: Hand, cfg: TaskloopConfig) -> VerifyResult:
    """The C2 measurement: error vector, norm, tolerance, HERO decision and goal shift. ``target_rb`` must be the
    intended PALM GOAL (object point - approach x standoff), not the object centre: the error then is zero for a palm
    parked correctly at the standoff.

    Example: see the module docstring.
    """
    err = (palm_rb[0] - target_rb[0], palm_rb[1] - target_rb[1], palm_rb[2] - target_rb[2])
    n = _norm(err)
    g = cfg.hero.shift_gain
    return VerifyResult(hand=hand, palm_rb=palm_rb, target_rb=target_rb, error_rb=err, norm_m=n, tol_m=cfg.tolerances.position_m,
                        within_tol=n < cfg.tolerances.position_m, decision=hero_decision(n, cfg),
                        shift_rb=(-g * err[0] + 0.0, -g * err[1] + 0.0, -g * err[2] + 0.0))  # fmt: skip


def stance_check(target_rb: Vec3, cfg: TaskloopConfig) -> list[str]:
    """R5 Being-0 stance gate (C1): which band the target is outside of (empty = manipulate from here).

    Example:
        >>> stance_check((0.4, 0.0, 0.8), TaskloopConfig()), stance_check((0.9, 0.0, 0.8), TaskloopConfig())
        ([], ['x 0.9 m outside [0.25, 0.55]'])
    """
    out = []
    for axis, v, (lo, hi) in zip("xyz", target_rb, (cfg.stance.band_x_m, cfg.stance.band_y_m, cfg.stance.band_z_m)):
        if not lo <= v <= hi:
            out.append(f"{axis} {v:g} m outside [{lo:g}, {hi:g}]")
    return out


# ------------------------------------------------------------------------------------------------ protocols
@runtime_checkable
class Perceiver(Protocol):
    """Head-camera perception in ``robot_base`` (library perception primitives: detect / segment / deproject / locate).

    ``locate_rb``: one fresh frame; ``method`` e.g. ``"detect"`` / ``"colour"``, ``depth_source`` e.g. ``"head_rgbd"``,
    ``min_score`` overrides the detector threshold (explore step 0). Explore hooks: ``hypotheses`` (step 1: Claude ranks
    likely locations from the current view + history) and ``visual_diff`` (R10: a short text diff between two frames,
    instead of a second image in Claude's context).

    Example:
        >>> from agentic_humanoids.taskloop.fakes import FakePerceiver
        >>> isinstance(FakePerceiver(), Perceiver)
        True
    """

    async def locate_rb(self, phrase: str, method: str | None = None, depth_source: str | None = None,
                        min_score: float | None = None) -> TargetObs | NotFound: ...  # fmt: skip

    async def hypotheses(self, phrase: str, history: list[ExploreStep]) -> list[LocationHypothesis]: ...

    async def visual_diff(self, before_frame_id: str | None, after_frame_id: str) -> str: ...


@runtime_checkable
class StateReader(Protocol):
    """Proprioception: one ``rt/lowstate`` + hand-state snapshot with palm points by FK (sensors registry).

    Example:
        >>> from agentic_humanoids.taskloop.fakes import FakeStateReader
        >>> isinstance(FakeStateReader(), StateReader)
        True
    """

    async def read(self) -> RobotStateObs: ...


@runtime_checkable
class MotionGenerator(Protocol):
    """DreamControl live generation (API-1, host from ``generation.host``) + own IK correction (motiongen/ik PyRoki,
    end-effector the Inspire palm point), both exported with the hard joint-limit / speed checks.

    ``feasibility`` (R7) runs BEFORE ``generate``: reachability, IK solvable, joint limits, stance band.
    ``ik_correct``: shift the last motion's goal by ``-gain * error_rb`` and re-solve with IK (< ``hero.ik_max_m``).

    Example:
        >>> from agentic_humanoids.taskloop.fakes import FakeMotionGenerator
        >>> isinstance(FakeMotionGenerator(), MotionGenerator)
        True
    """

    async def feasibility(self, spec: DCMotionSpec, state: RobotStateObs | None = None) -> FeasibilityReport: ...

    async def generate(self, spec: DCMotionSpec) -> GeneratedMotion: ...

    async def ik_correct(self, error_rb: Vec3, hand: Hand, base: GeneratedMotion | None = None,
                         state: RobotStateObs | None = None) -> GeneratedMotion: ...  # fmt: skip


@runtime_checkable
class Executor(Protocol):
    """Approval card (ALWAYS asked: ``moves_robot=True``, never auto-approved) then SONIC streaming over the run's
    RobotLink (``stream_motion.py --manager`` / ``sonic_planner.py``). A motion whose export checks failed is refused
    without a card. ``monitor`` (R8) runs while it plays; a breach soft-stops (controller Ctrl-C path).

    Example:
        >>> from agentic_humanoids.taskloop.fakes import FakeExecutor
        >>> isinstance(FakeExecutor(), Executor)
        True
    """

    async def approve_and_stream(self, motion: GeneratedMotion, summary: str, details: dict[str, Any] | None = None,
                                 monitor: Monitor | None = None) -> ExecutionResult: ...  # fmt: skip

    async def soft_stop(self, reason: str) -> None: ...


@runtime_checkable
class HandActuator(Protocol):
    """Inspire hand actions, each behind an always-asked approval card.

    Example:
        >>> from agentic_humanoids.taskloop.fakes import FakeHandActuator
        >>> isinstance(FakeHandActuator(), HandActuator)
        True
    """

    async def approve_and_act(self, cmd: HandCommand, summary: str) -> ExecutionResult: ...


@runtime_checkable
class Monitor(Protocol):
    """R8 DoReMi / Code-as-Monitor runtime monitor: IMU tilt, unexpected hand force, joint tracking error vs the
    reference, thresholds from ``monitors``.

    Example:
        >>> from agentic_humanoids.taskloop.fakes import FakeMonitor
        >>> isinstance(FakeMonitor(), Monitor)
        True
    """

    async def start(self, motion: GeneratedMotion, expect_contact: bool = False) -> None: ...

    async def poll(self) -> MonitorBreach | None: ...

    async def stop(self) -> None: ...


@runtime_checkable
class UserAsker(Protocol):
    """R9 KnowNo escalation / ``ask_user``: a question card; returns the user's text answer (None: no answer).

    Example:
        >>> from agentic_humanoids.taskloop.fakes import FakeUserAsker
        >>> isinstance(FakeUserAsker(), UserAsker)
        True
    """

    async def ask(self, question: str, options: list[str] | None = None, evidence: dict[str, Any] | None = None) -> str | None: ...
