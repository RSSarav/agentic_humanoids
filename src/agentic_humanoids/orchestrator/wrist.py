"""``rotate_wrist`` through API-2: a mechanical skill that turns one wrist joint, tracked by SONIC without a reset.

The agent (or any caller) chooses **what** to do with semantic parameters; this module builds **how**:

* ``options["side"]``: ``left`` | ``right``; ``options["axis"]``: ``roll`` | ``pitch`` | ``yaw`` (the G1 joint
  ``<side>_wrist_<axis>_joint``);
* ``options["angle_deg"]`` (relative to the current angle) **or** ``options["target_deg"]`` (absolute joint angle).

The reference is a :class:`~agentic_humanoids.schemas.CanonicalMotion` (29 DoF, MuJoCo/SDK order, wxyz) that starts
at the robot's **current** pose (``hold_from: measured`` = ``robot_state()["q"]`` and the measured pelvis; or
``reference`` = the frame SONIC tracks now), holds every other joint and moves the one wrist joint along a
minimum-jerk profile (peak speed ``max_speed_deg_s``), clamped to the G1 MJCF joint limits
(``schemas.g1.JOINT_LOWER/UPPER`` shrunk by ``limit_margin_deg``; ``clamped`` reports it). The measured pelvis already
stands on the simulator's ground plane (soles at z = 0); the executor adds ``execution.ground_fix_m`` (0 for
sole-grounded motions), so that is subtracted here and the +0.035 m adapter fix is never applied a second time.

Execution: ``runtime.sim.execute(motion, align=True, lead_in_s=..., extra_hold_s=settle_s)`` -- the same hot-swap path
(``SonicTracker.set_reference``) play_motion and the pick runtime use, with **no** ``reset``, so it runs mid-task. In a
pick runtime (``PickRuntime`` or ``OrchestratorRuntime.extra["pick"]``) an attached object keeps following the palm
pose (the attach driver runs every step, see ``orchestrator.pick.runtime``) and the motion becomes
``PickRuntime.last_reference``, so a later ``place`` starts from the rotated pose. Configuration:
``configs/orchestrator_rotate_wrist.yaml``. Never raises.

Closed loop (``correction`` block): SONIC tracks the wrist joints with a steady-state error (measured in Isaac: about
8 deg short of a 90 deg roll, 23 deg short of a 40 deg pitch), so after the profile and ``settle_s`` the measured angle
is compared with the target and, up to ``max_iterations`` times, the wrist command is shifted by the residual (bounded by
``max_offset_deg`` beyond the target and by the same margin-shrunk limits as the target) and held again. Still
mechanical: one joint, measured angle in.

Metrics: ``success``, ``fell``, ``clamped``, ``duration_s`` (profile length), ``start_deg``, ``requested_target_deg``,
``commanded_target_deg``, ``measured_final_deg``, ``final_error_deg`` (commanded vs measured), ``requested_error_deg``
(requested vs measured), ``achieved_delta_deg`` (measured final - start), ``limit_lower_deg`` / ``limit_upper_deg`` (the margin-shrunk limits),
``max_tracking_error_deg`` (measured vs the profile, after the lead-in), ``profile_error_deg`` (error after the profile,
before any correction), ``corrections``, ``final_command_deg`` (the last wrist command), ``steps``; with an attached
object also ``palm_rot_deg``, ``object_rot_deg``, ``object_rel_rot_deg`` (object orientation change in the palm frame)
and ``still_attached``.

Success = no fall, object still attached, and ``requested_error_deg <= success_tol_deg``: it is judged against the
**requested** angle, so a request that the joint limit cuts short is ``TASK_FAILED`` with ``TARGET_UNREACHABLE``
(``detail.reason = joint_limit``), even when the wrist reached the clamped target; a tracking miss is ``TASK_FAILED``
with ``TRACKING_FAULT``. **Attachment grasp:** while an object is held, the pick runtime's attach driver re-poses it on
the palm every step (sim weld), so ``still_attached`` and ``object_rel_rot_deg = 0`` hold by construction and are not
evidence of a physical grasp; such results carry ``provenance.extra["grasp_mode"]`` (:data:`GRASP_DISCLOSURE`).

Example (kinematic fake runtime, no GPU):
    >>> from agentic_humanoids.orchestrator.fakes import make_fake_runtime
    >>> from agentic_humanoids.schemas import SkillRequest
    >>> rt = make_fake_runtime()
    >>> r = execute_rotate_wrist(SkillRequest(skill_id="rotate_wrist", options={"side": "right", "axis": "roll",
    ...                                                                         "angle_deg": 90}), rt)
    >>> r.status.value, r.metrics["commanded_target_deg"], r.metrics["final_error_deg"], r.metrics["clamped"]
    ('SUCCEEDED', 90.0, 0.0, False)
"""

from __future__ import annotations

import functools
import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from agentic_humanoids.common.config import ConfigModel, load_config
from agentic_humanoids.common.errors import (
    ErrorInfo,
    from_exception,
    invalid_request,
    robot_fell,
    target_unreachable,
    tracking_fault,
)
from agentic_humanoids.schemas import (
    CanonicalMotion,
    ExecutionResult,
    ExecutionStatus,
    SkillRequest,
)
from agentic_humanoids.schemas.api import Provenance, Timings
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES, JOINT_LOWER, JOINT_UPPER

__all__ = ["ROTATE_WRIST_SKILL", "SIDES", "AXES", "RotateWristConfig", "WristSequence", "WristValidationConfig",
           "WristCorrectionConfig", "correction_motion", "load_rotate_wrist_config", "WristCommand",
           "wrist_joint_index", "parse_rotate_wrist", "validate_rotate_wrist", "plan_wrist_command", "min_jerk",
           "profile_duration_s", "build_wrist_motion", "execute_rotate_wrist", "register_rotate_wrist",
           "agent_angle_bound_deg"]  # fmt: skip

ROTATE_WRIST_SKILL = "rotate_wrist"
#: ``provenance.extra["grasp_mode"]`` of a rotate_wrist that ran while holding an object: the attachment grasp moves the
#: object with the palm every step, so ``still_attached`` and ``object_rel_rot_deg = 0`` hold by construction
GRASP_DISCLOSURE = "attach (sim weld): the object follows the palm by construction, not a physical grasp"
SIDES = ("left", "right")
AXES = ("roll", "pitch", "yaw")


class WristSequence(BaseModel):
    """A named list of ``rotate_wrist`` option dicts run back to back (validation script).

    Example:
        >>> WristSequence(name="x", calls=[{"side": "right", "axis": "roll", "angle_deg": 90}]).calls[0]["axis"]
        'roll'
    """

    model_config = ConfigDict(extra="forbid")
    name: str
    calls: list[dict[str, Any]]


class WristValidationConfig(BaseModel):
    """Isaac validation matrix of ``scripts/orchestrator/rotate_wrist_run.py`` (``validation`` block).

    Example:
        >>> load_rotate_wrist_config().validation.holding_layouts
        [0, 2]
    """

    model_config = ConfigDict(extra="forbid")
    task: str = "t_sort_probe"
    pick_set: list[str] = Field(default_factory=list)
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    settle_s: float = 1.0
    standing: list[WristSequence] = Field(default_factory=list)
    holding_layouts: list[int] = Field(default_factory=lambda: [0, 2])
    holding_calls: list[dict[str, Any]] = Field(default_factory=list)
    agent_layouts: list[int] = Field(default_factory=lambda: [0])
    agent_seeds: list[int] = Field(default_factory=lambda: [0])
    agent_wrist: dict[str, Any] = Field(default_factory=lambda: {"side": "right", "axis": "roll", "angle_deg": 90})
    agent_instruction: str = "Put the cube in the basket, turning the right wrist 90 degrees before the place."
    agent_loop_set: list[str] = Field(default_factory=lambda: ["tools.skills=[pick_side_table,place,rotate_wrist]"])


class WristProbeCall(BaseModel):
    """One call of ``scripts/orchestrator/wrist_effort_probe.py``: a name and the ``rotate_wrist`` options.

    Example:
        >>> WristProbeCall(name="r", options={"side": "right", "axis": "pitch", "target_deg": 40.0}).options["axis"]
        'pitch'
    """

    model_config = ConfigDict(extra="forbid")
    name: str
    options: dict[str, Any]


class WristProbeConfig(BaseModel):
    """Calls and verdict thresholds of the wrist effort probe (``probe`` block; not read by the skill itself).
    The probe's "short of the reference" tolerance is the skill's ``success_tol_deg``. ``calls`` is required and
    non-empty, so a probe block without calls fails at load instead of running zero calls.

    Example:
        >>> p = load_rotate_wrist_config().probe; (len(p.calls), p.tol_deg, p.effort_frac)
        (5, 3.0, 0.9)
    """

    model_config = ConfigDict(extra="forbid")
    calls: list[WristProbeCall] = Field(min_length=1)
    tol_deg: float = Field(3.0, gt=0)
    effort_frac: float = Field(0.9, gt=0, le=1.0)


class WristCorrectionConfig(BaseModel):
    """Closed-loop re-command after the profile (``correction`` block): SONIC tracks the wrist with a steady-state error,
    so while ``|target - measured| > trigger_deg`` the wrist command is moved by ``gain x`` that residual (at most
    ``max_offset_deg`` beyond the target, inside the MJCF limits minus ``limit_margin_deg``) over ``move_s`` and held ``settle_s`` again.

    Example:
        >>> WristCorrectionConfig().max_iterations
        2
    """

    model_config = ConfigDict(extra="forbid")
    max_iterations: int = Field(2, ge=0)
    trigger_deg: float = Field(3.0, gt=0)
    gain: float = Field(1.0, gt=0)
    max_offset_deg: float = Field(30.0, ge=0)
    move_s: float = Field(0.4, gt=0)


class RotateWristConfig(ConfigModel):
    """``configs/orchestrator_rotate_wrist.yaml`` (see the file for each knob).

    Example:
        >>> RotateWristConfig(config_version=1).max_speed_deg_s
        90.0
    """

    max_speed_deg_s: float = Field(90.0, gt=0)
    min_duration_s: float = Field(0.6, gt=0)
    fps: float = Field(50.0, gt=0)
    lead_in_s: float = Field(0.2, ge=0)
    settle_s: float = Field(0.8, ge=0)
    max_extra_s: float = Field(5.0, ge=0)
    limit_margin_deg: float = Field(2.0, ge=0)
    success_tol_deg: float = Field(10.0, gt=0)
    hold_from: Literal["measured", "reference"] = "measured"
    correction: WristCorrectionConfig = Field(default_factory=WristCorrectionConfig)
    validation: WristValidationConfig = Field(default_factory=WristValidationConfig)
    probe: WristProbeConfig | None = None   # None: no probe block (the skill runs without one; the probe script refuses)


@functools.lru_cache(maxsize=1)
def agent_angle_bound_deg() -> float:
    """Largest ``|angle_deg|`` a request may carry: the ``maximum`` of ``angle_deg`` in ``configs/skills.yaml``
    (``rotate_wrist.arguments``), the one source the agent tool schema and this skill's validation share.

    Example:
        >>> agent_angle_bound_deg()
        180.0
    """
    from agentic_humanoids.agent.semantics import load_agent_registry

    ang = load_agent_registry("all_skills").get(ROTATE_WRIST_SKILL).arguments["angle_deg"]
    return float(min(abs(float(ang["minimum"])), abs(float(ang["maximum"]))))


def load_rotate_wrist_config(overrides: list[str] | None = None) -> RotateWristConfig:
    """Load ``configs/orchestrator_rotate_wrist.yaml`` (optionally with ``a=b`` overrides).

    Example:
        >>> c = load_rotate_wrist_config(); (c.max_speed_deg_s, c.hold_from)
        (90.0, 'measured')
        >>> load_rotate_wrist_config(["max_speed_deg_s=45"]).max_speed_deg_s
        45.0
    """
    return load_config("orchestrator_rotate_wrist", overrides, model=RotateWristConfig)


@dataclass(frozen=True)
class WristCommand:
    """One planned wrist move (radians): joint, start, requested and clamped target, and the limits used.

    Example:
        >>> c = plan_wrist_command(np.zeros(29), "right", "roll", angle_deg=90.0)
        >>> c.joint, round(math.degrees(c.target_rad), 1), c.clamped
        ('right_wrist_roll_joint', 90.0, False)
    """

    side: str
    axis: str
    joint: str
    index: int
    start_rad: float
    requested_rad: float
    target_rad: float
    lower_rad: float
    upper_rad: float

    @property
    def clamped(self) -> bool:
        """True when the requested target was outside the (margin-shrunk) joint limits."""
        return abs(self.requested_rad - self.target_rad) > 1e-9

    def summary(self) -> dict[str, Any]:
        """Degrees, rounded, for logs and ``provenance.extra``.

        Example:
            >>> plan_wrist_command(np.zeros(29), "left", "yaw", target_deg=200.0).summary()["commanded_target_deg"]
            90.5
        """
        d = lambda r: round(math.degrees(r), 2)  # noqa: E731
        return {"side": self.side, "axis": self.axis, "joint": self.joint, "start_deg": d(self.start_rad),
                "requested_target_deg": d(self.requested_rad), "commanded_target_deg": d(self.target_rad),
                "limits_deg": [d(self.lower_rad), d(self.upper_rad)], "clamped": self.clamped}  # fmt: skip


def wrist_joint_index(side: str, axis: str) -> int:
    """MuJoCo/SDK index of ``<side>_wrist_<axis>_joint``.

    Example:
        >>> wrist_joint_index("left", "roll"), wrist_joint_index("right", "yaw")
        (19, 28)
    """
    return G1_JOINT_NAMES.index(f"{side}_wrist_{axis}_joint")


def parse_rotate_wrist(options: dict[str, Any], cfg: RotateWristConfig | None = None) -> tuple[dict[str, Any] | None, ErrorInfo | None]:
    """Check ``SkillRequest.options`` -> ``({side, axis, angle_deg | None, target_deg | None}, None)`` or ``(None, error)``.

    Exactly one of ``angle_deg`` (relative) / ``target_deg`` (absolute) must be a finite number; ``|angle_deg|`` must
    not exceed :func:`agent_angle_bound_deg` (``configs/skills.yaml`` ``rotate_wrist.semantics``). Errors are ``INVALID_REQUEST`` with ``detail.reason``.

    Example:
        >>> parse_rotate_wrist({"side": "right", "axis": "roll", "angle_deg": 90})[0]
        {'side': 'right', 'axis': 'roll', 'angle_deg': 90.0, 'target_deg': None}
        >>> parse_rotate_wrist({"side": "up", "axis": "roll", "angle_deg": 9})[1].detail["reason"]
        'bad_side'
        >>> parse_rotate_wrist({"side": "left", "axis": "roll"})[1].detail["reason"]
        'missing_angle'
        >>> parse_rotate_wrist({"side": "left", "axis": "roll", "angle_deg": 500})[1].detail["reason"]
        'angle_out_of_range'
    """
    cfg = cfg or load_rotate_wrist_config()
    o = options or {}

    def bad(msg: str, reason: str, **kw: Any) -> tuple[None, ErrorInfo]:
        return None, invalid_request(msg, stage="request", detail={"reason": reason, **kw})

    side, axis = o.get("side"), o.get("axis")
    if side not in SIDES:
        return bad(f"rotate_wrist side must be one of {list(SIDES)} (got {side!r})", "bad_side", known=list(SIDES))
    if axis not in AXES:
        return bad(f"rotate_wrist axis must be one of {list(AXES)} (got {axis!r})", "bad_axis", known=list(AXES))
    rel, ab = o.get("angle_deg"), o.get("target_deg")
    if (rel is None) == (ab is None):
        return bad("rotate_wrist needs exactly one of angle_deg (relative) or target_deg (absolute)", "missing_angle")
    val = rel if rel is not None else ab
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        return bad(f"rotate_wrist angle must be a finite number (got {val!r})", "non_finite_angle")
    bound = agent_angle_bound_deg()
    if rel is not None and abs(float(rel)) > bound:
        return bad(f"|angle_deg| {abs(float(rel))} exceeds {bound}", "angle_out_of_range", max_abs_angle_deg=bound)
    return {"side": side, "axis": axis, "angle_deg": None if rel is None else float(rel),
            "target_deg": None if ab is None else float(ab)}, None  # fmt: skip


def validate_rotate_wrist(req: SkillRequest) -> ErrorInfo | None:
    """API-2 request validator (registered with the executor): ``None`` or an ``INVALID_REQUEST`` error.

    Example:
        >>> validate_rotate_wrist(SkillRequest(skill_id="rotate_wrist", options={"side": "left", "axis": "yaw",
        ...                                                                      "target_deg": 10})) is None
        True
        >>> validate_rotate_wrist(SkillRequest(skill_id="rotate_wrist")).code.value
        'INVALID_REQUEST'
    """
    return parse_rotate_wrist(req.options or {})[1]


def plan_wrist_command(q0: np.ndarray, side: str, axis: str, *, angle_deg: float | None = None, target_deg: float | None = None,
                       limit_margin_deg: float = 2.0) -> WristCommand:  # fmt: skip
    """Target of one wrist joint from the current joint vector ``q0`` (29, rad), clamped to the G1 MJCF limits.

    Example:
        >>> c = plan_wrist_command(np.zeros(29), "right", "pitch", angle_deg=120.0)   # pitch limit is +-92.5 deg
        >>> c.clamped, round(math.degrees(c.target_rad), 2)
        (True, 90.5)
    """
    j = wrist_joint_index(side, axis)
    start = float(q0[j])
    req = start + math.radians(angle_deg) if angle_deg is not None else math.radians(float(target_deg))
    m = math.radians(limit_margin_deg)
    lo, hi = float(JOINT_LOWER[j]) + m, float(JOINT_UPPER[j]) - m
    return WristCommand(side, axis, G1_JOINT_NAMES[j], j, start, req, float(np.clip(req, lo, hi)), lo, hi)


def min_jerk(s: np.ndarray) -> np.ndarray:
    """Minimum-jerk blend ``10 s^3 - 15 s^4 + 6 s^5`` on ``s`` in [0, 1] (zero velocity and acceleration at both ends).

    Example:
        >>> min_jerk(np.array([0.0, 0.5, 1.0])).tolist()
        [0.0, 0.5, 1.0]
    """
    s = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)
    return s**3 * (10.0 - 15.0 * s + 6.0 * s * s)


def profile_duration_s(delta_rad: float, cfg: RotateWristConfig) -> float:
    """Profile length so the peak speed (1.875 x the mean of a minimum-jerk move) is ``max_speed_deg_s``.

    Example:
        >>> profile_duration_s(math.pi / 2, RotateWristConfig(config_version=1))      # 90 deg at 90 deg/s peak
        1.875
        >>> profile_duration_s(0.0, RotateWristConfig(config_version=1))              # min_duration_s
        0.6
    """
    return round(max(cfg.min_duration_s, 1.875 * abs(delta_rad) / math.radians(cfg.max_speed_deg_s)), 6)


def build_wrist_motion(q0: np.ndarray, root_pos: np.ndarray, root_quat: np.ndarray, cmd: WristCommand,
                       cfg: RotateWristConfig) -> CanonicalMotion:  # fmt: skip
    """Reference: ``q0`` held on every joint, joint ``cmd.index`` from ``cmd.start_rad`` to ``cmd.target_rad``
    (minimum jerk), pelvis held at ``root_pos`` / ``root_quat`` (wxyz, soles at z = 0).

    Example:
        >>> c = plan_wrist_command(np.zeros(29), "right", "roll", angle_deg=90.0)
        >>> m = build_wrist_motion(np.zeros(29), np.array([0, 0, 0.78]), np.array([1.0, 0, 0, 0]), c,
        ...                        RotateWristConfig(config_version=1))
        >>> m.num_frames, round(float(np.degrees(m.q[-1, 26])), 1), float(np.abs(np.delete(m.q, 26, 1)).max())
        (95, 90.0, 0.0)
        >>> m.provenance["source"], m.phases[0].name
        ('rotate_wrist', 'blend')
    """
    from agentic_humanoids.schemas.motion import Phase

    T = profile_duration_s(cmd.target_rad - cmd.start_rad, cfg)
    n = int(math.ceil(T * cfg.fps)) + 1
    s = np.linspace(0.0, 1.0, n)
    q = np.repeat(np.asarray(q0, dtype=np.float64)[None], n, 0)
    q[:, cmd.index] = cmd.start_rad + (cmd.target_rad - cmd.start_rad) * min_jerk(s)
    rp = np.repeat(np.asarray(root_pos, dtype=np.float64).reshape(1, 3), n, 0)
    rq = np.repeat(np.asarray(root_quat, dtype=np.float64).reshape(1, 4), n, 0)
    return CanonicalMotion(q=q, root_pos=rp, root_quat=rq, fps=cfg.fps, phases=[Phase("blend", 0, n)],
                           provenance={"source": ROTATE_WRIST_SKILL, "generator": "mechanical (minimum jerk)",
                                       "duration_s": T, **cmd.summary()})  # fmt: skip


def correction_motion(prev: CanonicalMotion, index: int, to_rad: float, move_s: float) -> CanonicalMotion:
    """Hold ``prev``'s last frame and move joint ``index`` from its value there to ``to_rad`` (minimum jerk, ``move_s``).

    Example:
        >>> m = correction_motion(CanonicalMotion.standing(3), 26, 0.2, 0.4)          # 20 fps: 0.4 s = 8 frames + 1
        >>> m.num_frames, round(float(m.q[-1, 26]), 3), m.provenance["source"]
        (9, 0.2, 'rotate_wrist_correction')
    """
    from agentic_humanoids.schemas.motion import Phase

    n = int(math.ceil(move_s * prev.fps)) + 1
    q = np.repeat(np.asarray(prev.q[-1:], dtype=np.float64), n, 0)
    a = float(prev.q[-1, index])
    q[:, index] = a + (to_rad - a) * min_jerk(np.linspace(0.0, 1.0, n))
    return CanonicalMotion(q=q, root_pos=np.repeat(prev.root_pos[-1:], n, 0), root_quat=np.repeat(prev.root_quat[-1:], n, 0),
                           fps=prev.fps, phases=[Phase("blend", 0, n)], provenance={"source": "rotate_wrist_correction"})  # fmt: skip


def _commanded_at(cmd: WristCommand, T: float, t: float) -> float:
    return cmd.start_rad + (cmd.target_rad - cmd.start_rad) * float(min_jerk(np.array(t / T if T > 0 else 1.0)))


def _ground_fix(runtime: Any) -> float:
    for owner in (runtime, getattr(runtime, "extra", {}).get("pick") if isinstance(getattr(runtime, "extra", None), dict) else None):
        for name in ("cfg", "ocfg"):
            ex = getattr(getattr(owner, name, None), "execution", None)
            if ex is not None and hasattr(ex, "ground_fix_m"):
                return float(ex.ground_fix_m)
    return 0.0


def _base_pose(sim: Any, prt: Any, cfg: RotateWristConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """(q, root_pos, root_quat, source) the motion starts from; the root is always the measured pelvis."""
    st = sim.robot_state()
    q = np.asarray(st["q"], dtype=np.float64)
    src = "measured"
    if cfg.hold_from == "reference":
        ref = sim.reference_frame() if hasattr(sim, "reference_frame") else None
        if ref is not None:
            q, src = np.asarray(ref["q"], dtype=np.float64), "reference_frame"
        elif prt is not None and getattr(prt, "last_reference", None) is not None:
            q, src = np.asarray(prt.last_reference.q[-1], dtype=np.float64), "last_reference"
        else:
            src = "measured (no reference frame available)"
    return q, np.asarray(st["root_pos"], dtype=np.float64), np.asarray(st["root_quat"], dtype=np.float64), src


def _held_state(sim: Any) -> tuple[str | None, Any, Any]:
    """(held object id, palm quat, object quat) when the runtime has an attach driver and holds something."""
    if not hasattr(sim, "attached"):
        return None, None, None
    held = sim.attached()
    if held is None:
        return None, None, None
    return held, np.asarray(sim.palm_pose(sim.side).quat, dtype=np.float64), np.asarray(sim.objects()[held]["quat"], dtype=np.float64)


def _result(req: SkillRequest, status: ExecutionStatus, *, metrics: dict | None = None, error: ErrorInfo | None = None,
            timings: dict | None = None, extra: dict | None = None) -> ExecutionResult:  # fmt: skip
    base: dict[str, Any] = {"success": None, "fell": None, "duration_s": None, "clamped": None}
    base |= metrics or {}
    return ExecutionResult(request_id=req.request_id, skill_id=ROTATE_WRIST_SKILL, status=status, metrics=base, error=error,
                           timings=Timings(**(timings or {})),
                           provenance=Provenance(skill_id=ROTATE_WRIST_SKILL, seed=req.seed, extra=extra or {}))  # fmt: skip


def execute_rotate_wrist(req: SkillRequest, runtime: Any, *, run_dir: Any = None, cfg: RotateWristConfig | None = None) -> ExecutionResult:
    """Plan and track one wrist rotation on ``runtime.sim`` without a reset (see module docstring). Never raises.

    ``runtime`` is an ``OrchestratorRuntime`` or a ``PickRuntime`` (anything with ``.sim``), or a bare sim runtime.
    ``run_dir`` is accepted for the executor-registry signature; nothing is written.

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime, make_fake_runtime
        >>> rt = make_fake_runtime(); rt.sim = KinematicRuntime(fall_after_s=0.5)
        >>> r = execute_rotate_wrist(SkillRequest(skill_id="rotate_wrist", options={"side": "left", "axis": "roll",
        ...                                                                         "angle_deg": -90}), rt)
        >>> r.status.value, r.metrics["fell"], r.error.code.value
        ('ABORTED', True, 'ROBOT_FELL')
        >>> r = execute_rotate_wrist(SkillRequest(skill_id="rotate_wrist", options={"side": "right", "axis": "pitch",
        ...                                                                         "target_deg": 120}), make_fake_runtime())
        >>> r.metrics["clamped"], r.metrics["commanded_target_deg"], r.provenance.extra["clamp_note"][:22]
        (True, 90.5, 'requested 120.0 deg is')
        >>> r.status.value, r.error.code.value, r.error.detail["reason"], r.metrics["requested_error_deg"]  # limit cut it short
        ('TASK_FAILED', 'TARGET_UNREACHABLE', 'joint_limit', 29.5)
    """
    t0 = time.time()
    try:
        cfg = cfg or load_rotate_wrist_config()
        args, err = parse_rotate_wrist(req.options or {}, cfg)
        if err is not None:
            return _result(req, ExecutionStatus.ERROR, error=err, timings={"total_s": time.time() - t0})
        from agentic_humanoids.orchestrator.pick.execute import pick_runtime_of

        prt = pick_runtime_of(runtime)
        sim = prt.sim if prt is not None else getattr(runtime, "sim", runtime)
        q0, root_pos, root_quat, src = _base_pose(sim, prt, cfg)
        cmd = plan_wrist_command(q0, args["side"], args["axis"], angle_deg=args["angle_deg"], target_deg=args["target_deg"],
                                 limit_margin_deg=cfg.limit_margin_deg)  # fmt: skip
        root_pos = root_pos.copy()
        root_pos[2] -= _ground_fix(runtime)  # the executor adds ground_fix_m back: the measured height is kept, no double fix
        motion = build_wrist_motion(q0, root_pos, root_quat, cmd, cfg)
        T = float(motion.provenance["duration_s"])
        extra: dict[str, Any] = {"motion_source": "mechanical (minimum jerk, no generation)", "hold_from": src,
                                 "reset": False, **cmd.summary()}  # fmt: skip
        if cmd.clamped:
            extra["clamp_note"] = (f"requested {math.degrees(cmd.requested_rad):.1f} deg is outside the {cmd.joint} limits "
                                   f"[{math.degrees(cmd.lower_rad):.1f}, {math.degrees(cmd.upper_rad):.1f}] deg "
                                   f"(MJCF limits minus {cfg.limit_margin_deg} deg); commanded {math.degrees(cmd.target_rad):.1f}")  # fmt: skip
        held, palm_q0, obj_q0 = _held_state(sim)
        trace: list[tuple[int, float]] = []

        def on_step(_rt: Any, k: int, s: dict) -> None:
            trace.append((k, float(np.asarray(s["q"], dtype=np.float64)[cmd.index])))
            return None

        t1 = time.time()
        seg = sim.execute(motion, name=f"rotate_wrist:{cmd.side}_{cmd.axis}", align=True, lead_in_s=cfg.lead_in_s,
                          on_step=on_step, extra_hold_s=cfg.settle_s, max_s=cfg.lead_in_s + T + cfg.settle_s + cfg.max_extra_s)  # fmt: skip
        step_s = float(getattr(sim, "step_s"))  # the runtime's control period (SimRuntime protocol)
        errs = [abs(qm - _commanded_at(cmd, T, (k - seg.n_lead_in) * step_s)) for k, qm in trace if k >= seg.n_lead_in]
        q_prof = float(np.asarray(sim.robot_state()["q"], dtype=np.float64)[cmd.index])  # after the profile + settle
        last, q_end, n_corr, steps = motion, q_prof, 0, int(seg.steps)
        cc, m_off = cfg.correction, math.radians(cfg.correction.max_offset_deg)
        while not seg.terminated and n_corr < cc.max_iterations and abs(cmd.target_rad - q_end) > math.radians(cc.trigger_deg):
            cur = float(last.q[-1, cmd.index])
            new = float(np.clip(cur + cc.gain * (cmd.target_rad - q_end), cmd.target_rad - m_off, cmd.target_rad + m_off))
            new = float(np.clip(new, cmd.lower_rad, cmd.upper_rad))  # the same margin-shrunk limits as the target
            if abs(new - cur) < 1e-4:  # nothing left to command (offset bound or joint limit reached)
                break
            last = correction_motion(last, cmd.index, new, cc.move_s)
            n_corr += 1
            seg = sim.execute(last, name=f"rotate_wrist:{cmd.side}_{cmd.axis}_corr{n_corr}", align=True, lead_in_s=0.0,
                              extra_hold_s=cfg.settle_s, max_s=cc.move_s + cfg.settle_s + cfg.max_extra_s)  # fmt: skip
            steps += int(seg.steps)
            q_end = float(np.asarray(sim.robot_state()["q"], dtype=np.float64)[cmd.index])
        timings = {"execution_s": time.time() - t1, "total_s": time.time() - t0}
        extra["open_loop"] = n_corr == 0  # True when no correction was commanded (or correction.max_iterations = 0)
        if prt is not None:
            prt.last_reference = last  # a later place starts from the rotated pose (as commanded)
        deg = lambda r: round(math.degrees(r), 2)  # noqa: E731
        metrics: dict[str, Any] = {
            "fell": bool(seg.terminated), "clamped": cmd.clamped, "duration_s": round(T, 3), "steps": steps,
            "start_deg": deg(cmd.start_rad), "requested_target_deg": deg(cmd.requested_rad),
            "commanded_target_deg": deg(cmd.target_rad), "measured_final_deg": deg(q_end),
            "final_error_deg": deg(abs(q_end - cmd.target_rad)), "requested_error_deg": deg(abs(q_end - cmd.requested_rad)),
            "achieved_delta_deg": deg(q_end - cmd.start_rad), "limit_lower_deg": deg(cmd.lower_rad),
            "limit_upper_deg": deg(cmd.upper_rad),
            "max_tracking_error_deg": deg(max(errs)) if errs else None,
            "profile_error_deg": deg(abs(q_prof - cmd.target_rad)), "corrections": n_corr,
            "final_command_deg": deg(float(last.q[-1, cmd.index])),
        }  # fmt: skip
        if held is not None:
            from agentic_humanoids.frames import quat_angle, quat_inv, quat_mul

            held1, palm_q1, obj_q1 = _held_state(sim)
            metrics["still_attached"] = held1 == held
            if held1 == held:
                rel0, rel1 = quat_mul(quat_inv(palm_q0), obj_q0), quat_mul(quat_inv(palm_q1), obj_q1)
                metrics |= {"palm_rot_deg": deg(float(quat_angle(palm_q0, palm_q1))),
                            "object_rot_deg": deg(float(quat_angle(obj_q0, obj_q1))),
                            "object_rel_rot_deg": deg(float(quat_angle(rel0, rel1)))}  # fmt: skip
            extra["held_object"] = held
            extra["grasp_mode"] = GRASP_DISCLOSURE  # the object follows the palm by construction (sim weld)
        # success is judged against the REQUESTED target: a request the joint limit cuts short is not a success
        metrics["success"] = bool(not seg.terminated and metrics["requested_error_deg"] <= cfg.success_tol_deg
                                  and metrics.get("still_attached", True))  # fmt: skip
        extra["segment"] = seg.to_dict()
        if seg.terminated:
            return _result(req, ExecutionStatus.ABORTED, metrics=metrics, timings=timings, extra=extra,
                           error=robot_fell(f"robot fell during rotate_wrist {cmd.side} {cmd.axis}", stage="execute",
                                            detail=(seg.info or {}).get("guard") or {}))  # fmt: skip
        if metrics["success"]:
            return _result(req, ExecutionStatus.SUCCEEDED, metrics=metrics, timings=timings, extra=extra)
        if metrics.get("still_attached") is False:
            err = tracking_fault(f"the held object {held} was released during rotate_wrist", stage="execute", detail={"reason": "object_lost"})
        elif cmd.clamped:
            err = target_unreachable(
                f"{cmd.joint}: requested {metrics['requested_target_deg']} deg is beyond the joint limit; reached "
                f"{metrics['measured_final_deg']} deg (moved {metrics['achieved_delta_deg']} deg, limits {extra['limits_deg']})",
                stage="plan", detail={"reason": "joint_limit", "requested_target_deg": metrics["requested_target_deg"],
                                      "measured_final_deg": metrics["measured_final_deg"], "limits_deg": extra["limits_deg"]})  # fmt: skip
        else:
            err = tracking_fault(f"{cmd.joint}: measured {metrics['measured_final_deg']} deg, target "
                                 f"{metrics['commanded_target_deg']} deg (error {metrics['final_error_deg']} > {cfg.success_tol_deg})",
                                 stage="execute", detail={"reason": "wrist_tracking_error"})  # fmt: skip
        return _result(req, ExecutionStatus.TASK_FAILED, metrics=metrics, timings=timings, extra=extra, error=err)
    except Exception as e:  # noqa: BLE001 - API boundary: structured error, never raise
        return _result(req, ExecutionStatus.ERROR, error=from_exception(e, stage="orchestrator.wrist"), timings={"total_s": time.time() - t0})


def register_rotate_wrist() -> None:
    """Register ``rotate_wrist`` in the API-2 override layer (``skill_executors``). Not done at import since ticket G1:
    API-2 runs ``rotate_wrist`` through its catalogue executor kind ``mechanical``, which calls the same validator and
    executor; this is for callers that want the override layer explicitly.

    Example:
        >>> from agentic_humanoids.orchestrator.skill_executors import registered_skills, unregister_skill_executor
        >>> register_rotate_wrist(); "rotate_wrist" in registered_skills()
        True
        >>> unregister_skill_executor("rotate_wrist")
    """
    from agentic_humanoids.orchestrator.skill_executors import register_skill_executor

    register_skill_executor(ROTATE_WRIST_SKILL, lambda req, runtime, *, run_dir=None: execute_rotate_wrist(req, runtime, run_dir=run_dir),
                            validate=validate_rotate_wrist)  # fmt: skip
