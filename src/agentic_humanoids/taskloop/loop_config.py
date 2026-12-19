"""Settings of the task loop itself: ``configs/taskloop_loop.yaml`` (Claude turn budgets, the thresholds of the gates
the loop evaluates, walk bounds, the DreamControl texts of code-built motions). The shared interface numbers (HERO
window, tolerances, retries, explore caps, ...) stay in ``configs/taskloop.yaml`` (:mod:`.config`).

Example:
    >>> c = load_loop_config()
    >>> c.turns.max_turns, c.gates.contact_min_fingers, c.turns.auto_advance
    (60, 2, False)
    >>> c.texts.render("turn", -30.0)
    'turn right in place by 30 degrees and stand still'
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field

from agentic_humanoids.common.runs import repo_root
from agentic_humanoids.schemas.base import AHModel

__all__ = ["LoopConfig", "TurnsCfg", "GateThresholdsCfg", "WalkCfg", "LoopStanceCfg", "MotionTextsCfg", "PickCfg", "SafetyCfg",
           "load_loop_config", "DEFAULT_LOOP_PATH"]  # fmt: skip

#: repository-relative path of the config file
DEFAULT_LOOP_PATH = "configs/taskloop_loop.yaml"


class TurnsCfg(AHModel):
    """``turns``: Claude decision budgets, all PER STRATEGY: a spent budget starts a new strategy (fresh look, counters
    restart, a different plan), it never ends the task. ``max_user_questions`` only matters with
    ``autonomy.ask_user: true``.

    Example:
        >>> TurnsCfg().max_invalid_replies
        3
    """

    max_turns: int = Field(default=60, ge=1)
    max_invalid_replies: int = Field(default=3, ge=1)
    max_plan_attempts: int = Field(default=4, ge=1)
    max_user_questions: int = Field(default=4, ge=0)
    auto_advance: bool = False


class GateThresholdsCfg(AHModel):
    """``gates``: thresholds of the tactile / geometric gates the loop evaluates (R11: force / angles decide grasp).

    Example:
        >>> GateThresholdsCfg().closure_force_n
        1.5
    """

    thumb_index: int = Field(default=4, ge=0, le=5)
    contact_force_n: float = Field(default=1.0, gt=0.0)
    contact_min_fingers: int = Field(default=2, ge=1, le=6)
    closure_force_n: float = Field(default=1.5, gt=0.0)
    closure_min_fingers: int = Field(default=2, ge=1, le=6)
    lift_force_n: float = Field(default=1.0, gt=0.0)
    lift_min_fingers: int = Field(default=2, ge=1, le=6)
    release_max_force_n: float = Field(default=0.5, gt=0.0)
    closure_stall_margin: float = Field(default=0.05, ge=0.0, le=0.5)
    place_tol_m: float = Field(default=0.05, gt=0.0)


class WalkCfg(AHModel):
    """``walk``: bounds of one ``walk`` tool call.

    Example:
        >>> WalkCfg().max_turn_deg
        90.0
    """

    max_distance_m: float = Field(default=1.5, gt=0.0)
    max_turn_deg: float = Field(default=90.0, gt=0.0, le=180.0)


class LoopStanceCfg(AHModel):
    """``stance``: how far inside the stance band a suggested corrective walk aims.

    Example:
        >>> LoopStanceCfg().walk_margin_m
        0.05
    """

    walk_margin_m: float = Field(default=0.05, ge=0.0)


class MotionTextsCfg(AHModel):
    """``texts``: DreamControl texts of the code-built motions (explore moves, walks); ``{m}`` metres, ``{deg}``
    degrees, ``{dx}`` / ``{dy}`` / ``{dyaw}`` for walks.

    Example:
        >>> MotionTextsCfg().render("back", 0.3)
        'step back 0.30 meters and stand still, arms relaxed'
        >>> MotionTextsCfg().render_walk(0.5, 0.0, 20)
        'walk 0.50 meters forward, 0.00 meters left and turn 20 degrees, then stand still'
    """

    back: str = "step back {m:.2f} meters and stand still, arms relaxed"
    forward: str = "step forward {m:.2f} meters and stand still, arms relaxed"
    sidestep_left: str = "side step to the left {m:.2f} meters and stand still"
    sidestep_right: str = "side step to the right {m:.2f} meters and stand still"
    turn_left: str = "turn left in place by {deg:.0f} degrees and stand still"
    turn_right: str = "turn right in place by {deg:.0f} degrees and stand still"
    look_lower: str = "bend the knees and hips to lower the pelvis by {m:.2f} meters and lean forward slightly, back straight"
    stand_tall: str = "stand up straight with arms relaxed"
    walk: str = "walk {dx:.2f} meters forward, {dy:.2f} meters left and turn {dyaw:.0f} degrees, then stand still"

    def render(self, kind: str, magnitude: float) -> str:
        """The text of one explore move (``kind`` of :data:`~agentic_humanoids.taskloop.vocab.EXPLORE_KINDS`).

        Example: see the class docstring.
        """
        m = abs(magnitude)
        if kind == "sidestep":
            return (self.sidestep_left if magnitude > 0 else self.sidestep_right).format(m=m)
        if kind == "turn":
            return (self.turn_left if magnitude > 0 else self.turn_right).format(deg=m)
        if kind == "walk":
            return self.walk.format(dx=magnitude, dy=0.0, dyaw=0.0)
        return str(getattr(self, kind)).format(m=m, deg=m)

    def render_walk(self, dx_m: float, dy_m: float, dyaw_deg: float) -> str:
        """The text of a walk.

        Example: see the class docstring.
        """
        return self.walk.format(dx=dx_m, dy=dy_m, dyaw=dyaw_deg)


class PickCfg(AHModel):
    """``pick``: the pick of a perceived object with a planned grasp (tools ``grasp_plan``, ``ground_reach``, ``rise``;
    the walk to the reach stance; C3 / C4 with the plan's expected contacts; C5 = force sustained AND the head camera
    sees the object risen). Starting proposals, not calibrated (calibrate from ``gate_verdicts.jsonl``).

    ``stance_rb``: where the grasp point should sit in robot_base (x, y) after the walk, per hand, for each reach kind;
    ``stance_tol_m``: C1 passes within this planar distance of it. ``face_turn_deg``: a walk to an object first turns
    in place to face it when its bearing is larger. ``lift_sustain_reads`` force reads ``lift_sustain_interval_s`` apart
    must all pass C5's force threshold. ``probe_reach``: ``grasp_plan`` also asks the motion generator's R7
    feasibility whether a ``ground_reach`` of the grasp height is possible from the stance (before any walk).
    ``retry_lower_m``: the change a pick retry makes after a C3 / C4 miss (grasp
    point lowered by this per retry, never below the plan's own minimum grasp height, plus a new DreamControl seed), R12.
    ``finger_aliases``: the grasp planner's finger names -> ``finger_names``. ``squeeze_settle_s``: wait after the
    squeeze command of a planned grasp before C3 / C4 read the forces.

    Example:
        >>> c = PickCfg(); c.stance_rb["ground_reach"]["right"], c.lift_min_rise_m
        ((0.35, -0.15), 0.05)
    """

    stance_rb: dict[str, dict[str, tuple[float, float]]] = Field(default_factory=lambda: {
        "ground_reach": {"right": (0.35, -0.15), "left": (0.35, 0.15)},
        "reach": {"right": (0.40, -0.15), "left": (0.40, 0.15)}})  # fmt: skip
    stance_tol_m: float = Field(default=0.10, gt=0.0)
    probe_reach: bool = True
    face_turn_deg: float = Field(default=15.0, ge=0.0, le=90.0)
    max_walk_legs: int = Field(default=4, ge=1, le=8)
    finger_names: tuple[str, ...] = ("little", "ring", "middle", "index", "thumb", "thumb_rotation")
    finger_aliases: dict[str, str] = Field(default_factory=lambda: {"pinky": "little", "thumb_bend": "thumb", "thumb_rot": "thumb_rotation"})
    squeeze_settle_s: float = Field(default=0.5, ge=0.0, le=5.0)
    require_expected_contacts: bool = True
    lift_min_rise_m: float = Field(default=0.05, gt=0.0)
    lift_max_palm_dist_m: float = Field(default=0.15, gt=0.0)
    lift_sustain_reads: int = Field(default=3, ge=1)
    lift_sustain_interval_s: float = Field(default=0.3, ge=0.0)
    retry_lower_m: float = Field(default=0.01, ge=0.0, le=0.05)
    back_off_on_miss: bool = True
    ground_reach_text: str = "crouch down and reach the {obj} on the floor with the {hand} hand, {grasp} grasp"
    rise_text: str = "stand up holding the {obj} in the {hand} hand"
    rise_empty_text: str = "stand up with the {hand} hand open"


class SafetyCfg(AHModel):
    """``safety``: what ends a run besides success and the user's Stop: a state the robot cannot continue from.

    ``fall_tilt_deg``: IMU roll / pitch beyond this after a motion = the robot fell. ``soft_stop_ends_run``: a runtime
    monitor breach soft-stops the motion (R8); ``auto`` ends the run when that stop is the controller's exit
    (``configs/taskloop_motion.yaml`` ``stream.stop_on_breach: ctrl_c``: Init is needed again) and lets the loop go on
    when it is ``planner_idle`` (the robot stands in the planner); ``always`` / ``never`` force it.
    ``max_executor_errors``: motions in a row the executor could not send at all (controller not in walk mode, copy
    failed, robot tool missing) = a controller fault. ``max_step_errors``: steps in a row that RAISED an exception
    (one is a failed step for Claude, ``STEP_ERROR``; this many in a row = a broken component, the run ends as
    ``error``). Starting proposals, not calibrated.

    Example:
        >>> SafetyCfg().fall_tilt_deg, SafetyCfg().soft_stop_ends_run, SafetyCfg().max_step_errors
        (45.0, 'auto', 3)
    """

    fall_tilt_deg: float = Field(default=45.0, gt=0.0, le=180.0)
    soft_stop_ends_run: Literal["auto", "always", "never"] = "auto"
    max_executor_errors: int = Field(default=3, ge=1)
    max_step_errors: int = Field(default=3, ge=1)


class RobotIoCfg(AHModel):
    """``robot_io``: how a real run reads the robot and drives the hands (``taskloop.wiring``).

    ``lowstate``: ``stream`` (``real.lowstate_stream``, about ``stream_hz``; what the runtime monitors need) or
    ``capture`` (one ssh ``capture-lowstate`` per read, seconds each: perception only, monitors then report stale
    state). ``hands_command``: True = ``taskloop.hands.InspireHandActuator`` (address -> wrist mapping confirmed on the robot
    2026-12-07); False = hand cards send nothing. ``hand_sensors``: read Inspire force / angles for the tactile gates.
    ``lidar``: the head LiDAR (``taskloop.lidar``): the read-only ``lidar`` tool + a walk's measured displacement.

    Example:
        >>> RobotIoCfg().lowstate, RobotIoCfg().hands_command
        ('stream', True)
    """

    lowstate: Literal["stream", "capture"] = "stream"
    stream_hz: float = Field(default=25.0, gt=0.0, le=200.0)
    stream_max_age_s: float = Field(default=0.5, gt=0.0)
    first_sample_timeout_s: float = Field(default=15.0, gt=0.0)
    hands_command: bool = True
    hand_sensors: bool = True
    lidar: bool = True


class LoopConfig(AHModel):
    """The whole ``configs/taskloop_loop.yaml`` (defaults match the file).

    Example:
        >>> LoopConfig().walk.max_distance_m
        1.5
    """

    config_version: int = 1
    turns: TurnsCfg = Field(default_factory=TurnsCfg)
    gates: GateThresholdsCfg = Field(default_factory=GateThresholdsCfg)
    walk: WalkCfg = Field(default_factory=WalkCfg)
    stance: LoopStanceCfg = Field(default_factory=LoopStanceCfg)
    texts: MotionTextsCfg = Field(default_factory=MotionTextsCfg)
    pick: PickCfg = Field(default_factory=PickCfg)
    safety: SafetyCfg = Field(default_factory=SafetyCfg)
    robot_io: RobotIoCfg = Field(default_factory=RobotIoCfg)


def load_loop_config(path: str | Path | None = None) -> LoopConfig:
    """Load ``configs/taskloop_loop.yaml`` (``path`` or ``$AH_TASKLOOP_LOOP_CONFIG`` overrides; relative paths from
    the repository root).

    Example:
        >>> load_loop_config().gates.place_tol_m
        0.05
    """
    p = Path(path or os.environ.get("AH_TASKLOOP_LOOP_CONFIG") or DEFAULT_LOOP_PATH)
    if not p.is_absolute():
        p = repo_root() / p
    return LoopConfig.model_validate(yaml.safe_load(p.read_text()) or {})
