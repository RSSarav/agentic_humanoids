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

__all__ = ["LoopConfig", "TurnsCfg", "GateThresholdsCfg", "WalkCfg", "LoopStanceCfg", "MotionTextsCfg", "load_loop_config",
           "DEFAULT_LOOP_PATH"]  # fmt: skip

#: repository-relative path of the config file
DEFAULT_LOOP_PATH = "configs/taskloop_loop.yaml"


class TurnsCfg(AHModel):
    """``turns``: Claude decision budgets.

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
