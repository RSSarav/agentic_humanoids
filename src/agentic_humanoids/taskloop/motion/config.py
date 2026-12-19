"""Settings of the task-loop motion track: ``configs/taskloop_motion.yaml``, validated here (the shared task-loop
numbers stay in ``configs/taskloop.yaml`` / :class:`~agentic_humanoids.taskloop.config.TaskloopConfig`).

Example:
    >>> c = load_motion_config()
    >>> c.api1.port, c.skills.reach["touch"], c.walk.backend, c.export.slow_down_factor, c.stream.stop_on_breach
    (8765, 'press_button_stand', 'planner', 2.0, 'ctrl_c')
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field

from agentic_humanoids.common.runs import repo_root
from agentic_humanoids.schemas.base import AHModel

__all__ = ["MotionTrackConfig", "Api1Cfg", "SkillsCfg", "ReachCfg", "WholeBodyCfg", "WalkCfg", "ExportCfg", "IkCfg",
           "FeasibilityCfg", "StreamCfg", "MonitorExtraCfg", "WalkTrimCfg", "GroundReachCfg", "load_motion_config",
           "DEFAULT_PATH"]  # fmt: skip

#: repository-relative path of the config file
DEFAULT_PATH = "configs/taskloop_motion.yaml"


class Api1Cfg(AHModel):
    """``api1``: the API-1 server the generator talks to (port, autostart, GPU choice, K).

    Example:
        >>> Api1Cfg().tunnel_port
        18765
    """

    port: int = Field(default=8765, ge=1, le=65535)
    tunnel_port: int = Field(default=18765, ge=1, le=65535)
    autostart: bool = True
    gpu: int = Field(default=0, ge=0)
    ready_timeout_s: float = Field(default=240.0, gt=0.0)
    health_timeout_s: float = Field(default=3.0, gt=0.0)
    ssh_gpu_max_used_mb: float = Field(default=2000.0, ge=0.0)
    ssh_gpu_max_util_pct: float = Field(default=10.0, ge=0.0)
    download_dir: str = "runs/taskloop/motions/api1"
    num_candidates: int = Field(default=4, ge=1, le=32)
    respacing: str | None = None


class SkillsCfg(AHModel):
    """``skills``: which API-1 skill a :class:`~agentic_humanoids.taskloop.interfaces.DCMotionSpec` becomes.

    Example:
        >>> SkillsCfg().no_target
        'free_motion'
    """

    reach: dict[str, str] = Field(default_factory=lambda: {"default": "pick_side_table", "power": "pick_side_table",
                                                           "pinch": "pick_side_table", "touch": "press_button_stand",
                                                           "top": "pick_top_table"})  # fmt: skip
    place: str = "place_generated"
    no_target: str = "free_motion"
    variant: dict[str, str] = Field(default_factory=lambda: {"pick_side_table": "stand"})


class ReachCfg(AHModel):
    """``reach``: approach directions per grasp type, the DreamControl aim tip, the default grasp.

    Example:
        >>> ReachCfg().approach["top"]
        (0.0, 0.0, -1.0)
    """

    approach: dict[str, tuple[float, float, float]] = Field(default_factory=lambda: {
        "power": (1.0, 0.0, 0.0), "pinch": (1.0, 0.0, 0.0), "touch": (1.0, 0.0, 0.0), "top": (0.0, 0.0, -1.0),
        "default": (1.0, 0.0, 0.0)})  # fmt: skip
    dc_tip_m: float = 0.0415
    default_grasp: Literal["power", "pinch", "top", "touch"] = "power"
    cut_at_contact: tuple[str, ...] = ("reach", "place")  # kinds whose clip ends at its contact frame (generator.cut_at_contact)
    contact_hold_s: float = Field(default=1.0, ge=0.0, le=5.0)  # the contact frame held this long after the cut


class WholeBodyCfg(AHModel):
    """``whole_body``: displacement tolerance of generated walks / explore clips, seeds tried, whole-body kinds.

    Example:
        >>> WholeBodyCfg().max_seed_tries
        3
    """

    displacement_tol_m: float = Field(default=0.15, gt=0.0)
    yaw_tol_deg: float = Field(default=20.0, gt=0.0)
    max_seed_tries: int = Field(default=3, ge=1)
    kinds: list[str] = Field(default_factory=lambda: ["walk", "explore", "posture", "ground_reach", "rise"])


class PlannerTurnCfg(AHModel):
    """``walk.turn``: SONIC planner turn in place (``sonic_planner.py``, plan ``kind: turn``), the way SONIC's keyboard
    turns: the facing jumps in steps of at most ``step_deg``, each held until the IMU yaw is still (below
    ``still_deg_s`` for ``settle_s``) or ``step_max_s``; then at most ``max_corrections`` extra steps when the measured
    error exceeds ``tol_deg`` and ``min_correction_deg``. (A continuously ramped facing replans every message; the
    robot fell in the sim.)

    Example:
        >>> PlannerTurnCfg().step_deg, PlannerTurnCfg().tol_deg, PlannerTurnCfg().max_corrections
        (30.0, 6.0, 1)
    """

    mode: int = Field(default=0, ge=0)
    step_deg: float = Field(default=30.0, gt=0.0, le=45.0)
    tol_deg: float = Field(default=6.0, gt=0.0)
    settle_s: float = Field(default=1.0, ge=0.0)
    still_deg_s: float = Field(default=3.0, gt=0.0)
    step_max_s: float = Field(default=5.0, gt=0.0)
    min_correction_deg: float = Field(default=6.0, ge=0.0)
    max_corrections: int = Field(default=1, ge=0)


class PlannerSquatCfg(AHModel):
    """``walk.squat``: look lower = SONIC's squat mode (``IDEL_SQUAT`` = 4) at body height ``standing_height_m - drop``
    (SONIC accepts 0.2-0.8 m; never below ``min_height_m``), held by a detached holder on the robot for at most
    ``hold_max_s`` (then it stands up by itself); stand tall = IDLE at the default height.

    Example:
        >>> PlannerSquatCfg().standing_height_m, PlannerSquatCfg().min_height_m
        (0.789, 0.5)
    """

    mode: int = Field(default=4, ge=0)
    standing_height_m: float = Field(default=0.789, gt=0.0)
    min_height_m: float = Field(default=0.5, ge=0.2, le=0.8)
    transition_s: float = Field(default=3.0, gt=0.0)
    hold_max_s: float = Field(default=300.0, gt=0.0)


class WalkTrimCfg(AHModel):
    """``walk.trim``: cut an overshooting DreamControl walk clip at a double-support frame and end it standing
    (:mod:`agentic_humanoids.taskloop.motion.trim`). Speeds are in the generated clip's time (before the export's
    slow-down); ``blend_s`` / ``hold_s`` are seconds on the robot (after it).

    Example:
        >>> t = WalkTrimCfg(); t.enabled, t.contact_height_m, t.match_tol_m, t.blend_s
        (False, 0.03, 0.1, 1.2)
    """

    enabled: bool = False
    start_jump_m_s: float = Field(default=0.8, gt=0.0)
    max_start_drop: int = Field(default=2, ge=0)
    contact_height_m: float = Field(default=0.03, gt=0.0)
    contact_speed_m_s: float = Field(default=0.4, gt=0.0)
    max_stagger_m: float = Field(default=0.40, gt=0.0)
    min_width_m: float = Field(default=0.10, ge=0.0)
    max_width_m: float = Field(default=0.40, gt=0.0)
    yaw_weight_m_per_deg: float = Field(default=0.005, ge=0.0)
    match_tol_m: float = Field(default=0.10, gt=0.0)
    match_tol_deg: float = Field(default=20.0, gt=0.0)
    min_progress_frac: float = Field(default=0.5, ge=0.0, le=1.0)
    blend_s: float = Field(default=1.2, gt=0.0)
    hold_s: float = Field(default=0.5, ge=0.0)
    max_candidates: int = Field(default=6, ge=1)
    leg_ik_tol_m: float = Field(default=0.01, gt=0.0)
    ik_iters: int = Field(default=40, ge=1)


class WalkCfg(AHModel):
    """``walk``: ``dreamcontrol`` (live generated) or ``planner`` (``sonic_planner.py walk``) for the ``walk`` tool;
    ``explore_translate``: the same choice for explore STEPS (back / forward / sidestep); ``explore_turn`` for explore
    TURNS (planner: turn in place on SONIC's planner, closed loop on the IMU yaw; ``turn``); ``explore_posture`` for
    LOOK LOWER / STAND TALL (planner: SONIC's squat mode held on the robot; ``squat``). DreamControl turn / look-lower
    clips were measured to fail (30 deg turns came out 2-4 deg; look-lower PENETRATION), so all default to planner.
    ``trim``: DreamControl walk clips that overshoot are cut to the asked displacement (:class:`WalkTrimCfg`).

    Example:
        >>> w = WalkCfg(); w.explore_translate, w.explore_turn, w.explore_posture
        ('planner', 'planner', 'planner')
    """

    backend: Literal["dreamcontrol", "planner"] = "planner"
    fallback_dreamcontrol: bool = True  # planner refuses (e.g. a turn and a translation at once): generate it with DreamControl
    odometry: bool = True
    explore_translate: Literal["dreamcontrol", "planner"] = "planner"
    explore_turn: Literal["dreamcontrol", "planner"] = "planner"
    explore_posture: Literal["dreamcontrol", "planner"] = "planner"
    turn: PlannerTurnCfg = Field(default_factory=PlannerTurnCfg)
    squat: PlannerSquatCfg = Field(default_factory=PlannerSquatCfg)
    trim: WalkTrimCfg = Field(default_factory=WalkTrimCfg)


class ExportCfg(AHModel):
    """``export``: slow-down, lead-in from the held pose, holds, writer, output folder, start-pose tolerance.

    Example:
        >>> ExportCfg().writer
        'auto'
    """

    slow_down_factor: float = Field(default=2.0, ge=1.0, le=3.0)
    lead_in_s: float = Field(default=1.5, gt=0.0)
    start_hold_s: float = Field(default=0.2, ge=0.0)
    end_hold_s: float = Field(default=1.0, ge=0.0)
    writer: Literal["auto", "deploy", "builtin"] = "auto"
    out_dir: str = "runs/taskloop/motions"
    start_match_rad: float = Field(default=0.02, gt=0.0)


class IkCfg(AHModel):
    """``ik``: the own IK correction (pacing, residual, joint margin, iterations, hand-mass sag compensation).

    Example:
        >>> IkCfg().residual_tol_m
        0.005
    """

    max_joint_speed_rad_s: float = Field(default=0.6, gt=0.0)
    min_duration_s: float = Field(default=1.5, gt=0.0)
    residual_tol_m: float = Field(default=0.005, gt=0.0)
    joint_margin_rad: float = Field(default=0.05, ge=0.0)
    iters: int = Field(default=80, ge=1)
    gravity_sag_m_per_kg: float = Field(default=0.0, ge=0.0)


class FeasibilityCfg(AHModel):
    """``feasibility`` (R7).

    Example:
        >>> FeasibilityCfg().ik_tol_m
        0.02
    """

    ik_tol_m: float = Field(default=0.02, gt=0.0)
    check_workspace: bool = True


class StreamCfg(AHModel):
    """``stream``: the robot-side copy / stream / walk commands and the breach stop.

    Example:
        >>> StreamCfg().remote_subdir
        'ah_taskloop'
    """

    remote_subdir: str = Field(default="ah_taskloop", pattern=r"^[A-Za-z0-9_.-]+$")
    chunk_bytes: int = Field(default=60000, ge=1000, le=100000)
    copy_timeout_s: float = Field(default=20.0, gt=0.0)
    stream_timeout_s: float = Field(default=20.0, gt=0.0)
    play_offset_s: float = Field(default=1.0, ge=0.0)
    end_margin_s: float = Field(default=0.5, ge=0.0)
    walk_timeout_margin_s: float = Field(default=15.0, ge=0.0)
    stop_on_breach: Literal["ctrl_c", "planner_idle"] = "ctrl_c"


class MonitorExtraCfg(AHModel):
    """``monitors`` (R8 details; the thresholds are in ``configs/taskloop.yaml``).

    Example:
        >>> MonitorExtraCfg().tracking_joints
        'arms_waist'
    """

    confirm_samples: int = Field(default=2, ge=1)
    read_timeout_s: float = Field(default=0.5, gt=0.0)
    max_state_age_s: float = Field(default=0.5, gt=0.0)
    tracking_window_s: float = Field(default=0.3, ge=0.0)
    tracking_joints: Literal["all", "arms_waist", "legs"] = "arms_waist"


class WarmupCfg(AHModel):
    """``warmup``: Init's generation step (``taskloop.motion.warm``): make sure API-1 is up, then submit one throwaway
    reach so the one-time JAX compile (measured ~86 s on the Legion laptop GPU) runs before the first typed task.

    Example:
        >>> WarmupCfg().enabled, WarmupCfg().target_rb
        (True, [0.35, -0.15, 0.85])
    """

    enabled: bool = True
    text: str = "reach forward to the bottle with the right hand"
    target_rb: list[float] = Field(default=[0.35, -0.15, 0.85], min_length=3, max_length=3)
    hand: Literal["left", "right"] = "right"
    standoff_m: float = Field(default=0.06, ge=0.0)


class GroundReachCfg(AHModel):
    """``ground_reach``: the planted, balanced DreamControl crouch-and-reach (``ground_reach``) and the stand-up holding
    the object (``rise``), :mod:`agentic_humanoids.taskloop.motion.ground`.

    Example:
        >>> g = GroundReachCfg(); g.skill, g.arm, g.ik_tol_m, g.slow_down_factors[0]
        ('pick_ground', 'right', 0.005, 2.0)
    """

    skill: str = "pick_ground"            # API-1 skill (template wrist_ground_pick)
    variant: str = "approach"             # its only variant (DreamControl walks in, crouches, picks, stands up)
    arm: Literal["left", "right"] = "right"  # the skill's arm (DreamControl's ground pick is right-handed)
    dc_min_aim_z_m: float = Field(default=0.25, ge=0.0)  # API-1's pick_ground reachability gate refuses lower aims
    dc_min_aim_x_m: float = Field(default=0.20, ge=0.0)  # ... and aims closer than ~0.13-0.16 m (z 0.25; measured)
    dc_aim_forward_m: float = Field(default=0.0)  # DreamControl target this much further forward than the grasp point
    max_ik_correction_m: float = Field(default=0.60, gt=0.0)  # arm IK moves the hand point at most this far from the clip's
    ik_tol_m: float = Field(default=0.005, gt=0.0)  # hand point at the grasp point within this after the IK
    rot_tol_deg: float = Field(default=10.0, gt=0.0)  # wrist orientation within this of the planned one
    ik_w_rot: float = Field(default=0.3, gt=0.0)  # pose IK: 1 rad of orientation error weighs as this many metres
    ik_iters: int = Field(default=150, ge=10)  # pose IK iterations per start
    ik_approach_candidates: int = Field(default=12, ge=1)  # grasp poses tried (preferred first) until the straight approach works
    ik_random_starts: int = Field(default=256, ge=0)  # seeded random arm poses tried besides the clip's / standing / forward
    joint_margin_rad: float = Field(default=0.05, ge=0.0)  # the IK keeps the arm this far inside its hard joint limits
    waist_yaw_max_rad: float = Field(default=0.6, ge=0.0, le=1.2)  # the IK may turn the torso (waist yaw) up to this far either way (0: arm only)
    collision_scene: str | None = "assets/sim_robot/*/scene.xml"  # MuJoCo model for the arms' self-collision check (newest match; None: unchecked)
    max_arm_penetration_m: float = Field(default=0.005, ge=0.0)  # an arm may overlap the legs / torso at most this deep in the planned clip
    arm_arrival_fractions: list[float] = Field(default_factory=lambda: [1.0, 0.7, 0.4])  # arm at its pre-grasp shape after this part of the crouch
    off_arm_steps_rad: list[float] = Field(default_factory=lambda: [0.0, 0.3, 0.6, 0.9])  # other arm's rest shapes: elbow out / arm forward by these
    approach_m: float = Field(default=0.08, ge=0.0)  # final straight approach along the fingers (wrist x) onto the grasp
    approach_s: float = Field(default=1.5, gt=0.0, le=5.0)  # ... over this long on the robot
    balance_passes: int = Field(default=2, ge=1, le=4)  # re-balance after the arm IK (the arm moves the CoM)
    max_foot_error_m: float = Field(default=0.005, gt=0.0)  # planted feet stay at the stance within this, else refused
    slow_down_factors: list[float] = Field(default_factory=lambda: [2.0, 2.5, 3.0])  # tried in order until the
    #                                                                  joint-speed check passes (a slower clip, never a looser check)
    contact_hold_s: float = Field(default=1.0, ge=0.0, le=5.0)  # ground_reach ends holding the grasp this long
    rise_reuse_tol_m: float = Field(default=0.10, gt=0.0)  # rise reuses the last ground_reach clip when the palm is this close
    payload_kg: float = Field(default=0.3, ge=0.0)  # rise: object mass added at the palm in the balance check (upper bound)
    # feasibility (measured, scripts/taskloop/measure_ground_reach.py + ground_reach_envelope.py; README "Ground
    # reach"): limits of the grasp point in robot_base; lateral = distance to the reaching hand's side (right: -y)
    min_grasp_z_m: float = 0.30
    max_grasp_z_m: float = 0.45
    min_forward_m: float = 0.30
    max_forward_m: float = 0.50
    min_lateral_m: float = 0.05
    max_lateral_m: float = 0.25


class MotionTrackConfig(AHModel):
    """The whole ``configs/taskloop_motion.yaml`` (defaults match the file).

    Example:
        >>> MotionTrackConfig().ik.min_duration_s
        1.5
    """

    config_version: int = 1
    api1: Api1Cfg = Field(default_factory=Api1Cfg)
    skills: SkillsCfg = Field(default_factory=SkillsCfg)
    reach: ReachCfg = Field(default_factory=ReachCfg)
    texts: dict[str, str] = Field(default_factory=dict)
    whole_body: WholeBodyCfg = Field(default_factory=WholeBodyCfg)
    walk: WalkCfg = Field(default_factory=WalkCfg)
    export: ExportCfg = Field(default_factory=ExportCfg)
    ik: IkCfg = Field(default_factory=IkCfg)
    feasibility: FeasibilityCfg = Field(default_factory=FeasibilityCfg)
    stream: StreamCfg = Field(default_factory=StreamCfg)
    monitors: MonitorExtraCfg = Field(default_factory=MonitorExtraCfg)
    warmup: WarmupCfg = Field(default_factory=WarmupCfg)
    ground_reach: GroundReachCfg = Field(default_factory=GroundReachCfg)


def load_motion_config(path: str | Path | None = None) -> MotionTrackConfig:
    """Load ``configs/taskloop_motion.yaml`` (``path`` or ``$AH_TASKLOOP_MOTION_CONFIG``; relative = repo root).

    Example:
        >>> load_motion_config().texts["stand_tall"]
        'a person stands up straight and still'
    """
    p = Path(path or os.environ.get("AH_TASKLOOP_MOTION_CONFIG") or DEFAULT_PATH)
    if not p.is_absolute():
        p = repo_root() / p
    return MotionTrackConfig.model_validate(yaml.safe_load(p.read_text()) or {})
