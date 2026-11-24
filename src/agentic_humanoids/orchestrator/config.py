"""Orchestrator configuration (``configs/orchestrator.yaml``) as a validated pydantic model.

The API default closed-loop condition is **C3+S2** (re-grounding + arm servo; user decision): ``servo.enabled: true`` in
the yaml. Every pre-registered condition stays selectable by name (``conditions`` table, :func:`apply_condition`), through
``execute_skill(..., condition=)``, ``SkillRequest.options["condition"]`` or the ``condition`` config field.

Example:
    >>> cfg = load_orchestrator_config(["press.dwell_s=0.3"])
    >>> cfg.press.dwell_s, cfg.regrounding.pose_source, condition_label(cfg, True, False)
    (0.3, 'gt', 'C3+S2')
    >>> c3, closed = apply_condition(cfg, "C3"); condition_label(c3, closed, False)
    'C3'
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field

from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = [
    "PressCfg", "RegroundCfg", "ExecutionCfg", "CorrectiveStepCfg", "DriftWarpCfg", "ServoCfg", "ApproachCfg", "BankCfg", "Api1Cfg", "CliCfg",
    "ExperimentCfg", "ReachCfg", "IkReachCfg", "ConditionPreset", "OrchestratorConfig", "load_orchestrator_config", "repo_root",
    "condition_label", "apply_condition", "MOTION_SOURCE_ALIASES",
]

#: ``SkillRequest.options["motion_source"]`` values (eval arm vocabulary -> orchestrator source): ``fresh`` = the default
#: chain (bank + IK, escalating per ``reach.escalation``), ``cache`` = API-1's precomputed bank (135), ``ik`` = C5.
MOTION_SOURCE_ALIASES = {"auto": "auto", "fresh": "auto", "bank": "bank", "api1": "api1", "cache": "api1", "ik": "ik"}


def repo_root() -> Path:
    """Repository root (``$AH_ROOT`` if set, else derived from this file).

    Example:
        >>> (repo_root() / "configs").is_dir()
        True
    """
    import os

    env = os.environ.get("AH_ROOT")
    return Path(env) if env else Path(__file__).resolve().parents[3]


class _Sub(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PressCfg(_Sub):
    """Press geometry (forceful press: 15-20 mm penetration, 0.3-0.5 s dwell).

    Example:
        >>> PressCfg().penetration_m, PressCfg().dwell_s
        (0.0175, 0.4)
    """

    penetration_m: float = Field(0.0175, ge=0.0, le=0.05)
    dwell_s: float = Field(0.4, ge=0.0, le=2.0)
    patch_depth_m: float = Field(0.01, gt=0.0)
    allow_left_mirror: bool = False
    search_before_frames: int = Field(25, ge=0)
    search_after_frames: int = Field(6, ge=0)
    ik_ramp_frames: int = Field(20, ge=2)
    standoff_m: float = Field(0.06, ge=0.0, le=0.2)
    settle_s: float = Field(0.3, ge=0.0)
    stroke_speed_mps: float = Field(0.15, gt=0.0)
    retract_s: float = Field(0.4, gt=0.0)
    clearance_m: float = Field(0.03, ge=0.0, le=0.2)  # hand front stays this far behind the face plane until the pre-press point; 0 = off


class RegroundCfg(_Sub):
    """Closed-loop re-grounding (issue 139).

    Example:
        >>> RegroundCfg().pose_source, RegroundCfg().max_contact_error_m
        ('gt', 0.03)
    """

    pose_source: Literal["gt", "perception", "nominal"] = "gt"
    plan_frame: Literal["yaw_only", "full"] = "yaw_only"
    ik_postpass: bool = True
    motion_source: Literal["auto", "bank", "api1", "ik"] = "auto"
    max_contact_error_m: float = Field(0.03, gt=0.0)
    ik_max_correction_m: float = Field(0.25, gt=0.0)
    max_arm_correction_rad: float = Field(1.7, gt=0.0)
    ik_patch_iters: int = Field(2, ge=1, le=5)
    settle_s: float = Field(1.0, ge=0.0)
    generation_hold_s: float = Field(2.0, ge=0.0)
    bank_top_k: int = Field(3, ge=1)
    contact_window_s: float = Field(0.3, ge=0.0)
    late_reground: bool = True  # re-measure + re-plan after the whole-body reach lead-in (execution.reach_leadin=whole_body)


class ExecutionCfg(_Sub):
    """Segment execution on the tracker.

    Example:
        >>> ExecutionCfg().lead_in_s, ExecutionCfg().reach_arm_blend_s, ExecutionCfg().reach_leadin
        (0.5, 1.0, 'whole_body')
    """

    lead_in_s: float = Field(0.5, ge=0.0)
    extra_hold_s: float = Field(1.0, ge=0.0)
    max_segment_s: float = Field(40.0, gt=0.0)
    ground_fix_m: float = 0.0
    reach_arm_blend_s: float = Field(1.0, ge=0.0)  # reach arms start at the measured arms (motion_ops.blend_arms_from); 0 = pre-fix
    # reach lead-in fix: whole_body = pre-pose segment (measured state -> the reach clip's frame 0, all joints + pelvis z/tilt,
    # motion_ops.body_leadin_motion) + in-clip whole-body blend (motion_ops.blend_body_from); arms = arm-fix-only behaviour
    reach_leadin: Literal["whole_body", "arms"] = "whole_body"
    reach_body_blend_s: float = Field(1.0, gt=0.0)
    reach_leadin_settle_s: float = Field(1.0, ge=0.0)
    reach_leadin_after: Literal["walk", "always"] = "walk"  # whole_body only after an approach / corrective walk (stand: no pitch step)


class DriftWarpCfg(_Sub):
    """Online drift compensation of the remaining reference (issue 152).

    Example:
        >>> DriftWarpCfg().enabled, DriftWarpCfg().regrounding
        (False, False)
    """

    enabled: bool = False
    regrounding: bool = False
    mode: Literal["arm_reik", "heading"] = "arm_reik"
    period_s: float = Field(0.5, gt=0.0)
    min_offset_m: float = Field(0.005, ge=0.0)
    lead_in_s: float = Field(0.1, ge=0.0)
    heading_ramp_s: float = Field(0.5, gt=0.0)
    max_dyaw_rad: float = Field(0.3, gt=0.0)


class ServoCfg(_Sub):
    """Closed-loop arm correction during the pre-press hold (``drift_warp.ArmServo``; the S2 variant, condition ``+S2``).

    Example:
        >>> ServoCfg().enabled
        True
    """

    enabled: bool = True
    period_s: float = Field(0.2, gt=0.0)
    gain: float = Field(0.8, gt=0.0, le=1.0)
    max_offset_m: float = Field(0.12, ge=0.0)
    min_update_m: float = Field(0.005, ge=0.0)
    max_updates: int = Field(3, ge=0)
    wait_frames: int = Field(3, ge=0)
    # executed clearance guard (reach lead-in fix, verifier finding): keep the *measured* hand front press.clearance_m
    # behind the face plane until the stroke by retreating the pre-press point (press.clearance_m = 0 also turns it off)
    clearance_guard: bool = True
    clearance_guard_after: Literal["walk", "always"] = "walk"  # walk: only reaches after an approach / corrective walk
    guard_period_s: float = Field(0.1, gt=0.0)
    guard_margin_m: float = Field(0.005, ge=0.0)  # allowance for the arm overshooting its reference (while it is not measured)
    guard_lookahead_s: float = Field(0.3, ge=0.0)  # pelvis speed toward the face x this is added (SONIC's reference lag)
    guard_lookahead_max_m: float = Field(0.01, ge=0.0)  # cap of that term (a speed spike must not use up the retreat)
    guard_min_update_m: float = Field(0.005, ge=0.0)
    guard_max_retreat_m: float = Field(0.04, ge=0.0)  # total; the stroke grows by at most this much
    guard_max_updates: int = Field(6, ge=0)


class CorrectiveStepCfg(_Sub):
    """Short corrective step instead of a refusal when the reach plan misses the contact gate by a small margin.

    Example:
        >>> c = CorrectiveStepCfg(); c.enabled, c.margin_m, c.max_retries
        (True, 0.03, 2)
    """

    enabled: bool = True
    margin_m: float = Field(0.03, ge=0.0)  # correct when predicted error <= regrounding.max_contact_error_m + this
    max_retries: int = Field(2, ge=0)
    min_step_m: float = Field(0.05, ge=0.0)  # a smaller standoff residual cannot be fixed by stepping
    max_step_m: float = Field(0.25, gt=0.0)  # the step command is clipped to this length
    min_frac: float = Field(0.0, ge=0.0, le=1.0)  # walk-clip stop may be any double-support frame (first steps)
    settle_s: float = Field(1.0, ge=0.0)


class ApproachCfg(_Sub):
    """Walk-to-standoff prefix (issue 140).

    Example:
        >>> ApproachCfg().max_iterations, ApproachCfg().gain_min, ApproachCfg().standoff_xy, ApproachCfg().arm_pose
        (4, 0.67, (0.45, -0.2), 'walking')
    """

    enabled: bool = True
    standoff_xy: tuple[float, float] = (0.45, -0.20)
    reach_box_x: tuple[float, float] = (0.38, 0.60)
    reach_box_y: tuple[float, float] = (-0.33, -0.06)
    max_iterations: int = Field(4, ge=0)
    min_walk_m: float = Field(0.12, ge=0.0)
    max_yaw_err_rad: float = Field(0.35, gt=0.0)
    gain_min: float = Field(0.67, gt=0.0, le=1.0)
    aim_short_m: float = Field(0.0, ge=0.0)
    max_match_cost_m: float = Field(0.45, gt=0.0)
    arm_pose: Literal["walking", "reach_freeze"] = "walking"  # motion_ops.truncate_for_approach; reach_freeze = pre-fix
    arm_rise_m: float = Field(0.05, gt=0.0)
    arm_blend_s: float = Field(0.5, ge=0.0)
    corrective: CorrectiveStepCfg = CorrectiveStepCfg()
    stand_tilt: bool = False  # option: the post-walk hold also straightens the pelvis (stop pitch -> upright); off: changed the walks


class BankCfg(_Sub):
    """Motion-bank directories (CanonicalMotion ``.npz``).

    Example:
        >>> BankCfg().press_stand
        'runs/orchestrator/bank/press_stand'
    """

    press_stand: str = "runs/orchestrator/bank/press_stand"
    walk_approach: str = "runs/import_dc/Button_Press"


class Api1Cfg(_Sub):
    """API-1 client source (``sources.Api1Source``).

    Example:
        >>> Api1Cfg().timeout_s, Api1Cfg().transport, Api1Cfg().mode
        (900.0, 'library', 'bank_only')
    """

    enabled: bool = True
    transport: Literal["library", "http"] = "library"
    mode: Literal["live", "cache_first", "bank_only"] = "bank_only"
    url: str | None = None
    timeout_s: float = Field(900.0, gt=0.0)
    num_candidates: int = Field(4, ge=1)
    palm_to_patch_m: float = Field(0.172, ge=0.0)


class CliCfg(_Sub):
    """Offline pre-validation ranges of the ``ah`` CLI (issue 077).

    Example:
        >>> CliCfg().stand_z_range
        (0.65, 1.35)
    """

    slow_down_range: tuple[float, float] = (1.0, 3.0)
    stand_z_range: tuple[float, float] = (0.65, 1.35)
    stand_x_margin_m: float = Field(0.05, ge=0.0)
    walk_max_dist_m: float = Field(4.0, gt=0.0)
    walk_z_range: tuple[float, float] = (0.5, 1.6)


class ExperimentCfg(_Sub):
    """Experiment scripts: per-seed spawn perturbation (seed 0 = nominal spawn; seeds >= 1 draw from ``1000 + seed``).

    Example:
        >>> ExperimentCfg().spawn_jitter_xy_m
        0.05
    """

    spawn_jitter_xy_m: float = Field(0.05, ge=0.0)
    spawn_jitter_yaw_rad: float = Field(0.10, ge=0.0)


class ReachCfg(_Sub):
    """Reaching buttons the bank + 25 cm IK radius cannot: escalation steps and the 037 workspace classification.

    Example:
        >>> ReachCfg().escalation, ReachCfg().ext_ik_max_correction_m
        (['ext_radius', 'api1'], 0.3)
    """

    escalation: list[Literal["ext_radius", "api1"]] = ["ext_radius", "api1"]
    ext_ik_max_correction_m: float = Field(0.30, gt=0.0)
    workspace_check: bool = True
    palm_to_patch_m: float = Field(0.172, ge=0.0)


class IkReachCfg(_Sub):
    """IK-only reach reference (issue 147, condition C5): stand -> min-jerk to an arm IK solution -> hold -> retract.

    Example:
        >>> IkReachCfg().reach_s, IkReachCfg().fps
        (2.0, 20.0)
    """

    hold_s: float = Field(1.0, ge=0.0)
    reach_s: float = Field(2.0, gt=0.0)
    contact_hold_s: float = Field(1.0, ge=0.0)
    retract_s: float = Field(2.0, gt=0.0)
    end_hold_s: float = Field(0.5, ge=0.0)
    fps: float = Field(20.0, gt=0.0)
    restarts: int = Field(32, ge=0)
    max_err_m: float = Field(0.002, gt=0.0)
    w_orient: float = Field(0.5, ge=0.0)
    w_reg: float = Field(0.002, ge=0.0)
    seed_elbow_rad: float = 1.2


class ConditionPreset(_Sub):
    """One named H1 condition: ``closed_loop`` + dotted switch overrides applied on top of the config.

    Example:
        >>> ConditionPreset(set=["servo.enabled=false"]).closed_loop
        True
    """

    closed_loop: bool = True
    set: list[str] = []


class OrchestratorConfig(ConfigModel):
    """Top-level model of ``configs/orchestrator.yaml``.

    Example:
        >>> OrchestratorConfig(config_version=1).execution.ground_fix_m
        0.0
    """

    press: PressCfg = PressCfg()
    regrounding: RegroundCfg = RegroundCfg()
    execution: ExecutionCfg = ExecutionCfg()
    drift_warp: DriftWarpCfg = DriftWarpCfg()
    servo: ServoCfg = ServoCfg()
    approach: ApproachCfg = ApproachCfg()
    banks: BankCfg = BankCfg()
    api1: Api1Cfg = Api1Cfg()
    cli: CliCfg = CliCfg()
    experiment: ExperimentCfg = ExperimentCfg()
    reach: ReachCfg = ReachCfg()
    ik_reach: IkReachCfg = IkReachCfg()
    condition: str | None = None
    conditions: dict[str, ConditionPreset] = {}
    state_timeouts_s: dict[str, float] = {}
    runs_dir: str = "runs/orchestrator"
    tracker_overrides: dict[str, Any] = {}

    def path(self, p: str) -> Path:
        """Resolve a repo-relative path.

        Example:
            >>> OrchestratorConfig(config_version=1).path("configs").name
            'configs'
        """
        q = Path(p)
        return q if q.is_absolute() else repo_root() / q


def condition_label(cfg: OrchestratorConfig, closed_loop: bool, walk_up: bool) -> str:
    """H1 condition name (Research Plan / issue 139) of an effective config.

    C1 / C1b = open loop (walk-up / stand), C2 = drift warp instead of re-grounding (152), C3 = re-ground on the
    simulator pelvis, C3p = re-ground on a perceived pelvis, C4 = C3 without the IK post-pass, C5 = C3 with the
    IK-only reach reference instead of DreamControl (147); ``+S2`` = with the online arm servo (S2 variant; the API
    default is C3+S2), ``+152`` = re-grounding plus the drift warp.

    Example:
        >>> cfg = OrchestratorConfig(config_version=1)
        >>> condition_label(cfg, True, True), condition_label(cfg, False, True), condition_label(cfg, False, False)
        ('C3+S2', 'C1', 'C1b')
        >>> cfg.servo.enabled = False; condition_label(cfg, True, False)
        'C3'
        >>> cfg.regrounding.motion_source = "ik"; condition_label(cfg, True, False)
        'C5'
        >>> cfg.regrounding.motion_source = "auto"; cfg.drift_warp.enabled = True; condition_label(cfg, True, True)
        'C2'
    """
    if not closed_loop:
        return "C1" if walk_up else "C1b"
    if cfg.drift_warp.enabled and not cfg.drift_warp.regrounding:
        return "C2"
    rg = cfg.regrounding
    base = {"gt": "C3", "perception": "C3p", "nominal": "C1" if walk_up else "C1b"}[rg.pose_source]
    if rg.motion_source == "ik" and rg.pose_source != "nominal":
        base = "C5" if rg.pose_source == "gt" else "C5p"
    elif not rg.ik_postpass:
        base = "C4" if rg.pose_source == "gt" else base + "-noIK"
    if cfg.drift_warp.enabled:
        base += "+152"
    elif cfg.servo.enabled:
        base += "+S2"
    return base


def apply_condition(cfg: OrchestratorConfig, name: str) -> tuple[OrchestratorConfig, bool]:
    """Copy of ``cfg`` with the named condition's switches applied, plus the condition's ``closed_loop``.

    The presets live in ``configs/orchestrator.yaml`` (``conditions:``); every preset sets all the switches it depends
    on, so the result does not depend on how ``cfg`` was configured before. Unknown names raise ``KeyError``.

    Example:
        >>> cfg = load_orchestrator_config()
        >>> c, closed = apply_condition(cfg, "C1b"); closed, condition_label(c, closed, False)
        (False, 'C1b')
        >>> c, closed = apply_condition(cfg, "C5"); c.regrounding.motion_source, c.servo.enabled, condition_label(c, closed, False)
        ('ik', False, 'C5')
        >>> sorted(cfg.conditions)[:4]
        ['C1', 'C1b', 'C2', 'C3']
    """
    if name not in cfg.conditions:
        raise KeyError(f"unknown condition {name!r} (configured: {sorted(cfg.conditions)})")
    from agentic_humanoids.common.config import apply_overrides

    p = cfg.conditions[name]
    d = apply_overrides(cfg.model_dump(mode="python"), list(p.set))
    out = OrchestratorConfig.model_validate(d)
    return out, bool(p.closed_loop)


def load_orchestrator_config(overrides: Sequence[str] | None = None) -> OrchestratorConfig:
    """Load ``configs/orchestrator.yaml`` with dotted ``a.b=value`` overrides.

    Example:
        >>> load_orchestrator_config(["regrounding.ik_postpass=false"]).regrounding.ik_postpass
        False
    """
    return load_config("orchestrator", overrides, model=OrchestratorConfig)  # type: ignore[return-value]
