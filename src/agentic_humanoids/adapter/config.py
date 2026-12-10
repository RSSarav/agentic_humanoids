"""Adapter configuration (``configs/adapter/adapter.yaml``) as a validated pydantic model.

All thresholds that the issue specs call "proposed" live here, never inline. The in-code defaults equal the
YAML, so the adapter also works when the YAML is absent (e.g. an installed wheel).

Example:
    >>> cfg = load_adapter_config()
    >>> cfg.ground.method, cfg.ground.offset_m, cfg.importer.hold_frames
    ('constant', 0.035, 10)
    >>> load_adapter_config(["ground.method=sole"]).ground.method
    'sole'
    >>> cfg.strict.waist_policy, cfg.strict.waist_tol_rad
    ('reject', 0.0001)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = ["AdapterConfig", "load_adapter_config", "TaskSpec", "StrictCfg", "ReikCfg"]


class _Sub(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GroundCfg(_Sub):
    """Grounding (042): ``constant`` adds ``offset_m``; ``sole`` shifts by FK foot-sole height.

    Example:
        >>> GroundCfg().offset_m
        0.035
    """

    method: Literal["constant", "sole"] = "constant"
    offset_m: float = 0.035


class TaskSpec(_Sub):
    """Per-task importer table row: pkl target tag key and effector link.

    Example:
        >>> TaskSpec(tag_key="hit_pos").effector
        'right_rubber_hand'
    """

    tag_key: str
    effector: str = "right_rubber_hand"
    tag_tol_m: float = 0.005  # |FK target - pkl tag| above this raises a TARGET_MISMATCH warning


def _default_tasks() -> dict[str, TaskSpec]:
    r = "right_rubber_hand"
    return {
        "Button_Press": TaskSpec(tag_key="hit_pos", effector=r),
        "Pick": TaskSpec(tag_key="grab_pos", effector=r, tag_tol_m=0.06),
        "Ground_Pick": TaskSpec(tag_key="ground_grab_pos", effector=r),
        "Ground_Pick_Top": TaskSpec(tag_key="ground_grab_pos", effector=r),
        "Punch": TaskSpec(tag_key="punch_pos", effector=r),
        "Kick": TaskSpec(tag_key="kick_pos", effector=r),
        "Sit": TaskSpec(tag_key="sit_pos", effector="pelvis", tag_tol_m=0.2),
        "Open_Drawer": TaskSpec(tag_key="open_drawer_pos", effector=r, tag_tol_m=0.06),
        "Free": TaskSpec(tag_key="hit_pos", effector=r),   # M3 free_motion: target-free, nominal contact frame
    }


class ImporterCfg(_Sub):
    """DC pickle importer (134) constants.

    Example:
        >>> ImporterCfg().tasks["Kick"].tag_key
        'kick_pos'
    """

    dc_fps: float = 20.0
    hold_frames: int = 10
    blend_frames: int = 10
    approach_lead_frames: int = 20
    tasks: dict[str, TaskSpec] = _default_tasks()


class ValidationCfg(_Sub):
    """Kinematic feasibility thresholds (043).

    Example:
        >>> ValidationCfg().vel_warn_fraction
        0.8
    """

    limit_margin_warn_rad: float = 0.02
    limit_tol_rad: float = 0.001
    vel_warn_fraction: float = 0.8
    vel_limit_source: Literal["urdf"] = "urdf"
    jump_speed_factor: float = 2.0
    acc_warn_rad_s2: float = 800.0
    root_lin_speed_max_m_s: float = 3.0
    root_ang_speed_max_rad_s: float = 6.0
    duration_min_s: float = 2.0
    duration_max_s: float = 30.0
    repair_max_overshoot_rad: float = 0.1


class ContactCfg(_Sub):
    """Foot/contact thresholds (044).

    Example:
        >>> ContactCfg().speed_contact_m_s
        0.05
    """

    height_contact_m: float = 0.02
    speed_contact_m_s: float = 0.05
    penetration_warn_m: float = 0.005
    penetration_err_m: float = 0.02
    skate_warn_m: float = 0.05
    skate_err_m: float = 0.15
    stand_drift_err_m: float = 0.03


class ResampleCfg(_Sub):
    """Resampling (045).

    Example:
        >>> ResampleCfg().fps_out
        50.0
    """

    method: Literal["linear", "cubic"] = "linear"
    fps_out: float = 50.0


class TimescaleCfg(_Sub):
    """Time scaling (046).

    Example:
        >>> (TimescaleCfg().min_factor, TimescaleCfg().max_factor)
        (1.0, 3.0)
    """

    min_factor: float = 1.0
    max_factor: float = 3.0
    ramp_s: float = 0.2


class BlendCfg(_Sub):
    """Blend from measured state (133).

    Example:
        >>> BlendCfg().duration_s
        1.0
    """

    duration_s: float = 1.0
    max_joint_speed_rad_s: float = 2.0


class ReikCfg(_Sub):
    """Arm re-IK used by the ``arm_reik`` waist policy (damped least squares on the numpy FK, both 7-DoF arms).

    Each hand keeps its pelvis-frame pose (rubber-hand point + ``wrist_yaw_link`` orientation) after waist roll/pitch
    are zeroed. ``max_residual_m`` is R1's E-R5 pass level (re-IK hand displacement <= 20 mm).

    Example:
        >>> ReikCfg().max_residual_m, ReikCfg().max_iters
        (0.02, 200)
    """

    max_iters: int = 200
    damping: float = 0.05  # initial Levenberg-Marquardt lambda; lambda^2 is added to J J^T
    damping_up: float = 4.0  # lambda x this when a step does not lower the error (step rejected)
    damping_down: float = 0.5  # lambda x this after an accepted step
    damping_min: float = 1.0e-4
    damping_max: float = 10.0
    rot_weight_m: float = 0.2  # metres per radian: orientation error weight against position error
    max_step_rad: float = 0.2  # per-iteration cap on the largest arm-joint change
    joint_reg_m_per_rad: float = 0.003  # pull towards the input arm angles: 1 rad of change costs like 3 mm of hand error
    tol_pos_m: float = 1.0e-5  # convergence (every frame, both hands)
    tol_rot_rad: float = 1.0e-4
    max_residual_m: float = 0.02  # above this the projection fails: WaistNonZeroError(reason="waist_reik_failed")
    max_residual_rad: float = 0.1


class StrictCfg(_Sub):
    """Strict 27+zeros contract (binding user decision "adapter strict").

    ``waist_roll_joint`` / ``waist_pitch_joint`` (MuJoCo idx 13, 14) must satisfy ``|q| <= waist_tol_rad``.
    ``waist_policy``: ``reject`` (default) raises ``WaistNonZeroError``; ``arm_reik`` zeroes the waist and re-solves the
    arms (:class:`ReikCfg`). ``allow_measured_blend``: frames of the ``blend`` phase written by ``blend_from_state``
    (they start at the robot's *measured* waist) give a ``WAIST_NONZERO`` warning instead of an error.

    Example:
        >>> StrictCfg().waist_policy, StrictCfg().allow_measured_blend
        ('reject', True)
    """

    waist_tol_rad: float = 1.0e-4
    waist_policy: Literal["reject", "arm_reik"] = "reject"
    allow_measured_blend: bool = True
    reik: ReikCfg = ReikCfg()


class AdapterConfig(ConfigModel):
    """Top-level adapter config. See ``configs/adapter/adapter.yaml`` for field docs.

    Example:
        >>> AdapterConfig(config_version=1).ground.method
        'constant'
    """

    waist_fill: float = 0.0
    ground: GroundCfg = GroundCfg()
    importer: ImporterCfg = ImporterCfg()
    validation: ValidationCfg = ValidationCfg()
    contact: ContactCfg = ContactCfg()
    resample: ResampleCfg = ResampleCfg()
    timescale: TimescaleCfg = TimescaleCfg()
    blend: BlendCfg = BlendCfg()
    strict: StrictCfg = StrictCfg()

    @model_validator(mode="after")
    def _waist_fill_is_zero(self) -> AdapterConfig:
        """Strict contract: ``waist_fill`` must be 0 (within ``strict.waist_tol_rad``).

        Example:
            >>> try: AdapterConfig(config_version=1, waist_fill=0.1)
            ... except ValueError as e: "strict 27+zeros" in str(e)
            True
        """
        if abs(self.waist_fill) > self.strict.waist_tol_rad:
            raise ValueError(
                f"waist_fill={self.waist_fill} violates the strict 27+zeros contract "
                f"(|waist_fill| must be <= strict.waist_tol_rad={self.strict.waist_tol_rad})"
            )
        return self


def load_adapter_config(overrides: Sequence[str] | None = None) -> AdapterConfig:
    """Load ``configs/adapter/adapter.yaml`` (falls back to in-code defaults if the file is missing).

    Example:
        >>> load_adapter_config(["blend.duration_s=2.0"]).blend.duration_s
        2.0
    """
    try:
        return load_config("adapter/adapter", overrides, model=AdapterConfig)
    except FileNotFoundError:
        from agentic_humanoids.common.config import apply_overrides

        d = apply_overrides({"config_version": 1}, overrides)
        return AdapterConfig.model_validate(d)
