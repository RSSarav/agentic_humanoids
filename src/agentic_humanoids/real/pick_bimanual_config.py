"""Config model of the two-hand pick (``pick_bimanual:`` in ``configs/real/g1_real.yaml``; ``real.pick_bimanual``).

Kept apart from ``real.config`` so that file only gains the field. Every number is explained in the YAML.

Example:
    >>> c = PickBimanualCfg(); c.enabled, c.min_width_m < c.max_width_m, c.grasp_type
    (False, True, 'clamp')
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["PickBimanualCfg"]


class PickBimanualCfg(BaseModel):
    """Two-hand variant of ``pick_stand``: both open hands press on opposite faces of a wide box, lift it, set it back
    down and let go. Lengths in metres, times in seconds, angles in degrees.

    Example:
        >>> PickBimanualCfg(squeeze_depth_m=0.02).squeeze_depth_m, len(PickBimanualCfg().contact_offset_m)
        (0.02, 3)
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # which objects, and how they may lie
    min_width_m: float = Field(default=0.18, gt=0.0)
    max_width_m: float = Field(default=0.40, gt=0.0)
    max_yaw_deg: float = Field(default=12.0, ge=0.0)
    # the hand (right wrist frame, y mirrored for the left hand)
    contact_offset_m: list[float] = Field(default=[0.22, 0.013, 0.0], min_length=3, max_length=3)
    fingertip_ahead_m: float = Field(default=0.067, ge=0.0)
    fingertip_inset_m: float = Field(default=0.01, ge=0.0)
    thumb_below_top_m: float = Field(default=0.04, ge=0.0)
    top_margin_m: float = Field(default=0.015, ge=0.0)
    # the squeeze
    squeeze_depth_m: float = Field(default=0.04, ge=0.0)
    approach_clearance_m: float = Field(default=0.05, gt=0.0)
    approach_raise_m: float = Field(default=0.03, ge=0.0)
    max_separation_change_m: float = Field(default=0.003, gt=0.0)
    max_palm_tilt_deg: float = Field(default=3.0, gt=0.0)
    # the raised pose beside the body, before the hands go forward over the table
    pre_wrist_x_m: float = 0.12
    pre_half_width_m: float = Field(default=0.30, gt=0.0)
    pre_pitch_deg: float = Field(default=50.0, ge=0.0, le=90.0)
    raise_edge_gap_m: float = Field(default=0.02, gt=0.0)
    # the motion, before export.slow_down_factor
    fps: float = Field(default=20.0, gt=0.0)
    hold_s: float = Field(default=0.5, ge=0.0)
    raise_s: float = Field(default=1.5, gt=0.0)
    approach_s: float = Field(default=1.2, gt=0.0)
    squeeze_s: float = Field(default=0.75, gt=0.0)
    rest_s: float = Field(default=0.3, gt=0.0)
    lift_m: float = Field(default=0.06, gt=0.0)
    lift_s: float = Field(default=1.0, gt=0.0)
    # the exported motion (after the slow-down)
    dwell_s: float = Field(default=2.0, ge=0.0)
    hold_lifted_s: float = Field(default=2.0, ge=0.0)
    set_down_settle_s: float = Field(default=1.0, ge=0.0)
    # the fingers
    grasp_type: str = "clamp"
    hand_actions: bool = True
    release: bool = True
    # inverse kinematics of one frame
    ik_iters: int = Field(default=60, ge=1)
    ik_rot_weight_m: float = Field(default=0.1, gt=0.0)
    ik_pos_tol_m: float = Field(default=0.002, gt=0.0)
    ik_rot_tol_deg: float = Field(default=1.0, gt=0.0)
    ik_joint_margin_rad: float = Field(default=0.05, ge=0.0)
    # force estimate (not a measurement)
    arm_kp_nm_per_rad: list[float] = Field(default=[14.25, 14.25, 14.25, 14.25, 14.25, 16.78, 16.78], min_length=7, max_length=7)
    assumed_friction: float = Field(default=0.5, gt=0.0)
