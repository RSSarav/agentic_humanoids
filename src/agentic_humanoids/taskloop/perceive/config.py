"""Settings of track P (perception in ``robot_base``, state, C0 / C1 / C2 gates, explore): ``configs/taskloop_perceive.yaml``.

The numbers shared with the other tracks (``perception.*``, ``hero.*``, ``explore.*`` caps) stay in
``configs/taskloop.yaml`` (:class:`~agentic_humanoids.taskloop.config.TaskloopConfig`); only this track's own are here.

Example:
    >>> c = load_perceive_config()
    >>> c.camera.mount, c.locate.merge_radius_m, c.extents.depth_policy, c.frame.unknown_time
    ('hse', 0.05, 'auto', 'refuse')
    >>> c.explore.text("turn", -30.0)
    'turn in place to the right by 30 degrees'
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from agentic_humanoids.common.runs import repo_root
from agentic_humanoids.schemas.base import AHModel

__all__ = ["PerceiveConfig", "CameraCfg", "FrameCfg", "StateCfg", "LocateCfg", "ExtentsCfg", "VerifyCfg", "HypothesesCfg",
           "VlmLocateCfg", "VisualDiffCfg", "ExploreTextsCfg", "load_perceive_config", "DEFAULT_PATH"]  # fmt: skip

DEFAULT_PATH = "configs/taskloop_perceive.yaml"


def _band(v: list[float]) -> list[float]:
    if len(v) != 2 or v[0] >= v[1]:
        raise ValueError(f"need [lo, hi] with lo < hi, got {v}")
    return v


class CameraCfg(AHModel):
    """``camera``: which D435 mount, plus calibration offsets (not calibrated yet).

    Example:
        >>> CameraCfg().pitch_correction_deg
        0.0
    """

    mount: Literal["hse", "perception"] = "hse"
    pitch_correction_deg: float = Field(default=0.0, ge=-15.0, le=15.0)
    mount_offset_m: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)


class FrameCfg(AHModel):
    """``frame``: what to do with a frame whose arrival time is unknown, and how far in the future (clock skew) a
    frame stamp may be before it is refused.

    Example:
        >>> FrameCfg().unknown_time
        'refuse'
    """

    unknown_time: Literal["refuse", "accept"] = "refuse"
    max_future_s: float = Field(default=1.0, ge=0.0)


class StateCfg(AHModel):
    """``state``: joint-state / frame skew bound, the stillness bound, robot I/O timeouts and the palm point definition.

    Example:
        >>> StateCfg().palm_from
        'inspire'
    """

    max_skew_s: float = Field(default=2.0, gt=0.0)
    still_max_dq_rad_s: float = Field(default=0.2, gt=0.0)
    read_timeout_s: float = Field(default=75.0, gt=0.0)
    hands_timeout_s: float = Field(default=5.0, gt=0.0)
    palm_from: Literal["inspire", "rubber"] = "inspire"


class LocateCfg(AHModel):
    """``locate``: candidate threshold, depth validity, duplicate merge radius, workspace, point convention.

    Example:
        >>> LocateCfg().workspace_z_m
        [-0.1, 2.2]
    """

    max_n: int = Field(default=5, ge=1, le=10)
    candidate_min_score: float = Field(default=0.10, ge=0.0, le=1.0)
    min_depth_valid_frac: float = Field(default=0.20, ge=0.0, le=1.0)
    merge_radius_m: float = Field(default=0.05, ge=0.0)
    workspace_x_m: list[float] = Field(default_factory=lambda: [0.05, 4.0])
    workspace_y_m: list[float] = Field(default_factory=lambda: [-3.0, 3.0])
    workspace_z_m: list[float] = Field(default_factory=lambda: [-0.10, 2.20])
    point: Literal["centre", "surface"] = "centre"

    @model_validator(mode="after")
    def _bands(self) -> LocateCfg:
        for b in (self.workspace_x_m, self.workspace_y_m, self.workspace_z_m):
            _band(b)
        return self


class ExtentsCfg(AHModel):
    """``extents``: robust object size from the mask's depth points.

    Example:
        >>> ExtentsCfg().hi_pct
        95.0
    """

    min_points: int = Field(default=30, ge=3)
    mad_k: float = Field(default=3.0, gt=0.0)
    lo_pct: float = Field(default=5.0, ge=0.0, le=50.0)
    hi_pct: float = Field(default=95.0, ge=50.0, le=100.0)
    depth_policy: Literal["auto", "visible"] = "auto"
    min_visible_depth_m: float = Field(default=0.03, ge=0.0)
    max_assumed_depth_m: float = Field(default=0.15, gt=0.0)


class VerifyCfg(AHModel):
    """``verify``: C2 re-perception and the pre-motion fallback target's bounds (age, base displacement / yaw since).

    Example:
        >>> VerifyCfg().relocate
        True
    """

    relocate: bool = True
    fallback_target_max_age_s: float = Field(default=5.0, ge=0.0)
    fallback_max_base_move_m: float = Field(default=0.02, ge=0.0)
    fallback_max_base_yaw_deg: float = Field(default=2.0, ge=0.0)


class HypothesesCfg(AHModel):
    """``hypotheses``: what Claude gets when it ranks likely locations.

    Example:
        >>> HypothesesCfg().max_history_steps
        6
    """

    max_history_steps: int = Field(default=6, ge=0)
    image_max_side_px: int = Field(default=640, ge=64)


class VlmLocateCfg(AHModel):
    """``vlm_locate``: Claude's own box on the head-camera frame (``locate`` method ``claude``,
    :mod:`.vlm_locate`): the confidence score per self-rated label (C0 / KnowNo compares it with
    ``perception.min_confidence``), the call's timeout, the image sent and its coordinate grid.

    Example:
        >>> c = VlmLocateCfg(); c.scores["unsure"], c.timeout_s, c.grid_px
        (0.1, 60.0, 80)
    """

    scores: dict[str, float] = Field(default_factory=lambda: {"certain": 0.6, "likely": 0.3, "unsure": 0.1})
    timeout_s: float = Field(default=60.0, gt=0.0)
    image_max_side_px: int = Field(default=1024, ge=64)
    grid_px: int = Field(default=80, ge=0)
    min_box_px: float = Field(default=4.0, ge=1.0)
    local_inner_crop: float = Field(default=0.6, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _labels(self) -> VlmLocateCfg:
        if set(self.scores) != {"certain", "likely", "unsure"} or any(not 0.0 <= v <= 1.0 for v in self.scores.values()):
            raise ValueError(f"vlm_locate.scores needs certain / likely / unsure in [0, 1], got {self.scores}")
        return self


class VisualDiffCfg(AHModel):
    """``visual_diff`` (R10): change measure and frame memory.

    Example:
        >>> VisualDiffCfg().pixel_change
        25
    """

    downsample: int = Field(default=4, ge=1)
    pixel_change: int = Field(default=25, ge=1, le=255)
    keep_frames: int = Field(default=16, ge=2)


class ExploreTextsCfg(AHModel):
    """``explore.texts``: the DreamControl prompt of each explore move kind.

    Example:
        >>> ExploreTextsCfg().text("look_lower", 0.2)[:41]
        'bend the knees and hips to lower the body'
    """

    texts: dict[str, str] = Field(default_factory=lambda: {
        "back": "take small steps backward {cm} cm, facing forward", "forward": "take small steps forward {cm} cm",
        "sidestep_left": "side-step to the left {cm} cm", "sidestep_right": "side-step to the right {cm} cm",
        "turn_left": "turn in place to the left by {deg} degrees", "turn_right": "turn in place to the right by {deg} degrees",
        "look_lower": "bend the knees and hips to lower the body by {cm} cm and lean forward slightly, torso upright, to look lower",
        "stand_tall": "stand up straight and tall, arms relaxed", "walk": "walk forward {m} m"})  # fmt: skip

    @model_validator(mode="after")
    def _all(self) -> ExploreTextsCfg:
        need = {"back", "forward", "sidestep_left", "sidestep_right", "turn_left", "turn_right", "look_lower", "stand_tall", "walk"}
        if need - set(self.texts):
            raise ValueError(f"explore.texts misses {sorted(need - set(self.texts))}")
        return self

    def text(self, kind: str, magnitude: float) -> str:
        """The prompt of one move (sign picks left / right for sidesteps and turns).

        Example: see the class docstring.
        """
        key = kind
        if kind == "sidestep":
            key = "sidestep_left" if magnitude > 0 else "sidestep_right"
        elif kind == "turn":
            key = "turn_left" if magnitude > 0 else "turn_right"
        m = abs(float(magnitude))
        return self.texts[key].format(cm=f"{100 * m:.0f}", deg=f"{m:.0f}", m=f"{m:.2f}")


class PerceiveConfig(AHModel):
    """The whole ``configs/taskloop_perceive.yaml`` (defaults match the file).

    Example:
        >>> PerceiveConfig().verify.fallback_target_max_age_s
        5.0
    """

    config_version: int = 1
    camera: CameraCfg = Field(default_factory=CameraCfg)
    frame: FrameCfg = Field(default_factory=FrameCfg)
    state: StateCfg = Field(default_factory=StateCfg)
    locate: LocateCfg = Field(default_factory=LocateCfg)
    extents: ExtentsCfg = Field(default_factory=ExtentsCfg)
    verify: VerifyCfg = Field(default_factory=VerifyCfg)
    hypotheses: HypothesesCfg = Field(default_factory=HypothesesCfg)
    vlm_locate: VlmLocateCfg = Field(default_factory=VlmLocateCfg)
    visual_diff: VisualDiffCfg = Field(default_factory=VisualDiffCfg)
    explore: ExploreTextsCfg = Field(default_factory=ExploreTextsCfg)


def load_perceive_config(path: str | Path | None = None) -> PerceiveConfig:
    """Load ``configs/taskloop_perceive.yaml`` (``path`` or ``$AH_TASKLOOP_PERCEIVE_CONFIG`` overrides; relative paths
    from the repository root).

    Example:
        >>> load_perceive_config().extents.min_points
        30
    """
    p = Path(path or os.environ.get("AH_TASKLOOP_PERCEIVE_CONFIG") or DEFAULT_PATH)
    if not p.is_absolute():
        p = repo_root() / p
    return PerceiveConfig.model_validate(yaml.safe_load(p.read_text()) or {})
