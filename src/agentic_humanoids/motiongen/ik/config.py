"""Config model for ``configs/motiongen/ik.yaml`` (workspace map + IK post-pass tunables).

Example:
    >>> cfg = load_ik_config(); cfg.ik.max_correction_m, cfg.workspace.voxel_m, cfg.benchmark.standoff_m
    (0.3, 0.02, 0.3)
    >>> load_ik_config(["ik.max_correction_m=0.2"]).ik.max_correction_m
    0.2
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from pydantic import BaseModel, ConfigDict

from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = ["WorkspaceCfg", "IKCfg", "BenchmarkCfg", "IKConfig", "load_ik_config", "default_config"]


class _Sub(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WorkspaceCfg(_Sub):
    """Reachability-map build/query parameters (see ``configs/motiongen/ik.yaml``)."""

    tip: str = "rubber_hand"
    voxel_m: float = 0.02
    n_samples: int = 2_000_000
    chunk: int = 200_000
    seed: int = 0
    joint_margin_rad: float = 0.05
    refine_tol_m: float = 0.004
    refine_shells: int = 8
    refine_iters: int = 40
    grid_min: tuple[float, float, float] = (-0.5, -0.9, -0.9)
    grid_max: tuple[float, float, float] = (0.9, 0.9, 0.9)
    pelvis_height_stand_m: float = 0.778
    pelvis_heights_m: tuple[float, ...] = (0.778, 0.70, 0.65)
    floor_clearance_m: float = 0.0
    asset_dir: str = "assets/workspace"


class IKCfg(_Sub):
    """Target-correcting IK parameters (see ``configs/motiongen/ik.yaml`` for the meaning of each)."""

    max_correction_m: float = 0.30
    residual_tol_m: float = 0.005
    joint_margin_rad: float = 0.05
    use_waist_yaw: bool = False
    ramp_in_frames: int = 20
    hold_before_frames: int = 0
    hold_after_frames: int = 2
    ramp_out_frames: int = 20
    w_contact: float = 2000.0
    w_track: float = 100.0
    w_rot: float = 3.0
    w_reg: float = 0.05
    w_vel: float = 0.5
    w_acc: float = 4.0
    w_vlim: float = 50.0
    vel_gain: float = 1.2
    vel_add_rad_s: float = 0.5
    vel_cap_frac: float = 0.9
    max_iters: int = 120
    tol_step: float = 1e-10
    blas_threads: int = 1
    restart_seeds: int = 64


class BenchmarkCfg(_Sub):
    """Benchmark button grid + G2A gate (issue 037 reachable set; see ``configs/motiongen/ik.yaml``)."""

    standoff_m: float = 0.30
    standoffs_report_m: tuple[float, ...] = (0.25, 0.30, 0.35, 0.40)
    heights_m: tuple[float, ...] = (0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
    lateral_m: tuple[float, ...] = (-0.4, -0.2, 0.0, 0.2, 0.4)
    press_depth_m: float = 0.02
    spatial_margin_m: float = 0.0
    arms: str = "auto"
    g2a_threshold_m: float = 0.02
    g2a_min_fraction: float = 0.80


class IKConfig(ConfigModel):
    """Top-level config of ``configs/motiongen/ik.yaml``."""

    workspace: WorkspaceCfg = WorkspaceCfg()
    ik: IKCfg = IKCfg()
    benchmark: BenchmarkCfg = BenchmarkCfg()


def load_ik_config(overrides: Sequence[str] | None = None) -> IKConfig:
    """Load ``configs/motiongen/ik.yaml`` (dotted ``a.b=value`` overrides allowed).

    Example:
        >>> load_ik_config().workspace.pelvis_heights_m
        (0.778, 0.7, 0.65)
    """
    return load_config("motiongen/ik", overrides, model=IKConfig)


@lru_cache(maxsize=1)
def default_config() -> IKConfig:
    """Cached default config (parsed once; treat as read-only). Used when a function is called with ``cfg=None``.

    Example:
        >>> default_config() is default_config()
        True
    """
    return load_ik_config()
