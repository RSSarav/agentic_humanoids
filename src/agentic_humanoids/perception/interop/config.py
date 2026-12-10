"""Config of the teammate-API interop layer (``configs/perception/interop.yaml``; separate from ``perception.yaml``, so
no existing default or config hash changes).

Example:
    >>> c = load_interop_config()
    >>> c.base_frame, c.ransac.threshold_m, c.hsv.min_sat, sorted(c.skills)
    ('pelvis', 0.004, 0.15, ['any', 'button_press'])
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from agentic_humanoids.common.config import ConfigModel, load_config

BaseFrame = Literal["pelvis", "robot_base", "world"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GrounderCfg(_Strict):
    """``GrounderBackend`` options: which grounder (``spec`` = ``"module:Class"`` or None = HSV), how a detection
    becomes a mask, what the table mask falls back to, how much tabletop-object masks are eroded.

    Example:
        >>> GrounderCfg().mask_fallback, GrounderCfg().table_fallback
        ('box_inner', 'ransac')
    """

    spec: str | None = None
    mask_fallback: Literal["box_inner", "disc"] = "box_inner"
    inner_crop: float = Field(0.5, gt=0.0, le=1.0)
    disc_radius_px: int = Field(6, ge=1)
    table_fallback: Literal["ransac", "none"] = "ransac"
    depth_source: Literal["sensor", "mono"] = "sensor"
    tabletop_shrink_px: int = Field(1, ge=0)


class LocatorCfg(_Strict):
    """``PipelineTargetLocator`` options.

    Example:
        >>> LocatorCfg().target, LocatorCfg().min_confidence
        ('centroid', 0.1)
    """

    mode: Literal["auto", "object", "tabletop"] = "auto"
    target: Literal["centroid", "side_grasp", "top_grasp"] = "centroid"
    min_confidence: float = Field(0.10, ge=0.0, le=1.0)


class RansacCfg(_Strict):
    """``plane_ransac.ransac_plane`` options; ``z_band_m`` = heights above the **ground** (shifted by
    ``pelvis_height_m`` for a pelvis base frame).

    Example:
        >>> RansacCfg().z_band_m, RansacCfg().band_in("pelvis")
        ([0.3, 1.5], (-0.46, 0.74))
    """

    threshold_m: float = Field(0.004, gt=0.0)
    iterations: int = Field(300, ge=1)
    max_tilt_deg: float = Field(15.0, gt=0.0, le=90.0)
    max_points: int = Field(20000, ge=3)
    min_inliers: int = Field(500, ge=3)
    seed: int = 0
    refine_tol_m: float = Field(0.002, gt=0.0)
    z_band_m: list[float] | None = Field(default_factory=lambda: [0.3, 1.5])
    pelvis_height_m: float = 0.76

    def band_in(self, base: str) -> tuple[float, float] | None:
        """``z_band_m`` expressed in ``base`` (``pelvis``: minus the nominal pelvis height).

        Example:
            >>> RansacCfg().band_in("robot_base")
            (0.3, 1.5)
        """
        if self.z_band_m is None:
            return None
        off = self.pelvis_height_m if base == "pelvis" else 0.0
        return (round(self.z_band_m[0] - off, 6), round(self.z_band_m[1] - off, 6))


class HsvCfg(_Strict):
    """``HsvGrounder`` thresholds (``perception.color`` names colours from s >= 0.25; masks use s >= 0.15 so the
    shaded side of a sphere is kept, see ``configs/perception/interop.yaml``) and cleanup.

    Example:
        >>> HsvCfg().min_area_px, HsvCfg().open_px, HsvCfg().shrink_px
        (30, 1, 0)
    """

    min_sat: float = Field(0.15, ge=0.0, le=1.0)
    min_val: float = Field(0.15, ge=0.0, le=1.0)
    open_px: int = Field(1, ge=0)
    close_px: int = Field(0, ge=0)
    shrink_px: int = Field(0, ge=0)
    min_area_px: int = Field(30, ge=1)
    max_detections: int = Field(5, ge=1)
    # P1: colour words tried for a multi-instance class (learned.multi_instance_classes) with a grounder that needs a
    # colour in its query (HSV): one query per colour, every component an instance <class>_<colour>
    instance_colors: list[str] = Field(default_factory=lambda: ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink"])


class SkillPreset(_Strict):
    """A ``SkillSpec`` preset (null bound = unbounded) in ``frame``.

    Example:
        >>> SkillPreset(bounds=[[0, 1], [None, None], [0, 1]]).bounds_array()[1].tolist()
        [-inf, inf]
    """

    frame: BaseFrame = "pelvis"
    bounds: list[list[float | None]] = Field(default_factory=lambda: [[None, None]] * 3)
    fixed_z: float | None = None
    grasp_offset: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)

    def bounds_array(self) -> np.ndarray:
        """(3, 2) float array, None -> -inf / +inf.

        Example:
            >>> SkillPreset().bounds_array()[0].tolist()
            [-inf, inf]
        """
        b = np.array([[(-np.inf if lo is None else lo), (np.inf if hi is None else hi)] for lo, hi in self.bounds], float)
        if b.shape != (3, 2):
            raise ValueError(f"bounds must be 3 x [lo, hi], got {self.bounds!r}")
        return b


class InteropConfig(ConfigModel):
    """Root of ``configs/perception/interop.yaml``.

    Example:
        >>> InteropConfig(config_version=1).hse_commit
        'c14f5de'
    """

    hse_path: str = "submodules/humanoid_skill_execution"
    hse_commit: str = "c14f5de"
    base_frame: BaseFrame = "pelvis"
    camera_id: str = "torso_cam"
    query_text: Literal["prompt", "class"] = "prompt"
    grounder: GrounderCfg = Field(default_factory=GrounderCfg)
    locator: LocatorCfg = Field(default_factory=LocatorCfg)
    ransac: RansacCfg = Field(default_factory=RansacCfg)
    hsv: HsvCfg = Field(default_factory=HsvCfg)
    skills: dict[str, SkillPreset] = Field(default_factory=dict)

    def skill_spec(self, name: str):
        """``hse_schema.SkillSpec`` of preset ``name`` (KeyError if unknown).

        Example:
            >>> s = load_interop_config().skill_spec("button_press")
            >>> s.name, s.bounds[0].tolist()
            ('button_press', [0.43, 0.54])
        """
        from agentic_humanoids.perception.interop.hse_schema import SkillSpec

        p = self.skills[name]
        return SkillSpec(name=name, bounds=p.bounds_array(), fixed_z=p.fixed_z, grasp_offset=np.asarray(p.grasp_offset))


def load_interop_config(overrides: list[str] | None = None) -> InteropConfig:
    """Load ``configs/perception/interop.yaml`` with dotted overrides.

    Example:
        >>> load_interop_config(["base_frame=robot_base"]).base_frame
        'robot_base'
    """
    return load_config("perception/interop", overrides, model=InteropConfig)  # type: ignore[return-value]
