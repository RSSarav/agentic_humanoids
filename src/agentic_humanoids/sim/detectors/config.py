"""Configuration of the task detectors (``configs/sim/detectors.yaml``).

Example:
    >>> c = DetectorsConfig.from_yaml()
    >>> c.pick.lift_m, c.pick.hold_s, c.basket.window_s, c.dt_s
    (0.1, 1.0, 2.0, 0.02)
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel

from ..paths import repo_root

DEFAULT_YAML = repo_root() / "configs" / "sim" / "detectors.yaml"


class PickDetectorConfig(BaseModel):
    """Issue 086 thresholds.

    Example:
        >>> PickDetectorConfig().lift_m
        0.1
    """

    lift_m: float = 0.10
    hold_s: float = 1.0
    hysteresis_m: float = 0.01
    table_clearance_m: float = 0.002


class BasketDetectorConfig(BaseModel):
    """Issue 087 thresholds.

    Example:
        >>> BasketDetectorConfig().top_open
        True
    """

    window_s: float = 2.0
    max_final_speed_mps: float = 0.05
    top_open: bool = True
    floor_tolerance_m: float = 0.003


class ContainerDetectorConfig(BaseModel):
    """"Placed" = the object comes to rest inside a container's inner volume (``container.ContainerRestDetector``).

    Example:
        >>> ContainerDetectorConfig().settle_s, ContainerDetectorConfig().timeout_s
        (0.5, 5.0)
    """

    settle_speed_mps: float = 0.05
    settle_s: float = 0.5
    timeout_s: float = 5.0
    wall_tol_m: float = 0.005
    floor_tol_m: float = 0.005


class SortDetectorConfig(BaseModel):
    """Sort detector (``sort.SortDetector``, plan M5): an object counts as at rest after ``settle_s`` below
    ``settle_speed_mps`` (the inside test uses the ``container`` slack).

    Example:
        >>> SortDetectorConfig().settle_s
        0.5
    """

    settle_speed_mps: float = 0.05
    settle_s: float = 0.5


class KickDetectorConfig(BaseModel):
    """Issue 067.1 threshold (horizontal displacement along the kick direction's horizontal part).

    Example:
        >>> KickDetectorConfig().min_displacement_m
        0.1
    """

    min_displacement_m: float = 0.10


class SitDetectorConfig(BaseModel):
    """Issue 067.2 thresholds.

    The pelvis-height limit is ``reference pelvis origin above the seat top + height_margin_m``; the reference comes
    from the Sit motion the chair was placed from (``fallback_pelvis_above_seat_m`` when the scene has none).

    Example:
        >>> c = SitDetectorConfig(); c.min_seated_s, round(c.fallback_pelvis_above_seat_m + c.height_margin_m, 3)
        (1.0, 0.196)
    """

    min_seated_s: float = 1.0
    xy_margin_m: float = 0.05
    height_margin_m: float = 0.03
    fallback_pelvis_above_seat_m: float = 0.166
    max_speed_mps: float = 0.05
    min_seat_force_n: float = 50.0


class SquatDetectorConfig(BaseModel):
    """Issue 161 thresholds (proposals until the user approves them).

    Example:
        >>> c = SquatDetectorConfig(); c.min_drop_m, c.recover_margin_m, c.recover_hold_s
        (0.15, 0.05, 0.5)
    """

    min_drop_m: float = 0.15
    recover_margin_m: float = 0.05
    recover_hold_s: float = 0.5


class PunchDetectorConfig(BaseModel):
    """Issue 160 thresholds (proposals until the user approves them).

    Example:
        >>> c = PunchDetectorConfig(); c.contact_m, c.min_hand_speed_mps, c.min_pad_displacement_m
        (0.03, 1.0, 0.02)
    """

    contact_m: float = 0.03
    min_hand_speed_mps: float = 1.0
    min_pad_displacement_m: float = 0.02


class DetectorsConfig(BaseModel):
    """All detector configs + the control period.

    Example:
        >>> DetectorsConfig().sit.xy_margin_m
        0.05
    """

    dt_s: float = 0.02
    pick: PickDetectorConfig = PickDetectorConfig()
    basket: BasketDetectorConfig = BasketDetectorConfig()
    container: ContainerDetectorConfig = ContainerDetectorConfig()
    sort: SortDetectorConfig = SortDetectorConfig()
    kick: KickDetectorConfig = KickDetectorConfig()
    sit: SitDetectorConfig = SitDetectorConfig()
    squat: SquatDetectorConfig = SquatDetectorConfig()
    punch: PunchDetectorConfig = PunchDetectorConfig()

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_YAML) -> DetectorsConfig:
        """Load the YAML config.

        Example:
            >>> DetectorsConfig.from_yaml().kick.min_displacement_m
            0.1
        """
        with open(path) as f:
            return cls(**(yaml.safe_load(f) or {}))
