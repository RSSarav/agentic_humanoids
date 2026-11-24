"""Tabletop manipulation scene (issue 065): a kinematic table + 1-4 dynamic graspable primitives.

``build_tabletop(cfg, seed)`` samples object xy on the table top inside ``region`` with non-overlap rejection
(``np.random.default_rng(seed)``: same seed -> same poses), random yaw for boxes/cylinders, and returns a
:class:`SceneSpec`. ``extras`` carries ``table_top_z`` and the sampling region, used by the pick detector (086)
and by ground truth. The robot spawns at the env origin facing +x. Objects are primitives (box / cylinder "mug" /
sphere) so the MuJoCo twin can mirror them and the attachment grasp (141) applies.

Example:
    >>> cfg = TabletopConfig.from_yaml()
    >>> s = build_tabletop(cfg, seed=3)
    >>> [o.object_id for o in s.objects]
    ['table', 'mug_red', 'box_blue', 'ball_green']
    >>> round(s.extras["table_top_z"], 3), round(s.get("box_blue").pos[2], 3)
    (0.86, 0.911)
    >>> build_tabletop(cfg, 3).get("mug_red").pos == s.get("mug_red").pos     # deterministic
    True
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel

from ..paths import repo_root
from .base import PartSpec, SceneObjectSpec, SceneSpec, primitive_extents, sample_xy_non_overlapping

DEFAULT_YAML = repo_root() / "configs" / "sim" / "scenes" / "tabletop.yaml"


class TableConfig(BaseModel):
    """Kinematic table: top slab + 4 legs.

    Example:
        >>> TableConfig().height_m
        0.86
    """

    center_xy: tuple[float, float] = (0.85, 0.0)
    top_size: tuple[float, float] = (0.60, 1.00)
    top_thickness_m: float = 0.04
    height_m: float = 0.86
    leg_size_m: float = 0.05
    color_name: str = "brown"


class RegionConfig(BaseModel):
    """Axis-aligned sampling region relative to the table centre.

    Example:
        >>> RegionConfig(lo=(-0.2, -0.4), hi=(0.1, 0.4)).hi
        (0.1, 0.4)
    """

    lo: tuple[float, float]
    hi: tuple[float, float]


class TabletopConfig(BaseModel):
    """Tabletop scene configuration (``configs/sim/scenes/tabletop.yaml``).

    Example:
        >>> TabletopConfig.from_yaml().min_gap_m
        0.03
    """

    table: TableConfig = TableConfig()
    objects: list[dict]
    region: RegionConfig
    min_gap_m: float = 0.03
    yaw_range_rad: tuple[float, float] = (-0.6, 0.6)
    spawn_clearance_m: float = 0.001

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_YAML) -> TabletopConfig:
        """Load the YAML config.

        Example:
            >>> len(TabletopConfig.from_yaml().objects)
            3
        """
        with open(path) as f:
            return cls(**yaml.safe_load(f))


def table_object(t: TableConfig, object_id: str = "table") -> SceneObjectSpec:
    """The table as a static compound object (frame origin = bounding-box centre, z = height/2).

    Example:
        >>> tab = table_object(TableConfig())
        >>> tab.extents().round(3).tolist(), [p.name for p in tab.parts][:2]
        ([0.6, 1.0, 0.86], ['top', 'leg0'])
    """
    h, th, leg = t.height_m, t.top_thickness_m, t.leg_size_m
    dx, dy = t.top_size[0] / 2 - leg / 2, t.top_size[1] / 2 - leg / 2
    leg_h = h - th
    parts = [PartSpec(name="top", size=(t.top_size[0], t.top_size[1], th), offset=(0.0, 0.0, h / 2 - th / 2))]
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        parts.append(PartSpec(name=f"leg{i}", size=(leg, leg, leg_h), offset=(sx * dx, sy * dy, -h / 2 + leg_h / 2)))
    return SceneObjectSpec(object_id=object_id, class_name="table", color_name=t.color_name, shape="compound",
                           parts=parts, pos=(t.center_xy[0], t.center_xy[1], h / 2), static=True)


def build_tabletop(cfg: TabletopConfig, seed: int = 0) -> SceneSpec:
    """Sample one tabletop layout.

    Args:
        cfg: scene config.
        seed: layout seed.

    Returns:
        :class:`SceneSpec` named ``tabletop`` with ``extras = {table_top_z, region_lo_w, region_hi_w}``.

    Example:
        >>> s = build_tabletop(TabletopConfig.from_yaml(), seed=0)
        >>> all(o.static is False for o in s.objects[1:])
        True
    """
    rng = np.random.default_rng(seed)
    t = cfg.table
    objs = [SceneObjectSpec(**{"static": False, **o}) for o in cfg.objects]  # objects are dynamic by default
    radii = [float(np.linalg.norm(primitive_extents(o.shape, o.size)[:2]) / 2) for o in objs]
    c = np.asarray(t.center_xy, float)
    xy = sample_xy_non_overlapping(rng, c + np.asarray(cfg.region.lo), c + np.asarray(cfg.region.hi), radii,
                                   cfg.min_gap_m)
    placed = [table_object(t)]
    for o, p in zip(objs, xy):
        half_h = primitive_extents(o.shape, o.size)[2] / 2
        yaw = float(rng.uniform(*cfg.yaw_range_rad)) if o.shape in ("box", "cylinder") else 0.0
        placed.append(o.model_copy(update={"pos": (float(p[0]), float(p[1]),
                                                   t.height_m + half_h + cfg.spawn_clearance_m), "yaw": yaw}))
    return SceneSpec(name="tabletop", seed=seed, objects=placed,
                     extras={"table_top_z": t.height_m,
                             "region_lo_w": (c + np.asarray(cfg.region.lo)).tolist(),
                             "region_hi_w": (c + np.asarray(cfg.region.hi)).tolist()})
