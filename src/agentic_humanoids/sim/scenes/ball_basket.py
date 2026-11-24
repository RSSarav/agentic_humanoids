"""Ball-and-basket scene (issue 066), "ball on a table first" (user decision).

Balls are dynamic spheres (radius >= 4 cm, angular damping so they stop rolling) sampled on a kinematic table
(seeded, non-overlapping); the basket is a static compound of 5 kinematic boxes (floor + 4 walls) standing on the
ground. ``extras["basket_inner_aabb"]`` = ``[[xmin, ymin, zmin], [xmax, ymax, zmax]]`` (world, axis aligned; zmin =
top of the basket floor, zmax = rim) is the volume the basket detector (087) uses.

Example:
    >>> s = build_ball_basket(BallBasketConfig.from_yaml(), seed=1)
    >>> [o.object_id for o in s.objects]
    ['table', 'basket', 'ball_red', 'ball_green', 'ball_blue']
    >>> lo, hi = s.extras["basket_inner_aabb"]
    >>> [round(v, 3) for v in lo], [round(v, 3) for v in hi]
    ([0.6, -0.6, 0.012], [0.9, -0.3, 0.162])
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel

from ..paths import repo_root
from .base import PartSpec, SceneObjectSpec, SceneSpec, sample_xy_non_overlapping
from .tabletop import RegionConfig, TableConfig, table_object

DEFAULT_YAML = repo_root() / "configs" / "sim" / "scenes" / "ball_basket.yaml"


class BallsConfig(BaseModel):
    """Balls placed on the table.

    Example:
        >>> BallsConfig().count
        3
    """

    count: int = 3
    radius_m: float = 0.04
    mass_kg: float = 0.1
    colors: list[str] = ["red", "green", "blue"]
    linear_damping: float = 0.5
    angular_damping: float = 2.0
    restitution: float = 0.2


class BasketConfig(BaseModel):
    """Open box basket on the floor.

    Example:
        >>> BasketConfig().inner_size
        (0.3, 0.3, 0.15)
    """

    center_xy: tuple[float, float] = (0.75, -0.45)
    inner_size: tuple[float, float, float] = (0.30, 0.30, 0.15)
    wall_thickness_m: float = 0.012
    floor_thickness_m: float = 0.012
    color_name: str = "orange"


class BallBasketConfig(BaseModel):
    """Scene configuration (``configs/sim/scenes/ball_basket.yaml``).

    Example:
        >>> BallBasketConfig.from_yaml().basket.center_xy
        (0.75, -0.45)
    """

    table: TableConfig = TableConfig(center_xy=(0.8, 0.3), top_size=(0.5, 0.7), height_m=0.75)
    balls: BallsConfig = BallsConfig()
    region: RegionConfig
    min_gap_m: float = 0.03
    basket: BasketConfig = BasketConfig()
    spawn_clearance_m: float = 0.001

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_YAML) -> BallBasketConfig:
        """Load the YAML config.

        Example:
            >>> BallBasketConfig.from_yaml().balls.radius_m
            0.04
        """
        with open(path) as f:
            return cls(**yaml.safe_load(f))


def basket_object(b: BasketConfig, object_id: str = "basket") -> tuple[SceneObjectSpec, list[list[float]]]:
    """Basket compound (5 boxes) and its world inner AABB.

    Example:
        >>> obj, aabb = basket_object(BasketConfig())
        >>> len(obj.parts), [round(v, 3) for v in aabb[1]]
        (5, [0.9, -0.3, 0.162])
    """
    ix, iy, ih = b.inner_size
    w, f = b.wall_thickness_m, b.floor_thickness_m
    ox, oy, oh = ix + 2 * w, iy + 2 * w, f + ih          # outer size
    zc = oh / 2                                           # object frame = bbox centre
    parts = [
        PartSpec(name="floor", size=(ox, oy, f), offset=(0.0, 0.0, -zc + f / 2)),
        PartSpec(name="wall_xp", size=(w, oy, ih), offset=(ix / 2 + w / 2, 0.0, -zc + f + ih / 2)),
        PartSpec(name="wall_xn", size=(w, oy, ih), offset=(-ix / 2 - w / 2, 0.0, -zc + f + ih / 2)),
        PartSpec(name="wall_yp", size=(ix, w, ih), offset=(0.0, iy / 2 + w / 2, -zc + f + ih / 2)),
        PartSpec(name="wall_yn", size=(ix, w, ih), offset=(0.0, -iy / 2 - w / 2, -zc + f + ih / 2)),
    ]
    cx, cy = b.center_xy
    obj = SceneObjectSpec(object_id=object_id, class_name="basket", color_name=b.color_name, shape="compound",
                          parts=parts, pos=(cx, cy, zc), static=True)
    aabb = [[cx - ix / 2, cy - iy / 2, f], [cx + ix / 2, cy + iy / 2, f + ih]]
    return obj, aabb


def build_ball_basket(cfg: BallBasketConfig, seed: int = 0) -> SceneSpec:
    """Sample one layout: balls on the table (seeded), basket fixed.

    Returns:
        :class:`SceneSpec` named ``ball_basket`` with extras ``table_top_z``, ``basket_inner_aabb``, ``ball_radius_m``.

    Example:
        >>> s = build_ball_basket(BallBasketConfig.from_yaml(), seed=0)
        >>> round(s.get("ball_red").pos[2], 3)
        0.791
    """
    rng = np.random.default_rng(seed)
    t, bc = cfg.table, cfg.balls
    c = np.asarray(t.center_xy, float)
    r = bc.radius_m
    xy = sample_xy_non_overlapping(rng, c + np.asarray(cfg.region.lo), c + np.asarray(cfg.region.hi),
                                   [r] * bc.count, cfg.min_gap_m)
    basket, aabb = basket_object(cfg.basket)
    objs = [table_object(t), basket]
    for i, p in enumerate(xy):
        color = bc.colors[i % len(bc.colors)]
        objs.append(SceneObjectSpec(
            object_id=f"ball_{color}" if bc.count <= len(bc.colors) else f"ball_{color}_{i}", class_name="ball",
            color_name=color, shape="sphere", size=(r, 0.0, 0.0),
            pos=(float(p[0]), float(p[1]), t.height_m + r + cfg.spawn_clearance_m), static=False, mass_kg=bc.mass_kg,
            linear_damping=bc.linear_damping, angular_damping=bc.angular_damping, restitution=bc.restitution,
            graspable=True))
    return SceneSpec(name="ball_basket", seed=seed, objects=objs,
                     extras={"table_top_z": t.height_m, "basket_inner_aabb": aabb, "ball_radius_m": r})
