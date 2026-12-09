"""M0a sort reach map, pure part: bucket geometry, sweep cells, keep-out checks and layout selection (no IK).

The probe asks where three coloured buckets can stand so that the robot places a held 6 cm cube into each of them from
the standing pick stance next to the table (``configs/sim/scenes/sort_bins.yaml``). The robot_base frame of that stance
is the frame of every number here: x forward (toward the table), y left, z up, origin under the pelvis. A bucket is the
``basket_object`` compound (inner size, walls, floor) standing on the floor or on a stand of height ``h``; its inner
AABB is what the place planner aims into. The IK part (held pose, ``closest_reachable_release``) is in
:mod:`.sort_reach_ik`; the driver is ``scripts/orchestrator/sort_reach_map.py``.

Example:
    >>> cfg = load_sort_bins_config()
    >>> lo, hi = bucket_inner_aabb([0.0, -0.45], 0.3, cfg)
    >>> [round(v, 3) for v in lo], [round(v, 3) for v in hi]
    ([-0.11, -0.56, 0.312], [0.11, -0.34, 0.462])
    >>> blocked_reason([0.0, -0.45], cfg), blocked_reason([0.0, -0.1], cfg), blocked_reason([0.4, 0.0], cfg)
    (None, 'robot', 'table')
"""

from __future__ import annotations

import itertools
from typing import Any, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = ["sites_of", "robust_of", "box_perturbations", "to_perturbed_rb", "perturbation_label", "perturbation_counts", "candidates_robust", "SortBinsConfig", "load_sort_bins_config", "Cell", "bucket_inner_aabb", "bucket_outer_half", "blocked_reason",
           "sweep_cells", "footprint_gap", "select_layouts", "table_rb_aabb"]  # fmt: skip


def box_perturbations(dx_m: float, dy_m: float, dyaw_deg: float) -> list[tuple[float, float, float]]:
    """Stance errors that sample the box ``|dx| <= dx_m, |dy| <= dy_m, |dyaw| <= dyaw_deg``: the 6 single-axis face
    centres (one axis at a time, both signs) then the 8 corners (all three at once).

    Example:
        >>> b = box_perturbations(0.05, 0.05, 5.0); len(b), b[0], b[5], b[6]
        (14, (-0.05, 0.0, 0.0), (0.0, 0.0, 5.0), (-0.05, -0.05, -5.0))
    """
    amp = (float(dx_m), float(dy_m), float(dyaw_deg))
    faces = [tuple(sg * amp[i] if j == i else 0.0 for j in range(3)) for i in range(3) for sg in (-1.0, 1.0)]
    corners = [(sx * amp[0], sy * amp[1], sw * amp[2]) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sw in (-1.0, 1.0)]
    return faces + corners


class _Sub(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StanceCfg(_Sub):
    """The standing pick stance the places start from (robot_base of the pelvis, facing the table).

    Example:
        >>> StanceCfg().object_x_rb_m
        0.33
    """

    object_x_rb_m: float = 0.33          # held cube was picked this far ahead of the pelvis (approach.calib_target_x_m)
    object_y_abs_m: float = 0.20         # ... and this far to the side of the grasping hand (approach.standoff_y_abs_m)
    pelvis_z_m: float = 0.778            # standing pelvis height (KinematicPickRuntime STAND_Z)
    # robustness: stance errors (dx_m toward the table, dy_m along it to the left, dyaw_deg) the places are re-checked from;
    # default = the 6 face centres + 8 corners of the +-5 cm, +-5 cm, +-5 deg box
    perturbations: list[tuple[float, float, float]] = Field(default_factory=lambda: box_perturbations(0.05, 0.05, 5.0))


class BucketCfg(_Sub):
    """Bucket = ``basket_object`` compound (``sim.scenes.ball_basket``).

    Example:
        >>> BucketCfg().inner_size
        (0.22, 0.22, 0.15)
    """

    inner_size: tuple[float, float, float] = (0.22, 0.22, 0.15)   # inner x, y, wall height above the floor top
    wall_thickness_m: float = 0.012
    floor_thickness_m: float = 0.012
    colors: list[str] = Field(default_factory=lambda: ["red", "green", "blue"])


class SweepCfg(_Sub):
    """Bucket centres swept on arcs around the pelvis (angle 0 = forward, positive = left).

    Example:
        >>> len(SweepCfg().angles_deg) > 0
        True
    """

    radii_m: list[float] = Field(default_factory=lambda: [0.30, 0.40, 0.50])
    angles_deg: list[float] = Field(default_factory=lambda: [-90.0, 90.0])
    stands_m: list[float] = Field(default_factory=lambda: [0.0, 0.3, 0.5])
    hands: list[str] = Field(default_factory=lambda: ["right", "left"])


class KeepoutCfg(_Sub):
    """Footprints a bucket (outer walls) may not overlap: the robot's feet / leg swing box and the table top.

    Example:
        >>> KeepoutCfg().robot_rb
        ((-0.25, -0.22), (0.2, 0.22))
    """

    robot_rb: tuple[tuple[float, float], tuple[float, float]] = ((-0.25, -0.22), (0.20, 0.22))   # (xmin, ymin), (xmax, ymax)
    table_margin_m: float = 0.03


class LayoutCfg(_Sub):
    """Layout selection from the reachable cells.

    Example:
        >>> LayoutCfg().n_layouts, LayoutCfg().require_tier
        (6, 'margin')
    """

    n_layouts: int = 6
    n_buckets: int = 3
    min_gap_m: float = 0.05              # outer-wall gap between two buckets (stands have the bucket's footprint)
    min_spread_m: float = 0.15           # two chosen layouts differ by at least this (best bucket matching, mean site distance)
    angle_range_deg: tuple[float, float] = (-120.0, 120.0)   # bucket bearing allowed in layouts (beside the robot, not behind it)
    require_robust: bool = True          # a hand counts for a site only if it also reaches it from every perturbed stance
    require_tier: str = "margin"         # margin = predicted cube centre inside the opening by r + opening_margin_m | detector
    max_cells: int = 80                  # best cells kept for the triple enumeration
    candidates: list[list[dict[str, Any]]] = Field(default_factory=list)   # recorded layouts (draft for M5): [{xy, stand_m, hands}]


class SortBinsConfig(ConfigModel):
    """Whole ``configs/sim/scenes/sort_bins.yaml``.

    Example:
        >>> load_sort_bins_config().cube_size_m
        0.06
    """

    cube_size_m: float = 0.06
    stance: StanceCfg = StanceCfg()
    bucket: BucketCfg = BucketCfg()
    sweep: SweepCfg = SweepCfg()
    keepout: KeepoutCfg = KeepoutCfg()
    layouts: LayoutCfg = LayoutCfg()
    runs_dir: str = "runs/orchestrator/sort_reach_map"


def load_sort_bins_config(overrides: Sequence[str] | None = None) -> SortBinsConfig:
    """Load ``configs/sim/scenes/sort_bins.yaml`` with dotted ``a.b=value`` overrides.

    Example:
        >>> load_sort_bins_config(["cube_size_m=0.05"]).cube_size_m
        0.05
    """
    return load_config("sim/scenes/sort_bins", overrides, model=SortBinsConfig)  # type: ignore[return-value]


class Cell(BaseModel):
    """One sweep cell: a bucket centre (robot_base xy), stand height and the placing hand.

    Example:
        >>> Cell(radius_m=0.5, angle_deg=-90, stand_m=0.0, hand="right").xy_rb
        (0.0, -0.5)
    """

    radius_m: float
    angle_deg: float
    stand_m: float
    hand: str

    @property
    def xy_rb(self) -> tuple[float, float]:
        """Bucket centre in robot_base (m, rounded to 0.1 mm).

        Example:
            >>> Cell(radius_m=0.4, angle_deg=90, stand_m=0.3, hand="left").xy_rb
            (0.0, 0.4)
        """
        a = np.radians(self.angle_deg)
        return round(float(self.radius_m * np.cos(a)), 4) + 0.0, round(float(self.radius_m * np.sin(a)), 4) + 0.0

    @property
    def key(self) -> str:
        """Stable id ``r<cm>_a<deg>_s<cm>_<hand>``.

        Example:
            >>> Cell(radius_m=0.4, angle_deg=-105, stand_m=0.3, hand="right").key
            'r40_a-105_s30_right'
        """
        return f"r{round(100 * self.radius_m)}_a{round(self.angle_deg)}_s{round(100 * self.stand_m)}_{self.hand}"


def bucket_outer_half(cfg: SortBinsConfig) -> np.ndarray:
    """Half extents (x, y) of the bucket's outer footprint.

    Example:
        >>> bucket_outer_half(load_sort_bins_config()).round(3).tolist()
        [0.122, 0.122]
    """
    b = cfg.bucket
    return np.array([b.inner_size[0] / 2 + b.wall_thickness_m, b.inner_size[1] / 2 + b.wall_thickness_m])


def bucket_inner_aabb(center_xy, stand_m: float, cfg: SortBinsConfig) -> tuple[np.ndarray, np.ndarray]:
    """Inner AABB ``(lo, hi)`` of a bucket centred at ``center_xy`` on a stand ``stand_m`` high (same frame as
    ``center_xy``; ``lo`` z = floor top, ``hi`` z = rim), as ``basket_object`` builds it.

    Example:
        >>> lo, hi = bucket_inner_aabb([0.5, 0.0], 0.0, load_sort_bins_config()); round(float(hi[2]), 3)
        0.162
    """
    b = cfg.bucket
    ix, iy, ih = b.inner_size
    c = np.asarray(center_xy, dtype=np.float64)
    f = float(stand_m) + b.floor_thickness_m
    return np.array([c[0] - ix / 2, c[1] - iy / 2, f]), np.array([c[0] + ix / 2, c[1] + iy / 2, f + ih])


def table_rb_aabb(pick_cfg: Any, cfg: SortBinsConfig) -> tuple[np.ndarray, np.ndarray]:
    """Table top footprint ``(lo_xy, hi_xy)`` in the stance robot_base: the cube sat ``strip_x`` (mean) behind the
    front edge and ``stance.object_x_rb_m`` ahead of the pelvis.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> lo, hi = table_rb_aabb(load_pick_config(), load_sort_bins_config()); lo.round(3).tolist(), hi.round(3).tolist()
        ([0.27, -0.5], [0.87, 0.5])
    """
    t = pick_cfg.scenes.table
    front = cfg.stance.object_x_rb_m - float(np.mean(pick_cfg.scenes.strip_x))
    return np.array([front, -t["top_size"][1] / 2]), np.array([front + t["top_size"][0], t["top_size"][1] / 2])


def _overlap(lo_a, hi_a, lo_b, hi_b) -> bool:
    return bool(np.all(np.asarray(lo_a) < np.asarray(hi_b)) and np.all(np.asarray(lo_b) < np.asarray(hi_a)))


def to_perturbed_rb(xy, delta=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Nominal-stance robot_base ``xy`` seen from the stance moved by ``delta = (dx_m, dy_m, dyaw_deg)`` (that stance's
    own robot_base: origin under the moved pelvis, x along its heading).

    Example:
        >>> to_perturbed_rb([0.0, -0.5], (0.05, 0.0, 0.0)).round(3).tolist()
        [-0.05, -0.5]
        >>> to_perturbed_rb([0.0, -0.5], (0.0, 0.0, 90.0)).round(3).tolist()
        [-0.5, -0.0]
    """
    dx, dy, dyaw = (float(v) for v in delta)
    c, s = np.cos(np.radians(dyaw)), np.sin(np.radians(dyaw))
    v = np.asarray(xy, dtype=np.float64)[:2] - np.array([dx, dy])
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])


def perturbation_label(delta) -> str:
    """Short text key of a stance perturbation ``(dx_m, dy_m, dyaw_deg)``.

    Example:
        >>> perturbation_label((0.05, 0.0, 0.0)), perturbation_label((0.0, 0.0, -5.0))
        ('dx+0.05', 'yaw-5')
        >>> perturbation_label((0.0, 0.0, 0.0)), perturbation_label((0.05, -0.05, 5.0))
        ('nominal', 'dx+0.05 dy-0.05 yaw+5')
    """
    dx, dy, dyaw = (float(v) for v in delta)
    parts = [f"dx{dx:+.2f}"] * (dx != 0) + [f"dy{dy:+.2f}"] * (dy != 0) + [f"yaw{dyaw:+g}"] * (dyaw != 0)
    return " ".join(parts) or "nominal"


def blocked_reason(center_xy, cfg: SortBinsConfig, table: tuple[np.ndarray, np.ndarray] | None = None, delta=(0.0, 0.0, 0.0)) -> str | None:
    """``'robot'`` / ``'table'`` when the bucket's outer footprint at ``center_xy`` (nominal robot_base) overlaps that
    keep-out, else None. ``table`` defaults to :func:`table_rb_aabb` of ``configs/orchestrator_pick.yaml`` and stays put;
    the robot box moves with the stance error ``delta = (dx_m, dy_m, dyaw_deg)`` (the bucket footprint, axis-aligned in
    the nominal frame, is bounded by its AABB in the moved frame).

    Example:
        >>> blocked_reason([0.1, 0.33], load_sort_bins_config())
        'robot'
        >>> blocked_reason([0.1, 0.36], load_sort_bins_config()), blocked_reason([0.1, 0.36], load_sort_bins_config(), delta=(0.0, 0.05, 0.0))
        (None, 'robot')
    """
    if table is None:
        from agentic_humanoids.orchestrator.pick.config import load_pick_config

        table = table_rb_aabb(load_pick_config(), cfg)
    c, h = np.asarray(center_xy, dtype=np.float64), bucket_outer_half(cfg)
    a = np.radians(float(delta[2]))
    hp = np.abs(np.array([[np.cos(a), np.sin(a)], [np.sin(a), np.cos(a)]])) @ h
    cp = to_perturbed_rb(c, delta)
    r = cfg.keepout.robot_rb
    if _overlap(cp - hp, cp + hp, r[0], r[1]):
        return "robot"
    m = cfg.keepout.table_margin_m
    if _overlap(c - h, c + h, table[0] - m, table[1] + m):
        return "table"
    return None


def sweep_cells(cfg: SortBinsConfig) -> list[Cell]:
    """Every (radius, angle, stand, hand) cell of the sweep.

    Example:
        >>> c = load_sort_bins_config(["sweep.radii_m=[0.5]", "sweep.angles_deg=[-90, 90]", "sweep.stands_m=[0.0]"])
        >>> [x.key for x in sweep_cells(c)]
        ['r50_a-90_s0_right', 'r50_a-90_s0_left', 'r50_a90_s0_right', 'r50_a90_s0_left']
    """
    s = cfg.sweep
    return [Cell(radius_m=r, angle_deg=a, stand_m=h, hand=hd) for h in s.stands_m for r in s.radii_m for a in s.angles_deg for hd in s.hands]


def footprint_gap(xy_a, xy_b, cfg: SortBinsConfig) -> float:
    """Gap between the outer footprints of two buckets (negative = they overlap); axis-aligned boxes.

    Example:
        >>> round(footprint_gap([0, 0], [0.3, 0.0], load_sort_bins_config()), 3)
        0.056
    """
    d = np.abs(np.asarray(xy_a, dtype=np.float64) - np.asarray(xy_b, dtype=np.float64)) - 2 * bucket_outer_half(cfg)
    return float(np.linalg.norm(np.clip(d, 0.0, None))) if np.any(d > 0) else float(np.max(d))


def _layout_distance(a: list[dict], b: list[dict]) -> float:
    pa = [np.r_[x["xy_rb"], x["stand_m"]] for x in a]
    pb = [np.r_[x["xy_rb"], x["stand_m"]] for x in b]
    return min(float(np.mean([np.linalg.norm(pa[i] - pb[j]) for i, j in enumerate(p)])) for p in itertools.permutations(range(len(pb))))


def select_layouts(sites: list[dict], cfg: SortBinsConfig) -> list[list[dict]]:
    """Diverse ``n_layouts`` sets of ``n_buckets`` bucket sites, all mutually ``min_gap_m`` apart.

    ``sites`` are reachable bucket positions ``{xy_rb, stand_m, hands, score_mm}`` (``score_mm`` = predicted cube centre
    distance from the opening centre, best hand; lower is better). Triples are ranked by their worst bucket, then by the
    sum; a layout is taken when it differs from every taken one by at least ``min_spread_m`` (best bucket matching, mean
    3D site distance, stand height counted as z).

    Example:
        >>> cfg = load_sort_bins_config(["layouts.n_layouts=2"])
        >>> s = [{"xy_rb": [0.0, -0.45], "stand_m": 0.3, "hands": ["right"], "score_mm": 5.0},
        ...      {"xy_rb": [0.0, 0.45], "stand_m": 0.3, "hands": ["left"], "score_mm": 6.0},
        ...      {"xy_rb": [-0.4, -0.3], "stand_m": 0.3, "hands": ["right"], "score_mm": 9.0},
        ...      {"xy_rb": [-0.4, 0.3], "stand_m": 0.5, "hands": ["left"], "score_mm": 30.0}]
        >>> [[tuple(b["xy_rb"]) for b in lay] for lay in select_layouts(s, cfg)]
        [[(0.0, -0.45), (-0.4, -0.3), (0.0, 0.45)], [(0.0, -0.45), (-0.4, 0.3), (0.0, 0.45)]]
    """
    lc = cfg.layouts
    pool = sorted(sites, key=lambda s: s["score_mm"])[: lc.max_cells]
    n = len(pool)
    ok = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            ok[i, j] = ok[j, i] = footprint_gap(pool[i]["xy_rb"], pool[j]["xy_rb"], cfg) >= lc.min_gap_m
    combos = [c for c in itertools.combinations(range(n), lc.n_buckets) if all(ok[a, b] for a, b in itertools.combinations(c, 2))]
    combos.sort(key=lambda c: (max(pool[i]["score_mm"] for i in c), sum(pool[i]["score_mm"] for i in c), c))
    chosen: list[list[dict]] = []
    for c in combos:
        lay = sorted((pool[i] for i in c), key=lambda s: (s["xy_rb"][1], s["xy_rb"][0]))  # right to left
        if all(_layout_distance(lay, other) >= lc.min_spread_m for other in chosen):
            chosen.append(lay)
        if len(chosen) >= lc.n_layouts:
            break
    return chosen


def sites_of(rows: list[dict], cfg: SortBinsConfig, robust: dict[tuple, bool] | None = None) -> list[dict]:
    """Bucket sites (one per centre + stand) from evaluated cell rows. A hand counts when its cell is reachable at
    ``layouts.require_tier`` (``margin``; ``detector`` accepts either tier), the bearing is inside
    ``layouts.angle_range_deg`` and, given ``robust`` (``(key, hand) -> reachable from every perturbed stance``) and
    ``layouts.require_robust``, the hand also reaches it from the perturbed stances. ``score_mm`` = the best hand's
    predicted cube centre distance from the opening centre.

    Example:
        >>> r = [{"key": "a", "xy_rb": [0, -0.5], "stand_m": 0.3, "hand": "right", "status": "reachable", "tier": "margin",
        ...       "from_centre_mm": 4.0, "pred_rel_mm": [4.0, 0.0, 300.0]},
        ...      {"key": "b", "xy_rb": [0, -0.5], "stand_m": 0.3, "hand": "left", "status": "unreachable"}]
        >>> s = sites_of(r, load_sort_bins_config(), {("a", "right"): True}); s[0]["hands"], s[0]["score_mm"]
        (['right'], 4.0)
        >>> sites_of(r, load_sort_bins_config(), {("a", "right"): False})
        []
    """
    lc = cfg.layouts
    by: dict[tuple, dict] = {}
    for r in rows:
        if r["status"] != "reachable" or (lc.require_tier == "margin" and r["tier"] != "margin"):
            continue
        ang = float(r["angle_deg"]) if "angle_deg" in r else float(np.degrees(np.arctan2(r["xy_rb"][1], r["xy_rb"][0])))
        if not lc.angle_range_deg[0] - 0.01 <= ang <= lc.angle_range_deg[1] + 0.01:  # xy_rb is rounded to 0.1 mm
            continue
        if robust is not None and lc.require_robust and not robust.get((r["key"], r["hand"]), False):
            continue
        k = (tuple(r["xy_rb"]), r["stand_m"])
        s = by.setdefault(k, {"xy_rb": list(r["xy_rb"]), "stand_m": r["stand_m"], "hands": [], "score_mm": 1e9, "by_hand": {}})
        s["hands"].append(r["hand"])
        s["by_hand"][r["hand"]] = {"from_centre_mm": r["from_centre_mm"], "pred_rel_mm": r.get("pred_rel_mm"), "tier": r["tier"]}
        s["score_mm"] = min(s["score_mm"], r["from_centre_mm"])
    return list(by.values())


def robust_of(rows_shifted: list[dict], cfg: SortBinsConfig) -> dict[tuple, bool]:
    """``(cell key, hand) -> True`` when every perturbed-stance row of that cell is reachable at ``layouts.require_tier``.

    Example:
        >>> rs = [{"key": "a", "hand": "right", "status": "reachable", "tier": "margin", "stance_delta": [0.05, 0.0, 0.0]},
        ...       {"key": "a", "hand": "right", "status": "blocked", "stance_delta": [0.0, 0.0, 5.0]}]
        >>> robust_of(rs, load_sort_bins_config())
        {('a', 'right'): False}
    """
    out: dict[tuple, bool] = {}
    for r in rows_shifted:
        ok = r["status"] == "reachable" and (cfg.layouts.require_tier != "margin" or r["tier"] == "margin")
        k = (r["key"], r["hand"])
        out[k] = out.get(k, True) and ok
    return out


def perturbation_counts(rows_perturbed: list[dict], cfg: SortBinsConfig) -> dict[str, dict[str, int]]:
    """Per stance perturbation (:func:`perturbation_label`): ``of`` (cell, hand) rows, how many are still ``reached`` at
    ``layouts.require_tier`` and how many became ``blocked`` (the moved robot box meets the bucket).

    Example:
        >>> rs = [{"status": "reachable", "tier": "margin", "stance_delta": [0.05, 0.0, 0.0]},
        ...       {"status": "blocked", "stance_delta": [0.05, 0.0, 0.0]}, {"status": "unreachable", "stance_delta": [0.0, 0.0, 5.0]}]
        >>> perturbation_counts(rs, load_sort_bins_config())
        {'dx+0.05': {'reached': 1, 'of': 2, 'blocked': 1}, 'yaw+5': {'reached': 0, 'of': 1, 'blocked': 0}}
    """
    out: dict[str, dict[str, int]] = {}
    for r in rows_perturbed:
        c = out.setdefault(perturbation_label(r["stance_delta"]), {"reached": 0, "of": 0, "blocked": 0})
        c["of"] += 1
        c["reached"] += int(r["status"] == "reachable" and (cfg.layouts.require_tier != "margin" or r["tier"] == "margin"))
        c["blocked"] += int(r["status"] == "blocked")
    return out


def candidates_robust(candidates: list[list[dict]], rows: list[dict], robust: dict[tuple, bool]) -> list[bool]:
    """Per recorded layout (``layouts.candidates``: ``[{xy_rb, stand_m, hand}, ...]``): True when every bucket's hand is
    robust (``robust[(cell key, hand)]``, from :func:`robust_of`); the cell key is looked up in the nominal ``rows`` by
    centre, stand and hand. A bucket missing from ``rows`` or from ``robust`` counts as not robust.

    Example:
        >>> rows = [{"key": "a", "xy_rb": [0.0, -0.4], "stand_m": 0.3, "hand": "right"},
        ...         {"key": "b", "xy_rb": [0.0, 0.4], "stand_m": 0.3, "hand": "left"}]
        >>> lay = [{"xy_rb": [0.0, -0.4], "stand_m": 0.3, "hand": "right"}, {"xy_rb": [0.0, 0.4], "stand_m": 0.3, "hand": "left"}]
        >>> candidates_robust([lay], rows, {("a", "right"): True, ("b", "left"): True}), candidates_robust([lay], rows, {("a", "right"): True})
        ([True], [False])
    """
    key = {(tuple(r["xy_rb"]), r["stand_m"], r["hand"]): r["key"] for r in rows}
    out = []
    for lay in candidates:
        ks = [key.get((tuple(b["xy_rb"]), b["stand_m"], b["hand"])) for b in lay]
        out.append(all(k is not None and robust.get((k, b["hand"]), False) for k, b in zip(ks, lay)))
    return out
