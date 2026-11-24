"""The benchmark's reachable button set (issue 037): which grid cells a standing G1 can press, and which are out of workspace.

User rule (binding): benchmark only the *reachable set* (roughly height 0.9-1.3 m), use the left hand (mirrored workspace)
for ``y > 0``, and report out-of-range cells separately as ``out_of_workspace`` (never as failures).

A cell is the hand-tip (``rubber_hand`` origin) position at the contact frame, in ``robot_base`` (pelvis xy, yaw only,
z = height above the floor): ``x = benchmark.standoff_m`` (0.30 m), ``y in benchmark.lateral_m``, ``z in benchmark.heights_m``.
It is *reachable* when both the cell and the press-depth point ``(x + press_depth_m, y, z)`` (commanded penetration) lie
inside the reachable set of the chosen arm with every arm joint >= ``ik.joint_margin_rad`` from its limit
(:func:`agentic_humanoids.motiongen.ik.workspace.is_reachable`, pelvis at the stand height 0.778 m, waist fixed).

Example:
    >>> rs = compute_reachable_set()
    >>> len(rs.cells), len(rs.reachable), len(rs.out_of_workspace)
    (35, 19, 16)
    >>> c = rs.reachable[0]; (c.x, c.y, c.z, c.arm, c.reason)
    (0.3, -0.2, 0.9, 'right', 'ok')
    >>> button_reachability([0.30, 0.2, 1.1]).arm, button_reachability([0.30, 0.0, 1.4]).reason
    ('left', 'out_of_reach')
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.motiongen.ik.config import IKConfig, default_config
from agentic_humanoids.motiongen.ik.workspace import ReachResult, is_reachable, select_arm

__all__ = [
    "ButtonCell", "ReachableSet", "button_reachability", "compute_reachable_set", "load_reachable_set",
    "load_reachable_set_from_dict",
]  # fmt: skip


@dataclass(frozen=True)
class ButtonCell:
    """One benchmark cell (robot_base frame, metres).

    Attributes:
        x, y, z: contact-frame hand-tip target (x standoff, y lateral, z height above the floor).
        arm: ``right`` (y <= 0) or ``left`` (y > 0, mirrored). reachable / reason / margin_m: from
        :func:`button_reachability` (reason ``ok | out_of_reach | near_limit | below_floor``; margin = signed distance to the
        reachable-set boundary, min over the cell and its press-depth point).

    Example:
        >>> c = ButtonCell(0.3, -0.2, 1.1, "right", True, "ok", 0.05); c.target_robot_base.tolist(), c.cell_id
        ([0.3, -0.2, 1.1], 'x0.30_y-0.20_z1.10')
    """

    x: float
    y: float
    z: float
    arm: str
    reachable: bool
    reason: str
    margin_m: float

    @property
    def target_robot_base(self) -> np.ndarray:
        """``(3,)`` target in robot_base (m)."""
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @property
    def cell_id(self) -> str:
        """Stable string id, e.g. ``x0.30_y-0.20_z1.10``."""
        return f"x{self.x:.2f}_y{self.y:+.2f}_z{self.z:.2f}".replace("+", "")

    def to_json(self) -> dict[str, Any]:
        """JSON dict (adds ``cell_id``).

        Example:
            >>> ButtonCell(0.3, 0.0, 1.0, "right", True, "ok", 0.1).to_json()["cell_id"]
            'x0.30_y0.00_z1.00'
        """
        d = asdict(self)
        d["margin_m"] = round(float(d["margin_m"]), 4)
        d["cell_id"] = self.cell_id
        return d


@dataclass
class ReachableSet:
    """All candidate cells of the benchmark grid with their reachability; JSON round-trippable.

    Example:
        >>> rs = compute_reachable_set(); d = rs.to_json()
        >>> d["counts"]["reachable"], sorted(d)[:3]
        (19, ['cells', 'counts', 'grid'])
        >>> [c.cell_id for c in load_reachable_set_from_dict(d).reachable] == d["reachable_ids"]
        True
    """

    cells: list[ButtonCell]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def reachable(self) -> list[ButtonCell]:
        """Cells inside the workspace (the benchmark set)."""
        return [c for c in self.cells if c.reachable]

    @property
    def out_of_workspace(self) -> list[ButtonCell]:
        """Cells outside the workspace (reported separately, never counted as failures)."""
        return [c for c in self.cells if not c.reachable]

    def to_json(self) -> dict[str, Any]:
        """JSON-serialisable dict: ``meta``, ``grid``, ``counts``, ``cells`` (all), ``reachable_ids``, ``out_of_workspace_ids``."""
        xs = sorted({c.x for c in self.cells})
        ys = sorted({c.y for c in self.cells})
        zs = sorted({c.z for c in self.cells})
        by_reason: dict[str, int] = {}
        for c in self.out_of_workspace:
            by_reason[c.reason] = by_reason.get(c.reason, 0) + 1
        return {
            "meta": self.meta,
            "grid": {"x": xs, "y": ys, "z": zs, "frame": "robot_base (pelvis xy, yaw only, z above the floor)"},
            "counts": {"cells": len(self.cells), "reachable": len(self.reachable),
                       "out_of_workspace": len(self.out_of_workspace), "out_of_workspace_by_reason": by_reason},
            "cells": [c.to_json() for c in self.cells],
            "reachable_ids": [c.cell_id for c in self.reachable],
            "out_of_workspace_ids": [c.cell_id for c in self.out_of_workspace],
        }  # fmt: skip

    def save(self, path: str | Path) -> str:
        """Write :meth:`to_json` to ``path`` (parents created); returns the path.

        Example:
            >>> import tempfile, os; p = compute_reachable_set().save(os.path.join(tempfile.mkdtemp(), "rs.json"))
            >>> len(load_reachable_set(p).reachable)
            19
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1))
        return str(path)


def load_reachable_set_from_dict(d: dict[str, Any]) -> ReachableSet:
    """Rebuild a :class:`ReachableSet` from :meth:`ReachableSet.to_json` output.

    Example:
        >>> load_reachable_set_from_dict({"cells": [], "meta": {}}).cells
        []
    """
    keys = ("x", "y", "z", "arm", "reachable", "reason", "margin_m")
    return ReachableSet([ButtonCell(*(c[k] for k in keys)) for c in d["cells"]], dict(d.get("meta", {})))


def load_reachable_set(path: str | Path) -> ReachableSet:
    """Load a reachable set written by :meth:`ReachableSet.save`.

    Example:
        >>> import tempfile, os; p = compute_reachable_set().save(os.path.join(tempfile.mkdtemp(), "rs.json"))
        >>> load_reachable_set(p).meta["standoff_m"]
        0.3
    """
    return load_reachable_set_from_dict(json.loads(Path(path).read_text()))


def button_reachability(
    target_xyz, frame: str = "robot_base", arm: str = "auto", *, press_depth_m: float | None = None,
    margin: float | None = None, pelvis_height_m: float | None = None, cfg: IKConfig | None = None,
) -> ReachResult:  # fmt: skip
    """Reachability of a button press at ``target_xyz`` (the target *and* the point ``press_depth_m`` further along +x).

    Args:
        target_xyz: ``(3,)`` hand-tip target at contact, ``frame`` = ``robot_base`` (z above the floor) or ``pelvis``.
        arm: ``auto`` (right for y <= 0, left for y > 0) | ``right`` | ``left``.
        press_depth_m / margin / pelvis_height_m: default ``benchmark.press_depth_m`` (0.02), ``benchmark.spatial_margin_m`` (0),
            stand pelvis height (0.778 m).

    Returns:
        :class:`ReachResult` ``(reachable, margin_m, reason)`` with ``.arm``; the worse of the two points decides.

    Example:
        >>> r = button_reachability([0.30, -0.2, 1.0]); (r.reachable, r.arm, r.reason)
        (True, 'right', 'ok')
        >>> button_reachability([0.30, 0.4, 1.3]).reason         # left hand, too high and wide
        'out_of_reach'
    """
    cfg = cfg or default_config()
    b = cfg.benchmark
    depth = b.press_depth_m if press_depth_m is None else press_depth_m
    marg = b.spatial_margin_m if margin is None else margin
    p = np.asarray(target_xyz, dtype=np.float64).reshape(3)
    side = select_arm(float(p[1])) if arm == "auto" else arm
    kw = dict(pelvis_height_m=pelvis_height_m, cfg=cfg)
    r0 = is_reachable(p, frame, side, marg, **kw)
    r1 = is_reachable(p + np.array([depth, 0.0, 0.0]), frame, side, marg, **kw) if depth > 0 else r0
    worst = r0 if (not r0.reachable or r1.reachable) else r1
    return ReachResult(r0.reachable and r1.reachable, min(r0.margin_m, r1.margin_m), worst.reason, side)


def compute_reachable_set(
    cfg: IKConfig | None = None, standoff_m: float | None = None, *, pelvis_height_m: float | None = None,
) -> ReachableSet:  # fmt: skip
    """Evaluate every benchmark cell (``standoff_m`` x ``lateral_m`` x ``heights_m``) with :func:`button_reachability`.

    Args:
        cfg: :class:`IKConfig` (default ``configs/motiongen/ik.yaml``). standoff_m: override ``benchmark.standoff_m``.
        pelvis_height_m: stand pelvis height (default ``workspace.pelvis_height_stand_m`` = 0.778 m).

    Returns:
        :class:`ReachableSet` with cells ordered by z then y; ``meta`` records every parameter used.

    Example:
        >>> rs = compute_reachable_set(standoff_m=0.25); len(rs.reachable)
        25
    """
    cfg = cfg or default_config()
    b = cfg.benchmark
    x = b.standoff_m if standoff_m is None else standoff_m
    h = cfg.workspace.pelvis_height_stand_m if pelvis_height_m is None else pelvis_height_m
    cells = []
    for z in b.heights_m:
        for y in b.lateral_m:
            arm = b.arms if b.arms != "auto" else select_arm(float(y))
            r = button_reachability([x, y, z], "robot_base", arm, pelvis_height_m=h, cfg=cfg)
            cells.append(ButtonCell(round(float(x), 4), round(float(y), 4), round(float(z), 4), r.arm, bool(r.reachable),
                                    r.reason, float(r.margin_m)))  # fmt: skip
    meta = dict(
        standoff_m=x, pelvis_height_m=h, press_depth_m=b.press_depth_m, spatial_margin_m=b.spatial_margin_m,
        joint_margin_rad=cfg.ik.joint_margin_rad, arms=b.arms, waist_yaw="fixed", tip=cfg.workspace.tip,
        voxel_m=cfg.workspace.voxel_m, rule="right hand for y <= 0, mirrored left hand for y > 0",
        note="kinematic only (no balance, no collisions); boundary uncertainty about one voxel",
    )  # fmt: skip
    return ReachableSet(cells, meta)
