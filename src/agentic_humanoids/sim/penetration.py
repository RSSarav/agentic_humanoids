"""Measured interpenetration of hand links and objects with a table slab (pure numpy, CPU; recorded telemetry).

Hand geometry: the per-link 64-vertex Dex3 hulls (``configs/sim/dex3_link_hulls.npz``, wrist frame at the zero finger
pose, the shapes PhysX collides). :func:`hand_hulls` returns them in the frame of each RECORDED body: with SONIC's
fixed asset every link of a side rides on ``<side>_wrist_yaw_link``; with articulated hands (tracking ``hand_model:
dex3``) the wrist body carries the wrist + palm hulls and each ``<side>_hand_<finger>_link`` body its own hull (moved
from the wrist frame by the link's zero-pose origin, URDF chain of pure translations).

Penetration depth of a point inside an axis-aligned box = its distance to the nearest box face (0 outside), as in
``scripts/orchestrator/table_collision_probe.py``.

Example:
    >>> slab_depth(np.array([[0.0, 0.0, 0.855], [0.0, 0.0, 0.9]]), [-1, -1, 0.82], [1, 1, 0.86]).round(4).tolist()
    [0.005, 0.0]
    >>> box_corners([0, 0, 0.89], [1, 0, 0, 0], [0.06, 0.06, 0.06])[:, 2].min().round(3)
    0.86
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from agentic_humanoids.frames import quat_to_mat


def slab_depth(points, lo, hi) -> np.ndarray:
    """Depth (m) of each point inside the box ``[lo, hi]`` (distance to its nearest face), 0 outside.

    Example:
        >>> slab_depth([[0.5, 0.5, 0.5]], [0, 0, 0], [1, 1, 1]).tolist()
        [0.5]
    """
    p = np.atleast_2d(np.asarray(points, float))
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    d = np.minimum(p - lo, hi - p).min(axis=1)
    return np.maximum(d, 0.0)


def box_corners(center, quat, size) -> np.ndarray:
    """The 8 corners (world) of a box of edge lengths ``size`` at ``center`` / ``quat`` (wxyz).

    Example:
        >>> box_corners([0, 0, 0], [1, 0, 0, 0], [2, 2, 2]).max(axis=0).tolist()
        [1.0, 1.0, 1.0]
    """
    h = np.asarray(size, float) / 2
    c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * h
    return c @ quat_to_mat(np.asarray(quat, float)).T + np.asarray(center, float)


def table_slab(center_xy, top_size, height_m: float, top_thickness_m: float) -> tuple[np.ndarray, np.ndarray]:
    """``(lo, hi)`` of a table-top slab (``sim.scenes.tabletop.TableConfig`` numbers).

    Example:
        >>> [v.tolist() for v in table_slab([0.85, 0.0], [0.6, 1.0], 0.86, 0.04)]
        [[0.55, -0.5, 0.82], [1.15, 0.5, 0.86]]
    """
    cx, cy = (float(v) for v in center_xy)
    sx, sy = (float(v) / 2 for v in top_size)
    return (np.round(np.array([cx - sx, cy - sy, height_m - top_thickness_m]), 9),
            np.round(np.array([cx + sx, cy + sy, height_m]), 9))


def hand_hulls(body_names: list[str]) -> dict[str, np.ndarray]:
    """Hull vertices per recorded hand body, in that body's frame (see module docstring).

    Example:
        >>> h = hand_hulls(["right_wrist_yaw_link"]); sorted(h), h["right_wrist_yaw_link"].shape[1]
        (['right_wrist_yaw_link'], 3)
        >>> sorted(hand_hulls(["right_wrist_yaw_link", "right_hand_index_1_link"]))
        ['right_hand_index_1_link', 'right_wrist_yaw_link']
    """
    from .dex3_hulls import LINK_SUFFIXES, URDF, _link_offsets, hand_side, load_link_hulls

    hulls = load_link_hulls()
    root = ET.parse(URDF).getroot()
    names = set(body_names)
    out: dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        wrist = f"{side}_wrist_yaw_link"
        if wrist not in names:
            continue
        off = _link_offsets(root, side)
        merged = []
        for suf in LINK_SUFFIXES:
            link = f"{side}_{suf}"
            if link in names and link != wrist:
                out[link] = hulls[link].vertices - off[link]  # articulated finger link: its own body
            else:
                merged.append(hulls[link].vertices)  # rides on the wrist body
        out[wrist] = np.vstack(merged)
        assert hand_side(wrist) == side
    return out


def hand_penetration(hulls: dict[str, np.ndarray], body_names: list[str], pos: np.ndarray, quat: np.ndarray,
                     lo, hi) -> tuple[float, str | None]:
    """Deepest hand-hull vertex inside the slab at one step: ``(depth m, body)``.

    Args:
        hulls: :func:`hand_hulls`. body_names / pos (B,3) / quat (B,4): the recorded hand bodies at that step.

    Example:
        >>> h = {"b": np.array([[0.0, 0.0, -0.01]])}
        >>> hand_penetration(h, ["b"], np.array([[0, 0, 0.86]]), np.array([[1.0, 0, 0, 0]]), [-1, -1, 0.82], [1, 1, 0.86])
        (0.01, 'b')
    """
    best, who = 0.0, None
    for k, n in enumerate(body_names):
        v = hulls.get(n)
        if v is None:
            continue
        w = v @ quat_to_mat(quat[k]).T + pos[k]
        d = float(slab_depth(w, lo, hi).max())
        if d > best:
            best, who = round(d, 9), n
    return best, who
