"""LiDAR helpers (numpy only): the simulator twin's ray caster, the LLM summary and the UI's top-down plot.

* :func:`ray_directions` - unit rays of a spinning multi-channel LiDAR in its own frame;
* :func:`cast_boxes` - first hit of each ray on a ground plane (z = 0) and yaw-rotated boxes (the scene's objects);
* :func:`summarise_points` - nearest obstacle per direction sector (robot_base: x forward, y left), the nearest overall
  and a ``front_clear`` flag;
* :func:`topdown_plot` - an RGB image of the points seen from above (robot at the centre, forward = up).

Example (a 1 m wall straight ahead of a sensor 1 m up):
    >>> import numpy as np
    >>> d = ray_directions(36, [0.0])
    >>> pts = cast_boxes(np.array([0, 0, 1.0]), d, [((1.5, 0, 0.5), (1.0, 4.0, 1.0), 0.0)], max_range=5.0)
    >>> s = summarise_points(pts, sectors=4, ground_z=0.03, near_m=0.35, max_range=5.0)
    >>> s["sectors"][0]["direction_deg"], s["sectors"][0]["distance_m"], s["front_clear"]
    (0, 1.0, True)
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["ray_directions", "cast_boxes", "summarise_points", "topdown_plot", "scene_boxes"]


def ray_directions(n_azimuth: int, elevation_deg: list[float]) -> np.ndarray:
    """``(n_azimuth * len(elevation), 3)`` unit rays (x forward, z up in the sensor frame).

    Example:
        >>> ray_directions(4, [0.0]).round(3).tolist()[1]
        [0.0, 1.0, 0.0]
    """
    az = np.linspace(0.0, 2 * np.pi, int(n_azimuth), endpoint=False)
    el = np.radians(np.asarray(elevation_deg, np.float64))
    a, e = np.meshgrid(az, el, indexing="ij")
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3)


def cast_boxes(origin: np.ndarray, dirs: np.ndarray, boxes: list[tuple[Any, Any, float]], max_range: float) -> np.ndarray:
    """World hit points ``(M, 3)`` of rays from ``origin`` (rays with no hit within ``max_range`` are dropped).

    ``boxes``: ``(centre xyz, size xyz, yaw rad)``; the ground plane z = 0 is always present.

    Example:
        >>> cast_boxes(np.array([0, 0, 1.0]), np.array([[0, 0, -1.0], [0, 0, 1.0]]), [], 5.0).tolist()
        [[0.0, 0.0, 0.0]]
    """
    o = np.asarray(origin, np.float64)
    d = np.asarray(dirs, np.float64)
    t = np.full(len(d), np.inf)
    down = d[:, 2] < -1e-9
    t[down] = -o[2] / d[down, 2]
    for c, size, yaw in boxes:
        c, h = np.asarray(c, np.float64), 0.5 * np.asarray(size, np.float64)
        cy, sy = np.cos(-yaw), np.sin(-yaw)
        rot = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
        ol, dl = rot @ (o - c), d @ rot.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-h - ol) / dl, (h - ol) / dl
        tn = np.nanmax(np.minimum(t1, t2), axis=1)
        tf = np.nanmin(np.maximum(t1, t2), axis=1)
        hit = (tf >= np.maximum(tn, 0.0)) & (tn > 1e-6)
        t[hit] = np.minimum(t[hit], tn[hit])
    keep = t <= max_range
    return o + d[keep] * t[keep, None]


def scene_boxes(spec: Any, live: dict[str, dict[str, Any]] | None = None) -> list[tuple[Any, Any, float]]:
    """Boxes of a pick scene spec (compound parts expanded), with live poses for objects the simulator moves.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
        >>> len(scene_boxes(task_scene(load_pick_config(), "t_sort_probe", layout=0)))
        13
    """
    out: list[tuple[Any, Any, float]] = []
    live = live or {}
    for o in getattr(spec, "objects", []) or []:
        lv = live.get(o.object_id) or {}
        pos = np.asarray(lv.get("pos", o.pos), np.float64)
        yaw = float(lv.get("yaw", o.yaw))
        if o.parts:
            c, s = np.cos(yaw), np.sin(yaw)
            for p in o.parts:
                off = np.asarray(p.offset, np.float64)
                out.append((pos + np.array([c * off[0] - s * off[1], s * off[0] + c * off[1], off[2]]), p.size, yaw))
        elif any(float(x) > 0 for x in o.size):
            out.append((pos, o.size, yaw))
    return out


def summarise_points(pts_base: np.ndarray, *, sectors: int, ground_z: float, near_m: float, max_range: float) -> dict[str, Any]:
    """LLM summary of points in robot_base (z up from the floor): nearest obstacle per sector (``direction_deg`` = the
    sector centre, + = left; ``distance_m`` horizontal; ``top_z_m`` = highest point of that obstacle within 0.15 m),
    ``nearest``, ``front_clear`` (nothing closer than ``near_m`` in the front sector) and point counts.

    Example: see the module docstring.
    """
    p = np.asarray(pts_base, np.float64).reshape(-1, 3)
    obst = p[p[:, 2] > ground_z]
    width = 360.0 / sectors
    rows: list[dict[str, Any]] = []
    if len(obst):
        rng = np.hypot(obst[:, 0], obst[:, 1])
        ang = (np.degrees(np.arctan2(obst[:, 1], obst[:, 0])) + width / 2) % 360.0
        k = (ang // width).astype(int)
    for i in range(sectors):
        centre = int(round(((i * width + 180.0) % 360.0) - 180.0))
        row: dict[str, Any] = {"direction_deg": centre, "distance_m": None, "top_z_m": None}
        if len(obst) and np.any(k == i):
            sel = k == i
            j = int(np.argmin(np.where(sel, rng, np.inf)))
            near = sel & (rng <= rng[j] + 0.15)
            row.update(distance_m=round(float(rng[j]), 2), top_z_m=round(float(obst[near, 2].max()), 2))
        rows.append(row)
    seen = [r for r in rows if r["distance_m"] is not None]
    nearest = min(seen, key=lambda r: r["distance_m"]) if seen else None
    front = rows[0]["distance_m"]
    return {"sectors": rows, "nearest": nearest, "front_clear": front is None or front > near_m,
            "n_points": int(len(p)), "n_obstacle_points": int(len(obst)), "max_range_m": max_range}  # fmt: skip


def topdown_plot(pts_base: np.ndarray, *, px: int = 320, range_m: float = 3.0, ground_z: float = 0.03) -> np.ndarray:
    """``(px, px, 3)`` uint8 top-down plot: floor points grey, obstacles by height (blue low -> red high), 1 m rings,
    the robot a black triangle at the centre pointing forward (up).

    Example:
        >>> topdown_plot(np.array([[1.0, 0.0, 0.5]]), px=64).shape
        (64, 64, 3)
    """
    img = np.full((px, px, 3), 255, np.uint8)
    c, s = px / 2.0, px / (2.0 * range_m)
    yy, xx = np.mgrid[0:px, 0:px]
    r = np.hypot(xx - c, yy - c) / s
    for ring in range(1, int(range_m) + 1):
        img[np.abs(r - ring) < 0.5 / s] = (120, 120, 120)
    p = np.asarray(pts_base, np.float64).reshape(-1, 3)
    u = np.round(c - p[:, 1] * s).astype(int)
    v = np.round(c - p[:, 0] * s).astype(int)
    ok = (u >= 0) & (u < px) & (v >= 0) & (v < px)
    floor = ok & (p[:, 2] <= ground_z)
    img[v[floor], u[floor]] = (200, 200, 200)
    ob = ok & ~floor
    h = np.clip(p[ob, 2] / 1.5, 0.0, 1.0)
    col = np.stack([255 * h, 60 * np.ones_like(h), 255 * (1 - h)], -1).astype(np.uint8)
    for du in (0, 1):
        for dv in (0, 1):
            img[np.clip(v[ob] + dv, 0, px - 1), np.clip(u[ob] + du, 0, px - 1)] = col
    for i in range(6):   # robot marker
        img[int(c) - 6 + i, int(c) - i // 2: int(c) + i // 2 + 1] = 0
    return img
