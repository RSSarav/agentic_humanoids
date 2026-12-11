"""LiDAR helpers (numpy only): the simulator twin's ray caster, the LLM summary and the UI's top-down plot.

* :func:`ray_directions` - unit rays of a spinning multi-channel LiDAR in its own frame;
* :func:`cast_boxes` - first hit of each ray on a ground plane (z = 0) and yaw-rotated boxes (the scene's objects);
* :func:`summarise_points` - nearest obstacle per direction sector (robot_base: x forward, y left), the nearest overall
  and a ``front_clear`` flag;
* :func:`topdown_plot` - an RGB image of the points seen from above (robot at the centre, forward = up);
* :func:`torso_pose_rb` / :func:`sensor_to_base` - the real LiDAR's points into ``robot_base`` (torso_link by FK on the
  measured joints + pelvis IMU roll / pitch, lower sole at z = 0; then the configured mount);
* :func:`drop_self` / :func:`floor_height` / :func:`corridor_ahead` - the walking summary: the robot's own body removed,
  the floor height (about 0 when the transform is right), the nearest surface / table edge ahead and the obstacles in
  the walk corridor in front of the robot.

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

__all__ = ["ray_directions", "cast_boxes", "summarise_points", "topdown_plot", "scene_boxes", "rpy_matrix", "torso_pose_rb",
           "sensor_to_base", "drop_self", "floor_height", "corridor_ahead", "corridor_text"]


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


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """``Rz(yaw) Ry(pitch) Rx(roll)`` (URDF / the sim twin's mount convention).

    Example:
        >>> np.round(rpy_matrix(np.pi, 0.0, 0.0) @ [0, 0, 1.0], 6).tolist()      # upside down: sensor z points down
        [0.0, -0.0, -1.0]
    """
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]]) @ np.array([[cp, 0, sp], [0, 1.0, 0], [-sp, 0, cp]])
            @ np.array([[1.0, 0, 0], [0, cr, -sr], [0, sr, cr]]))  # fmt: skip


def torso_pose_rb(q29: Any, roll: float = 0.0, pitch: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """``(position (3,), rotation (3, 3))`` of ``torso_link`` in ``robot_base`` from the MEASURED joints and the pelvis
    IMU roll / pitch (yaw dropped; the lower foot sole at z = 0), by the adapter's G1-29 FK.

    Example (zero pose, level):
        >>> p, r = torso_pose_rb(np.zeros(29)); [round(float(v), 3) for v in p]
        [-0.004, 0.0, 0.836]
    """
    from agentic_humanoids.adapter import fk
    from agentic_humanoids.frames import mat_to_quat

    q = np.asarray(q29, np.float64).reshape(1, 29)
    quat = mat_to_quat(rpy_matrix(float(roll), float(pitch), 0.0))[None]
    sole = fk.foot_sole_height(q, np.zeros((1, 3)), quat)
    h = float(-min(sole["left"][0], sole["right"][0]))
    pos, rot = fk.fk_bodies(q, np.array([[0.0, 0.0, h]]), quat)
    t = fk.BODY_NAMES.index("torso_link")
    return pos[0, t], rot[0, t]


def sensor_to_base(pts_sensor: Any, torso_pos: Any, torso_rot: Any, mount_xyz: Any, mount_rpy: Any) -> np.ndarray:
    """LiDAR-frame points (N, 3) -> ``robot_base``: ``torso x mount x p`` (mount = xyz + rpy in ``torso_link``).

    Example (sensor 1 m up, upside down: a point 1 m along the sensor's +z is on the floor):
        >>> (sensor_to_base([[0, 0, 1.0]], [0, 0, 0.5], np.eye(3), [0, 0, 0.5], [np.pi, 0, 0]).round(6) + 0.0).tolist()
        [[0.0, 0.0, 0.0]]
    """
    p = np.asarray(pts_sensor, np.float64).reshape(-1, 3)
    r = np.asarray(torso_rot, np.float64)
    rm = rpy_matrix(*(float(v) for v in mount_rpy))
    origin = np.asarray(torso_pos, np.float64) + r @ np.asarray(mount_xyz, np.float64)
    return origin + p @ (r @ rm).T


def drop_self(pts_rb: Any, box: dict[str, Any]) -> np.ndarray:
    """Points outside the robot's own body box (``{"x": [lo, hi], "y": [...], "z": [...]}`` in ``robot_base``).

    Example:
        >>> drop_self(np.array([[0.1, 0, 1.0], [1.0, 0, 0.5]]), {"x": [-0.2, 0.3], "y": [-0.3, 0.3], "z": [0, 1.7]}).tolist()
        [[1.0, 0.0, 0.5]]
    """
    p = np.asarray(pts_rb, np.float64).reshape(-1, 3)
    inside = np.ones(len(p), bool)
    for i, k in enumerate("xyz"):
        lo, hi = box.get(k, (-np.inf, np.inf))
        inside &= (p[:, i] >= float(lo)) & (p[:, i] <= float(hi))
    return p[~inside]


def floor_height(pts_rb: Any, band_m: float = 0.15, r_min_m: float = 0.3, r_max_m: float = 3.0) -> float | None:
    """Median z of the points within ``band_m`` of z = 0 at ``r_min_m``..``r_max_m`` horizontal range: about 0 when the
    transform (mount, joints, IMU) is right; None when no point is near the floor (e.g. a wrong mount roll).

    Example:
        >>> floor_height(np.array([[1.0, 0, 0.01], [1.5, 0, -0.01], [2.0, 0, 0.02], [1.0, 0, 0.8]]))
        0.01
    """
    p = np.asarray(pts_rb, np.float64).reshape(-1, 3)
    r = np.hypot(p[:, 0], p[:, 1])
    sel = (np.abs(p[:, 2]) <= band_m) & (r >= r_min_m) & (r <= r_max_m)
    return round(float(np.median(p[sel, 2])), 3) if sel.any() else None


def _kth(v: np.ndarray, k: int) -> float:
    k = max(1, min(int(k), len(v)))
    return float(np.partition(v, k - 1)[k - 1])


def corridor_ahead(pts_rb: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    """Walking summary of the corridor in front of the robot (``robot_base``: x forward, y left, z up from the floor).

    ``cfg`` (``library/sensors.yaml`` ``lidar.real.corridor``): ``half_width_m`` (corridor |y|), ``x_min_m`` /
    ``x_max_m``, ``ground_z_m`` (points above it are obstacles), ``z_max_m`` (points above are ignored: ceiling /
    overhangs higher than the robot), ``table_z_m`` ``[lo, hi]`` (a table top's height band), ``min_points`` (a surface
    needs this many points: the k-th nearest is reported, so single noise points do not count), ``bin_m`` (obstacle
    clustering along x).

    Returns ``nearest_surface_ahead_m`` (x of the nearest obstacle surface in the corridor, None = clear),
    ``table_edge_ahead_m`` / ``table_top_z_m`` (nearest points in the table band), ``obstacles`` (up to 3 clusters:
    ``x_m`` near edge, ``y_m`` [min, max], ``top_z_m``, ``points``), ``n_corridor_points``.

    Example (a 0.75 m table whose edge is 0.6 m ahead, plus floor points):
        >>> rng = np.random.default_rng(0)
        >>> top = np.c_[rng.uniform(0.6, 1.2, 400), rng.uniform(-0.4, 0.4, 400), np.full(400, 0.75)]
        >>> floor = np.c_[rng.uniform(0.3, 3, 400), rng.uniform(-1, 1, 400), np.zeros(400)]
        >>> c = corridor_ahead(np.r_[top, floor], {"half_width_m": 0.3, "table_z_m": [0.5, 1.1], "min_points": 5})
        >>> c["nearest_surface_ahead_m"], c["table_edge_ahead_m"], c["table_top_z_m"], len(c["obstacles"])
        (0.607, 0.607, 0.75, 1)
    """
    p = np.asarray(pts_rb, np.float64).reshape(-1, 3)
    hw, x0, x1 = float(cfg.get("half_width_m", 0.3)), float(cfg.get("x_min_m", 0.1)), float(cfg.get("x_max_m", 4.0))
    gz, zmax, k = float(cfg.get("ground_z_m", 0.05)), float(cfg.get("z_max_m", 1.8)), int(cfg.get("min_points", 5))
    tlo, thi = (float(v) for v in cfg.get("table_z_m", (0.5, 1.1)))
    c = p[(np.abs(p[:, 1]) <= hw) & (p[:, 0] >= x0) & (p[:, 0] <= x1)]
    ob = c[(c[:, 2] > gz) & (c[:, 2] <= zmax)]
    out: dict[str, Any] = {"nearest_surface_ahead_m": None, "nearest_surface_top_z_m": None, "table_edge_ahead_m": None,
                           "table_top_z_m": None, "obstacles": [], "n_corridor_points": int(len(c)),
                           "corridor": {"half_width_m": hw, "x_m": [x0, x1], "z_m": [gz, zmax]}}  # fmt: skip
    if len(ob) >= k:
        xn = _kth(ob[:, 0], k)
        near = ob[ob[:, 0] <= xn + 0.15]
        out.update(nearest_surface_ahead_m=round(xn, 3), nearest_surface_top_z_m=round(float(np.percentile(near[:, 2], 95)), 3))
    tb = ob[(ob[:, 2] >= tlo) & (ob[:, 2] <= thi)]
    if len(tb) >= k:
        xe = _kth(tb[:, 0], k)
        out.update(table_edge_ahead_m=round(xe, 3),
                   table_top_z_m=round(float(np.percentile(tb[tb[:, 0] <= xe + 0.3, 2], 90)), 3))  # fmt: skip
    bin_m = float(cfg.get("bin_m", 0.1))
    if len(ob):
        b = np.floor((ob[:, 0] - x0) / bin_m).astype(int)
        occ = np.flatnonzero(np.bincount(b) >= k)
        groups = np.split(occ, np.flatnonzero(np.diff(occ) > 1) + 1) if len(occ) else []
        for g in groups[:3]:
            q = ob[(b >= g[0]) & (b <= g[-1])]
            out["obstacles"].append({"x_m": round(_kth(q[:, 0], k), 2), "y_m": [round(float(q[:, 1].min()), 2), round(float(q[:, 1].max()), 2)],
                                     "top_z_m": round(float(np.percentile(q[:, 2], 95)), 2), "points": int(len(q))})  # fmt: skip
    return out


def corridor_text(c: dict[str, Any], floor_z: float | None = None, rate: float | None = None) -> str:
    """One line for Claude / a step result from :func:`corridor_ahead` (+ floor height, points per second).

    Example:
        >>> corridor_text({"nearest_surface_ahead_m": 0.6, "nearest_surface_top_z_m": 0.75, "table_edge_ahead_m": 0.6,
        ...                "table_top_z_m": 0.75, "obstacles": [{}], "corridor": {"half_width_m": 0.3, "x_m": [0.1, 4.0]}}, 0.01)
        'corridor 0.6 m wide ahead: nearest surface 0.6 m (top 0.75 m); table edge 0.6 m, top 0.75 m; 1 obstacle(s); floor z 0.01 m'
    """
    cw = c.get("corridor", {})
    head = f"corridor {2 * float(cw.get('half_width_m', 0)):g} m wide ahead: "
    if c.get("nearest_surface_ahead_m") is not None:
        head += f"nearest surface {c['nearest_surface_ahead_m']} m (top {c['nearest_surface_top_z_m']} m)"
    else:
        head += f"clear to {(cw.get('x_m') or [0, '?'])[1]} m"
    parts = [head]
    if c.get("table_edge_ahead_m") is not None:
        parts.append(f"table edge {c['table_edge_ahead_m']} m, top {c['table_top_z_m']} m")
    parts.append(f"{len(c.get('obstacles') or [])} obstacle(s)")
    if floor_z is not None:
        parts.append(f"floor z {floor_z} m")
    if rate is not None:
        parts.append(f"{rate:.0f} points/s")
    return "; ".join(parts)
