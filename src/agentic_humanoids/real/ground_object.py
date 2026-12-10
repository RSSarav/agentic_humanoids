"""Where an object to pick from the ground is, from one RGB-D frame: geometry only, no colour (``ground_pick.locate``).

The depth image is back-projected into ``robot_base`` (x forward, y left, z up, z = 0 at the soles). Object points
stand at least ``min_height_m`` above the floor inside the search window (around ``near`` when it is given). Of the
connected pixel regions, the largest one is the object (with ``near``: the largest within ``near_radius_m``). The top
face is its points within ``top_band_m`` of its highest (98th percentile). The grasp point sits on the
top, centred across, ``grasp_inset_m`` behind the near edge (or at the top's centre if that is nearer: the hand comes
down on the near part of a long top), ``grasp_below_top_m`` below the top's median height within ``local_top_half_m``
of it (the fingers close over the top edge; the far end of a top reads 2-4 cm high at a grazing view angle). Used by ``scripts/real/locate_ground_object.py`` (``g1_task.sh ground plan
--look`` and the camera re-check after the walk in ``ground run``).

Example (top-down 1 cm point grid: floor plus a 0.14 x 0.27 m box top at 0.36 m; ``tests/unit/test_ground_object.py``):
    >>> from agentic_humanoids.real.config import load_real_config
    >>> x, y = np.meshgrid(np.arange(0.3, 1.2, 0.01), np.arange(-0.4, 0.4, 0.01), indexing="ij")
    >>> z = np.where((x > 0.56) & (x < 0.83) & (np.abs(y) < 0.07), 0.36, 0.0)
    >>> r = locate_in_points(np.stack([x, y, z], -1), np.ones_like(z, bool), load_real_config())
    >>> r["error"], r["top_z_m"], [round(v, 2) for v in r["grasp_rb"]]
    (None, 0.36, [0.64, -0.01, 0.33])
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["locate_object", "locate_in_points", "points_robot_base", "own_hand_points"]


def points_robot_base(frame: Any, max_depth_m: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """``(P (H, W, 3) robot_base, valid (H, W))`` from a ``PerceptionFrame`` (``real.capture.frame_from_capture``).

    Example:
        >>> from agentic_humanoids.real.capture import frame_from_capture, synthetic_capture
        >>> from agentic_humanoids.real.config import load_real_config
        >>> P, ok = points_robot_base(frame_from_capture(synthetic_capture(), load_real_config()))
        >>> P.shape[-1], bool(ok.any())
        (3, True)
    """
    from agentic_humanoids.frames import quat_to_mat

    o = frame.obs
    d = np.asarray(o.depth, float)
    K = np.asarray(o.K, float)
    T = o.T_robot_base_cam
    R, t = quat_to_mat(np.asarray(T.quat, float)), np.asarray(T.pos, float)
    v, u = np.mgrid[0 : d.shape[0], 0 : d.shape[1]]
    ok = np.isfinite(d) & (d > 0.1) & (d < max_depth_m)
    X = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
    with np.errstate(invalid="ignore"):
        P = np.where(ok[..., None], np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0) @ R.T + t, np.nan)
    return P, ok


def own_hand_points(q29: Any, imu_quat_wxyz: Any, cfg: Any) -> np.ndarray:
    """Points on the robot's own hands (both hand envelopes, ``real.pick.hand_frame``), robot frame, from a capture's
    joint angles and IMU: :func:`locate_in_points` ignores depth points near them (the hands hang in the camera's view
    when the robot stands close to an object).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config()
        >>> own_hand_points(cfg.export.controller_default_q_mj, [1.0, 0, 0, 0], cfg).shape
        (52, 3)
    """
    from agentic_humanoids.real.capture import pelvis_pose_from_state
    from agentic_humanoids.real.pick import hand_frame, wrist_pose

    q = np.asarray(q29, float)
    pel = pelvis_pose_from_state(q, np.asarray(imu_quat_wxyz, float))[0]
    out = []
    for side in ("left", "right"):
        p, R = wrist_pose(q, pel.pos, pel.quat, side)
        out += [p, p + R @ hand_frame(cfg, side)["offset"]] + [p + R @ v for v in hand_frame(cfg, side)["points"]]
    return np.asarray(out, float)


def locate_in_points(P: np.ndarray, ok: np.ndarray, cfg: Any, near: Any = None, exclude: Any = None) -> dict[str, Any]:
    """The object in an organised point image (see the module doc). Returns ``grasp_rb`` [x, y, z], ``top_z_m``,
    ``top_center_rb``, ``top_extent_m`` {x, y: [min, max]}, ``points``, ``pixel_box`` [u0, v0, w, h] and ``error``.

    Example: see the module doc.
    """
    import cv2

    c = cfg.ground_pick.locate
    out: dict[str, Any] = {"error": None, "near": None if near is None else [round(float(v), 3) for v in near[:2]]}
    with np.errstate(invalid="ignore"):
        m = ok & (P[..., 2] > c.min_height_m) & (P[..., 2] < c.max_height_m)
        m &= (P[..., 0] > c.x_range_m[0]) & (P[..., 0] < c.x_range_m[1]) & (np.abs(P[..., 1]) < c.half_width_m)
        if near is not None:
            m &= np.hypot(P[..., 0] - float(near[0]), P[..., 1] - float(near[1])) < c.near_radius_m
        if exclude is not None and len(exclude):  # the robot's own hands (own_hand_points)
            for e in np.asarray(exclude, float):
                m &= np.linalg.norm(np.nan_to_num(P) - e, axis=-1) > c.own_hand_radius_m
    if m.ndim == 2 and c.split_jump_m > 0:  # cut the mask where depth jumps (a hand or anything in front of the object)
        D = np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
        jump = np.zeros(m.shape)
        jump[:-1] = np.maximum(jump[:-1], np.linalg.norm(D[1:] - D[:-1], axis=-1))
        jump[1:] = np.maximum(jump[1:], np.linalg.norm(D[1:] - D[:-1], axis=-1))
        jump[:, :-1] = np.maximum(jump[:, :-1], np.linalg.norm(D[:, 1:] - D[:, :-1], axis=-1))
        jump[:, 1:] = np.maximum(jump[:, 1:], np.linalg.norm(D[:, 1:] - D[:, :-1], axis=-1))
        m &= jump < c.split_jump_m
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        out["error"] = "nothing standing above the floor" + ("" if near is None else f" within {c.near_radius_m} m of {out['near']}")
        return out
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    pts = P[lab == i]
    out["points"], out["pixel_box"] = int(len(pts)), [int(v) for v in st[i, :4]]
    if len(pts) < min(c.min_points, P.shape[0] * P.shape[1] // 2):
        out["error"] = f"object too small: {len(pts)} points < ground_pick.locate.min_points {c.min_points}"
        return out
    top = float(np.percentile(pts[:, 2], 98))
    tp = pts[pts[:, 2] > top - c.top_band_m]
    x0, x1 = float(np.percentile(tp[:, 0], 3)), float(np.percentile(tp[:, 0], 97))
    y0, y1 = float(np.percentile(tp[:, 1], 3)), float(np.percentile(tp[:, 1], 97))
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    gx = min(cx, x0 + c.grasp_inset_m)
    # the top's height where the hand goes: the median there (the far end reads high at a grazing view angle)
    loc = tp[np.abs(tp[:, 0] - gx) < c.local_top_half_m]
    top_here = float(np.median(loc[:, 2])) if len(loc) >= 10 else top
    r3 = lambda v: round(float(v), 3)  # noqa: E731
    # what the object stands on (a platform): its points outside the top's footprint, well below the top
    mg = 0.03
    outside = ~((pts[:, 0] > x0 - mg) & (pts[:, 0] < x1 + mg) & (pts[:, 1] > y0 - mg) & (pts[:, 1] < y1 + mg))
    low = pts[outside & (pts[:, 2] < top_here - 0.05)]
    out["platform_z_m"] = r3(np.percentile(low[:, 2], 95)) if len(low) >= 300 else None
    out.update(top_z_m=r3(top_here), top_max_z_m=r3(top), top_center_rb=[r3(cx), r3(cy), r3(top_here)],
               top_extent_m={"x": [r3(x0), r3(x1)], "y": [r3(y0), r3(y1)]},
               grasp_rb=[r3(gx), r3(cy), r3(top_here - c.grasp_below_top_m)])  # fmt: skip
    return out


def locate_object(frame: Any, cfg: Any, near: Any = None, exclude: Any = None) -> dict[str, Any]:
    """:func:`locate_in_points` on a ``PerceptionFrame``.

    Example:
        >>> from agentic_humanoids.real.capture import frame_from_capture, synthetic_capture
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config()
        >>> "error" in locate_object(frame_from_capture(synthetic_capture(), cfg), cfg)
        True
    """
    P, ok = points_robot_base(frame)
    return locate_in_points(P, ok, cfg, near, exclude)
