"""Camera completion check (wave6): is an object inside a container, judged from one RGB-D frame. Pure numpy (+PIL).

``check_placed(rgb, depth, K, T_world_cam, object_color, container_color, cfg)`` (settings
``configs/perception.yaml: tools.verify_placed``, :class:`~agentic_humanoids.perception.config.VerifyPlacedToolConfig`):

1. **Segment the container**: HSV colour mask of the container's colour (``interop.yaml: hsv`` thresholds,
   :class:`~agentic_humanoids.perception.interop.grounders.HsvGrounder`), largest connected component, its pixels with
   a depth hit -> world points.
2. **Opening**: rim height = the ``rim_pct`` percentile of those points' z; the points within ``rim_band_m`` below it
   (wall tops, upper outer faces) give the outer rectangle (minimum-area rectangle, 1-99 % extents in its axes); the
   opening is that rectangle shrunk by ``wall_thickness_m`` per side. Floor = the ``floor_pct`` percentile of the
   container points inside the opening (fallback ``rim - inner_height_m`` when none is visible).
3. **Segment the object**: the object colour's mask -> world points. When object and container share a colour, the
   object is the points inside the opening standing at least ``min_height_above_floor_m`` above the floor (plus any
   other component of that colour, i.e. the object elsewhere).
4. **Decide**: points inside the opening (``interior_margin_m`` in from the inner walls), between the floor and
   ``above_rim_tol_m`` over the rim. ``inside`` with at least ``min_object_points`` of them; else ``not_inside`` when
   at least that many object points are seen elsewhere (their median is reported); else ``unsure`` (container or object
   not visible: out of view or occluded, e.g. by the hand still over the opening).

:func:`check_overlay` draws the evidence: container pixels (cyan), the opening rectangle at rim height (white), object
pixels counted inside (yellow) and elsewhere (magenta), and the verdict line.

Example (synthetic top-down frame: a red cube inside a red bucket, camera 2 m above the floor looking down):
    >>> f = synthetic_bucket_frame(cube_in=True)
    >>> r = check_placed(*f, "red", "red", VerifyPlacedToolConfig())
    >>> r["verdict"], r["object"]["n_inside"] > 15, abs(r["container"]["rim_z"] - 0.66) < 0.01, r["container"]["opening_size"]
    ('inside', True, True, [0.214, 0.214])
    >>> check_placed(*synthetic_bucket_frame(cube_in=False), "red", "red", VerifyPlacedToolConfig())["verdict"]
    'not_inside'
    >>> f = synthetic_bucket_frame(cube_in=True, cube_rgb=(40, 70, 220))         # a blue cube in the red bucket
    >>> check_placed(*f, "blue", "red")["verdict"], check_placed(*f, "blue", "blue")["verdict"]
    ('inside', 'unsure')
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose
from agentic_humanoids.perception.camera import CameraModel
from agentic_humanoids.perception.config import VerifyPlacedToolConfig

__all__ = ["check_placed", "check_overlay", "synthetic_bucket_frame", "VERDICTS"]

VERDICTS = ("inside", "not_inside", "unsure")


def _points(mask: np.ndarray, depth: np.ndarray, K, T_world_cam: Pose) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.asarray(depth, np.float64)
    m = np.asarray(mask, bool) & np.isfinite(d) & (d > 0)
    rows, cols = np.nonzero(m)
    if len(rows) == 0:
        return np.zeros((0, 3)), rows, cols
    cam = CameraModel.from_K(np.asarray(K, np.float64), d.shape[1], d.shape[0])
    return T_world_cam.apply(cam.backproject_pixels(rows, cols, d[rows, cols])), rows, cols


def _in_rect(xy: np.ndarray, center, yaw: float, half) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    rel = np.asarray(xy, float).reshape(-1, 2) - np.asarray(center, float)
    u = np.c_[c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]]
    return np.all(np.abs(u) <= np.asarray(half, float), axis=1)


def _grounder() -> Any:
    from agentic_humanoids.perception.interop.grounders import HsvGrounder

    return HsvGrounder.from_config()


def check_placed(rgb, depth, K, T_world_cam: Pose, object_color: str, container_color: str,
                 cfg: VerifyPlacedToolConfig | None = None, grounder: Any = None) -> dict[str, Any]:  # fmt: skip
    """Verdict whether the ``object_color`` object is inside the ``container_color`` container (module docstring).

    Returns ``{verdict, inside, reason, method, container: {...}, object: {...}}`` plus ``_masks`` (pixel masks for
    :func:`check_overlay`; drop before serialising). ``inside`` is True / False / None (``unsure``).

    Example: see the module docstring.
    """
    from agentic_humanoids.perception.interop.grounders import label_components
    from agentic_humanoids.perception.localize_tabletop import min_area_rect

    c = cfg or VerifyPlacedToolConfig()
    g = grounder or _grounder()
    rgb = np.asarray(rgb, np.uint8)
    h, w = rgb.shape[:2]
    out: dict[str, Any] = {"method": f"{c.segmenter} colour masks + sensor depth -> opening rectangle and floor -> object points inside",
                           "object_color": object_color, "container_color": container_color, "container": None, "object": None}  # fmt: skip
    empty = np.zeros((h, w), bool)
    cmask_all = g.color_mask(rgb, container_color)
    lab, n = label_components(cmask_all)
    if n == 0:
        return out | {"verdict": "unsure", "inside": None, "reason": f"no {container_color} container pixels in view",
                      "_masks": {"container": empty, "inside": empty, "outside": empty, "rect_w": None}}  # fmt: skip
    sizes = np.bincount(lab.reshape(-1))[1:]
    k = int(np.argmax(sizes)) + 1
    cmask = lab == k
    P, rows, cols = _points(cmask, depth, K, T_world_cam)
    if len(P) < c.min_container_points:
        return out | {"verdict": "unsure", "inside": None,
                      "reason": f"{container_color} container not seen well enough ({len(P)} points < {c.min_container_points})",
                      "_masks": {"container": cmask, "inside": empty, "outside": empty, "rect_w": None}}  # fmt: skip
    rim_z = float(np.percentile(P[:, 2], c.rim_pct))
    top = P[P[:, 2] >= rim_z - c.rim_band_m]
    ctr, yaw, _ = min_area_rect(top[:, :2])
    cy, sy = np.cos(yaw), np.sin(yaw)
    rel = top[:, :2] - ctr
    u = np.c_[cy * rel[:, 0] + sy * rel[:, 1], -sy * rel[:, 0] + cy * rel[:, 1]]
    lo, hi = np.percentile(u, 1, axis=0), np.percentile(u, 99, axis=0)
    mid = (lo + hi) / 2
    ctr = ctr + np.array([cy * mid[0] - sy * mid[1], sy * mid[0] + cy * mid[1]])
    outer = hi - lo
    half_open = np.maximum(outer / 2 - c.wall_thickness_m, 0.0)
    half_in = np.maximum(half_open - c.interior_margin_m, 0.0)
    in_open = _in_rect(P[:, :2], ctr, yaw, half_in)
    floor_pts = P[in_open & (P[:, 2] < rim_z - c.rim_band_m)]
    floor_src = "measured"
    if len(floor_pts) >= c.min_object_points:
        floor_z = float(np.percentile(floor_pts[:, 2], c.floor_pct))
    else:
        floor_z, floor_src = rim_z - c.inner_height_m, "rim - inner_height_m (floor not visible)"
    corners = np.array([[sx, sy_] for sx, sy_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) * half_open
    rect_w = np.c_[ctr + corners @ np.array([[cy, sy], [-sy, cy]]), np.full(4, rim_z)]
    out["container"] = {"n_points": int(len(P)), "center_xy": [round(float(v), 4) for v in ctr], "yaw_deg": round(float(np.degrees(yaw)), 1),
                        "outer_size": [round(float(v), 3) for v in outer], "opening_size": [round(float(v), 3) for v in 2 * half_open],
                        "rim_z": round(rim_z, 4), "floor_z": round(floor_z, 4), "floor_source": floor_src,
                        "opening_corners_world": [[round(float(v), 4) for v in p] for p in rect_w]}  # fmt: skip
    same = object_color == container_color
    omask = cmask_all if same else g.color_mask(rgb, object_color)
    Q, qr, qc = _points(omask, depth, K, T_world_cam)
    if len(Q):
        inz = (Q[:, 2] >= floor_z - c.above_rim_tol_m) & (Q[:, 2] <= rim_z + c.above_rim_tol_m)
        inside = _in_rect(Q[:, :2], ctr, yaw, half_in) & inz
        if same:
            inside &= Q[:, 2] >= floor_z + c.min_height_above_floor_m
            in_cont = cmask[qr, qc]
            outside = ~in_cont  # other components of the container's colour
        else:
            outside = ~inside
    else:
        inside = outside = np.zeros(0, bool)
    n_in, n_out = int(inside.sum()), int(outside.sum())
    m_in, m_out = empty.copy(), empty.copy()
    m_in[qr[inside], qc[inside]] = True
    m_out[qr[outside], qc[outside]] = True
    obj: dict[str, Any] = {"n_points": int(len(Q)), "n_inside": n_in, "n_elsewhere": n_out}
    if n_in:
        obj["inside_median_world"] = [round(float(v), 4) for v in np.median(Q[inside], axis=0)]
        obj["inside_top_above_floor_m"] = round(float(np.percentile(Q[inside][:, 2], 95)) - floor_z, 4)
    if n_out:
        obj["elsewhere_median_world"] = [round(float(v), 4) for v in np.median(Q[outside], axis=0)]
    out["object"] = obj
    if n_in >= c.min_object_points:
        v, why = "inside", f"{n_in} {object_color} object points inside the {container_color} container's opening, between its floor and rim"
    elif n_out >= c.min_object_points:
        p = obj["elsewhere_median_world"]
        v, why = "not_inside", (f"the {object_color} object is seen outside the {container_color} container "
                                f"(median point x {p[0]:.2f}, y {p[1]:.2f}, z {p[2]:.2f} m; rim at z {rim_z:.2f})")  # fmt: skip
    else:
        v, why = "unsure", f"the {object_color} object is not visible ({n_in} points inside, {n_out} elsewhere): out of view or occluded"
    return out | {"verdict": v, "inside": {"inside": True, "not_inside": False}.get(v), "reason": why,
                  "_masks": {"container": cmask, "inside": m_in, "outside": m_out, "rect_w": rect_w}}  # fmt: skip


def check_overlay(rgb, K, T_world_cam: Pose, result: dict[str, Any], title: str = "", alpha: float = 0.55) -> np.ndarray:
    """Evidence image of a :func:`check_placed` result (module docstring); returns a new uint8 image.

    Example:
        >>> f = synthetic_bucket_frame(cube_in=True); r = check_placed(*f, "red", "red")
        >>> check_overlay(f[0], f[2], f[3], r, "cube_red in bucket_red").shape
        (480, 640, 3)
    """
    from PIL import Image, ImageDraw

    from agentic_humanoids.perception.trace import tint
    from agentic_humanoids.perception.visualize import _font

    m = result.get("_masks") or {}
    img = (np.asarray(rgb, np.float64) * 0.6).astype(np.uint8)
    for key, col in (("container", (40, 220, 230)), ("outside", (240, 60, 240)), ("inside", (255, 230, 0))):
        if m.get(key) is not None:
            img = tint(img, m[key], col, alpha)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    rect = m.get("rect_w")
    if rect is not None:
        pc = T_world_cam.inverse().apply(np.asarray(rect, float))
        K = np.asarray(K, float)
        if np.all(pc[:, 2] > 0):
            uv = [(float(K[0, 0] * p[0] / p[2] + K[0, 2]), float(K[1, 1] * p[1] / p[2] + K[1, 2])) for p in pc]
            d.line(uv + [uv[0]], fill=(255, 255, 255), width=2)
    col = {"inside": (60, 230, 90), "not_inside": (250, 70, 70)}.get(result.get("verdict"), (250, 200, 40))
    d.rectangle([0, 0, im.width, 34], fill=(18, 18, 22))
    d.text((6, 2), f"{title}  verdict: {result.get('verdict')}", fill=col, font=_font(13))
    d.text((6, 18), str(result.get("reason", ""))[:140], fill=(220, 220, 220), font=_font(10))
    return np.asarray(im)


def synthetic_bucket_frame(cube_in: bool = True, width: int = 640, height: int = 480,
                           cube_rgb: tuple[int, int, int] = (235, 50, 40)) -> tuple:
    """Analytic top-down RGB-D frame of a red bucket (inner 0.22 m square, wall 0.012 m, floor top z 0.51, rim 0.66)
    centred at world (0.3, -0.4) and a 0.06 x 0.06 x 0.10 cube (``cube_rgb``, default red) standing on the bucket floor (``cube_in``) or on a
    table top at z 0.75 at (0.6, -0.15). Camera 2 m above the floor at (0.3, -0.3) looking straight down, image up =
    world +x. Returns ``(rgb, depth, K, T_world_cam)``.

    Example:
        >>> rgb, depth, K, T = synthetic_bucket_frame(); rgb.shape, abs(float(depth.min()) - 1.25) < 0.01, T.pos.tolist()
        ((480, 640, 3), True, [0.3, -0.3, 2.0])
    """
    from agentic_humanoids.frames import mat_to_quat

    f = 0.5 * width / np.tan(np.radians(35.0))
    K = np.array([[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]])
    R = np.stack([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], axis=1)  # columns: cam x = -y_w, y = -x_w, z = -z_w
    T = Pose([0.3, -0.3, 2.0], mat_to_quat(R))
    cols, rows = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    ray = np.stack([(cols - K[0, 2]) / f, (rows - K[1, 2]) / f, np.ones_like(cols)], -1) @ R.T  # world direction per pixel

    def hmap(x, y):
        hgt = np.zeros_like(x)
        col = np.zeros(x.shape + (3,), np.uint8) + np.array([120, 110, 100], np.uint8)
        cx, cy, hi, wt = 0.3, -0.4, 0.11, 0.012
        ax, ay = np.abs(x - cx), np.abs(y - cy)
        wall = (np.maximum(ax, ay) <= hi + wt) & (np.maximum(ax, ay) > hi)
        floor = np.maximum(ax, ay) <= hi
        hgt[wall], col[wall] = 0.66, (220, 40, 35)
        hgt[floor], col[floor] = 0.51, (200, 35, 30)
        table = (np.abs(x - 0.65) < 0.15) & (np.abs(y + 0.1) < 0.3)
        hgt[table], col[table] = 0.75, (190, 170, 140)
        qx, qy, qz = (0.3, -0.4, 0.61) if cube_in else (0.6, -0.15, 0.85)
        cube = (np.abs(x - qx) <= 0.03) & (np.abs(y - qy) <= 0.03)
        hgt[cube], col[cube] = qz, cube_rgb
        return hgt, col

    hit = np.full((height, width), np.nan)
    for t in np.arange(1.0, 2.0 + 1e-9, 0.005):  # march down each ray; first height-map surface it reaches
        x, y = T.pos[0] + t * ray[..., 0], T.pos[1] + t * ray[..., 1]
        hgt, _ = hmap(x, y)
        new = np.isnan(hit) & (T.pos[2] - t <= hgt)
        hit[new] = t
    hit = np.where(np.isnan(hit), T.pos[2], hit)
    _, rgb = hmap(T.pos[0] + hit * ray[..., 0], T.pos[1] + hit * ray[..., 1])
    depth = hit.astype(np.float32)  # z-depth = ray parameter (the optical axis is world -z, ray z component -1)
    return rgb.astype(np.uint8), depth, K, T
