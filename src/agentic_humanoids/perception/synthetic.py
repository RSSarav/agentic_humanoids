"""Analytic RGB-D renderer for tests and doctests (pure numpy): primitives seen by the torso camera.

Ray-casts boxes (any pose), vertical capped cylinders and spheres through every pixel centre of a pinhole camera and
returns exact z-depth + object index images, the same contract the Isaac RTX capture writes. Used to test the 071
tabletop rules and the C3p pelvis estimator without a GPU; numbers measured on real RTX frames are in
``internal/results/phase3_M3B_tabletop.md``.

Example:
    >>> from agentic_humanoids.frames import Pose
    >>> from agentic_humanoids.perception.camera import CameraModel, LINK_FROM_CV
    >>> cam = CameraModel(64, 48, 60.0, 60.0, 32.0, 24.0)
    >>> T_wc = Pose([0.0, 0.0, 1.0]) @ Pose.from_rotation(LINK_FROM_CV)          # looking along world +x
    >>> depth, ids, labels = render([Prim("ball", "sphere", Pose([1.0, 0.0, 1.0]), (0.1,))], T_wc, cam)
    >>> round(float(depth[24, 32]), 3), labels, int((ids == 1).sum()) > 0
    (0.901, {1: 'ball'}, True)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agentic_humanoids.frames import Pose, make_robot_base
from agentic_humanoids.perception.camera import CameraModel, camera_pose_world
from agentic_humanoids.perception.config import PerceptionConfig
from agentic_humanoids.schemas.scene import SceneObservation


@dataclass
class Prim:
    """One primitive: ``kind`` box (``size`` = full edge lengths in its frame) | cylinder (``(radius, height)``, axis =
    its frame z) | sphere (``(radius,)``); ``pose`` = centre pose in world (wxyz).

    Example:
        >>> Prim("t", "box", Pose([0, 0, 0.5]), (1.0, 1.0, 0.04)).kind
        'box'
    """

    object_id: str
    kind: str
    pose: Pose
    size: tuple
    rgb: tuple[int, int, int] = (128, 128, 128)


def _rays(cam: CameraModel, T_wc: Pose) -> tuple[np.ndarray, np.ndarray]:
    cols, rows = np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5)
    d_cam = np.stack([(cols - cam.cx) / cam.fx, (rows - cam.cy) / cam.fy, np.ones_like(cols)], axis=-1).reshape(-1, 3)
    return np.broadcast_to(T_wc.pos, d_cam.shape), T_wc.rotate(d_cam)  # direction scaled so that t = z-depth


def _hit_box(o: np.ndarray, d: np.ndarray, half: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (-half - o) / d, (half - o) / d
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    return np.where((tmax >= tmin) & (tmin > 1e-9), tmin, np.inf)


def _hit_sphere(o: np.ndarray, d: np.ndarray, r: float) -> np.ndarray:
    a = np.einsum("ij,ij->i", d, d)
    b = 2.0 * np.einsum("ij,ij->i", o, d)
    c = np.einsum("ij,ij->i", o, o) - r * r
    disc = b * b - 4 * a * c
    t = (-b - np.sqrt(np.maximum(disc, 0.0))) / (2 * a)
    return np.where((disc >= 0) & (t > 1e-9), t, np.inf)


def _hit_cylinder(o: np.ndarray, d: np.ndarray, r: float, h: float) -> np.ndarray:
    a = d[:, 0] ** 2 + d[:, 1] ** 2
    b = 2.0 * (o[:, 0] * d[:, 0] + o[:, 1] * d[:, 1])
    c = o[:, 0] ** 2 + o[:, 1] ** 2 - r * r
    disc = b * b - 4 * a * c
    with np.errstate(divide="ignore", invalid="ignore"):
        ts = (-b - np.sqrt(np.maximum(disc, 0.0))) / (2 * a)
    zs = o[:, 2] + ts * d[:, 2]
    side = np.where((disc >= 0) & (a > 1e-12) & (ts > 1e-9) & (np.abs(zs) <= h / 2), ts, np.inf)
    best = side
    for zc in (h / 2, -h / 2):
        with np.errstate(divide="ignore", invalid="ignore"):
            tc = (zc - o[:, 2]) / d[:, 2]
        xy = o[:, :2] + tc[:, None] * d[:, :2]
        cap = np.where((tc > 1e-9) & (np.einsum("ij,ij->i", xy, xy) <= r * r), tc, np.inf)
        best = np.minimum(best, cap)
    return best


def render(prims: list[Prim], T_world_cam: Pose, cam: CameraModel) -> tuple[np.ndarray, np.ndarray, dict[int, str]]:
    """Exact z-depth (0 = no hit), object index image (1-based per distinct ``object_id``, 0 = background), labels.

    Example:
        >>> from agentic_humanoids.perception.camera import LINK_FROM_CV
        >>> cam = CameraModel(32, 24, 30.0, 30.0, 16.0, 12.0)
        >>> T = Pose([0.0, 0.0, 1.0]) @ Pose.from_rotation(LINK_FROM_CV)
        >>> d, ids, lab = render([Prim("wall", "box", Pose([2.05, 0, 1.0]), (0.1, 5.0, 5.0))], T, cam)
        >>> float(d.min()), float(d.max()), lab
        (2.0, 2.0, {1: 'wall'})
    """
    o_w, d_w = _rays(cam, T_world_cam)
    best = np.full(len(o_w), np.inf)
    who = np.zeros(len(o_w), np.int32)
    index: dict[str, int] = {}
    for p in prims:
        idx = index.setdefault(p.object_id, len(index) + 1)
        inv = p.pose.inverse()
        o, d = inv.apply(o_w), inv.rotate(d_w)
        if p.kind == "box":
            t = _hit_box(o, d, np.asarray(p.size, float) / 2)
        elif p.kind == "sphere":
            t = _hit_sphere(o, d, float(p.size[0]))
        elif p.kind == "cylinder":
            t = _hit_cylinder(o, d, float(p.size[0]), float(p.size[1]))
        else:
            raise ValueError(f"unknown primitive {p.kind!r}")
        closer = t < best
        best[closer], who[closer] = t[closer], idx
    depth = np.where(np.isfinite(best), best, 0.0).reshape(cam.height, cam.width).astype(np.float32)
    return depth, who.reshape(cam.height, cam.width), {v: k for k, v in index.items()}


def prims_from_scene(spec) -> list[Prim]:
    """``Prim`` list of a sim ``SceneSpec`` at its spec poses (compound parts keep their object's id; colours from the spec).

    Example:
        >>> from agentic_humanoids.sim.scenes import build_scene
        >>> p = prims_from_scene(build_scene("tabletop", seed=0))
        >>> sorted({x.object_id for x in p}), len(p)
        (['ball_green', 'box_blue', 'mug_red', 'table'], 8)
    """
    out = []
    for o in spec.objects:
        rgb = tuple(int(round(255 * c)) for c in o.color())
        shapes = ([(o.shape, o.size, o.pose())] if o.shape != "compound"
                  else [(pt.shape, pt.size, o.part_poses()[f"{o.object_id}__{pt.name}"]) for pt in o.parts])
        for kind, size, pose in shapes:
            sz = tuple(size) if kind == "box" else ((size[0], size[1]) if kind == "cylinder" else (size[0],))
            out.append(Prim(o.object_id, kind, pose, sz, rgb))
    return out


def synthetic_frame(prims: list[Prim], pelvis_w: Pose, q29, cfg: PerceptionConfig, gt_objects: list | None = None,
                    frame_id: str = "syn", extra: dict | None = None):
    """A ``PerceptionFrame`` (source ``synthetic``) of ``prims`` seen by the configured torso camera at ``pelvis_w`` / ``q29``.

    RGB is the flat primitive colour (grey background); ``T_world_cam`` uses the same waist-FK chain as the RTX capture.

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> cfg = load_perception_config(["camera.width=160", "camera.height=120", "camera.fx=154", "camera.fy=154",
        ...                               "camera.cx=80", "camera.cy=60"])
        >>> f = synthetic_frame([Prim("wall_1", "box", Pose([2.0, 0, 1.0]), (0.1, 4.0, 4.0))], Pose([0, 0, 0.76]),
        ...                     np.zeros(29), cfg)
        >>> f.source, f.obs.depth.shape, f.labels
        ('synthetic', (120, 160), {1: 'wall_1'})
    """
    from agentic_humanoids.perception.types import PerceptionFrame, RobotState

    cam = CameraModel.from_config(cfg.camera)
    T_wc = camera_pose_world(pelvis_w, q29, cfg.camera)
    depth, ids, labels = render(prims, T_wc, cam)
    rgb = np.full((cam.height, cam.width, 3), 200, np.uint8)
    colours = {p.object_id: p.rgb for p in prims}
    for idx, oid in labels.items():
        rgb[ids == idx] = colours[oid]
    obs = SceneObservation(stamp_s=0.0, sim_step=0, depth=depth, instance_ids=ids, K=cam.K, rgb=rgb,
                           T_world_cam=T_wc, T_robot_base_cam=make_robot_base(pelvis_w).inverse() @ T_wc)
    return PerceptionFrame(obs=obs, robot=RobotState(pelvis_w, np.asarray(q29, float)), gt_objects=list(gt_objects or []),
                           labels=labels, source="synthetic", frame_id=frame_id, extra=dict(extra or {}))
