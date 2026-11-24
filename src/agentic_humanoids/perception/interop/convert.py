"""Converters between the teammate API (``interop.hse_schema``, their c14f5de contract) and our perception types.

Adapted from humanoid_skill_execution@c14f5de (their ``RGBDFrame`` / ``Detection2D`` /
``PlaneEstimate`` / ``TargetStatus`` contract); the conversions themselves are new. Pure numpy.

Two conventions differ and are handled here (and only here):

* **pixels**: our ``K`` is continuous (pixel ``(col, row)`` centre = ``(col + 0.5, row + 0.5)``, ``cx = W / 2``);
  their ``points_base`` uses integer pixel indices, so ``cx_api = cx - 0.5``, ``uv_api = uv - 0.5`` and boxes shift by
  -0.5. Skipping the shift biases lifted points by half a pixel (about 1 mm lateral at 1.2 m).
* **depth**: ours marks "no hit" with 0 (or inf); theirs requires NaN (their constructor rejects zeros).
* **base frame**: theirs is the robot root at skill start (DreamControl: the pelvis); ours is ``robot_base`` (yaw-only,
  z = 0 on the ground). Every converter takes an explicit ``base`` (``pelvis`` | ``robot_base`` | ``world``).

Example:
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> f = to_rgbd_frame(PerceptionFrame.synthetic_example(), "pelvis")
    >>> f.intrinsics.cx, f.camera_id, np.round(f.T_base_cam[:3, 3], 3).tolist()
    (31.5, 'torso_cam', [0.08, 0.0, 0.24])
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.common.errors import ErrorInfo
from agentic_humanoids.frames import Pose, make_robot_base
from agentic_humanoids.perception.interop.hse_schema import (
    CameraIntrinsics,
    Detection2D,
    PlaneEstimate,
    RGBDFrame,
    SkillSpec,
    TargetResult,
    TargetStatus,
)

#: our continuous pixel coordinate minus theirs (integer-centre convention).
PIXEL_SHIFT = 0.5
BASES = ("pelvis", "robot_base", "world")


# ----------------------------------------------------------------------------- pixels / intrinsics
def intrinsics_from_K(K, width: int, height: int) -> CameraIntrinsics:
    """Their ``CameraIntrinsics`` from our continuous-pixel ``K`` (``cx, cy - 0.5``).

    Example:
        >>> intrinsics_from_K(np.array([[615.0, 0, 320.0], [0, 615.0, 240.0], [0, 0, 1]]), 640, 480)
        CameraIntrinsics(fx=615.0, fy=615.0, cx=319.5, cy=239.5, width=640, height=480)
    """
    K = np.asarray(K, np.float64)
    return CameraIntrinsics(fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]) - PIXEL_SHIFT,
                            cy=float(K[1, 2]) - PIXEL_SHIFT, width=int(width), height=int(height))


def K_from_intrinsics(k: CameraIntrinsics) -> np.ndarray:
    """Our continuous-pixel ``K`` from their intrinsics (inverse of :func:`intrinsics_from_K`).

    Example:
        >>> K_from_intrinsics(CameraIntrinsics(615.0, 615.0, 319.5, 239.5, 640, 480))[:2, 2].tolist()
        [320.0, 240.0]
    """
    return np.array([[k.fx, 0.0, k.cx + PIXEL_SHIFT], [0.0, k.fy, k.cy + PIXEL_SHIFT], [0.0, 0.0, 1.0]])


def uv_ours_to_api(uv) -> np.ndarray:
    """Continuous image coordinates (ours) -> integer-centre coordinates (theirs).

    Example:
        >>> uv_ours_to_api([320.0, 240.0]).tolist()
        [319.5, 239.5]
    """
    return np.asarray(uv, np.float64) - PIXEL_SHIFT


def uv_api_to_ours(uv) -> np.ndarray:
    """Integer-centre coordinates (theirs) -> continuous image coordinates (ours).

    Example:
        >>> uv_api_to_ours([[0.0, 0.0]]).tolist()
        [[0.5, 0.5]]
    """
    return np.asarray(uv, np.float64) + PIXEL_SHIFT


# ----------------------------------------------------------------------------- frames
def pose_of_base(frame, base: str = "pelvis") -> Pose:
    """World pose of the base frame of a ``PerceptionFrame``: simulator pelvis, its yaw-only ``robot_base`` or world.

    Example:
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> f = PerceptionFrame.synthetic_example()
        >>> pose_of_base(f, "pelvis").pos.tolist(), pose_of_base(f, "robot_base").pos.tolist()
        ([-0.08, 0.0, 0.76], [-0.08, 0.0, 0.0])
    """
    if base == "pelvis":
        return frame.robot.pelvis_w
    if base == "robot_base":
        return make_robot_base(frame.robot.pelvis_w)
    if base == "world":
        return Pose()
    raise ValueError(f"base must be one of {BASES}, got {base!r}")


def api_depth(depth) -> np.ndarray:
    """float32 depth with every non-positive or non-finite value as NaN (their invalid marker).

    Example:
        >>> api_depth(np.array([[0.0, 1.5], [np.inf, -1.0]])).tolist()
        [[nan, 1.5], [nan, nan]]
    """
    d = np.array(depth, dtype=np.float32, copy=True)
    d[~np.isfinite(d) | (d <= 0)] = np.nan
    return d


def to_rgbd_frame(frame, base: str = "pelvis", camera_id: str = "torso_cam", depth=None) -> RGBDFrame:
    """Their ``RGBDFrame`` from our ``PerceptionFrame``: depth 0 -> NaN, intrinsics -0.5 px, ``T_base_cam`` from the
    frame's FK camera pose (``obs.T_world_cam``) and the chosen base. ``depth`` overrides the frame's depth (e.g. mono).

    Raises:
        ValueError: the frame has no RGB image (their contract requires it) or an unknown base.

    Example:
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> f = to_rgbd_frame(PerceptionFrame.synthetic_example(), "world")
        >>> f.rgb.shape, bool(np.isnan(f.depth_m).any()), np.round(f.T_base_cam[:3, 3], 3).tolist()
        ((48, 64, 3), False, [0.0, 0.0, 1.0])
    """
    o = frame.obs
    if o.rgb is None:
        raise ValueError(f"frame {frame.frame_id} has no RGB image; the teammate RGBDFrame requires one")
    T = (pose_of_base(frame, base).inverse() @ o.T_world_cam).matrix()
    return RGBDFrame(rgb=np.ascontiguousarray(o.rgb, dtype=np.uint8), depth_m=api_depth(o.depth if depth is None else depth),
                     intrinsics=intrinsics_from_K(o.K, o.width, o.height), T_base_cam=np.asarray(T, np.float64),
                     stamp=float(o.stamp_s), camera_id=camera_id)


def from_rgbd_frame(f: RGBDFrame, base_pose_world: Pose | None = None, pelvis_w: Pose | None = None,
                    frame_id: str = "hse000", source: str = "hse"):
    """Our ``PerceptionFrame`` from their ``RGBDFrame`` (for running our learned / grounder backends on their frames):
    NaN depth -> 0, intrinsics +0.5 px, ``T_world_cam = base_pose_world @ T_base_cam`` (default: base = world), no
    segmentation ids or ground truth; ``pelvis_w`` defaults to the base pose (their base is the pelvis).

    Example:
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> g = PerceptionFrame.synthetic_example()
        >>> back = from_rgbd_frame(to_rgbd_frame(g, "pelvis"), base_pose_world=g.robot.pelvis_w)
        >>> back.obs.K[0, 2], np.round(back.obs.T_world_cam.pos, 6).tolist(), float(back.obs.depth.max())
        (32.0, [0.0, 0.0, 1.0], 1.0)
    """
    from agentic_humanoids.perception.types import PerceptionFrame, RobotState
    from agentic_humanoids.schemas.scene import SceneObservation

    bw = base_pose_world or Pose()
    T_wc = bw @ Pose.from_matrix(np.asarray(f.T_base_cam, np.float64))
    pel = pelvis_w or bw
    d = np.nan_to_num(np.asarray(f.depth_m, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    obs = SceneObservation(stamp_s=float(f.stamp) if np.isfinite(f.stamp) else 0.0, depth=d,
                           instance_ids=np.zeros(d.shape, np.int32), K=K_from_intrinsics(f.intrinsics),
                           rgb=np.asarray(f.rgb, np.uint8), T_world_cam=T_wc,
                           T_robot_base_cam=make_robot_base(pel).inverse() @ T_wc)
    return PerceptionFrame(obs=obs, robot=RobotState(pel, np.zeros(29)), gt_objects=[], labels={}, source=source,
                           frame_id=frame_id, extra={"camera_id": f.camera_id})


# ----------------------------------------------------------------------------- detections / masks
def mask_uv_api(mask) -> tuple[float, float] | None:
    """Mask centroid in their pixel convention: ``(mean column index, mean row index)``; None for an empty mask.

    Example:
        >>> m = np.zeros((4, 6), bool); m[1:3, 2:4] = True
        >>> mask_uv_api(m)
        (2.5, 1.5)
    """
    rows, cols = np.nonzero(np.asarray(mask, bool))
    if len(rows) == 0:
        return None
    return (float(cols.mean()), float(rows.mean()))


def candidate_to_detection2d(c) -> Detection2D:
    """Their ``Detection2D`` from our ``backends.sensing.Candidate``: ``uv`` = mask centroid (integer-centre pixels;
    box centre if the mask is empty), ``box`` -0.5 px, ``score`` clipped to [0, 1], ``label`` = class name.

    Example:
        >>> from agentic_humanoids.perception.backends.sensing import Candidate
        >>> m = np.zeros((4, 6), bool); m[1:3, 2:4] = True
        >>> d = candidate_to_detection2d(Candidate("mug_1", "mug", "red", m, 0.7, [2.0, 1.0, 4.0, 3.0], "hsv"))
        >>> d.uv, d.box.tolist(), d.score, d.label
        ((2.5, 1.5), [1.5, 0.5, 3.5, 2.5], 0.7, 'mug')
    """
    box = None if c.bbox is None else uv_ours_to_api(np.asarray(c.bbox, np.float64).reshape(2, 2)).reshape(4)
    uv = mask_uv_api(c.mask)
    if uv is None:
        if box is None:
            raise ValueError(f"candidate {c.object_id} has neither mask pixels nor a box")
        uv = (float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2))
    return Detection2D(uv=uv, score=float(np.clip(c.score, 0.0, 1.0)), label=c.class_name, box=box,
                       mask=np.asarray(c.mask, bool))


def detection2d_to_mask(det, shape: tuple[int, int], fallback: str = "box_inner", inner_crop: float = 0.5,
                        disc_radius_px: int = 6) -> tuple[np.ndarray, str]:
    """(H, W) bool mask + provenance of a detection: its ``mask`` if non-empty, else the inner crop of its box
    (``fallback="box_inner"``, like our learned path without SAM), else a disc of ``disc_radius_px`` around ``uv``.

    Example:
        >>> m, kind = detection2d_to_mask(Detection2D((5.0, 4.0), 0.9, box=np.array([1.5, 1.5, 9.5, 7.5])), (10, 12))
        >>> kind, int(m.sum())
        ('box_inner', 12)
        >>> m, kind = detection2d_to_mask(Detection2D((5.0, 4.0), 0.9), (10, 12), disc_radius_px=1)
        >>> kind, int(m.sum()), bool(m[4, 5])
        ('disc', 5, True)
    """
    from agentic_humanoids.perception.backends.sensing import box_inner_mask

    if det.mask is not None:
        m = np.asarray(det.mask, bool)
        if m.shape != tuple(shape):
            raise ValueError(f"detection mask {m.shape} does not match the image {tuple(shape)}")
        if m.any():
            return m, "mask"
    if det.box is not None and fallback == "box_inner":
        b = uv_api_to_ours(np.asarray(det.box, np.float64).reshape(2, 2)).reshape(4)
        return box_inner_mask(tuple(shape), [float(v) for v in b], inner_crop), "box_inner"
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]]
    u, v = det.uv
    return (cols - u) ** 2 + (rows - v) ** 2 <= float(disc_radius_px) ** 2, "disc"


# ----------------------------------------------------------------------------- planes
def table_plane_to_estimate(t, n_considered: int | None = None, stamp: float = float("nan")) -> PlaneEstimate:
    """Their ``PlaneEstimate`` from our ``localize_tabletop.TablePlane`` (same frame): normal up,
    ``offset = -n . centroid``, ``num_inliers = n_points``, ``rmse_m = rms_m``; ``inlier_ratio`` = n_points /
    ``n_considered`` (1.0 if not given).

    Example:
        >>> from agentic_humanoids.perception.localize_tabletop import TablePlane
        >>> p = table_plane_to_estimate(TablePlane(np.array([0.8, 0.0, 0.86]), np.array([0.0, 0.0, 1.0]), 900, 0.001),
        ...                             1000)
        >>> p.offset, p.num_inliers, p.inlier_ratio, p.height_at(0.5, 0.0)
        (-0.86, 900, 0.9, 0.86)
    """
    n = np.asarray(t.normal_w, np.float64)
    n = n / np.linalg.norm(n)
    if n[2] < 0:
        n = -n
    ratio = 1.0 if not n_considered else float(t.n_points) / float(n_considered)
    return PlaneEstimate(normal=n, offset=float(-n @ np.asarray(t.centroid_w, np.float64)), num_inliers=int(t.n_points),
                         inlier_ratio=float(np.clip(ratio, 0.0, 1.0)), rmse_m=float(t.rms_m), stamp=stamp)


def ransac_to_estimate(r, stamp: float = float("nan")) -> PlaneEstimate:
    """Their ``PlaneEstimate`` from a ``plane_ransac.RansacPlane`` (normal flipped to z >= 0).

    Example:
        >>> from agentic_humanoids.perception.plane_ransac import RansacPlane
        >>> r = RansacPlane(np.array([0.0, 0.0, -1.0]), 0.86, np.zeros(3), np.ones(3, bool), 3, 0.5, 0.001, 10)
        >>> p = ransac_to_estimate(r)
        >>> (p.normal + 0.0).tolist(), p.offset, p.inlier_ratio
        ([0.0, 0.0, 1.0], -0.86, 0.5)
    """
    n, off = np.asarray(r.normal, np.float64), float(r.offset)
    if n[2] < 0:
        n, off = -n, -off
    return PlaneEstimate(normal=n, offset=off, num_inliers=int(r.n_inliers), inlier_ratio=float(r.inlier_ratio),
                         rmse_m=float(r.rms_m), stamp=stamp)


# ----------------------------------------------------------------------------- errors / results
def error_to_status(info: ErrorInfo | None) -> TargetStatus:
    """Their ``TargetStatus`` for one of our typed perception errors: too few valid depth pixels, no plane inliers or no
    table points -> ``NO_DEPTH``; anything else (no detection, empty mask) -> ``NOT_FOUND``.

    Example:
        >>> from agentic_humanoids.common.errors import perception_failed
        >>> error_to_status(perception_failed("mug_1: 3 valid pixels < 30", detail={"valid_px": 3})).value
        'no_depth'
        >>> error_to_status(perception_failed("no mug detected (threshold 0.1)", detail={"class": "mug"})).value
        'not_found'
    """
    if info is None:
        return TargetStatus.NOT_FOUND
    d = info.detail or {}
    msg = info.message or ""
    if "valid_px" in d or "no plane inliers" in msg or " points < " in msg:
        return TargetStatus.NO_DEPTH
    return TargetStatus.NOT_FOUND


def adapt_target(raw_base, skill: SkillSpec) -> np.ndarray:
    """``target_base`` = raw point + ``skill.grasp_offset``, z replaced by ``skill.fixed_z`` when set (never clamped).

    Example:
        >>> s = SkillSpec("x", [[0, 1]] * 3, fixed_z=0.2, grasp_offset=[0.0, 0.0, -0.05])
        >>> adapt_target([0.5, 0.1, 0.9], s).tolist()
        [0.5, 0.1, 0.2]
    """
    t = np.asarray(raw_base, np.float64).reshape(3) + skill.grasp_offset
    if skill.fixed_z is not None:
        t[2] = float(skill.fixed_z)
    return t


def make_result(raw_base, skill: SkillSpec, query: str, confidence: float, min_confidence: float,
                detection: Detection2D | None = None, stamp: float = float("nan"), debug: dict | None = None
                ) -> TargetResult:
    """``TargetResult`` with the status rule: confidence below ``min_confidence`` -> ``LOW_CONFIDENCE``; adapted target
    outside ``skill.bounds`` -> ``OUT_OF_DISTRIBUTION`` (still carries ``target_base``); else ``OK``.

    Example:
        >>> s = SkillSpec("button_press", [[0.43, 0.54], [-0.27, -0.04], [0.13, 0.29]])
        >>> make_result([0.45, -0.2, 0.2], s, "button", 1.0, 0.1).status.value
        'ok'
        >>> make_result([1.2, 0.0, 0.3], s, "button", 1.0, 0.1).status.value
        'out_of_distribution'
        >>> make_result([0.45, -0.2, 0.2], s, "button", 0.05, 0.1).status.value
        'low_confidence'
    """
    raw = np.asarray(raw_base, np.float64).reshape(3)
    tgt = adapt_target(raw, skill)
    if confidence < min_confidence:
        status = TargetStatus.LOW_CONFIDENCE
    elif not skill.contains(tgt):
        status = TargetStatus.OUT_OF_DISTRIBUTION
    else:
        status = TargetStatus.OK
    return TargetResult(status=status, skill=skill.name, query=query, target_base=tgt, raw_base=raw,
                        confidence=float(confidence), detection=detection, stamp=stamp, debug=dict(debug or {}))


def scene_graph_to_result(graph, query: str, skill: SkillSpec, T_base_robot_base: Pose | None = None,
                          min_confidence: float = 0.0) -> TargetResult:
    """``TargetResult`` for the first scene-graph object whose id or class is ``query`` (graph = ``robot_base``;
    ``T_base_robot_base`` re-expresses the centroid in another base, e.g. ``pelvis_w.inverse() @ robot_base_w``).
    Scene graphs carry no confidence (taken as 1.0); a missing object -> ``NOT_FOUND``.

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> from agentic_humanoids.perception.backends import make_backend
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> g = make_backend(load_perception_config(["localize.min_pixels=10"]), "oracle").observe(
        ...     PerceptionFrame.synthetic_example())
        >>> s = SkillSpec("any", [[-9, 9]] * 3)
        >>> r = scene_graph_to_result(g, "button", s)
        >>> r.status.value, r.target_base.tolist(), scene_graph_to_result(g, "mug", s).status.value
        ('ok', [1.07, 0.0, 1.0], 'not_found')
    """
    obj = next((o for o in graph.objects if query in (o.object_id, o.class_name)), None)
    if obj is None:
        return TargetResult(status=TargetStatus.NOT_FOUND, skill=skill.name, query=query, stamp=float(graph.stamp_s),
                            debug={"base_frame": "robot_base", "ids": graph.ids()})
    p = np.asarray(obj.centroid, np.float64)
    if T_base_robot_base is not None:
        p = T_base_robot_base.apply(p)
    return make_result(p, skill, query, 1.0, min_confidence, stamp=float(graph.stamp_s),
                       debug={"object_id": obj.object_id, "class_name": obj.class_name, "color_name": obj.color_name})


def result_to_scene_object(result: TargetResult, T_robot_base_base: Pose, object_id: str | None = None,
                           class_name: str | None = None, color_name: str | None = None, use_raw: bool = True):
    """Our ``SceneObject`` (``robot_base``) from a ``TargetResult`` of any locator (e.g. a teammate skill):
    ``T_robot_base_base`` maps their base frame into ``robot_base`` (``robot_base_w.inverse() @ pelvis_w`` for a pelvis
    base). Uses ``raw_base`` (the perceived point) unless ``use_raw=False``; no extents (zeros).

    Raises:
        ValueError: the result carries no point.

    Example:
        >>> r = TargetResult(TargetStatus.OK, "s", "mug", np.array([0.5, 0.0, 0.1]), np.array([0.5, 0.0, 0.1]))
        >>> o = result_to_scene_object(r, Pose([0.0, 0.0, 0.76]))
        >>> o.object_id, o.centroid, o.distance_m
        ('mug_1', [0.5, 0.0, 0.86], 0.5)
    """
    from agentic_humanoids.schemas.scene import SceneObject

    p = result.raw_base if use_raw and result.raw_base is not None else result.target_base
    if p is None:
        raise ValueError(f"result for {result.query!r} has no point (status {result.status.value})")
    c = T_robot_base_base.apply(np.asarray(p, np.float64))
    cls = class_name or (result.debug.get("class_name") if result.debug else None) or result.query
    r = lambda a: [round(float(x), 4) + 0.0 for x in np.asarray(a).reshape(-1)]  # noqa: E731
    return SceneObject(object_id=object_id or f"{cls}_1", class_name=cls, color_name=color_name, centroid=r(c),
                       extents=[0.0, 0.0, 0.0], distance_m=round(float(np.hypot(c[0], c[1])), 4),
                       bearing_deg=round(float(np.degrees(np.arctan2(c[1], c[0]))), 2))
