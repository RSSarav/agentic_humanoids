"""Perception-estimated pelvis pose for the C3p ablation (re-ground on a perceived pelvis instead of the simulator's).

The torso camera sees a **landmark with a known world pose**: a flat fiducial on the button wall (``marker_1``, placed by
``marker_landmark`` at a fixed wall-frame offset from the button; it stays in view at the orchestrator's press stance,
where the button itself is outside the 55 deg field of view) or the button cap face (``button_1``). A sensing backend
(``oracle`` | ``hybrid`` | ``learned``) localizes the landmark's face centre ``p`` and face normal ``n``; both are taken
back to the CAMERA frame (the simulator pelvis used by the backend's world chain cancels out), then

    T_pelvis_cam = FK_waist(q) * mount                 (proprioception + camera calibration, 068)
    R_rp         = pelvis IMU orientation with its yaw removed    (gravity: roll/pitch; ``pelvis_estimator.gravity``)
    yaw          = heading(n_world) - heading(R_rp T_pelvis_cam n_cam)     (the face normal fixes the heading)
    pelvis_pos   = p_world - Rz(yaw) R_rp T_pelvis_cam p_cam               (the face centre fixes the position)

so yaw and xyz come from vision, roll/pitch from the IMU (the simulator's pelvis orientation stands in for a real IMU's
gravity estimate). Errors are typed: no landmark with enough pixels -> ``PERCEPTION_FAILED``.

Orchestrator use (C3p, ``regrounding.pose_source=perception``): ``make_pelvis_pose_provider(...)`` returns the
``() -> Pose`` callable that ``OrchestratorRuntime.perception_pose`` expects (call signature in
``internal/Docs/memory/orchestrator.md``, Requests).

Example (synthetic exact RGB-D: robot at (0.1, -0.05) heading 10 deg, waist yaw 0.2 rad, marker 1.25 m ahead):
    >>> from agentic_humanoids.perception.config import load_perception_config
    >>> cfg = load_perception_config()
    >>> f, lms = synthetic_wall_frame(cfg, Pose([0.1, -0.05, 0.76], quat_from_yaw(np.radians(10))), waist_yaw=0.2)
    >>> est = estimate_pelvis_pose(f, lms, cfg, "oracle")
    >>> err = pelvis_errors(est, f)
    >>> est.landmark, err["pos_err_mm"] < 1.0, err["yaw_err_deg"] < 0.05
    ('marker_1', True, True)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from agentic_humanoids.common.errors import AHError, invalid_request, perception_failed
from agentic_humanoids.frames import Pose, mat_to_quat, quat_angle, quat_from_yaw, quat_to_mat, quat_yaw
from agentic_humanoids.perception.camera import mount_pose_in_link
from agentic_humanoids.perception.config import CameraConfig, PerceptionConfig
from agentic_humanoids.perception.kinematics import torso_in_pelvis_from_q
from agentic_humanoids.perception.types import PerceptionFrame


@dataclass
class Landmark:
    """A planar landmark with a known world pose: ``position_w`` = centre of the face the camera sees, ``normal_w`` =
    its outward unit normal (toward the robot). ``prop_pose_w`` (markers only) = where the fiducial box centre goes.

    Example:
        >>> Landmark("button_1", np.array([1.0, 0.0, 1.1]), np.array([-1.0, 0.0, 0.0])).object_id
        'button_1'
    """

    object_id: str
    position_w: np.ndarray
    normal_w: np.ndarray
    prop_pose_w: Pose | None = None


@dataclass
class PelvisEstimate:
    """Result of :func:`estimate_pelvis_pose` (``pelvis_w`` env-local world, wxyz).

    Example:
        >>> PelvisEstimate(Pose([0, 0, 0.76]), "marker_1", 900).to_dict()["landmark"]
        'marker_1'
    """

    pelvis_w: Pose
    landmark: str
    n_points: int
    tried: dict[str, str] = field(default_factory=dict)
    backend: str = ""
    p_cam: list[float] | None = None
    n_cam: list[float] | None = None

    def to_dict(self) -> dict:
        """JSON-friendly dict.

        Example:
            >>> sorted(PelvisEstimate(Pose(), "button_1", 10).to_dict())
            ['backend', 'landmark', 'n_cam', 'n_points', 'p_cam', 'pelvis_w', 'tried']
        """
        return {"pelvis_w": self.pelvis_w.to_dict(), "landmark": self.landmark, "n_points": self.n_points,
                "tried": self.tried, "backend": self.backend, "p_cam": self.p_cam, "n_cam": self.n_cam}


def button_landmark(face_w, wall_yaw: float, object_id: str = "button_1") -> Landmark:
    """The button cap rest face as a landmark (outward normal = ``-(cos yaw, sin yaw, 0)``).

    Example:
        >>> (button_landmark([1.0, 0.0, 1.1], 0.0).normal_w + 0.0).tolist()
        [-1.0, 0.0, 0.0]
    """
    return Landmark(object_id, np.asarray(face_w, float), -np.array([np.cos(wall_yaw), np.sin(wall_yaw), 0.0]))


def marker_landmark(button_face_w, wall_yaw: float, cfg: PerceptionConfig, protrusion_m: float | None = None, *,
                    lateral_m: float | None = None, height_m: float | None = None) -> Landmark:
    """Fiducial pose for a button at ``button_face_w`` (rest-face centre) on a wall of yaw ``wall_yaw``: flat on the wall
    front face (``protrusion_m`` behind the cap face; default from ``configs/scenes/button.yaml``), ``marker.lateral_m``
    along the wall's +y, centre at world height ``marker.height_m``. ``lateral_m`` / ``height_m`` override the configured
    offset (:func:`marker_offset_for_view` picks one that stays in the camera's view).

    Example:
        >>> lm = marker_landmark([1.0, -0.2, 1.0], 0.0, load_perception_config(), protrusion_m=0.015)
        >>> np.round(lm.position_w, 4).tolist(), (lm.normal_w + 0.0).tolist(), np.round(lm.prop_pose_w.pos, 4).tolist()
        ([1.013, 0.0, 1.2], [-1.0, 0.0, 0.0], [1.014, 0.0, 1.2])
        >>> np.round(marker_landmark([1.0, 0.2, 1.0], 0.0, load_perception_config(), 0.015, lateral_m=-0.2).position_w, 4).tolist()
        [1.013, 0.0, 1.2]
    """
    if protrusion_m is None:
        from agentic_humanoids.sim.config import ButtonSceneConfig

        protrusion_m = float(ButtonSceneConfig.from_yaml().button.protrusion_m)
    mk = cfg.pelvis_estimator.marker
    thick = float(cfg.objects[mk.object_id].extents[0])
    d = np.array([np.cos(wall_yaw), np.sin(wall_yaw), 0.0])     # press direction (into the wall)
    left = np.array([-np.sin(wall_yaw), np.cos(wall_yaw), 0.0])  # wall +y
    lat = float(mk.lateral_m if lateral_m is None else lateral_m)
    wall = np.asarray(button_face_w, float) + protrusion_m * d + lat * left
    wall[2] = float(mk.height_m if height_m is None else height_m)
    return Landmark(mk.object_id, wall - thick * d, -d, Pose(wall - 0.5 * thick * d, quat_from_yaw(wall_yaw)))


def marker_offset_for_view(button_face_w, wall_yaw: float, stance: Pose, cfg: PerceptionConfig, *, alt_dz_m: float = 0.10,
                           clearance_m: float = 0.02) -> dict:
    """Where on the wall to put the C3p fiducial so the torso camera sees it from ``stance`` (the robot's
    ``robot_base`` pose, or its pelvis: only xy + yaw are used).

    The configured placement (``marker.lateral_m`` = 0.20 m to the wall's +y, the robot's left, at ``marker.height_m``)
    puts the fiducial in the image centre when the button is on the robot's right (the right-hand press stance). For a
    button on the robot's left it lands 0.40 m to the left, outside the 55 deg field of view. Candidates, in this order:
    ``(+lateral, height)``, ``(-lateral, height)``, ``(0, height)``, ``(0, height + alt_dz_m)``, ``(0, height - alt_dz_m)``;
    a candidate whose square comes closer than ``clearance_m`` to the button cap (radius 0.04 m) is dropped; the
    remaining one whose centre is closest to the robot's forward axis (``|y|`` in the stance frame, plus the height
    change) wins (ties keep the earlier candidate). Equivalent to a row of fiducials on the wall of which the camera uses
    the one in view.

    Returns ``{"lateral_m", "height_m", "y_stance_m", "candidate"}``.

    Example:
        >>> cfg = load_perception_config()
        >>> [marker_offset_for_view([0.45, y, 1.0], 0.0, Pose(), cfg)["lateral_m"] for y in (-0.2, 0.2)]   # right / left button
        [0.2, -0.2]
        >>> o = marker_offset_for_view([0.45, 0.0, 1.0], 0.0, Pose(), cfg); o["lateral_m"], o["height_m"]   # centre button, low
        (0.0, 1.2)
        >>> o = marker_offset_for_view([0.45, 0.0, 1.1], 0.0, Pose(), cfg); o["lateral_m"], o["height_m"]   # centre, at 1.1 m
        (0.0, 1.3)
    """
    mk = cfg.pelvis_estimator.marker
    half = 0.5 * float(cfg.objects[mk.object_id].extents[1])
    lat0, h0 = float(mk.lateral_m), float(mk.height_m)
    cands = [(lat0, h0), (-lat0, h0), (0.0, h0), (0.0, h0 + alt_dz_m), (0.0, h0 - alt_dz_m)]
    face = np.asarray(button_face_w, float)
    left = np.array([-np.sin(wall_yaw), np.cos(wall_yaw), 0.0])
    yaw_s = float(quat_yaw(stance.quat))
    best = None
    for i, (lat, h) in enumerate(cands):
        # square (half side ``half``) at wall offset (lat, h - z_button) vs the cap disc (radius 0.04): box-circle distance
        dx, dz = abs(lat), abs(h - float(face[2]))
        gap = float(np.hypot(max(dx - half, 0.0), max(dz - half, 0.0))) - 0.04
        if gap < clearance_m:
            continue
        c = face + lat * left
        rel = c[:2] - np.asarray(stance.pos, float)[:2]
        y_s = float(-np.sin(yaw_s) * rel[0] + np.cos(yaw_s) * rel[1])
        cost = abs(y_s) + abs(h - h0)
        if best is None or cost < best[0] - 1e-9:
            best = (cost, i, lat, h, y_s)
    if best is None:  # nothing clears the cap: keep the configured placement
        return {"lateral_m": lat0, "height_m": h0, "y_stance_m": None, "candidate": 0}
    _, i, lat, h, y_s = best
    return {"lateral_m": round(lat, 4) + 0.0, "height_m": round(h, 4), "y_stance_m": round(y_s, 4), "candidate": i}


def button_landmarks(button_face_w, wall_yaw: float, cfg: PerceptionConfig, protrusion_m: float | None = None, *,
                     lateral_m: float | None = None, height_m: float | None = None) -> list[Landmark]:
    """``[marker, button]`` landmarks of a button scene (the configured ``pelvis_estimator.landmarks`` order);
    ``lateral_m`` / ``height_m``: marker offset override (see :func:`marker_landmark`).

    Example:
        >>> [l.object_id for l in button_landmarks([1.0, 0, 1.0], 0.0, load_perception_config(), 0.015)]
        ['marker_1', 'button_1']
    """
    by_id = {"button_1": button_landmark(button_face_w, wall_yaw)}
    by_id[cfg.pelvis_estimator.marker.object_id] = marker_landmark(button_face_w, wall_yaw, cfg, protrusion_m,
                                                                   lateral_m=lateral_m, height_m=height_m)
    return [by_id[k] for k in cfg.pelvis_estimator.landmarks if k in by_id]


def pelvis_from_landmark(p_cam, n_cam, landmark: Landmark, q29, cam: CameraConfig, gravity_quat=None) -> Pose:
    """Pelvis pose from one landmark measurement in the camera frame (module doc equations).

    ``gravity_quat`` = pelvis orientation from the IMU (only its roll/pitch are used); None = level pelvis.

    Example:
        >>> from agentic_humanoids.perception.camera import camera_pose_world
        >>> true = Pose([0.2, 0.1, 0.76], quat_from_yaw(0.3)); q = np.zeros(29); cam = CameraConfig()
        >>> T_wc = camera_pose_world(true, q, cam); lm = Landmark("m", np.array([1.5, 0.5, 1.2]), np.array([-1.0, 0, 0]))
        >>> T_cw = T_wc.inverse()
        >>> est = pelvis_from_landmark(T_cw.apply(lm.position_w), T_cw.rotate(lm.normal_w), lm, q, cam, true.quat)
        >>> np.round(est.pos, 6).tolist(), round(float(quat_yaw(est.quat)), 6)
        ([0.2, 0.1, 0.76], 0.3)
    """
    T_pc = torso_in_pelvis_from_q(q29) @ mount_pose_in_link(cam)
    p_p = T_pc.apply(np.asarray(p_cam, float))
    n_p = T_pc.rotate(np.asarray(n_cam, float))
    if gravity_quat is None:
        R_rp = np.eye(3)
    else:
        R = quat_to_mat(np.asarray(gravity_quat, float))
        R_rp = quat_to_mat(quat_from_yaw(-float(quat_yaw(gravity_quat)))) @ R
    n_l = R_rp @ n_p
    nw = np.asarray(landmark.normal_w, float)
    if np.hypot(n_l[0], n_l[1]) < 1e-6 or np.hypot(nw[0], nw[1]) < 1e-6:
        raise AHError(perception_failed(f"{landmark.object_id}: horizontal landmark normal needed for the heading",
                                        stage="perception", detail={"object_id": landmark.object_id}))
    yaw = float(np.arctan2(nw[1], nw[0]) - np.arctan2(n_l[1], n_l[0]))
    R_est = quat_to_mat(quat_from_yaw(yaw)) @ R_rp
    return Pose(np.asarray(landmark.position_w, float) - R_est @ p_p, mat_to_quat(R_est))


def _make(cfg: PerceptionConfig, backend):
    from agentic_humanoids.perception.backends import make_backend
    from agentic_humanoids.perception.backends.sensing import SensingBackend

    b = make_backend(cfg, backend) if backend is None or isinstance(backend, str) else backend
    if not isinstance(b, SensingBackend):
        raise AHError(invalid_request(f"pelvis estimation needs a sensing backend (oracle/hybrid/learned), got "
                                      f"{getattr(b, 'name', backend)!r}", stage="perception"))
    return b


def estimate_pelvis_pose(frame: PerceptionFrame, landmarks: list[Landmark], cfg: PerceptionConfig,
                         backend=None) -> PelvisEstimate:
    """Estimate the pelvis pose from the best visible landmark (most face-inlier pixels, at least
    ``pelvis_estimator.min_pixels``, fully visible: not cut by the image border and ``visible_fraction`` >=
    ``localize.min_visible_fraction`` (a partial face biases the centre), measured normal within ``max_normal_tilt_deg``
    of the landmark's tilt).

    ``backend``: name or instance (default ``cfg.backend``; ``gt`` is rejected). Uses ``frame.robot.q`` (waist FK) and,
    with ``gravity: imu``, the roll/pitch of ``frame.robot.pelvis_w``.

    Raises:
        AHError: ``PERCEPTION_FAILED`` (no usable landmark; ``detail.tried`` says why per landmark), ``INVALID_REQUEST``.

    Example:
        >>> cfg = load_perception_config()
        >>> f, lms = synthetic_wall_frame(cfg, Pose([0.0, 0.0, 0.76]), marker=False)     # only the button is there
        >>> e = estimate_pelvis_pose(f, lms, cfg, "oracle"); e.landmark, e.tried["marker_1"]
        ('button_1', 'not seen')
    """
    b = _make(cfg, backend)
    pe = cfg.pelvis_estimator
    T_cw = frame.obs.T_world_cam.inverse()
    tried: dict[str, str] = {}
    best = None
    for lm in landmarks:
        meta = cfg.meta_for(lm.object_id)
        query = meta.class_name if meta is not None else None
        try:
            r = b.observe_detailed(frame, query=query)
        except AHError as exc:
            tried[lm.object_id] = f"backend error: {exc.info.message}"
            continue
        est = r.objects.get(lm.object_id) or next(
            (o for o in r.objects.values() if query and o["class_name"] == query), None)
        if est is None or est.get("normal_w") is None:
            tried[lm.object_id] = "not seen"
            continue
        if est["n_inliers"] < pe.min_pixels:
            tried[lm.object_id] = f"{est['n_inliers']} px < {pe.min_pixels}"
            continue
        if est.get("truncated") or est.get("visible_fraction", 1.0) < cfg.localize.min_visible_fraction:
            tried[lm.object_id] = (f"partly visible (visible_fraction {est.get('visible_fraction', 1.0):.2f}, "
                                   f"cut by the image border: {bool(est.get('truncated'))})")
            continue
        n_w_meas = np.asarray(est["normal_w"], float)
        tilt = lambda v: float(np.degrees(np.arcsin(np.clip(v[2] / np.linalg.norm(v), -1, 1))))  # noqa: E731
        if abs(tilt(n_w_meas) - tilt(lm.normal_w)) > pe.max_normal_tilt_deg:
            tried[lm.object_id] = f"normal tilt {tilt(n_w_meas):.1f} deg"
            continue
        tried[lm.object_id] = f"ok ({est['n_inliers']} px)"
        cand = (est["n_inliers"], lm, T_cw.apply(np.asarray(est["position_w"], float)), T_cw.rotate(n_w_meas))
        if best is None or cand[0] > best[0]:
            best = cand
    if best is None:
        raise AHError(perception_failed("pelvis estimate: no landmark usable", stage="perception",
                                        detail={"tried": tried, "kind": "pelvis_landmark"}))
    n_px, lm, p_c, n_c = best
    grav = frame.robot.pelvis_w.quat if pe.gravity == "imu" else None
    pose = pelvis_from_landmark(p_c, n_c, lm, frame.robot.q, cfg.camera, grav)
    return PelvisEstimate(pose, lm.object_id, int(n_px), tried, b.name, [round(float(v), 6) for v in p_c],
                          [round(float(v), 6) for v in n_c])


def pelvis_errors(est: PelvisEstimate, frame: PerceptionFrame, target_w=None) -> dict:
    """Estimate vs the simulator pelvis: 3D / xy / z position error (mm), yaw and full rotation error (deg), and, for a
    target point (default: the first GT object), the error of that target expressed in the (yaw-only) pelvis frame -
    the quantity a C3p plan inherits.

    Example:
        >>> f = PerceptionFrame.synthetic_example()
        >>> e = pelvis_errors(PelvisEstimate(Pose([-0.07, 0.0, 0.76]), "button_1", 50), f)
        >>> e["pos_err_mm"], e["xy_err_mm"], e["yaw_err_deg"], e["target_in_pelvis_err_mm"]
        (10.0, 10.0, 0.0, 10.0)
    """
    true = frame.robot.pelvis_w
    p = est.pelvis_w
    yaw_err = float(np.degrees(np.angle(np.exp(1j * (quat_yaw(p.quat) - quat_yaw(true.quat))))))
    out = {"pos_err_mm": round(1000.0 * float(np.linalg.norm(p.pos - true.pos)), 3),
           "xy_err_mm": round(1000.0 * float(np.linalg.norm(p.pos[:2] - true.pos[:2])), 3),
           "z_err_mm": round(1000.0 * float(p.pos[2] - true.pos[2]), 3),
           "yaw_err_deg": round(abs(yaw_err), 4),
           "rot_err_deg": round(float(np.degrees(quat_angle(p.quat, true.quat))), 4)}
    if target_w is None and frame.gt_objects:
        target_w = frame.gt_objects[0].position_w
    if target_w is not None:
        lvl = lambda q: Pose(q.pos, quat_from_yaw(float(quat_yaw(q.quat))))  # noqa: E731  (orchestrator plan_frame)
        t = np.asarray(target_w, float)
        d = lvl(p).inverse().apply(t) - lvl(true).inverse().apply(t)
        out["target_in_pelvis_err_mm"] = round(1000.0 * float(np.linalg.norm(d)), 3)
    return out


def make_pelvis_pose_provider(frame_source: Callable[[], PerceptionFrame],
                              landmark_source: Callable[[], list[Landmark]] | list[Landmark],
                              cfg: PerceptionConfig | None = None, backend: str | None = None,
                              on_estimate: Callable | None = None) -> Callable[[], Pose]:
    """The ``() -> Pose`` callable for ``OrchestratorRuntime.perception_pose`` (C3p).

    Each call grabs a frame (``frame_source()``, e.g. ``LiveTorsoCamera(tracker, cfg).grab``), gets the known landmarks
    (``landmark_source()``, e.g. ``lambda: button_landmarks(face_w, yaw, cfg)``) and returns the estimated pelvis pose
    (env-local world, wxyz). ``provider.last`` keeps the last :class:`PelvisEstimate`; ``on_estimate(est, frame)`` is
    called after each estimate (logging). Raises ``AHError(PERCEPTION_FAILED)`` when no landmark is usable.

    Example:
        >>> cfg = load_perception_config()
        >>> f, lms = synthetic_wall_frame(cfg, Pose([0.3, 0.0, 0.76]))
        >>> prov = make_pelvis_pose_provider(lambda: f, lms, cfg, "oracle")
        >>> (np.round(prov().pos, 3) + 0.0).tolist(), prov.last.landmark
        ([0.3, 0.0, 0.76], 'marker_1')
    """
    from agentic_humanoids.perception.config import load_perception_config as _load

    cfg = cfg or _load()
    b = _make(cfg, backend or cfg.backend)

    def provider() -> Pose:
        frame = frame_source()
        lms = landmark_source() if callable(landmark_source) else list(landmark_source)
        est = estimate_pelvis_pose(frame, lms, cfg, b)
        provider.last = est  # type: ignore[attr-defined]
        if on_estimate is not None:
            on_estimate(est, frame)
        return est.pelvis_w

    provider.last = None  # type: ignore[attr-defined]
    return provider


# ----------------------------------------------------------------------------- synthetic frames (tests / doctests)
def synthetic_wall_frame(cfg: PerceptionConfig, pelvis_w: Pose, waist_yaw: float = 0.0, standoff_m: float = 1.25,
                         button_y: float = -0.2, button_z: float = 1.0, wall_yaw: float | None = None,
                         marker: bool = True) -> tuple[PerceptionFrame, list[Landmark]]:
    """Exact synthetic frame of a button wall (cap + optional marker) ``standoff_m`` ahead of the camera heading, plus
    the scene's landmarks (``button_landmarks``). Joints are zero except the waist yaw.

    Example:
        >>> f, lms = synthetic_wall_frame(load_perception_config(), Pose([0.0, 0.0, 0.76]))
        >>> sorted(f.labels.values()), [l.object_id for l in lms]
        (['button_1', 'marker_1', 'wall_1'], ['marker_1', 'button_1'])
    """
    from agentic_humanoids.perception.kinematics import WAIST_IDX
    from agentic_humanoids.perception.synthetic import Prim, synthetic_frame
    from agentic_humanoids.perception.types import GTObject

    q = np.zeros(29)
    q[WAIST_IDX[0]] = waist_yaw
    head = float(quat_yaw(pelvis_w.quat)) + waist_yaw
    wy = head if wall_yaw is None else wall_yaw
    d = np.array([np.cos(head), np.sin(head), 0.0])
    left = np.array([-np.sin(head), np.cos(head), 0.0])
    face = np.array([pelvis_w.pos[0], pelvis_w.pos[1], 0.0]) + standoff_m * d + button_y * left
    face[2] = button_z
    prot = 0.015
    dw = np.array([np.cos(wy), np.sin(wy), 0.0])
    qw = quat_from_yaw(wy)
    prims = [Prim("button_1", "cylinder", Pose(face + dw * prot / 2, qw) @ Pose(quat=[np.cos(np.pi / 4), 0,
                                                                                     np.sin(np.pi / 4), 0]),
                  (0.04, prot), (217, 40, 30)),
             Prim("wall_1", "box", Pose(face + dw * (prot + 0.05), qw), (0.1, 1.6, 3.0), (215, 215, 212))]
    lms = button_landmarks(face, wy, cfg, prot)
    if marker:
        mk = next(lm for lm in lms if lm.object_id == cfg.pelvis_estimator.marker.object_id)
        prims.insert(1, Prim(mk.object_id, "box", mk.prop_pose_w, tuple(cfg.objects[mk.object_id].extents),
                             (242, 204, 13)))
    gt = [GTObject(object_id="button_1", class_name="button", color_name="red", position_w=face.tolist(),
                   normal_w=(-dw).tolist())]
    return synthetic_frame(prims, pelvis_w, q, cfg, gt, "syn_wall"), lms


def load_perception_config(overrides: list[str] | None = None) -> PerceptionConfig:
    """Re-export of ``perception.config.load_perception_config`` (doctest convenience).

    Example:
        >>> load_perception_config().pelvis_estimator.marker.object_id
        'marker_1'
    """
    from agentic_humanoids.perception.config import load_perception_config as _load

    return _load(overrides)
