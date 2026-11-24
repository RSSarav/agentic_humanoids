"""Button placements for a capture run, expressed in the robot_base frame at capture time. Pure python.

Sets (``capture_plan``): ``grid`` (reachable band 0.9-1.3 m, frames ``fNNN``), ``proposal`` (070's proposal grid,
seeded uniform z 1.0-1.5 m / y +-0.4 m, frames ``pNNN``), ``cases`` (069 visibility cases + the 154 three-object scene,
frames ``c_<name>``), and for 068 / C3p: ``calib_stand`` (``sNNN``) and ``calib_yaw`` (``yNNN``, after a waist yaw) =
the same seeded placements in the camera-view frame, and ``press_stance`` (``qNNN``, the orchestrator's press geometry).
Cells of the last three sets carry ``marker: True`` (the C3p fiducial is placed on the wall) and ``waist_yaw_deg``.

Example:
    >>> from agentic_humanoids.perception.config import CaptureConfig
    >>> g = capture_grid(CaptureConfig())
    >>> len(g), g[0]
    (33, {'standoff_m': 1.0, 'lateral_m': -0.3, 'height_m': 0.9, 'yaw_deg': 0.0})
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.frames import Pose, quat_yaw
from agentic_humanoids.frames.transforms import make_robot_base
from agentic_humanoids.perception.config import CaptureConfig


def capture_grid(cfg: CaptureConfig) -> list[dict[str, float]]:
    """Full standoff x lateral x height grid at wall yaw 0 (wall faces the robot), then extra-yaw captures at the
    middle standoff and middle height for every lateral offset.

    Example:
        >>> capture_grid(CaptureConfig(standoffs_m=[1.0], lateral_m=[0.0], heights_m=[1.1], extra_yaw_deg=[20.0]))
        [{'standoff_m': 1.0, 'lateral_m': 0.0, 'height_m': 1.1, 'yaw_deg': 0.0}, {'standoff_m': 1.0, 'lateral_m': 0.0, 'height_m': 1.1, 'yaw_deg': 20.0}]
    """
    out = [
        {"standoff_m": float(s), "lateral_m": float(y), "height_m": float(z), "yaw_deg": 0.0}
        for s in cfg.standoffs_m for y in cfg.lateral_m for z in cfg.heights_m
    ]
    s_mid = cfg.standoffs_m[len(cfg.standoffs_m) // 2]
    z_mid = cfg.heights_m[len(cfg.heights_m) // 2]
    for yaw in cfg.extra_yaw_deg:
        for y in cfg.lateral_m:
            out.append({"standoff_m": float(s_mid), "lateral_m": float(y), "height_m": float(z_mid),
                        "yaw_deg": float(yaw)})
    return out


def view_base(T_world_cam: Pose, pelvis_w: Pose) -> Pose:
    """Camera-view frame: pelvis xy, z = 0, heading = the camera optical axis projected on the ground (= robot_base
    when the waist is straight; turned with the waist otherwise).

    Example:
        >>> from agentic_humanoids.frames import quat_yaw
        >>> from agentic_humanoids.perception.camera import camera_pose_world
        >>> from agentic_humanoids.perception.config import CameraConfig
        >>> q = np.zeros(29); q[12] = 0.5                                   # waist yaw 0.5 rad
        >>> b = view_base(camera_pose_world(Pose([0.1, 0.0, 0.76]), q, CameraConfig()), Pose([0.1, 0.0, 0.76]))
        >>> b.pos.tolist(), round(float(quat_yaw(b.quat)), 4)
        ([0.1, 0.0, 0.0], 0.5)
    """
    from agentic_humanoids.frames import quat_from_yaw

    a = T_world_cam.rotate([0.0, 0.0, 1.0])
    return Pose([pelvis_w.pos[0], pelvis_w.pos[1], 0.0], quat_from_yaw(float(np.arctan2(a[1], a[0]))))


def button_world_placement(pelvis_w: Pose, cell: dict[str, float], base: Pose | None = None) -> tuple[np.ndarray, float]:
    """World face-centre position and wall yaw for one grid cell (wall normal faces the robot heading); ``base`` replaces
    the robot_base frame (e.g. :func:`view_base` for the waist-yaw set).

    Example:
        >>> from agentic_humanoids.frames import quat_from_yaw
        >>> p, yaw = button_world_placement(Pose([0.1, 0.0, 0.76], quat_from_yaw(0.0)),
        ...     {"standoff_m": 1.0, "lateral_m": 0.2, "height_m": 1.1, "yaw_deg": 0.0})
        >>> np.round(p, 3).tolist(), round(yaw, 3)
        ([1.1, 0.2, 1.1], 0.0)
    """
    rb = base if base is not None else make_robot_base(pelvis_w)
    p = rb.apply([cell["standoff_m"], cell["lateral_m"], 0.0])
    p[2] = cell["height_m"]
    yaw = float(quat_yaw(rb.quat)) + np.radians(cell["yaw_deg"])
    return np.asarray(p, dtype=np.float64), float(yaw)


def proposal_cells(cfg: CaptureConfig) -> list[dict[str, float]]:
    """``cfg.proposal_n`` seeded uniform placements on the proposal grid (wall facing the robot).

    Example:
        >>> c = proposal_cells(CaptureConfig(proposal_n=2))
        >>> len(c), sorted(c[0]), 1.0 <= c[0]["height_m"] <= 1.5
        (2, ['height_m', 'lateral_m', 'standoff_m', 'yaw_deg'], True)
    """
    rng = np.random.default_rng(cfg.proposal_seed)
    out = []
    for _ in range(cfg.proposal_n):
        s, y, z = (float(rng.uniform(*r)) for r in (cfg.proposal_standoff_m, cfg.proposal_lateral_m,
                                                     cfg.proposal_height_m))
        out.append({"standoff_m": round(s, 4), "lateral_m": round(y, 4), "height_m": round(z, 4), "yaw_deg": 0.0})
    return out


def calib_cells(cfg: CaptureConfig) -> list[dict]:
    """068 sets: ``calib.n`` seeded placements in the camera-view frame, captured standing (``sNNN``, waist 0) and
    after the waist yaw (``yNNN``, same placements); every cell places the C3p marker.

    Example:
        >>> c = calib_cells(CaptureConfig())
        >>> len(c), c[0]["id"], c[10]["id"], c[10]["waist_yaw_deg"], c[0]["frame"], c[0]["standoff_m"] == c[10]["standoff_m"]
        (20, 's000', 'y000', 30.0, 'view', True)
    """
    k = cfg.calib
    rng = np.random.default_rng(k.seed)
    cells = []
    for _ in range(k.n):
        s, y, z, w = (float(rng.uniform(*r)) for r in (k.standoff_m, k.lateral_m, k.height_m, k.wall_yaw_deg))
        cells.append({"standoff_m": round(s, 4), "lateral_m": round(y, 4), "height_m": round(z, 4),
                      "yaw_deg": round(w, 2)})
    out = []
    for prefix, name, wy in (("s", "calib_stand", 0.0), ("y", "calib_yaw", float(k.waist_yaw_deg))):
        out += [{"id": f"{prefix}{i:03d}", "set": name, "frame": "view", "waist_yaw_deg": wy, "marker": True, **c}
                for i, c in enumerate(cells)]
    return out


def press_stance_cells(cfg: CaptureConfig) -> list[dict]:
    """C3p press-stance set ``qNNN``: seeded button positions around the orchestrator's press standoff (robot_base),
    wall facing the robot, marker on the wall.

    Example:
        >>> c = press_stance_cells(CaptureConfig())
        >>> len(c), c[0]["id"], 0.40 <= c[0]["standoff_m"] <= 0.46, c[0]["marker"]
        (10, 'q000', True, True)
    """
    k = cfg.press_stance
    rng = np.random.default_rng(k.seed)
    out = []
    for i in range(k.n):
        x, y, z = (float(rng.uniform(*r)) for r in (k.x_m, k.y_m, k.height_m))
        out.append({"id": f"q{i:03d}", "set": "press_stance", "frame": "robot_base", "waist_yaw_deg": 0.0,
                    "marker": True, "standoff_m": round(x, 4), "lateral_m": round(y, 4), "height_m": round(z, 4),
                    "yaw_deg": 0.0})
    return out


def capture_plan(cfg: CaptureConfig) -> list[dict]:
    """Every capture of a run, in order: grid (``f``), proposal (``p``), cases (``c_``), calib_stand (``s``),
    press_stance (``q``), calib_yaw (``y``; last, so the waist turns once); each cell has ``id`` and ``set``.

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> plan = capture_plan(load_perception_config().capture)
        >>> len(plan), plan[0]["id"], plan[33]["id"], plan[67]["id"], plan[68]["id"], plan[78]["id"], plan[-1]["id"]
        (98, 'f000', 'p000', 'c_three_objects', 's000', 'q000', 'y009')
    """
    plan = [{"id": f"f{i:03d}", "set": "grid", **c} for i, c in enumerate(capture_grid(cfg))]
    plan += [{"id": f"p{i:03d}", "set": "proposal", **c} for i, c in enumerate(proposal_cells(cfg))]
    plan += [{"id": f"c_{c.name}", "set": "cases", "case": c.name, **c.model_dump(exclude={"name"})} for c in cfg.cases]
    cal = calib_cells(cfg)
    plan += [c for c in cal if c["set"] == "calib_stand"] + press_stance_cells(cfg)
    plan += [c for c in cal if c["set"] == "calib_yaw"]
    return plan


def lateral_for_image_u(T_world_cam: Pose, K, robot_base_w: Pose, standoff_m: float, height_m: float,
                        u: float) -> float:
    """robot_base lateral offset y such that the wall point (standoff, y, height) projects to image column ``u``.

    Example:
        >>> from agentic_humanoids.perception.camera import LINK_FROM_CV
        >>> T = Pose([0.0, 0.0, 1.1]) @ Pose.from_rotation(LINK_FROM_CV)          # level camera looking along +x
        >>> K = np.array([[615.0, 0, 320.0], [0, 615.0, 240.0], [0, 0, 1.0]])
        >>> round(lateral_for_image_u(T, K, Pose(), 1.0, 1.1, 0.0), 4)            # left image border at 1 m
        0.5203
    """
    K = np.asarray(K, float)
    T_cw = T_world_cam.inverse()

    def col(y: float) -> float:
        p = T_cw.apply(robot_base_w.apply([standoff_m, y, 0.0]) + np.array([0.0, 0.0, height_m]))
        return float(K[0, 0] * p[0] / p[2] + K[0, 2])

    lo, hi = -3.0, 3.0  # +y (left) -> smaller u
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if col(mid) > u:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def occluder_face_center(face_w, cam_pos_w, heading_yaw: float, gap_m: float, half_width_m: float) -> np.ndarray:
    """World face centre of an occluder ``gap_m`` in front of a button (along the robot heading) whose -y edge passes
    through the camera ray of the button centre, so it hides about half of the cap.

    Example:
        >>> occluder_face_center([1.0, 0.0, 1.1], [0.0, 0.0, 1.1], 0.0, 0.25, 0.04).round(4).tolist()
        [0.75, 0.04, 1.1]
    """
    face, cam = np.asarray(face_w, float), np.asarray(cam_pos_w, float)
    fwd = np.array([np.cos(heading_yaw), np.sin(heading_yaw), 0.0])
    left = np.array([-np.sin(heading_yaw), np.cos(heading_yaw), 0.0])
    ray = cam - face
    q = face + ray * (gap_m / max(abs(float(np.dot(ray, fwd))), 1e-6))
    return q + half_width_m * left
