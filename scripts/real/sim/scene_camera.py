"""Scene camera of the sim robot: a smooth tracking three-quarter view of the robot and the objects it works on.

The UI's "Scene camera (sim)" panel shows what the head camera cannot: the whole robot, the box, the hands at the box.
``sim_robot.py --scene-cam-port P`` renders it in its own process (never in the physics loop: see the head camera's
measured stall in ``sim_robot.py``) and serves it with the ``rs_stream_server.py`` protocol (colour JPEG, empty depth).

Framing (all numbers in ``configs/real/sim_robot.yaml`` ``scene_camera``):

* the **focus** is the pelvis, pulled ``box_weight`` of the way towards the nearest focus body (``focus_bodies``, the
  box) when it is within ``max_sep_m``; the camera looks at the focus at height ``lookat_z_m``;
* the camera stands ``side_deg`` off the robot-to-box line (negative: the robot's right, the grasping hand's side), at
  a fixed height ``height_m``, ``distance_base_m + distance_per_sep * separation`` away horizontally (clipped);
* focus, distance and azimuth follow with a first-order lag of ``smooth_s`` seconds of SIM time (a jump larger than
  ``snap_m``, e.g. a reset, re-frames at once). Turning in place does not move the camera (the robot-to-box line is
  unchanged), so a search turn reads as the robot turning.

Pure numpy (no MuJoCo here): :class:`TrackingCamera` turns poses into MuJoCo free-camera parameters.

Example:
    >>> cfg = SceneCamConfig(smooth_s=0.0)
    >>> cam = TrackingCamera(cfg)
    >>> v = cam.update(t=0.0, pelvis_xy=(0.0, 0.0), yaw=0.0, targets=[(1.0, 0.0, 0.1)])
    >>> [round(x, 2) for x in v.lookat], round(v.distance, 2), round(v.azimuth, 1), round(v.elevation, 1)
    ([0.4, 0.0, 0.55], 3.32, 120.0, -21.2)
    >>> [round(x, 2) for x in v.position]
    [1.95, -2.68, 1.75]
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Sequence

import numpy as np

__all__ = ["SceneCamConfig", "CameraView", "TrackingCamera", "load_scene_cam_config"]


@dataclass
class SceneCamConfig:
    """``configs/real/sim_robot.yaml`` ``scene_camera`` (defaults: the values in that file).

    Example:
        >>> c = SceneCamConfig(); (c.width, c.height, c.hz), c.side_deg
        ((960, 540, 12.0), -60.0)
    """

    width: int = 960
    height: int = 540
    hz: float = 12.0
    jpeg_quality: int = 80
    fovy_deg: float = 45.0
    height_m: float = 1.75
    lookat_z_m: float = 0.55
    side_deg: float = -60.0
    distance_base_m: float = 2.3
    distance_per_sep: float = 0.8
    distance_min_m: float = 2.0
    distance_max_m: float = 5.5
    box_weight: float = 0.4
    max_sep_m: float = 6.0
    min_sep_for_bearing_m: float = 0.35
    smooth_s: float = 1.2
    snap_m: float = 1.5
    focus_bodies: list[str] = field(default_factory=lambda: ["box"])
    label: bool = True

    def __post_init__(self) -> None:
        if self.width < 16 or self.height < 16 or not (0.0 < self.hz <= 60.0) or not (1 <= self.jpeg_quality <= 100):
            raise ValueError(f"scene_camera: bad image settings {self.width}x{self.height} @ {self.hz} Hz q{self.jpeg_quality}")
        if not (5.0 <= self.fovy_deg <= 120.0) or self.height_m <= self.lookat_z_m:
            raise ValueError("scene_camera: fovy_deg in [5, 120] and height_m > lookat_z_m")
        if not (0.0 < self.distance_min_m <= self.distance_max_m) or not (0.0 <= self.box_weight <= 1.0) or self.smooth_s < 0:
            raise ValueError("scene_camera: 0 < distance_min_m <= distance_max_m, box_weight in [0, 1], smooth_s >= 0")


def load_scene_cam_config(path: str | Path | None) -> SceneCamConfig:
    """The ``scene_camera`` block of a YAML file (unknown keys are an error); defaults when ``path`` is None.

    Example:
        >>> import tempfile
        >>> p = Path(tempfile.mkdtemp()) / "s.yaml"; _ = p.write_text("scene_camera:\\n  hz: 10\\n  side_deg: 45\\n")
        >>> c = load_scene_cam_config(p); c.hz, c.side_deg, c.width
        (10.0, 45.0, 960)
        >>> _ = p.write_text("scene_camera:\\n  hzz: 10\\n")
        >>> load_scene_cam_config(p)
        Traceback (most recent call last):
        ...
        ValueError: scene_camera: unknown keys ['hzz']
    """
    if path is None:
        return SceneCamConfig()
    import yaml

    raw = (yaml.safe_load(Path(path).read_text()) or {}).get("scene_camera") or {}
    known = {f.name: f for f in fields(SceneCamConfig)}
    bad = sorted(set(raw) - set(known))
    if bad:
        raise ValueError(f"scene_camera: unknown keys {bad}")
    kw: dict[str, Any] = {}
    for k, v in raw.items():
        t = known[k].type
        kw[k] = float(v) if t == "float" else int(v) if t == "int" else bool(v) if t == "bool" else list(v) if k == "focus_bodies" else v
    return SceneCamConfig(**kw)


@dataclass
class CameraView:
    """MuJoCo free-camera parameters (``MjvCamera``: ``lookat``, ``distance``, ``azimuth`` / ``elevation`` in degrees,
    azimuth = the viewing direction) and the camera's world position.

    Example: see the module docstring.
    """

    lookat: list[float]
    distance: float
    azimuth: float
    elevation: float
    position: list[float]


def _wrap(a: float) -> float:
    """Angle in (-pi, pi].

    >>> round(_wrap(3 * math.pi), 3)
    3.142
    """
    return math.atan2(math.sin(a), math.cos(a))


class TrackingCamera:
    """Smoothed framing of the robot and its focus bodies (see the module docstring).

    Example (the robot walks 1 m towards the box: the focus moves with it, the azimuth stays):
        >>> cam = TrackingCamera(SceneCamConfig(smooth_s=0.0))
        >>> a = cam.update(0.0, (0.0, 0.0), 0.0, [(3.0, 0.0, 0.1)]); b = cam.update(1.0, (1.0, 0.0), 0.0, [(3.0, 0.0, 0.1)])
        >>> round(b.lookat[0] - a.lookat[0], 2), round(b.azimuth - a.azimuth, 1), round(a.distance - b.distance, 2)
        (0.6, 0.0, 0.77)
    """

    def __init__(self, cfg: SceneCamConfig) -> None:
        self.cfg = cfg
        self.t: float | None = None
        self.focus = np.zeros(2)
        self.r = cfg.distance_base_m
        self.az = 0.0  # direction from the focus to the camera (rad)
        self.bearing: float | None = None

    def targets(self, pelvis_xy: Sequence[float], yaw: float, targets: Sequence[Sequence[float]]) -> tuple[np.ndarray, float, float]:
        """(focus xy, horizontal distance, azimuth focus->camera) this frame aims at, before smoothing.

        Example:
            >>> f, r, az = TrackingCamera(SceneCamConfig()).targets((0, 0), 0.0, [])
            >>> f.tolist(), r, round(math.degrees(az), 1)
            ([0.0, 0.0], 2.3, -60.0)
        """
        c = self.cfg
        p = np.asarray(pelvis_xy[:2], float)
        near = [np.asarray(x[:2], float) for x in targets if np.linalg.norm(np.asarray(x[:2], float) - p) <= c.max_sep_m]
        bearing = self.bearing if self.bearing is not None else float(yaw)
        if near:
            box = min(near, key=lambda x: float(np.linalg.norm(x - p)))
            sep_v = box - p
            sep = float(np.linalg.norm(sep_v))
            focus = p + c.box_weight * sep_v
            if sep >= c.min_sep_for_bearing_m:  # right at the box the line is noisy: keep the last bearing
                bearing = math.atan2(sep_v[1], sep_v[0])
        else:
            sep, focus = 0.0, p
            bearing = float(yaw)
        self.bearing = bearing
        r = float(np.clip(c.distance_base_m + c.distance_per_sep * sep, c.distance_min_m, c.distance_max_m))
        return focus, r, _wrap(bearing + math.radians(c.side_deg))

    def update(self, t: float, pelvis_xy: Sequence[float], yaw: float, targets: Sequence[Sequence[float]]) -> CameraView:
        """One frame at sim time ``t`` (s): pelvis xy (m), heading (rad), focus-body positions (world, m).

        Example: see the class docstring.
        """
        c = self.cfg
        focus, r, az = self.targets(pelvis_xy, yaw, targets)
        dt = 0.0 if self.t is None else min(max(t - self.t, 0.0), 0.5)
        if self.t is None or float(np.linalg.norm(focus - self.focus)) > c.snap_m or t < self.t:
            self.focus, self.r, self.az = focus.copy(), r, az
        else:
            k = 1.0 if c.smooth_s <= 0 else 1.0 - math.exp(-dt / c.smooth_s)
            self.focus = self.focus + k * (focus - self.focus)
            self.r += k * (r - self.r)
            self.az = _wrap(self.az + k * _wrap(az - self.az))
        self.t = t
        h = c.height_m - c.lookat_z_m
        pos = [float(self.focus[0] + self.r * math.cos(self.az)), float(self.focus[1] + self.r * math.sin(self.az)), c.height_m]
        return CameraView(lookat=[float(self.focus[0]), float(self.focus[1]), c.lookat_z_m], distance=math.hypot(self.r, h),
                          azimuth=math.degrees(_wrap(self.az + math.pi)), elevation=-math.degrees(math.atan2(h, self.r)),
                          position=pos)  # fmt: skip


def preview(scene: str, cfg: SceneCamConfig, out: str, offsets: Sequence[float] = (-3.0, -1.5, 0.0)) -> list[CameraView]:
    """Offline framing check (MuJoCo EGL, no sim running): the robot standing at ``offsets`` m along its line to the
    box (0 = the scene's start pose), turned to the box, rendered side by side into ``out`` (PNG).

    Example (sim interpreter, ``MUJOCO_GL=egl``)::

        python scripts/real/sim/scene_camera.py --scene assets/sim_robot/<hash>/scene.xml --out logs/scene_cam_preview.png
        # -> 3 views, each 'robot at -3.0 m: lookat (..), dist .. m, az .., el ..'
    """
    import cv2
    import mujoco

    m = mujoco.MjModel.from_xml_path(scene)
    m.vis.global_.fovy = cfg.fovy_deg
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, cfg.width), max(m.vis.global_.offheight, cfg.height)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    bodies = [m.body(b).id for b in cfg.focus_bodies if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) >= 0]
    p0 = d.qpos[:2].copy()
    box = d.xpos[bodies[0]][:2].copy() if bodies else p0 + np.array([1.0, 0.0])
    u = (box - p0) / max(float(np.linalg.norm(box - p0)), 1e-6)
    r = mujoco.Renderer(m, cfg.height, cfg.width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    imgs, views = [], []
    for off in offsets:
        yaw = math.atan2(u[1], u[0])
        d.qpos[:2] = p0 + off * u
        d.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        mujoco.mj_forward(m, d)
        v = TrackingCamera(cfg).update(0.0, d.qpos[:2], yaw, [d.xpos[b] for b in bodies])
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = v.lookat, v.distance, v.azimuth, v.elevation
        r.update_scene(d, camera=cam)
        img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        cv2.putText(img, f"robot at {off:+.1f} m", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        imgs.append(img)
        views.append(v)
        print(f"robot at {off:+.1f} m: lookat ({v.lookat[0]:.2f}, {v.lookat[1]:.2f}, {v.lookat[2]:.2f}), dist {v.distance:.2f} m, "
              f"az {v.azimuth:.1f}, el {v.elevation:.1f}", flush=True)  # fmt: skip
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out, np.concatenate(imgs, axis=1))
    return views


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="offline preview of the scene camera's framing")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[3] / "configs/real/sim_robot.yaml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--offsets", default="-3.0,-1.5,0.0", help="robot positions (m) along its line to the box")
    ap.add_argument("--set", nargs="*", default=[], help="scene_camera overrides key=value (e.g. side_deg=45)")
    a = ap.parse_args()
    c = load_scene_cam_config(a.config)
    for kv in a.set:
        k, v = kv.split("=", 1)
        setattr(c, k, type(getattr(c, k))(float(v)) if not isinstance(getattr(c, k), (list, bool)) else v)
    preview(a.scene, c, a.out, [float(x) for x in a.offsets.split(",")])
