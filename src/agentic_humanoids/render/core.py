"""Public render API: ``render_motion``, ``render_compare``, ``render_telemetry``, ``side_by_side``.

All inputs are plain numpy (MuJoCo 29-joint order, world z-up, quaternions **wxyz**). Rendering is kinematic
(no physics): free-joint qpos and joint angles are set directly, then drawn with MuJoCo EGL (headless).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .config import load_config
from .joints import MJ_JOINT_ORDER, reorder_joints
from .overlay import KINEMATIC_LABEL, PREVIEW_LABEL, REPLAY_LABEL, draw_overlay
from .quat import quat_normalize, quat_slerp_resample
from .scene import Scene, fk_body_positions
from .video import write_video

Phases = Sequence[Tuple[str, int, int]]


@dataclass
class MotionArrays:
    """A kinematic motion: ``q`` (T,29) rad MuJoCo order, ``root_pos`` (T,3), ``root_quat`` (T,4) wxyz, ``fps``.

    ``t`` (optional, (T,) seconds) overrides ``fps`` for non-uniform sampling.

    Example:
        >>> m = MotionArrays(np.zeros((3, 29)), np.zeros((3, 3)), np.tile([1.0, 0, 0, 0], (3, 1)), 20.0)
        >>> m.times().tolist()
        [0.0, 0.05, 0.1]
    """
    q: np.ndarray
    root_pos: np.ndarray
    root_quat: np.ndarray
    fps: float = 20.0
    t: Optional[np.ndarray] = None

    def __post_init__(self):
        self.q = np.asarray(self.q, dtype=np.float64)
        self.root_pos = np.asarray(self.root_pos, dtype=np.float64)
        self.root_quat = quat_normalize(np.asarray(self.root_quat, dtype=np.float64))
        T = len(self.q)
        if self.q.ndim != 2 or self.q.shape[1] != 29:
            raise ValueError(f"q must be (T,29) in MuJoCo joint order, got {self.q.shape}")
        if self.root_pos.shape != (T, 3):
            raise ValueError(f"root_pos must be ({T},3), got {self.root_pos.shape}")
        if self.root_quat.shape != (T, 4):
            raise ValueError(f"root_quat must be ({T},4) wxyz, got {self.root_quat.shape}")

    def times(self) -> np.ndarray:
        """Sample times in seconds, (T,)."""
        return np.asarray(self.t, dtype=np.float64) if self.t is not None else np.arange(len(self.q)) / self.fps

    @property
    def duration(self) -> float:
        """Duration in seconds (last sample time)."""
        return float(self.times()[-1])

    def resample(self, t_out: np.ndarray) -> "MotionArrays":
        """Linear (q, root_pos) + slerp (root_quat) resample onto ``t_out`` seconds (clamped to the ends)."""
        t_in = self.times()
        t_c = np.clip(t_out, t_in[0], t_in[-1])
        q = np.stack([np.interp(t_c, t_in, self.q[:, j]) for j in range(29)], axis=1)
        p = np.stack([np.interp(t_c, t_in, self.root_pos[:, j]) for j in range(3)], axis=1)
        return MotionArrays(q, p, quat_slerp_resample(self.root_quat, t_in, t_c), fps=0.0, t=np.asarray(t_out))


def _as_motion(m: Union[MotionArrays, Dict[str, Any]]) -> MotionArrays:
    """Accept a ``MotionArrays`` or a dict with keys q, root_pos, root_quat, fps (and optionally t)."""
    return m if isinstance(m, MotionArrays) else MotionArrays(**m)


def _out_times(duration: float, cfg: dict, out_fps: Optional[float]) -> Tuple[np.ndarray, float]:
    fps = min(float(out_fps or cfg["out_fps"]), float(cfg["max_out_fps"]))
    n = int(np.floor(duration * fps + 1e-9)) + 1
    return np.arange(n) / fps, fps


def _cam_track(root_xy: np.ndarray, cfg: dict, fps: float, lookat: Optional[Sequence[float]]) -> np.ndarray:
    """(N,3) camera lookat points: smoothed root xy (or fixed ``lookat``)."""
    c = cfg["camera"]
    n = len(root_xy)
    if lookat is not None:
        return np.tile(np.asarray(lookat, dtype=np.float64), (n, 1))
    if not c.get("track", True):
        return np.tile(np.r_[root_xy[0], c["lookat_z"]], (n, 1))
    w = max(1, int(round(c["smooth_s"] * fps)))
    pad = np.pad(root_xy, ((w, w), (0, 0)), mode="edge")
    k = np.ones(2 * w + 1) / (2 * w + 1)
    xy = np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(2)], axis=1)
    return np.c_[xy, np.full(n, c["lookat_z"])]


def _phase_at(phases: Optional[Phases], frame_idx: float) -> str:
    for name, s, e in phases or []:
        if s <= frame_idx <= e:
            return str(name)
    return ""


def _object_positions(objs: Optional[List[dict]], n: int,
                      object_travel: Optional[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """(n,3) world position per object, base ``pos`` + travel * ``travel_axis`` when ``object_travel`` given."""
    out: Dict[str, np.ndarray] = {}
    for i, o in enumerate(objs or []):
        name = o.get("name", f"obj{i}")
        base = np.tile(np.asarray(o["pos"], dtype=np.float64), (n, 1))
        if object_travel and name in object_travel:
            tr = np.asarray(object_travel[name], dtype=np.float64).reshape(-1, 1)
            ax = np.asarray(o.get("travel_axis", [1.0, 0, 0]), dtype=np.float64)
            base = base + tr * ax[None]
        out[name] = base
    return out


def render_frames(
    primary: MotionArrays, ghost: Optional[MotionArrays] = None, *, fps_out: Optional[float] = None,
    scene_objects: Optional[List[dict]] = None, object_travel: Optional[Dict[str, np.ndarray]] = None,
    label: str = "", phases: Optional[Phases] = None, title: Optional[str] = None,
    bar: Optional[Tuple[np.ndarray, str]] = None, camera: Optional[dict] = None,
    size: Optional[Tuple[int, int]] = None, lookat: Optional[Sequence[float]] = None,
    show_time: bool = True, config: Optional[dict] = None, kind_label: Optional[str] = KINEMATIC_LABEL,
) -> Tuple[np.ndarray, float]:
    """Render all frames; returns ((N,H,W,3) uint8, output fps). Core of the three public render functions.

    ``kind_label`` is burned top-right on every frame (white on red) so no MuJoCo frame passes for a physics
    simulation: ``REPLAY_LABEL`` for recorded runs, ``PREVIEW_LABEL`` for references (``render.overlay``).

    ``bar`` = (per-source-sample fraction array in [0,1] resampled with the motion, caption).
    ``phases`` indices are in the primary motion's *source sample* frames.

    Example:
        >>> m = MotionArrays(np.zeros((5, 29)), np.tile([0, 0, 0.793], (5, 1)), np.tile([1.0, 0, 0, 0], (5, 1)), 5.0)
        >>> fr, fps = render_frames(m, size=(64, 48))      # doctest: +SKIP
        >>> fr.shape                                       # doctest: +SKIP
        (6, 48, 64, 3)
    """
    cfg = load_config({**(config or {}), **({"size": list(size)} if size else {}),
                       **({"camera": camera} if camera else {})})
    dur = primary.duration
    t_out, fps = _out_times(dur, cfg, fps_out)
    p = primary.resample(t_out)
    g = ghost.resample(t_out) if ghost is not None else None
    # objects move with travel arrays that are indexed by *source* sample -> resample by time
    trav = None
    if object_travel:
        t_in = primary.times()
        trav = {k: np.interp(np.clip(t_out, t_in[0], t_in[-1]), t_in, np.asarray(v, dtype=np.float64))
                for k, v in object_travel.items()}
    objpos = _object_positions(scene_objects, len(t_out), trav)
    bar_vals = None
    if bar is not None:
        t_in = primary.times()
        bar_vals = np.interp(np.clip(t_out, t_in[0], t_in[-1]), t_in, np.asarray(bar[0], dtype=np.float64))
    look = _cam_track(p.root_pos[:, :2], cfg, fps, lookat)
    sc = Scene(cfg, scene_objects, ghost=g is not None)
    ov = cfg["overlay"]
    frames: List[np.ndarray] = []
    try:
        for i in range(len(t_out)):
            sc.set_robot(0, p.root_pos[i], p.root_quat[i], p.q[i])
            if g is not None:
                sc.set_robot(1, g.root_pos[i], g.root_quat[i], g.q[i])
            for n, pos in objpos.items():
                sc.set_object(n, pos[i])
            img = sc.render(look[i])
            lines = []
            if show_time:
                lines.append(f"t={t_out[i]:.2f}s")
            if label:
                lines.append(label)
            ph = _phase_at(phases, t_out[i] * primary.fps if primary.t is None else
                           np.searchsorted(primary.times(), t_out[i]))
            if ph:
                lines.append(f"phase: {ph}")
            b = (float(bar_vals[i]), bar[1]) if bar_vals is not None else None
            frames.append(draw_overlay(img, lines, bar=b, title=title, font_size=int(ov["font_size"]),
                                       rgb=tuple(ov["text_rgb"]), kind_label=kind_label))
    finally:
        sc.close()
    return np.stack(frames), fps


def preview_frames(primary: MotionArrays, ghost: Optional[MotionArrays] = None, **kw: Any) -> Tuple[np.ndarray, float]:
    """:func:`render_frames` labelled ``REFERENCE MOTION PREVIEW - not simulated`` (DreamControl / bank references).

    Example:
        >>> m = MotionArrays(np.zeros((5, 29)), np.tile([0, 0, 0.793], (5, 1)), np.tile([1.0, 0, 0, 0], (5, 1)), 5.0)
        >>> preview_frames(m, size=(64, 48))[0].shape          # doctest: +SKIP
        (6, 48, 64, 3)
    """
    return render_frames(primary, ghost, **{"kind_label": PREVIEW_LABEL, **kw})


def replay_frames(primary: MotionArrays, ghost: Optional[MotionArrays] = None, **kw: Any) -> Tuple[np.ndarray, float]:
    """:func:`render_frames` labelled ``KINEMATIC REPLAY - no physics`` (recorded Isaac / SONIC runs; debug only:
    the run's own video is the Isaac RTX camera).

    Example:
        >>> m = MotionArrays(np.zeros((5, 29)), np.tile([0, 0, 0.793], (5, 1)), np.tile([1.0, 0, 0, 0], (5, 1)), 5.0)
        >>> replay_frames(m, size=(64, 48))[0].shape           # doctest: +SKIP
        (6, 48, 64, 3)
    """
    return render_frames(primary, ghost, **{"kind_label": REPLAY_LABEL, **kw})


def render_motion(
    q: np.ndarray, root_pos: np.ndarray, root_quat: np.ndarray, fps: float, out_path: str,
    scene_objects: Optional[List[dict]] = None, camera: Optional[dict] = None,
    size: Tuple[int, int] = (320, 240), *, label: str = "", phases: Optional[Phases] = None,
    out_fps: Optional[float] = None, object_travel: Optional[Dict[str, np.ndarray]] = None,
    title: Optional[str] = None, bar: Optional[Tuple[np.ndarray, str]] = None,
    lookat: Optional[Sequence[float]] = None, config: Optional[dict] = None,
    kind_label: Optional[str] = KINEMATIC_LABEL,
) -> str:
    """Kinematic replay of one motion to an mp4 (gif only if no encoder); returns the written path.

    Args:
        q: (T,29) joint angles, rad, MuJoCo order (see ``MJ_JOINT_ORDER``).
        root_pos: (T,3) pelvis world position (z-up; pelvis z ~0.79 standing).
        root_quat: (T,4) pelvis orientation, **wxyz**.
        fps: sample rate of the input arrays (Hz); output is resampled to ``out_fps`` (default 25).
        out_path: ``.mp4`` destination.
        scene_objects: optional primitives ``[{"name","type","pos","size","rgba","travel_axis"}]`` (button wall, box).
        camera: overrides of ``configs/render.yaml`` ``camera`` (``distance, azimuth, elevation, track``).
        size: (width, height) pixels.
        label / phases / title / bar: text overlays (time is always drawn; ``phases`` = [(name,start,end)] in frames).
        object_travel: {object name: (T,) displacement along its ``travel_axis``} for animated objects.

    Example:
        >>> import numpy as np, tempfile, os                              # doctest: +SKIP
        >>> T = 20
        >>> q = np.zeros((T, 29)); pos = np.tile([0, 0, 0.793], (T, 1)); quat = np.tile([1., 0, 0, 0], (T, 1))
        >>> p = render_motion(q, pos, quat, 20, os.path.join(tempfile.mkdtemp(), "m.mp4"),
        ...                   scene_objects=[{"name": "wall", "type": "box", "pos": [0.8, 0, 1.0],
        ...                                   "size": [0.02, 1.0, 1.0]}], label="standing")   # doctest: +SKIP
        >>> p.endswith(".mp4")                                             # doctest: +SKIP
        True
    """
    cfg = load_config(config)
    m = MotionArrays(q, root_pos, root_quat, fps)
    frames, ofps = render_frames(m, scene_objects=scene_objects, object_travel=object_travel, label=label,
                                 phases=phases, title=title, bar=bar, camera=camera, size=size,
                                 fps_out=out_fps, lookat=lookat, config=config, kind_label=kind_label)
    return write_video(frames, out_path, ofps, crf=int(cfg["crf"]))


def render_compare(
    ref: Union[MotionArrays, Dict[str, Any]], executed: Union[MotionArrays, Dict[str, Any]], out_path: str,
    scene_objects: Optional[List[dict]] = None, camera: Optional[dict] = None,
    size: Tuple[int, int] = (320, 240), *, ghost_root: str = "ref", label: str = "",
    phases: Optional[Phases] = None, out_fps: Optional[float] = None,
    object_travel: Optional[Dict[str, np.ndarray]] = None, bar: Optional[Tuple[np.ndarray, str]] = None,
    title: Optional[str] = None, config: Optional[dict] = None, kind_label: Optional[str] = REPLAY_LABEL,
) -> str:
    """Executed robot (opaque) with a translucent green ghost of the reference overlaid; returns the path.

    ``ref`` / ``executed`` are :class:`MotionArrays` or dicts ``{q, root_pos, root_quat, fps}``. They are aligned
    by time (each resampled to the output clock; the shorter one is held at its last frame).

    Args:
        ghost_root: ``"ref"`` places the ghost at the reference's own root (shows world drift);
            ``"executed"`` places it at the executed robot's root (isolates joint-tracking error).

    Example:
        >>> ref = dict(q=np.zeros((10, 29)), root_pos=np.tile([0, 0, .793], (10, 1)),
        ...            root_quat=np.tile([1., 0, 0, 0], (10, 1)), fps=10)          # doctest: +SKIP
        >>> ex = dict(ref, q=ref["q"] + 0.2)                                       # doctest: +SKIP
        >>> render_compare(ref, ex, "/tmp/cmp.mp4")                                # doctest: +SKIP
        '/tmp/cmp.mp4'
    """
    cfg = load_config(config)
    r, e = _as_motion(ref), _as_motion(executed)
    if ghost_root == "executed":
        n = len(e.q)
        te = e.times()
        rr = r.resample(np.clip(te, r.times()[0], r.times()[-1]))
        rr = MotionArrays(rr.q, e.root_pos, e.root_quat, fps=0.0, t=te)
    elif ghost_root == "ref":
        rr = r
    else:
        raise ValueError("ghost_root must be 'ref' or 'executed'")
    frames, ofps = render_frames(e, rr, scene_objects=scene_objects, object_travel=object_travel, label=label,
                                 phases=phases, title=title, bar=bar, camera=camera, size=size, fps_out=out_fps,
                                 config=config, kind_label=kind_label)
    return write_video(frames, out_path, ofps, crf=int(cfg["crf"]))


def load_telemetry(npz_path: str) -> Dict[str, np.ndarray]:
    """Load a ``telemetry.npz`` (keys t, q_ref, q, root_pos, root_quat, bodies_pos, button_travel).

    Optional key ``joint_names``: if present and not already MuJoCo order, ``q``/``q_ref`` are reordered by name.
    Missing optional keys (``bodies_pos``, ``button_travel``) are tolerated.

    Example:
        >>> import tempfile, os                                       # doctest: +SKIP
        >>> p = os.path.join(tempfile.mkdtemp(), "t.npz")             # doctest: +SKIP
        >>> np.savez(p, t=np.arange(3) / 50, q=np.zeros((3, 29)), q_ref=np.zeros((3, 29)),
        ...          root_pos=np.zeros((3, 3)), root_quat=np.tile([1., 0, 0, 0], (3, 1)))  # doctest: +SKIP
        >>> sorted(load_telemetry(p))[:3]                              # doctest: +SKIP
        ['q', 'q_ref', 'root_pos']
    """
    d = np.load(npz_path, allow_pickle=False)
    need = ["t", "q", "root_pos", "root_quat"]
    miss = [k for k in need if k not in d.files]
    if miss:
        raise KeyError(f"telemetry missing keys {miss}; has {d.files}")
    out = {k: np.asarray(d[k]) for k in d.files}
    if "joint_names" in out:
        names = [str(n) for n in out["joint_names"]]
        for k in ("q", "q_ref"):
            if k in out:
                out[k] = reorder_joints(out[k], names, MJ_JOINT_ORDER)
    return out


def render_telemetry(npz_path: str, out_path: str, scene_objects: Optional[List[dict]] = None,
                     camera: Optional[dict] = None, size: Tuple[int, int] = (320, 240), *, label: str = "",
                     out_fps: Optional[float] = None, ghost: bool = True, config: Optional[dict] = None,
                     kind_label: Optional[str] = REPLAY_LABEL) -> str:
    """Render an execution-telemetry ``.npz`` (as written by the sim/tracking agents) to mp4.

    Draws the executed robot (``q``, ``root_pos``, ``root_quat``) with, if ``q_ref`` exists and ``ghost``, a
    translucent reference ghost (posed with the *executed* root since telemetry stores no reference root), and a
    ``button_travel`` bar (metres of button depression) when that key exists. If a scene object named ``"button"``
    exists it is displaced along its ``travel_axis`` by ``button_travel``.

    Example:
        >>> render_telemetry("runs/x/telemetry.npz", "internal/results/x.mp4")    # doctest: +SKIP
        'internal/results/x.mp4'
    """
    cfg = load_config(config)
    d = load_telemetry(npz_path)
    t = np.asarray(d["t"], dtype=np.float64)
    t = t - t[0]
    ex = MotionArrays(d["q"], d["root_pos"], d["root_quat"], fps=0.0, t=t)
    gh = MotionArrays(d["q_ref"], d["root_pos"], d["root_quat"], fps=0.0, t=t) if (ghost and "q_ref" in d) else None
    travel = d.get("button_travel")
    obj_travel = {"button": travel} if travel is not None and any(
        o.get("name") == "button" for o in (scene_objects or [])) else None
    bar = None
    if travel is not None:
        mx = max(float(np.max(np.abs(travel))), 1e-6)
        bar = (np.abs(travel) / max(mx, 0.02), f"button travel {1000 * float(np.max(np.abs(travel))):.1f}mm max")
    frames, ofps = render_frames(ex, gh, scene_objects=scene_objects, object_travel=obj_travel, label=label,
                                 bar=bar, camera=camera, size=size, fps_out=out_fps, config=config,
                                 kind_label=kind_label)
    return write_video(frames, out_path, ofps, crf=int(cfg["crf"]))


def side_by_side(clips: Sequence[np.ndarray], out_path: str, fps: float, titles: Optional[Sequence[str]] = None,
                 crf: int = 28, font_size: int = 12) -> str:
    """Concatenate clips horizontally (shorter clips hold their last frame) and write an mp4.

    ``clips`` are (N_i,H,W,3) uint8 arrays from :func:`render_frames` at the same ``fps`` and height.

    Example:
        >>> a = np.zeros((3, 24, 32, 3), np.uint8); b = np.full((5, 24, 32, 3), 255, np.uint8)
        >>> import tempfile, os
        >>> p = side_by_side([a, b], os.path.join(tempfile.mkdtemp(), "s.mp4"), 10, titles=["A", "B"])
        >>> p.endswith(".mp4")
        True
    """
    n = max(len(c) for c in clips)
    cols = []
    for k, c in enumerate(clips):
        idx = np.minimum(np.arange(n), len(c) - 1)
        cc = c[idx]
        if titles:
            cc = np.stack([draw_overlay(f, title=titles[k], font_size=font_size, title_bottom=True) for f in cc])
        cols.append(cc)
    return write_video(np.concatenate(cols, axis=2), out_path, fps, crf=crf)
