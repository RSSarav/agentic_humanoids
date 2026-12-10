#!/usr/bin/env python3
"""DEBUG ONLY: render orchestrator run directories (``telemetry.npz``) side by side as a small MuJoCo EGL clip (sonic env, headless).

Not the run's video: Isaac runs record their own (``<run>/video/``, Isaac RTX camera; ``orchestrator.video``). Every
frame here is labelled ``KINEMATIC REPLAY - no physics``.

Each panel replays the *recorded* robot state (kinematic replay of the SONIC/Isaac run, not a new simulation) with the
button wall and cap (cap displaced by the recorded travel) and a travel bar. Panels: ``--runs DIR:LABEL ...``.

Run:
    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=6 .envs/sonic/bin/python scripts/orchestrator/render_press_clip.py \
        --runs runs/orchestrator/m2e/walkup6_v2/open_bp_10_s0:open runs/orchestrator/m2e/walkup6_v2/closed_bp_10_s0:closed \
        --out internal/results/phase2_M2E_completed.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def _quat_z_to(d: np.ndarray) -> list[float]:
    """wxyz quaternion rotating +z onto unit vector d."""
    z = np.array([0.0, 0.0, 1.0])
    d = d / np.linalg.norm(d)
    ax = np.cross(z, d)
    s = np.linalg.norm(ax)
    if s < 1e-9:
        return [1.0, 0.0, 0.0, 0.0]
    ang = np.arctan2(s, float(z @ d))
    ax = ax / s
    return [float(np.cos(ang / 2)), *(np.sin(ang / 2) * ax).tolist()]


def button_objects(face: np.ndarray, yaw: float) -> list[dict]:
    """Wall slab + cap as render scene objects (same geometry as configs/scenes/button.yaml)."""
    from agentic_humanoids.sim.config import ButtonSceneConfig

    c = ButtonSceneConfig.from_yaml()
    d = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    qyaw = [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]
    wall_c = face + d * (c.button.protrusion_m + c.wall.thickness_m / 2)
    wall_c[2] = face[2] + (c.wall.above_m - c.wall.below_m) / 2
    wall_c[2] = max(wall_c[2], (face[2] + c.wall.above_m) / 2)
    hz = (face[2] + c.wall.above_m) / 2
    wall = {"name": "wall", "type": "box", "pos": [float(wall_c[0]), float(wall_c[1]), hz],
            "size": [c.wall.thickness_m / 2, c.wall.width_m / 2, hz], "rgba": [0.75, 0.75, 0.72, 0.35], "quat": qyaw}  # fmt: skip
    cap_c = face + d * (c.button.cap_length_m / 2)
    cap = {"name": "button", "type": "cylinder", "pos": cap_c.tolist(), "size": [c.button.radius_m, c.button.cap_length_m / 2],
           "rgba": [0.85, 0.1, 0.1, 1.0], "quat": _quat_z_to(d), "travel_axis": d.tolist()}  # fmt: skip
    return [wall, cap]


def panel(run_dir: Path, label: str, size, fps_out: float, camera: dict | None = None, around: tuple[float, float] | None = None):
    from agentic_humanoids.render.core import MotionArrays, replay_frames as render_frames

    z = np.load(run_dir / "telemetry.npz", allow_pickle=False)
    res = json.loads((run_dir / "result.json").read_text())
    t_all = np.asarray(z["time_s"], dtype=float)
    sl = slice(None)
    if around is not None:  # window around the press (first activation, else the reach's planned contact)
        ext = res.get("provenance", {}).get("extra", {})
        k = (ext.get("detector") or {}).get("first_activation_step", -1)
        if k is None or k < 0:
            k = (ext.get("segment") or {}).get("contact_step") or len(t_all) - 1
        tc = float(k) * 0.02
        sl = (t_all >= tc - around[0]) & (t_all <= tc + around[1])
    t = t_all[sl]
    t = t - t[0]
    ex = MotionArrays(z["q"][sl], z["root_pos"][sl], z["root_quat"][sl], fps=0.0, t=t)
    face, yaw = np.asarray(z["button_pos"], dtype=float), float(z["button_yaw"])
    travel = np.asarray(z["button_travel"], dtype=float)[sl]
    ok = res.get("metrics", {}).get("success")
    lab = f"{label}: {'PRESSED' if ok else 'missed'} ({1000 * travel.max():.1f} mm)"
    bar = (np.clip(travel / 0.01, 0, 1), "button travel (10 mm = full)")
    frames, fps = render_frames(ex, None, scene_objects=button_objects(face, yaw), object_travel={"button": travel}, label=lab,
                                bar=bar, size=size, fps_out=fps_out, camera=camera)  # fmt: skip
    return frames, fps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, help="RUN_DIR:LABEL")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", nargs=2, type=int, default=[320, 240])
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--max-s", type=float, default=0.0, help="trim every panel to the last N seconds (0 = all)")
    ap.add_argument("--azimuth", type=float, default=300.0, help="camera azimuth (deg, MuJoCo); 300 = side view of a +x-facing robot")
    ap.add_argument("--around", nargs=2, type=float, default=None, metavar=("PRE_S", "POST_S"), help="window around the press")
    ap.add_argument("--distance", type=float, default=2.6)
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    from agentic_humanoids.render.core import side_by_side

    clips, titles, fps = [], [], a.fps
    for spec in a.runs:
        d, _, lab = spec.partition(":")
        cam = {"track": True, "distance": a.distance, "azimuth": a.azimuth, "elevation": -15.0, "lookat_z": 0.9, "smooth_s": 0.5}
        fr, fps = panel(REPO / d if not Path(d).is_absolute() else Path(d), lab or Path(d).name, tuple(a.size), a.fps, cam,
                        tuple(a.around) if a.around else None)
        if a.max_s > 0:
            fr = fr[-int(a.max_s * fps):]
        clips.append(fr)
        titles.append(lab or Path(d).name)
    out = side_by_side(clips, a.out, fps, titles=titles)
    print(json.dumps({"out": out, "panels": len(clips), "frames": [len(c) for c in clips], "fps": fps,
                      "bytes": Path(out).stat().st_size}))  # fmt: skip


if __name__ == "__main__":
    main()
