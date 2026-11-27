#!/usr/bin/env python3
"""Demo torso-camera overlay (``configs/demo/*.yaml``) and a button-visibility check over a recorded run (CPU).

The overlay is a set of dotted ``configs/perception.yaml`` overrides (e.g. ``camera.fx=420``). ``run_e2e.py`` applies it
to the Isaac RTX perception camera; ``build_stage_clip_v2.py`` applies the same overrides (read back from the run's
``camera.json``) to the MuJoCo torso-camera inset, so both show the same lens.

Visibility check: per telemetry row (50 Hz) the torso camera pose is ``camera_pose_world(pelvis, q, camera)`` (the
perception chain) and the visible fraction is the share of points sampled on the cap face disk (at the recorded cap
travel) that project inside the image in front of the camera. Occlusion is not counted (only the Dex3 fingertips ever
cover the cap: up to 36% of the face during the planned stroke in the example run). Rows are grouped by the run's stages
(capture, walks, settles, generation hold, reach lead-in, every press event with its phase, after the presses).

Run (sonic env, CPU, a few seconds):
    .envs/sonic/bin/python scripts/demo_e2e/demo_camera.py --run runs/demo/e2e/20261123T193008Z \
        --overlay configs/demo/camera_f420.yaml --baseline --out runs/demo/camera_f420_visibility.json
Output: one JSON line ``{"overlay": "f420_pitch10", "stages": [{"stage": "capture", "t_s": [..], "mean": 1.0, ...}, ...]}``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "scripts" / "orchestrator"))

STEP_S = 0.02


def load_overlay(path: str | Path | None) -> dict[str, Any]:
    """Overlay YAML -> ``{"name", "label", "path", "overrides": ["camera.fx=420.0", ...]}`` (None -> no overrides).

    >>> o = load_overlay("configs/demo/camera_f420.yaml"); o["name"], o["overrides"]
    ('f420_pitch10', ['camera.fx=420.0', 'camera.fy=420.0', 'camera.pitch_deg=10.0'])
    >>> load_overlay(None)["overrides"]
    []
    """
    import yaml

    if path is None:
        return {"name": "default", "label": None, "path": None, "overrides": []}
    p = Path(path) if Path(path).is_absolute() else REPO / path
    d = yaml.safe_load(p.read_text()) or {}
    ov = [f"{k}={v}" for k, v in (d.get("perception_overrides") or {}).items()]
    try:
        rp = str(p.resolve().relative_to(REPO))
    except ValueError:
        rp = str(p)
    return {"name": d.get("name", p.stem), "label": d.get("label"), "path": rp, "overrides": ov}


def camera_config(overrides: list[str] | None = None):
    """``CameraConfig`` of ``configs/perception.yaml`` with the overlay overrides.

    >>> c = camera_config(load_overlay("configs/demo/camera_f420.yaml")["overrides"]); c.fx, c.pitch_deg, c.width
    (420.0, 10.0, 640)
    """
    from agentic_humanoids.perception.config import load_perception_config

    return load_perception_config(list(overrides or [])).camera


def disk_points(face_w, yaw: float, radius: float, n_ring: int = 6, n_ang: int = 24) -> np.ndarray:
    """Points on the cap face disk (centre + ``n_ring`` rings x ``n_ang`` angles), in the wall plane (normal -x_wall).

    >>> P = disk_points([1.0, 0.0, 1.0], 0.0, 0.04); P.shape, float(np.ptp(P[:, 0])), round(float(P[:, 1].max()), 3)
    ((145, 3), 0.0, 0.04)
    """
    c, s = np.cos(yaw), np.sin(yaw)
    lat = np.array([-s, c, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    pts = [np.zeros(3)]
    for r in np.linspace(radius / n_ring, radius, n_ring):
        for a in np.linspace(0.0, 2 * np.pi, n_ang, endpoint=False):
            pts.append(r * (np.cos(a) * lat + np.sin(a) * up))
    return np.asarray(face_w, float) + np.asarray(pts)


def visible_fraction(T_world_cam, cam, pts_w) -> float:
    """Share of world points in front of the camera and inside the image.

    >>> from agentic_humanoids.frames import Pose
    >>> from agentic_humanoids.perception.camera import CameraModel, LINK_FROM_CV
    >>> cam = CameraModel(640, 480, 420.0, 420.0, 320.0, 240.0)
    >>> visible_fraction(Pose.from_rotation(LINK_FROM_CV), cam, [[2.0, 0.0, 0.0], [2.0, 5.0, 0.0], [-1.0, 0.0, 0.0]])
    0.3333333333333333
    """
    p = T_world_cam.inverse().apply(np.atleast_2d(np.asarray(pts_w, float)))
    return float(cam.in_image(cam.project(p)).mean())


def visibility_series(z, cam_cfg, radius: float, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(rows, visible fraction) for every ``stride``-th telemetry row (cap disk at the recorded travel)."""
    from agentic_humanoids.frames import Pose, quat_from_yaw, quat_to_mat
    from agentic_humanoids.perception.camera import CameraModel, camera_pose_world

    cam = CameraModel.from_config(cam_cfg)
    face, yaw = np.asarray(z["button_pos"], float), float(z["button_yaw"])
    ax = quat_to_mat(quat_from_yaw(yaw)) @ np.array([1.0, 0.0, 0.0])
    base = disk_points(face, yaw, radius)
    rows = np.arange(0, len(z["q"]), stride)
    out = np.empty(len(rows))
    for j, i in enumerate(rows):
        T = camera_pose_world(Pose(z["root_pos"][i], z["root_quat"][i]), z["q"][i], cam_cfg)
        out[j] = visible_fraction(T, cam, base + float(z["button_travel"][i]) * ax)
    return rows, out


def stage_windows(runs: list[tuple[str, float, float]], events: list[dict], t: np.ndarray) -> list[tuple[str, int, int]]:
    """Telemetry row windows ``(label, first, last)`` per stage: ``capture`` (last row of the spawn segment), every
    segment run, the reach split into ``reach lead-in`` / ``E<k> <phase>`` / ``after presses``.

    >>> runs = [("start", 0.0, 0.1), ("approach0", 0.1, 0.3), ("reach", 0.3, 0.9)]
    >>> ev = [{"start": 20, "end": 24, "phase_exact": "stroke"}]
    >>> stage_windows(runs, ev, np.arange(50) * 0.02)
    [('capture', 5, 5), ('approach0', 5, 14), ('reach lead-in', 15, 19), ('E1 stroke', 20, 24), ('after presses', 25, 44)]
    """
    def row(x: float) -> int:
        return int(np.clip(np.searchsorted(t, x - 1e-9), 0, len(t) - 1))

    out: list[tuple[str, int, int]] = []
    starts = [b for name, _, b in runs if name == "start"]
    if starts:  # spawn settle + perception capture (possibly several "start" runs): capture = the end of the last one
        out.append(("capture", row(max(starts)), row(max(starts))))
    for name, a, b in runs:
        i0, i1 = row(a), max(row(a), row(b) - 1)
        if name == "start":
            continue
        if name != "reach":
            out.append((name, i0, i1))
            continue
        ev = sorted(events, key=lambda e: e["start"])
        cur = i0
        for k, e in enumerate(ev, 1):
            if e["start"] > cur:
                out.append(("reach lead-in" if k == 1 else f"between E{k - 1} and E{k}", cur, e["start"] - 1))
            out.append((f"E{k} {e.get('phase_exact') or e.get('phase')}", e["start"], e["end"]))
            cur = e["end"] + 1
        if cur <= i1:
            out.append(("after presses" if ev else "reach", cur, i1))
    return out


def stage_visibility(vis: np.ndarray, windows: list[tuple[str, int, int]], t: np.ndarray) -> list[dict]:
    """Per window: time span, mean / min visible fraction, share of rows with >= 50% of the disk in view.

    >>> stage_visibility(np.array([1.0, 0.5, 0.0, 0.2]), [("a", 0, 1), ("b", 2, 3)], np.arange(4) * 0.02)
    [{'stage': 'a', 't_s': [0.0, 0.02], 'mean': 0.75, 'min': 0.5, 'rows_ge_50pct': 1.0}, {'stage': 'b', 't_s': [0.04, 0.06], 'mean': 0.1, 'min': 0.0, 'rows_ge_50pct': 0.0}]
    """
    out = []
    for name, a, b in windows:
        v = vis[a:b + 1]
        out.append({"stage": name, "t_s": [round(float(t[a]), 2), round(float(t[b]), 2)], "mean": round(float(v.mean()), 3),
                    "min": round(float(v.min()), 3), "rows_ge_50pct": round(float((v >= 0.5).mean()), 3)})
    return out


def analyze(run: Path, overrides: list[str]) -> dict:
    """Visibility of the cap through every stage of a recorded run under a camera overlay (module doc)."""
    import build_stage_clip as bsc
    import render_stages as rs
    from analyze_approach_arm import analyze_run

    from agentic_humanoids.sim.config import ButtonSceneConfig

    data = bsc.load_run(run)
    sd = rs.attempt_dir(run) / "step0_press_button"
    events = analyze_run(sd)["events"]
    cam = camera_config(overrides)
    _, vis = visibility_series(data["z"], cam, float(ButtonSceneConfig.from_yaml().button.radius_m))
    wins = stage_windows(data["runs"], events, data["t"])
    return {"camera": {"fx": cam.fx, "fy": cam.fy, "pitch_deg": cam.pitch_deg, "width": cam.width, "height": cam.height},
            "stages": stage_visibility(vis, wins, data["t"])}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--run", default="runs/demo/e2e/20261123T193008Z")
    ap.add_argument("--overlay", default="configs/demo/camera_f420.yaml")
    ap.add_argument("--baseline", action="store_true", help="also report the default camera (configs/perception.yaml)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    run = Path(a.run) if Path(a.run).is_absolute() else REPO / a.run
    ov = load_overlay(a.overlay)
    rec: dict[str, Any] = {"run": a.run, "overlay": ov["name"], ov["name"]: analyze(run, ov["overrides"])}
    if a.baseline:
        rec["default"] = analyze(run, [])
    if a.out:
        out = REPO / a.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
