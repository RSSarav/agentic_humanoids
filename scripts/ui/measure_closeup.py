#!/usr/bin/env python
"""Measure a recorded close-up: cube sizes in pixels and where the held cube goes (A-fixes close-up evidence).

For one recorded pick cell (``<cell>/video/closeup_camera.mp4`` + ``provenance.json``, ``<cell>/{pick,place}/telemetry.npz``):

* **cube sizes**: at each ``closeup_measure.times_s`` the close-up frame is decoded (ffmpeg), each cube colour is
  masked (that channel exceeds each other channel by >= ``min_delta``: the lit top faces render pale, e.g. the red top
  (245, 211, 207), so a ratio test would keep only the dark side faces), and the connected component
  nearest the cube's projected telemetry position (camera pose from ``provenance.json``) gives its bounding box
  (w x h px). The projected centre is used so a same-coloured basket rim is not taken for the cube.
* **held cube**: the attached object's telemetry positions while it is attached and at least ``lift_margin_m`` above
  its resting height (pick + place): z range (m), its x/y range, and the projected image box of its 8 corners
  (``cube_half_m``) over all those steps -- the numbers ``tests/unit/test_run_video.py`` checks the close-up against.

Thresholds live in the ``closeup_measure`` block of ``configs/ui.yaml``. CPU only (sonic env: numpy, scipy, ffmpeg).

Usage:
    PYTHONPATH=src .envs/sonic/bin/python scripts/ui/measure_closeup.py \\
        runs/orchestrator/pick/a1_closeup_B2/t_sort_probe_L0_s0 > logs/afx_closeup_measure_B2.log

Example output (one JSON line per frame time, then one for the held cube):
    {"event": "cubes", "t_s": 8.0, "cube_red": {"bbox_wh_px": [104, 101], ...}, ...}
    {"event": "held", "object": "cube_red", "n_steps": 812, "z_m": [0.95, 1.15], "uv_box_px": [[700, 40], [905, 260]]}
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))

#: channel index per cube colour name (RGB)
CHANNEL = {"red": 0, "green": 1, "blue": 2}


class CloseupMeasureConfig(BaseModel):
    """``closeup_measure`` block of ``configs/ui.yaml``.

    Example:
        >>> CloseupMeasureConfig(times_s=[8.0]).min_delta
        15
    """

    model_config = ConfigDict(extra="forbid")
    times_s: list[float]
    min_delta: int = 15
    min_component_px: int = 100
    lift_margin_m: float = 0.05
    cube_half_m: float = 0.03


def load_measure_config(overrides: list[str] | None = None) -> CloseupMeasureConfig:
    """Load ``closeup_measure`` from ``configs/ui.yaml``.

    Example:
        >>> load_measure_config().times_s
        [8.0]
    """
    from agentic_humanoids.common.config import load_config_dict

    return CloseupMeasureConfig(**load_config_dict("ui", overrides)["closeup_measure"])


def colour_mask(img: np.ndarray, colour: str, min_delta: int) -> np.ndarray:
    """Pixels whose ``colour`` channel exceeds each other channel by at least ``min_delta`` (0-255 scale).

    Example:
        >>> im = np.array([[[245, 211, 207], [237, 228, 217], [148, 41, 35]]], np.uint8)   # red top, table, red side
        >>> colour_mask(im, "red", 15).tolist()
        [[True, False, True]]
    """
    x = img.astype(np.int16)
    c = CHANNEL[colour]
    return np.all([x[..., c] - x[..., i] >= min_delta for i in range(3) if i != c], axis=0)


def component_near(mask: np.ndarray, uv: tuple[float, float], min_px: int) -> dict | None:
    """Bounding box of the connected component of ``mask`` (>= ``min_px`` pixels) nearest the pixel ``uv`` (u, v).

    Example:
        >>> m = np.zeros((20, 30), bool); m[2:6, 2:8] = True; m[10:18, 20:28] = True
        >>> component_near(m, (24.0, 14.0), 4)["bbox_wh_px"]
        [8, 8]
    """
    from scipy import ndimage

    lab, n = ndimage.label(mask)
    best = None
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        if len(xs) < min_px:
            continue
        d = float(np.min(np.hypot(xs - uv[0], ys - uv[1])))
        row = {"bbox_wh_px": [int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)], "area_px": int(len(xs)),
               "bbox_px": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], "dist_to_projection_px": round(d, 1)}
        if best is None or d < best["dist_to_projection_px"]:
            best = row
    return best


def read_frame(mp4: Path, t_s: float, width: int, height: int) -> np.ndarray:
    """RGB frame (H, W, 3) of ``mp4`` at ``t_s`` seconds (ffmpeg; needs imageio-ffmpeg or ffmpeg on PATH)."""
    from agentic_humanoids.render.video import _ffmpeg_exe

    raw = subprocess.run([_ffmpeg_exe(), "-v", "error", "-ss", f"{t_s:.3f}", "-i", str(mp4), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(height, width, 3)


def _telemetry(cell: Path) -> dict:
    """The episode's telemetry: ``place/telemetry.npz`` already holds the pick steps too (one tracker log per episode),
    so it is used when present, else ``pick/telemetry.npz``; neither -> ``FileNotFoundError`` naming both."""
    paths = [cell / s / "telemetry.npz" for s in ("place", "pick")]
    path = next((p for p in paths if p.exists()), None)
    if path is None:
        raise FileNotFoundError(f"no telemetry in {cell}: neither {paths[0]} nor {paths[1]} exists")
    d = np.load(path, allow_pickle=True)
    return {"time_s": d["time_s"], "obj_pos": d["obj_pos"], "attached": d["attached"], "object_ids": [str(o) for o in d["object_ids"]]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cell", help="recorded cell directory (has video/ and pick/)")
    ap.add_argument("--set", nargs="*", default=[], help="configs/ui.yaml overrides closeup_measure.a=v")
    a = ap.parse_args()
    from agentic_humanoids.sim.cameras.world_camera import WorldCameraConfig, project

    cfg = load_measure_config(a.set)
    cell = Path(a.cell)
    prov = json.loads((cell / "video" / "provenance.json").read_text())
    cam = WorldCameraConfig(**prov["cameras"]["closeup"])
    tel = _telemetry(cell)
    ids, t_all, pos = tel["object_ids"], tel["time_s"], tel["obj_pos"]
    print(json.dumps({"event": "camera", "eye_m": cam.eye_m, "target_m": cam.target_m, "hfov_deg": cam.hfov_deg,
                      "size": [cam.width, cam.height], "objects": ids}), flush=True)  # fmt: skip
    for t in cfg.times_s:
        img = read_frame(cell / "video" / "closeup_camera.mp4", t, cam.width, cam.height)
        i = int(np.argmin(np.abs(t_all - t)))
        row: dict = {"event": "cubes", "t_s": t, "telemetry_t_s": round(float(t_all[i]), 3)}
        for k, name in enumerate(ids):
            colour = next((c for c in CHANNEL if c in name), None)
            if colour is None:
                continue
            uv = project(cam, [pos[i, k]])[0]
            comp = component_near(colour_mask(img, colour, cfg.min_delta), (uv[0], uv[1]), cfg.min_component_px)
            row[name] = {"projected_uv_px": [round(float(uv[0]), 1), round(float(uv[1]), 1)], **(comp or {"bbox_wh_px": None})}
        print(json.dumps(row), flush=True)
    att = tel["attached"].astype(int)
    k = int(np.bincount(att[att >= 0]).argmax()) if (att >= 0).any() else 0
    z = pos[:, k, 2]
    lifted = (att == k) & (z >= z[0] + cfg.lift_margin_m)
    held = {"event": "held", "object": ids[k], "n_steps": int(lifted.sum())}
    if lifted.any():
        p = pos[lifted, k]
        h = cfg.cube_half_m
        corners = (p[:, None, :] + np.array([[dx, dy, dz] for dx in (-h, h) for dy in (-h, h) for dz in (-h, h)])[None]).reshape(-1, 3)
        uv = project(cam, corners)
        held.update(t_s=[round(float(t_all[lifted].min()), 2), round(float(t_all[lifted].max()), 2)],
                    z_m=[round(float(p[:, 2].min()), 3), round(float(p[:, 2].max()), 3)],
                    x_m=[round(float(p[:, 0].min()), 3), round(float(p[:, 0].max()), 3)],
                    y_m=[round(float(p[:, 1].min()), 3), round(float(p[:, 1].max()), 3)],
                    uv_box_px=[[round(float(np.nanmin(uv[:, 0])), 1), round(float(np.nanmin(uv[:, 1])), 1)],
                               [round(float(np.nanmax(uv[:, 0])), 1), round(float(np.nanmax(uv[:, 1])), 1)]])  # fmt: skip
    print(json.dumps(held), flush=True)


if __name__ == "__main__":
    main()
