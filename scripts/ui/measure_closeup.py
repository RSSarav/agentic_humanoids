#!/usr/bin/env python
"""Measure a recorded close-up: cube sizes in pixels and where the held cube goes (A-fixes close-up evidence).

For one recorded pick cell (``<cell>/video/closeup_camera.mp4`` + ``provenance.json``, ``<cell>/{pick,place}/telemetry.npz``):

* **cube sizes**: at each ``closeup_measure.times_s`` the close-up frame is decoded (ffmpeg), each cube colour is
  masked (that channel >= ``min_value`` and >= ``dominance`` x each other channel), and the connected component
  nearest the cube's projected telemetry position (camera pose from ``provenance.json``) gives its bounding box
  (w x h px). The projected centre is used so a same-coloured basket rim is not taken for the cube.
* **held cube**: the picked object's telemetry positions while it is at least ``lift_margin_m`` above its resting
  height (pick + place segments): z range (m), its x/y range, and the projected image box of its 8 corners
  (``cube_half_m``) over all those steps -- the numbers ``tests/unit/test_run_video.py`` checks the close-up against.

Thresholds live in the ``closeup_measure`` block of ``configs/ui.yaml``. CPU only (sonic env: numpy, scipy, ffmpeg).

Usage:
    PYTHONPATH=src .envs/sonic/bin/python scripts/ui/measure_closeup.py \\
        runs/orchestrator/pick/a1_closeup_B2/t_sort_probe_L0_s0 > logs/closeup_measure_B2.log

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
        >>> CloseupMeasureConfig(times_s=[8.0]).dominance
        1.6
    """

    model_config = ConfigDict(extra="forbid")
    times_s: list[float]
    min_value: int = 60
    dominance: float = 1.6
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


def colour_mask(img: np.ndarray, colour: str, min_value: int, dominance: float) -> np.ndarray:
    """Pixels whose ``colour`` channel is >= ``min_value`` and >= ``dominance`` x each other channel.

    Example:
        >>> im = np.array([[[200, 40, 30], [120, 110, 100]]], np.uint8)
        >>> colour_mask(im, "red", 60, 1.6).tolist()
        [[True, False]]
    """
    x = img.astype(np.float32)
    c = CHANNEL[colour]
    others = [x[..., i] for i in range(3) if i != c]
    return (x[..., c] >= min_value) & (x[..., c] >= dominance * others[0]) & (x[..., c] >= dominance * others[1])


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
    parts = [np.load(cell / s / "telemetry.npz", allow_pickle=True) for s in ("pick", "place") if (cell / s / "telemetry.npz").exists()]
    return {"time_s": np.concatenate([p["time_s"] for p in parts]), "obj_pos": np.concatenate([p["obj_pos"] for p in parts]),
            "attached": np.concatenate([p["attached"] for p in parts]), "object_ids": [str(o) for o in parts[0]["object_ids"]]}  # fmt: skip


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
            comp = component_near(colour_mask(img, colour, cfg.min_value, cfg.dominance), (uv[0], uv[1]), cfg.min_component_px)
            row[name] = {"projected_uv_px": [round(float(uv[0]), 1), round(float(uv[1]), 1)], **(comp or {"bbox_wh_px": None})}
        print(json.dumps(row), flush=True)
    att = tel["attached"].astype(int)
    k = int(np.bincount(att[att >= 0]).argmax()) if (att >= 0).any() else 0
    z = pos[:, k, 2]
    lifted = z >= z[0] + cfg.lift_margin_m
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
