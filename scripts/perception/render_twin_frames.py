"""Render the MuJoCo EGL twin of every captured frame (018.2) and compare its depth with the RTX depth.

  scripts/remote/clifford/run_job.sh 5 logs/perception/twin.log .envs/sonic/bin/python \
      scripts/perception/render_twin_frames.py --frames runs/perception/m3b/rtx/frames --out runs/perception/m3b/twin

Writes ``<out>/frames/fNNN.npz`` (PerceptionFrame, source=mujoco_twin), optionally ``<out>/overview/fNNN.png``
(third-person view, ``--overview``) and ``<out>/twin_vs_rtx.json`` with, per frame,
the median |depth_twin - depth_rtx| over pixels that both renderers label as the same object (button, wall), the
pixel-label agreement, and the twin render time. Last log line: ``TWIN_DONE frames=<n> depth_median_mm=<x>``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))


def depth_agreement(a, b) -> dict:
    """Median |depth| difference (mm) on pixels both frames assign to the same object (button or wall).

    Example:
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> f = PerceptionFrame.synthetic_example()
        >>> depth_agreement(f, f)["object_px_median_mm"]
        0.0
    """
    out = {}
    both = np.zeros(a.obs.depth.shape, bool)
    for obj in ("button_1", "wall_1"):
        ia, ib = a.label_index(obj), b.label_index(obj)
        if ia is None or ib is None:
            continue
        m = (a.obs.instance_ids == ia) & (b.obs.instance_ids == ib) & (a.obs.depth > 0) & (b.obs.depth > 0)
        both |= m
        if m.any():
            out[f"{obj}_median_mm"] = round(1000.0 * float(np.median(np.abs(a.obs.depth[m] - b.obs.depth[m]))), 3)
    out["object_px_median_mm"] = round(1000.0 * float(np.median(np.abs(a.obs.depth[both] - b.obs.depth[both]))), 3) \
        if both.any() else None
    ia, ib = a.label_index("button_1"), b.label_index("button_1")
    if ia is not None and ib is not None:
        ma, mb = a.obs.instance_ids == ia, b.obs.instance_ids == ib
        if (ma | mb).any():  # out-of-view frames (button in neither image) have no IoU
            out["button_mask_iou"] = round(float((ma & mb).sum() / (ma | mb).sum()), 4)
    return out


def appearance(f) -> dict:
    """Exposure / colour summary of one frame: % near-white pixels (all channels >= 250), mean cap and wall RGB.

    Example:
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> appearance(PerceptionFrame.synthetic_example())
        {'near_white_pct': 0.0, 'cap_rgb': [230.0, 50.0, 25.0], 'wall_rgb': [190.0, 190.0, 190.0]}
    """
    rgb = f.obs.rgb.astype(float)
    out = {"near_white_pct": round(100.0 * float((rgb >= 250).all(-1).mean()), 3)}
    for key, obj in (("cap_rgb", "button_1"), ("wall_rgb", "wall_1")):
        i = f.label_index(obj)
        m = f.obs.instance_ids == i if i is not None else None
        out[key] = [round(float(v), 1) for v in rgb[m].mean(0)] if m is not None and m.any() else None
    return out


def _mean_rgb(rows: list[dict], key: str) -> list[float] | None:
    v = [r[key] for r in rows if r.get(key)]
    return [round(float(x), 1) for x in np.mean(v, axis=0)] if v else None


def main() -> int:
    """Render twins, write frames and the agreement report.

    Example (shell, through run_job on one GPU)::

        scripts/remote/clifford/run_job.sh 5 logs/perception/twin.log .envs/sonic/bin/python \\
            scripts/perception/render_twin_frames.py --frames runs/perception/m3b/rtx/frames --out runs/perception/m3b/twin
        # last log line: "TWIN_DONE frames=<n> depth_median_mm=<x>"
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overview", action="store_true", help="also save a third-person MuJoCo view per frame (clip)")
    args = ap.parse_args()
    os.chdir(REPO)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.perception.render_twin import MujocoTwin
    from agentic_humanoids.perception.types import PerceptionFrame
    from agentic_humanoids.sim.config import ButtonSceneConfig

    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    twin = MujocoTwin(load_perception_config(), ButtonSceneConfig.from_yaml())
    rows = []
    for p in sorted(glob.glob(os.path.join(args.frames, "*.npz"))):
        f = PerceptionFrame.load(p)
        t = twin.render_frame(f)
        t.save(out / "frames" / f"{f.frame_id}.npz")
        if args.overview:
            import imageio.v2 as imageio

            (out / "overview").mkdir(exist_ok=True)
            imageio.imwrite(out / "overview" / f"{f.frame_id}.png", twin.render_overview(f))
        row = {"frame_id": f.frame_id, "render_ms": round(t.extra["render_ms"], 2), **depth_agreement(f, t),
               "rtx": appearance(f), "twin": appearance(t)}
        rows.append(row)
        print(f"[twin] {row}", flush=True)
    twin.close()
    med = [r["object_px_median_mm"] for r in rows if r.get("object_px_median_mm") is not None]
    summary = {"frames": len(rows), "object_px_median_mm_max": max(med) if med else None,
               "object_px_median_mm_median": float(np.median(med)) if med else None,
               "button_mask_iou_min": min((r["button_mask_iou"] for r in rows if "button_mask_iou" in r), default=None),
               "button_mask_iou_median": float(np.median([r["button_mask_iou"] for r in rows if "button_mask_iou" in r]))
               if any("button_mask_iou" in r for r in rows) else None,
               "render_ms_median": float(np.median([r["render_ms"] for r in rows])) if rows else None,
               "appearance": {src: {"near_white_pct_mean": round(float(np.mean([r[src]["near_white_pct"] for r in rows])), 3),
                                    "cap_rgb_mean": _mean_rgb([r[src] for r in rows], "cap_rgb"),
                                    "wall_rgb_mean": _mean_rgb([r[src] for r in rows], "wall_rgb")}
                              for src in ("rtx", "twin")} if rows else None,
               "rows": rows}
    (out / "twin_vs_rtx.json").write_text(json.dumps(summary, indent=1))
    print(f"TWIN_DONE frames={len(rows)} depth_median_mm={summary['object_px_median_mm_median']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
