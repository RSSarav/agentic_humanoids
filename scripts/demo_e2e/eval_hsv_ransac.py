#!/usr/bin/env python3
"""Button 3D error of the ``hsv_ransac`` backend vs ground truth on saved Isaac RTX torso-camera frames (CPU).

For every ``*.npz`` frame of each ``--frames`` directory (or single file) this runs ``hsv_ransac`` (HSV colour mask ->
3D points -> RANSAC plane -> centroid) next to two references on the same pixels: ``oracle`` (renderer ids mask +
least-squares plane) and the interop ``grounder`` backend (HSV mask + least-squares plane), and scores the button
estimate with ``perception.evaluate.object_errors`` (3D / depth / lateral error, normal error, detection).

Run (sonic env, CPU, about 10 s):
    .envs/sonic/bin/python scripts/demo_e2e/eval_hsv_ransac.py \
        --frames runs/perception/m3b/rtx/frames runs/demo/e2e/20261123T193008Z/attempt0_seed0/perception/frame_001.npz \
        --out runs/demo/hsv_ransac_eval.json
Output: ``--out`` JSON (per-backend aggregate per set, per-frame rows) and one summary JSON line, e.g.
    {"hsv_ransac": {"m3b/rtx/frames": {"n_objects": 68, "detection_rate": ..., "err_mm": {"median": ...}}}, ...}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

BACKENDS = ("hsv_ransac", "oracle", "grounder")


def frame_paths(spec: str) -> list[Path]:
    """Frames of a directory (sorted ``*.npz``) or a single ``.npz`` file.

    >>> import tempfile; d = Path(tempfile.mkdtemp()); _ = (d / "b.npz").write_bytes(b""); _ = (d / "a.npz").write_bytes(b"")
    >>> [p.name for p in frame_paths(str(d))]
    ['a.npz', 'b.npz']
    """
    p = Path(spec) if Path(spec).is_absolute() else REPO / spec
    return sorted(p.glob("*.npz")) if p.is_dir() else [p]


def set_name(spec: str) -> str:
    """Short label of a frame set (path without ``runs/perception/`` / ``runs/demo/e2e/``).

    >>> set_name("runs/perception/m3b/rtx/frames"), set_name("runs/demo/e2e/X/attempt0_seed0/perception/frame_001.npz")
    ('m3b/rtx/frames', 'X/attempt0_seed0/perception/frame_001.npz')
    """
    for pre in ("runs/perception/", "runs/demo/e2e/"):
        if spec.startswith(pre):
            return spec[len(pre):]
    return spec


def make(name: str):
    """Backend by name (``grounder`` = interop HSV mask + least-squares plane, not registered)."""
    from agentic_humanoids.perception.backends import make_backend
    from agentic_humanoids.perception.config import load_perception_config

    cfg = load_perception_config()
    if name == "grounder":
        from agentic_humanoids.perception.interop import make_grounder_backend

        return make_grounder_backend(cfg)
    return make_backend(cfg, name)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--frames", nargs="+", default=["runs/perception/m3b/rtx/frames",
                                                    "runs/demo/e2e/20261123T193008Z/attempt0_seed0/perception/frame_001.npz"])
    ap.add_argument("--out", default="runs/demo/hsv_ransac_eval.json")
    a = ap.parse_args(argv)
    from agentic_humanoids.perception.evaluate import aggregate, object_errors
    from agentic_humanoids.perception.types import PerceptionFrame

    bes = {n: make(n) for n in BACKENDS}
    rows: dict[str, dict[str, list[dict]]] = {n: {} for n in BACKENDS}
    for spec in a.frames:
        sname = set_name(spec)
        for fp in frame_paths(spec):
            fr = PerceptionFrame.load(fp)
            for n, be in bes.items():
                res = be.observe_detailed(fr, "button")
                for r in object_errors(res, fr):
                    if r["object_id"] == "button_1":
                        r["frame"] = fp.name
                        r["warnings"] = [(e.detail or {}).get("kind") for e in res.errors]
                        rows[n].setdefault(sname, []).append(r)
    agg = {n: {s: aggregate(v) for s, v in sets.items()} for n, sets in rows.items()}
    allrows = {n: aggregate([r for v in sets.values() for r in v]) for n, sets in rows.items()}
    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"aggregate": agg, "all": allrows, "rows": rows}, indent=1, default=str))
    brief = {n: {s: {"n": g["n_objects"], "det": g["detection_rate"], "err_mm": g["err_mm"],
                     "normal_deg": g["normal_err_deg"].get("median")} for s, g in sets.items()} for n, sets in agg.items()}
    print(json.dumps({"out": str(out.relative_to(REPO)), **brief}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
