#!/usr/bin/env python3
"""Simulator part of the issue-100 regression suite: re-track the 14 DreamControl baseline clips with SONIC in Isaac.

``--mode baseline`` uses the +0.035 m ground fix (the 129 / 054 path, measured: mean mpjpe_l 21.23 mm, 0 falls in
``runs/tracking/validation/dc14.json``). ``--mode no_height_fix`` is the 100 step-5 mutation (raw DreamControl heights, known
to make SONIC fall within ~1 s); the regression check ``sim_baseline_14`` must FAIL on its output. ``--mode both`` runs the
two in one Isaac process (one launch). Output: ``runs/regression/sim/<mode>.json``, read by
``python -m agentic_humanoids.eval.regression --only sim_baseline_14 [--mutate no_height_fix]``.

Run ONLY through the GPU wrapper (headless, one idle GPU, log to a file), from the repo root, e.g.:

    scripts/remote/clifford/run_job.sh 8 logs/eval_regression_sim.log .envs/sonic/bin/python scripts/eval/regression_sim.py --mode both

or ``python -m agentic_humanoids.eval.regression --launch-sim 8`` which issues that command.

Example output (``runs/regression/sim/baseline.json``)::

    {"mode": "baseline", "ground_fix_m": 0.035, "n": 14, "falls": 0, "mean_mpjpe_l_mm": 21.2, "clips": {...}}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))
import numpy as np  # noqa: E402

DC14 = REPO / "runs/compat_investigation/experiment/motions/dc_full29.pkl"
OUT = REPO / "runs/regression/sim"
FIX = {"baseline": 0.035, "no_height_fix": 0.0}


def track_all(tr, lib: dict, ground_fix_m: float, max_s: float) -> dict:
    """Track every clip of ``lib`` once (reset seed 0); returns per-clip status, fall flag and mpjpe_l (mm)."""
    from agentic_humanoids.tracking import mpjpe_l

    out = {}
    for k in sorted(lib):
        e = lib[k]
        ref = dict(q=np.asarray(e["dof"], np.float64), root_pos=np.asarray(e["root_trans_offset"], np.float64),
                   root_quat=np.asarray(e["root_rot"], np.float64)[:, [3, 0, 1, 2]], fps=float(e["fps"]), name=k,
                   ground_fix_m=ground_fix_m, end_hold_s=2.0)  # fmt: skip
        tr.reset(seed=0, reference=ref)
        s = tr.run_until_ref_done(max_s=max_s)
        tel = tr.telemetry_arrays()
        fell = bool(s.get("terminated")) or s.get("status") == "fell"
        out[k] = {"status": s.get("status"), "fell": fell, "guard": (s.get("guard") or {}).get("guard"),
                  "time_s": round(float(s.get("time_s", 0.0)), 2), "mpjpe_l_mm": round(float(mpjpe_l(tel)), 2)}  # fmt: skip
        print("clip", k, out[k], flush=True)
    return out


def summarize(mode: str, clips: dict, wall_s: float) -> dict:
    """Summary dict written to ``<mode>.json`` (mean over all clips, falls counted)."""
    mp = [v["mpjpe_l_mm"] for v in clips.values() if np.isfinite(v["mpjpe_l_mm"])]
    return {"mode": mode, "ground_fix_m": FIX[mode], "n": len(clips), "falls": int(sum(v["fell"] for v in clips.values())),
            "mean_mpjpe_l_mm": round(float(np.mean(mp)), 3) if mp else None, "clips": clips, "wall_s": round(wall_s, 1),
            "source": str(DC14.relative_to(REPO))}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description="issue 100: sim re-run of the 14-clip baseline (and the no_height_fix mutation)")
    ap.add_argument("--mode", choices=["baseline", "no_height_fix", "both"], default="both")
    ap.add_argument("--max-s", type=float, default=60.0)
    a = ap.parse_args()
    import joblib

    from agentic_humanoids.tracking import SonicTracker

    lib = joblib.load(DC14)
    OUT.mkdir(parents=True, exist_ok=True)
    tr = SonicTracker()
    modes = ["baseline", "no_height_fix"] if a.mode == "both" else [a.mode]
    for m in modes:
        t0 = time.time()
        res = summarize(m, track_all(tr, lib, FIX[m], a.max_s if m == "baseline" else 5.0), time.time() - t0)
        (OUT / f"{m}.json").write_text(json.dumps(res, indent=1, default=float))
        print("WROTE", (OUT / f"{m}.json").relative_to(REPO), {k: res[k] for k in ("n", "falls", "mean_mpjpe_l_mm")}, flush=True)
    os._exit(0)  # Isaac's shutdown can hang; results are on disk


if __name__ == "__main__":
    main()
