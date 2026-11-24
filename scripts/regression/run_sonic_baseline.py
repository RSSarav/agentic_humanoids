#!/usr/bin/env python3
"""Isaac runner for the baseline regression fixtures (129), their fresh-run check (100 a) and the time-scale study (059).

Tracks DreamControl clips from ``runs/compat_investigation/experiment/motions/dc_full29.pkl`` with the frozen SONIC
policy through ``agentic_humanoids.tracking.SonicTracker`` (read-only use: the same reset/run calls as the ``dc14``
stage of ``scripts/tracking/validate_tracking.py``; DR off, ``use_encoder=g1``, one env).  Jobs (several may run in
one Isaac launch, in the given order):

  baseline14  the 14 clips x ``--seeds`` with the +0.035 m ground fix (129 freeze / 100 fresh run)
  negative    the 14 clips, seed 0, WITHOUT the ground fix (``ground_fix_m=0``; 100 step-5 mutation: must fall)
  timescale   ``baseline_lib.TIMESCALE_CLIPS`` x ``--factors`` (slow_down_factor; time_scale = 1/f), seed 0 (059)

One JSON line per episode is appended to ``<out>/episodes.jsonl`` as soon as it finishes (``--resume`` skips keys
already there), then ``<out>/run_meta.json`` is written.  Run ONLY through the GPU wrapper, from the repo root:

    scripts/remote/clifford/run_job.sh 2 logs/regression_baseline_freeze.log .envs/sonic/bin/python \
        scripts/regression/run_sonic_baseline.py --jobs baseline14,negative,timescale --seeds 0 1 2 \
        --out runs/regression/baseline_14/freeze_v1

Example episode line (``episodes.jsonl``)::

    {"key": "baseline14/dc_Kick_11_n/s0/f1", "job": "baseline14", "clip": "dc_Kick_11_n", "seed": 0, "factor": 1.0,
     "ground_fix_m": 0.035, "status": "running", "fell": false, "success": true, "mpjpe_l_mm": 23.68, ...}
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_lib as bl  # noqa: E402
import numpy as np  # noqa: E402

DC_PKL = REPO / "runs/compat_investigation/experiment/motions/dc_full29.pkl"


def plan(jobs: list[str], seeds: list[int], factors: list[float]) -> list[dict]:
    """Ordered episode list for the requested jobs.

    Example:
        >>> [e["key"] for e in plan(["timescale"], [0], [1.0, 2.0])][:3]
        ['timescale/dc_Button_Press_0_n/s0/f1', 'timescale/dc_Button_Press_0_n/s0/f2', 'timescale/dc_Pick_10_n/s0/f1']
        >>> len(plan(["baseline14", "negative"], [0, 1, 2], [1.0]))
        56
    """
    out = []
    for j in jobs:
        if j == "baseline14":
            out += [dict(job=j, clip=c, seed=s, factor=1.0, ground_fix_m=0.035, max_s=60.0) for s in seeds for c in bl.DC14]
        elif j == "negative":
            out += [dict(job=j, clip=c, seed=0, factor=1.0, ground_fix_m=0.0, max_s=5.0) for c in bl.DC14]
        elif j == "timescale":
            out += [dict(job=j, clip=c, seed=0, factor=float(f), ground_fix_m=0.035, max_s=60.0 * float(f))
                    for c in bl.TIMESCALE_CLIPS for f in factors]  # fmt: skip
        else:
            raise SystemExit(f"unknown job {j!r}")
    for e in out:
        e["key"] = f"{e['job']}/{e['clip']}/s{e['seed']}/f{e['factor']:g}"
    return out


def run_episode(tr, entry: dict, ep: dict) -> dict:
    """Track one clip once; returns the episode row (status, fall, mpjpe_l/g, pelvis-frame hand errors)."""
    from agentic_humanoids.tracking import mpjpe_g, mpjpe_l

    ref = bl.reference_from_entry(entry, ep["clip"], ground_fix_m=ep["ground_fix_m"], time_scale=1.0 / ep["factor"])
    t0 = time.time()
    try:
        tr.reset(seed=ep["seed"], reference=ref)
        s = tr.run_until_ref_done(max_s=ep["max_s"])
    except Exception as e:  # noqa: BLE001 - one bad episode must not lose the rest of the run
        return dict(ep, status="error", fell=False, success=False, error=repr(e)[:300], wall_s=round(time.time() - t0, 1))
    tel = tr.telemetry_arrays()
    fell = bool(s.get("terminated")) or s.get("status") == "fell"
    rz = np.asarray(tel["robot_root_pos"])[:, 2]
    row = dict(ep, status=s.get("status"), terminated=bool(s.get("terminated")), fell=fell,
               success=(s.get("status") == "running" and not fell), guard=(s.get("guard") or {}).get("guard"),
               time_s=round(float(s.get("time_s", 0.0)), 2), frames=int(len(tel["time_s"])),
               mpjpe_l_mm=round(float(mpjpe_l(tel)), 3), mpjpe_g_mm=round(float(mpjpe_g(tel)), 3),
               hand_pel_r_mm=round(bl.hand_pelvis_error_mm(tel, "right"), 3),
               hand_pel_l_mm=round(bl.hand_pelvis_error_mm(tel, "left"), 3),
               min_pelvis_z_m=round(float(rz.min()), 4), wall_s=round(time.time() - t0, 1))  # fmt: skip
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="129/100a/059: SONIC tracking of the DreamControl baseline clips")
    ap.add_argument("--jobs", default="baseline14", help="comma list of baseline14, negative, timescale")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--factors", type=float, nargs="+", default=list(bl.TIMESCALE_FACTORS))
    ap.add_argument("--out", required=True, help="output dir (relative to the repo root)")
    ap.add_argument("--resume", action="store_true", help="skip episodes already in <out>/episodes.jsonl")
    a = ap.parse_args()
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    epf = out / "episodes.jsonl"
    eps = plan([j.strip() for j in a.jobs.split(",") if j.strip()], a.seeds, a.factors)
    done = {r["key"] for r in bl.load_episodes(epf)} if (a.resume and epf.exists()) else set()
    if not a.resume and epf.exists():
        epf.unlink()
    todo = [e for e in eps if e["key"] not in done]
    print(f"plan {len(eps)} episodes, {len(todo)} to run -> {out.relative_to(REPO)}", flush=True)
    import joblib

    from agentic_humanoids.tracking import SonicTracker

    lib = joblib.load(DC_PKL)
    meta = dict(argv=sys.argv[1:], dc_pkl=str(DC_PKL.relative_to(REPO)), dc_pkl_sha256=bl.sha256_file(DC_PKL),
                tracking_src_hash=bl.tree_hash([REPO / "src/agentic_humanoids/tracking"]),
                tracking_cfg_hash=bl.tree_hash([REPO / "configs/tracking.yaml"]))  # fmt: skip
    t_launch = time.time()
    tr = SonicTracker()
    meta.update(launch_s=round(time.time() - t_launch, 1), domain_randomization=bool(tr.cfg.domain_randomization),
                use_encoder=tr.cfg.use_encoder, num_envs=int(tr.cfg.num_envs))  # fmt: skip
    t0 = time.time()
    with open(epf, "a") as f:
        for i, ep in enumerate(todo):
            row = run_episode(tr, lib[ep["clip"]], ep)
            f.write(json.dumps(row, default=float) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(todo)}]", {k: row.get(k) for k in ("key", "status", "fell", "mpjpe_l_mm",
                                                                      "hand_pel_r_mm", "wall_s")}, flush=True)
    meta.update(n_episodes=len(eps), wall_s=round(time.time() - t0, 1))
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print("WROTE", epf.relative_to(REPO), flush=True)
    os._exit(0)  # Isaac's shutdown can hang; results are on disk


if __name__ == "__main__":
    main()
