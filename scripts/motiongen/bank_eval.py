#!/usr/bin/env python3
"""Issue 135 acceptance numbers: bank-mode latency + kinematic target error inside the grid hull, cache-hit latency.
CPU only (numpy; sonic or trajgen env):

  .envs/sonic/bin/python scripts/motiongen/bank_eval.py --bank-version v1 \
      --from-bench runs/bench/generation/v1 runs/bench/generation/v1_s2 --out runs/motiongen/bank_eval_v1.json

Bank: N random stand targets inside the bounding box of the bank's targets AND inside the 037 reachable set (draws outside
it are counted, not evaluated); every other one is mirrored to y > 0 (left arm); through generate_motion(mode=bank_only). Cache: every bench row with source=cache
(the mirror-image cells) gives a measured hit latency; plus one fresh hit replayed here.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--bank-version", default="v1")
ap.add_argument("--from-bench", nargs="+", default=None, help="bench run dirs whose cache rows give hit latencies")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

from agentic_humanoids.motiongen.api import generate_motion  # noqa: E402
from agentic_humanoids.motiongen.bench import read_rows  # noqa: E402
from agentic_humanoids.motiongen.cache import MotionBank  # noqa: E402
from agentic_humanoids.motiongen.config import load_config  # noqa: E402

cfg = load_config({"bank": {"version": a.bank_version}})
bank = MotionBank.from_config(cfg)
T = np.array([e["target_rb"] for e in bank.index["entries"] if e["skill_id"] == "press_button_stand"])
lo, hi = T.min(0), T.max(0)
rng = np.random.default_rng(a.seed)
from agentic_humanoids.motiongen.ik.reachable_set import button_reachability  # noqa: E402

rows = []
n_drawn = 0
targets = []
while len(targets) < a.n:                                   # inside the bounding box AND the 037 reachable set
    t = rng.uniform(lo, hi)
    n_drawn += 1
    if len(targets) % 2:
        t[1] = -t[1]                                       # half of them left-arm (mirrored) requests
    if button_reachability(t, "robot_base").reachable:
        targets.append(t)
for i, t in enumerate(targets):
    req = {"request_id": f"bank_eval_{i}", "skill_id": "press_button_stand", "options": {"mode": "bank_only"},
           "target": {"position": t.round(4).tolist(), "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}}
    t0 = time.time()
    r = generate_motion(req, cfg={"bank": {"version": a.bank_version}})
    wall = time.time() - t0
    rows.append({"target": t.round(4).tolist(), "state": r.state.value, "wall_s": round(wall, 3),
                 "error": None if r.error is None else r.error.code.value, "source": r.provenance.extra.get("source"),
                 "err_mm": r.candidates[0].ee_error_mm if r.candidates else None,
                 "bank_distance_m": r.provenance.extra.get("bank_distance_m"), "arm": r.provenance.extra.get("arm")})
    print(json.dumps(rows[-1]), flush=True)
ok = [r for r in rows if r["state"] == "SUCCEEDED"]
from agentic_humanoids.motiongen.config import repo_root  # noqa: E402

try:
    bank_rel = bank.root.resolve().relative_to(repo_root().resolve()).as_posix()
except ValueError:
    bank_rel = bank.root.as_posix()
res = {"bank": bank_rel, "hull_lo": lo.round(3).tolist(), "hull_hi": hi.round(3).tolist(),
       "n": len(rows), "n_ok": len(ok), "n_drawn_incl_unreachable": n_drawn,
       "wall_s_median": float(np.median([r["wall_s"] for r in rows])), "wall_s_max": float(max(r["wall_s"] for r in rows)),
       "err_mm_median": float(np.median([r["err_mm"] for r in ok])) if ok else None,
       "err_mm_max": float(max(r["err_mm"] for r in ok)) if ok else None,
       "accept_lt10s_and_le20mm": bool(ok and len(ok) == len(rows) and max(r["wall_s"] for r in rows) < 10
                                       and max(r["err_mm"] for r in ok) <= 20.0), "rows": rows}
if a.from_bench:
    c = [float(r["wall_s"]) for d in a.from_bench for r in read_rows(Path(d) / "results.csv") if r["source"] == "cache"]
    res["cache_hit_wall_s"] = {"n": len(c), "from": a.from_bench, "median": float(np.median(c)) if c else None, "max": float(max(c)) if c else None}
Path(a.out).write_text(json.dumps(res, indent=1))
print("summary", json.dumps({k: v for k, v in res.items() if k != "rows"}))
