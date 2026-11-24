#!/usr/bin/env python3
"""Replay the detector over a recorded open-loop run and print/write the per-clip table.

Run (sonic env, numpy only):
  .envs/sonic/bin/python -I scripts/sim/summarize_open_loop.py runs/sim/open_loop_v1 runs/sim/clips_v1/targets.json
Writes <run_dir>/metrics.json and <run_dir>/summary.md and prints the markdown table.
"""
import json
import sys

sys.path.insert(0, "src")
from agentic_humanoids.sim.analysis import analyze_dir  # noqa: E402


def fmt(x, scale=1000.0, nd=1):
    return "n/a" if x is None else f"{x * scale:.{nd}f}"


run_dir, targets = sys.argv[1], sys.argv[2]
res = analyze_dir(run_dir, targets)
tg = json.load(open(targets))
json.dump(res, open(f"{run_dir}/metrics.json", "w"), indent=1)
rows = ["| clip | hand | target button (x,y,z) m | pressed | max travel mm | min hand-button mm | hand err @contact (world) mm | hand err pelvis-rel mm | pelvis drift @contact mm | pelvis drift max mm | fell |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
for k, r in res.items():
    b = tg[k]["button_face_center"]
    rows.append(f"| {k} | {tg[k]['side']} | ({b[0]:.2f},{b[1]:.2f},{b[2]:.2f}) | {'YES' if r['pressed'] else 'no'} | "
                f"{fmt(r['max_travel_m'])} | {fmt(r['min_hand_dist_m'])} | {fmt(r['hand_world_err_m'])} | "
                f"{fmt(r['hand_pelvis_rel_err_m'])} | {fmt(r['pelvis_drift_m'])} | {fmt(r['pelvis_drift_max_m'])} | "
                f"{'yes' if r['terminated'] else 'no'} |")
n = len(res)
k = sum(r["pressed"] for r in res.values())
rows.append(f"\npressed: {k}/{n}")
open(f"{run_dir}/summary.md", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
