#!/usr/bin/env python3
"""Check a sim2sim run made by scripts/real/sim_gate.sh against the plan; writes <step_dir>/sim_gate/gate.json.

With --real-logs <dir> it checks a run on the robot instead (the deploy's CSV logs from run_real.sh, copied by
scripts/real/g1_task.sh review) and writes <step_dir>/real_review.json; the pelvis height is not logged there.

Usage:
  <ah_python> scripts/real/sim_gate_eval.py runs/real/<run>/step0
  <ah_python> scripts/real/sim_gate_eval.py runs/real/<run>/step0 --real-logs runs/real/<run>/robot_logs
Sample output:
  right arm err mean 0.072 rad; fist furthest point 0.001 m short of the plan (negative = past it) at -0.2 s, aim err
  0.018 m; legs drift 0.35 rad; min pelvis z 0.756 m
  GATE PASS
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def main() -> int:
    import numpy as np

    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.sim_gate import evaluate_gate, evaluate_walk

    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step_dir")
    ap.add_argument("--real-logs", default=None, help="deploy CSV log folder of a run on the robot")
    a = ap.parse_args()
    step = Path(a.step_dir)
    cfg = load_real_config()
    plan = json.loads((step / "plan.json").read_text())
    arrays = np.load(step / "sonic_arrays.npz")
    g = step / "sim_gate"
    if a.real_logs:
        deploy, lines, out, tag = Path(a.real_logs), [], step / "real_review.json", "REAL RUN"
        if not (deploy / "motion_playing.csv").exists():
            sys.exit(f"{deploy}: no motion_playing.csv (copy the run's log folder, run_real.sh --enable-csv-logs)")
    else:
        deploy, out, tag = g / "deploy", g / "gate.json", "GATE"
        lines = (g / "sim.log").read_text().splitlines()
        walk = None
        if (g / "walk_window").exists():  # a walk ran before the press (sim_gate.sh walk chain)
            w0, w1 = (int(x) for x in (g / "walk_window").read_text().split())
            plans = [json.loads(Path(f).read_text()) for f in (g / "walk_files").read_text().split()]
            walk = evaluate_walk("\n".join(lines[max(w0 - 1, 0):w1]), plans, cfg.sim_gate)
            if (g / "odom.json").exists() and walk.get("measured_m") is not None:  # closed loop: odometry vs sim truth
                od = json.loads((g / "odom.json").read_text())
                walk["odometry_m"] = [round(float(v), 4) for v in od["after_settle_m"]]
                walk["odometry_error_m"] = round(float(sum((a - b) ** 2 for a, b in zip(od["after_settle_m"], walk["measured_m"])) ** 0.5), 4)
                walk["odometry_stop"] = od["stop_reason"]
        if (g / "sim_window").exists():  # only the status lines printed while the motion played
            a0, b0 = (int(x) for x in (g / "sim_window").read_text().split())
            lines = lines[a0:b0]
    v = evaluate_gate(deploy, arrays["joint_pos"], (plan.get("export") or {}).get("press_frame"),
                      "\n".join(lines), cfg.sim_gate, arm=(plan.get("api1") or {}).get("arm") or "right",
                      press_depth_m=cfg.executor.press_depth_m, task_frames=(plan.get("export") or {}).get("task_frames"),
                      start_edge="last" if plan.get("after_walk_m") else "first")
    if not a.real_logs and walk is not None:
        v["walk"] = walk
        v["failures"] += walk["failures"]
        v["passed"] = not v["failures"]
    out.write_text(json.dumps(v, indent=1))
    m = v["metrics"]
    if "arm_err_mean_rad" in m:
        print(f"{m['arm']} arm err mean {m['arm_err_mean_rad']:.3f} rad; fist furthest point {m.get('reach_shortfall_m')} m short "
              f"of the plan (negative = past it) at {m.get('furthest_at_s')} s; face reached at {m.get('face_reached_at_s')} s, aim err "
              f"{m.get('aim_err_m')} m; legs drift "
              f"{m['leg_drift_rad']:.3f} rad; min pelvis z {m.get('min_pelvis_z_m')} m")
    if v.get("walk"):
        w = v["walk"]
        print(f"walk: commanded {w['commanded_m']} m, measured {w['measured_m']} m, error {w['error_m']} m, heading "
              f"{w['heading_change_deg']} deg (the robot re-plans after walking; error reported, not gated)")
        if w.get("odometry_m") is not None:
            print(f"leg odometry: estimated {w['odometry_m']} m vs sim {w['measured_m']} m, error {w['odometry_error_m']} m "
                  f"(stop: {w['odometry_stop']})")
    st = m.get("start_transition") or {}
    if st:
        print(f"after ]: max |dq| {st['after_max_dq_rad_s']:.2f} rad/s, max |tau| {st['after_max_tau_nm']:.1f} Nm in the first 1 s")
    print(f"{tag} PASS" if v["passed"] else f"{tag} FAIL " + "; ".join(v["failures"]))
    return 0 if v["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
