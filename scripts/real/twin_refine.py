#!/usr/bin/env python3
"""Sim twin refinement of a planned press: the sim gate's world-frame touch error (gate.json "touch", from the sim's
true state) is subtracted from the aim and the press is planned again from the same geometry (no new capture,
perception or agent call). The caller runs the sim gate again on the new plan (g1_task.sh plan with AH_TWIN=1).

The previous attempt is kept in <step_dir>/twin_<k>/ (plan.json, gate.json). Nothing is refined when the touch is
already within --tol, or when the gate has no touch score.

Usage (planning machine, repo root):
  $AH_PY scripts/real/twin_refine.py runs/real/<run>/step0 [--tol 0.004]
Sample output:
  TWIN error [fwd +0.031, left -0.006, up -0.012] m -> target_bias [-0.031, 0.006, 0.012]; re-planned (gate again)
  TWIN touch within 0.004 m: kept
Exit code: 0 re-planned, 3 nothing to do (kept), 1 failed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def main() -> int:
    from agentic_humanoids.real.config import load_hosts, load_real_config
    from agentic_humanoids.real.executor import plan_press
    from agentic_humanoids.real.export import load_writer
    from agentic_humanoids.real.touch_bench import touch_error

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step_dir")
    ap.add_argument("--tol", type=float, default=0.004, help="refine only above this error norm (m)")
    a = ap.parse_args()
    step = Path(a.step_dir)
    plan = json.loads((step / "plan.json").read_text())
    gate = step / "sim_gate" / "gate.json"
    t = json.loads(gate.read_text()).get("touch") if gate.exists() else None
    cfg = load_real_config()
    if not t:
        print("TWIN no touch score in the gate (sim without state.csv?): kept")
        return 3
    e = touch_error(t, cfg.executor.press_depth_m, float(plan.get("box_yaw_rad") or 0.0))
    if e is None:
        print("TWIN touch gave no error to correct: kept")
        return 3
    if float(np.linalg.norm(e)) <= a.tol:
        print(f"TWIN touch within {a.tol} m (error {np.round(e, 4).tolist()}): kept")
        return 3
    bias = np.asarray(plan.get("target_bias_m") or cfg.executor.target_bias_m, float) - e
    k = len(list(step.glob("twin_*")))
    keep = step / f"twin_{k}"
    keep.mkdir()
    shutil.copy(step / "plan.json", keep / "plan.json")
    shutil.copy(gate, keep / "gate.json")
    cfg = cfg.model_copy(update={"executor": cfg.executor.model_copy(update={"target_bias_m": bias.round(4).tolist()})})
    geo = {"center": plan["box_center"], "extents": plan["box_extents_m"], "press_point": plan["press_point"],
           "hand_target": plan["hand_target"], "yaw_rad": plan.get("box_yaw_rad"), "top_z": plan["box_top_z_m"],
           "table_z": plan.get("table_z_m"), "object_id": plan.get("object_id")}  # fmt: skip
    writer = load_writer(load_hosts()["AH_SONIC_DEPLOY_DIR"])
    shutil.rmtree(step / "reference", ignore_errors=True)
    r = plan_press(geo, cfg, step, writer, pelvis_xy=plan.get("pelvis_xy_from_feet_m"),
                   aim_from_pelvis=bool(plan.get("aim_from_pelvis", cfg.executor.aim_from_measured_pelvis)),
                   after_walk=plan.get("after_walk_m"))  # fmt: skip
    print(f"TWIN error [fwd {e[0]:+.3f}, left {e[1]:+.3f}, up {e[2]:+.3f}] m -> target_bias {bias.round(4).tolist()}; "
          f"{'re-planned (gate again)' if r['status'] == 'SUCCEEDED' else 'RE-PLAN ' + r['status']}")
    return 0 if r["status"] == "SUCCEEDED" else 1


if __name__ == "__main__":
    sys.exit(main())
