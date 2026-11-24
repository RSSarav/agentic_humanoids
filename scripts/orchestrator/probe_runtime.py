#!/usr/bin/env python3
"""Smoke probe of the orchestrator runtime (sonic env, one GPU): stand, place a button in front, plan a stand-in-place
press re-grounded on the measured pelvis (C3) and execute it; print one JSON line per trial.

Run:
    scripts/remote/clifford/run_job.sh 6 logs/orch_probe.log .envs/sonic/bin/python scripts/orchestrator/probe_runtime.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def main() -> None:
    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.geometry import press_dir_from_yaw, robot_base_pose
    from agentic_humanoids.orchestrator.isaac_runtime import IsaacButtonRuntime
    from agentic_humanoids.orchestrator.motion_bank import MotionBank
    from agentic_humanoids.orchestrator.regrounding import BankSource, nominal_pelvis, plan_press_reach
    from agentic_humanoids.frames import quat_yaw

    cfg = load_orchestrator_config()
    bank = MotionBank(cfg.path(cfg.banks.press_stand))
    t0 = time.time()
    rt = IsaacButtonRuntime(cfg)
    print(json.dumps({"event": "launched", "s": round(time.time() - t0, 1)}), flush=True)
    out = REPO / "runs/orchestrator/probe"
    targets = [(0.46, -0.18, 0.95), (0.45, -0.10, 1.05), (0.47, -0.25, 0.88)]
    for i, (x, y, z) in enumerate(targets):
        for mode in ("gt", "nominal"):
            rt.reset(seed=i)
            rt.hold(cfg.regrounding.settle_s)
            P0 = rt.pelvis_pose()
            rb = robot_base_pose(P0)
            yaw = float(quat_yaw(rb.quat))
            face = rb.apply(np.array([x, y, z]))
            rt.place_button(face, yaw)
            rt.hold(cfg.regrounding.generation_hold_s)
            P = rt.pelvis_pose() if mode == "gt" else nominal_pelvis(rb, 0.778)
            plan = plan_press_reach(face, press_dir_from_yaw(yaw), P, BankSource(bank), cfg)
            rec = {"trial": i, "mode": mode, "target_rb": [x, y, z], "plan": {k: plan.report()[k] for k in ("ok", "source", "predicted_error_mm", "pre_ik_error_mm")},
                   "pelvis0": P0.pos.round(4).tolist(), "pelvis_plan": rt.pelvis_pose().pos.round(4).tolist()}
            if plan.ok:
                seg = rt.execute(plan.motion, name="reach", align=True)
                a = rt.recorder.arrays()
                cs = seg.contact_step
                k = int(np.clip(cs, 0, len(a["step"]) - 1)) if cs is not None else None
                tip = a["hand_tip"][k, 1] if k is not None else None
                rec.update(seg=seg.to_dict(), det=rt.detector_result(),
                           tip_err_at_contact_mm=None if tip is None else round(1000 * float(np.linalg.norm(tip - plan.target_world)), 1),
                           min_tip_target_mm=round(1000 * float(np.min(np.linalg.norm(a["hand_tip"][:, 1] - plan.target_world, axis=1))), 1),
                           pelvis_at_contact=None if k is None else a["root_pos"][k].round(4).tolist(),
                           max_travel_mm=round(1000 * float(a["button_travel"].max()), 2))
                rt.save_telemetry(str(out / f"t{i}_{mode}.npz"))
            print(json.dumps(rec, default=str), flush=True)
    rt.close()
    print(json.dumps({"event": "done", "s": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
