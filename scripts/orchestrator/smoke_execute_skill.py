#!/usr/bin/env python3
"""Script-only API-2 smoke test (060.2 acceptance call; no CLI, no agent): runs ``execute_skill`` and checks the result schema.

Run (CPU fake simulator, seconds):   .envs/sonic/bin/python scripts/orchestrator/smoke_execute_skill.py --fake
Run (Isaac + SONIC, one GPU):        OMP_NUM_THREADS=4 scripts/remote/clifford/run_job.sh 6 logs/orch_smoke_api2.log \
                                         .envs/sonic/bin/python scripts/orchestrator/smoke_execute_skill.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--out", default="runs/api2_smoke")
    a = ap.parse_args()
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime, execute_skill
    from agentic_humanoids.orchestrator.geometry import robot_base_pose
    from agentic_humanoids.schemas import ExecutionResult, SkillRequest

    sim = None
    if a.fake:
        from agentic_humanoids.orchestrator.fakes import KinematicRuntime

        sim = KinematicRuntime(walk_gain=0.65)
    rt = OrchestratorRuntime.from_config(sim=sim, runs_dir=REPO / a.out)
    rt.sim.reset(seed=42)
    rt.sim.hold(1.0)
    rb = robot_base_pose(rt.sim.pelvis_pose())
    req = SkillRequest(skill_id="press_button", seed=42, slow_down_factor=1.5,
                       target={"position": [1.2, -0.15, 1.0], "frame": "robot_base",
                               "frame_pose_world": {"pos": rb.pos.tolist(), "quat_wxyz": rb.quat.tolist()}})  # fmt: skip
    res = execute_skill(req, rt)
    ExecutionResult.model_validate(json.loads(res.model_dump_json()))  # schema check
    keys = {"success", "mpjpe_l_mm", "mpjpe_g_mm", "ee_err_world_mm_at_contact", "ee_err_pelvis_mm", "min_ee_target_dist_mm", "fell", "duration_s"}
    ok = keys <= set(res.metrics) and (res.error is not None or res.status.value in ("SUCCEEDED", "TASK_FAILED", "ABORTED"))
    print(json.dumps({"status": res.status.value, "error": None if res.error is None else res.error.code.value,
                      "success": res.metrics.get("success"), "schema_ok": ok, "run_dir": res.run_dir}))  # fmt: skip
    if hasattr(rt.sim, "close"):
        rt.sim.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
