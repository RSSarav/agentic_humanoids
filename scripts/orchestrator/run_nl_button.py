#!/usr/bin/env python3
"""API-3 natural-language button press (issue 081) over seeded button positions (sonic env, one GPU).

"Press the elevator button" -> gt perceiver (privileged scene graph, disclosed) -> replayed agent (golden case
``direct_001``: pre-built ``plan_sequence press_button(button_1)``, no live LLM) -> grounding -> API-2 closed loop
(approach + re-grounded reach + arm IK; condition = API default C3+S2, or ``--condition`` / ``--set``) -> button detector.
Button heights 1.00-1.30 m (spec 081: z 1.0-1.5 m within the reachable set, about 1.0-1.3 m). ``--benchmark`` turns
retries off (079 benchmark mode; spec 081 step 2). Writes one run dir per seed and ``summary.json`` (``agent_source:
"replay (pre-built outputs)"``, perception tier, condition, Wilson 95% CI; unreachable buttons counted separately).

Run:
    OMP_NUM_THREADS=4 scripts/remote/clifford/run_job.sh 6 logs/orch_m3d_nl.log .envs/sonic/bin/python \
        scripts/orchestrator/run_nl_button.py --benchmark --out runs/orchestrator/m3d/nl_button_v4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

#: seeded button faces (world, robot starts at the origin facing +x; wall faces the robot, yaw 0); z 1.00-1.30 m
POSITIONS = [(1.5, -0.3, 1.00), (1.5, -0.1, 1.05), (1.5, 0.1, 1.10), (1.5, 0.3, 1.15), (1.6, 0.0, 1.20),
             (1.7, -0.2, 1.25), (1.7, 0.0, 1.30), (1.7, 0.2, 1.00), (1.8, -0.1, 1.10), (1.8, 0.3, 1.20)]  # fmt: skip
#: error reasons that mean "outside the reachable set" (reported separately, never counted as failures; decision log).
#: Other TARGET_UNREACHABLE reasons (beyond_ik_reach, contorted_ik, ...) are failures of ours and are counted.
UNREACHABLE = ("out_of_workspace",)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--instruction", default="Press the elevator button")
    ap.add_argument("--case-id", default="direct_001")
    ap.add_argument("--n", type=int, default=len(POSITIONS))
    ap.add_argument("--fake", action="store_true", help="kinematic fake simulator (CPU smoke run)")
    ap.add_argument("--perception", default="gt", choices=["gt", "oracle", "hybrid", "learned"],
                    help="gt = privileged simulator button pose; others = perception backend on live Isaac RTX torso-camera "
                         "frames (needs AH_ISOLATE=bwrap)")
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="subset of seed indices")
    ap.add_argument("--benchmark", action="store_true", help="retries off (079 benchmark mode)")
    ap.add_argument("--set", nargs="*", default=[], help="orchestrator config overrides a.b=v")
    ap.add_argument("--condition", default=None, help="named condition (default: API default C3+S2; e.g. C3)")
    a = ap.parse_args()

    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime, execute_instruction
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime
    from agentic_humanoids.orchestrator.metrics import wilson_ci
    from agentic_humanoids.orchestrator.retry import load_retry_policy

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_orchestrator_config(a.set)
    retry = load_retry_policy([f"benchmark_mode={'true' if a.benchmark else 'false'}"])
    (out / "config_snapshot.json").write_text(json.dumps({"orchestrator": cfg.model_dump(mode="json"), "retry": retry.model_dump(mode="json"),
                                                           "set": a.set}, indent=1))  # fmt: skip
    sim, pcfg = None, None
    t0 = time.time()
    if a.fake:
        from agentic_humanoids.orchestrator.fakes import KinematicRuntime

        sim = KinematicRuntime(walk_gain=0.65)
    elif a.perception != "gt":
        import os

        from agentic_humanoids.orchestrator.isaac_runtime import IsaacButtonRuntime
        from agentic_humanoids.orchestrator.live_perception import install_live_camera

        if os.environ.get("AH_ISOLATE") == "bwrap" or "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # the bwrap namespace exposes exactly one GPU (ordinal 0)
        pcfg = install_live_camera(a.perception)
        sim = IsaacButtonRuntime(cfg, inject_scene=False, tracker_overrides={"gpu": 0})
    orch = OrchestratorRuntime.from_config(cfg, sim=sim, runs_dir=out)
    perceiver = None
    if pcfg is not None:
        from agentic_humanoids.orchestrator.live_perception import LivePerceiver

        perceiver = LivePerceiver(orch.sim, pcfg)
    print(json.dumps({"event": "launched", "s": round(time.time() - t0, 1)}), flush=True)
    rows = []
    for k, pos in enumerate(POSITIONS[: a.n]):
        if a.seeds is not None and k not in a.seeds:
            continue
        orch.sim.reset(seed=k)
        orch.sim.hold(cfg.regrounding.settle_s, name="settle")
        orch.sim.place_button(list(pos), 0.0)
        rt = InstructionRuntime.from_orchestrator(orch, runs_dir=out / f"seed{k}", retry=retry, condition=a.condition)
        if perceiver is not None:
            rt.perceiver = perceiver
        t1 = time.time()
        res = execute_instruction(a.instruction, None, rt, {"case_id": a.case_id}, run_dir=out / f"seed{k}", seed=k)
        st = res.step_results[-1] if res.step_results else None
        m = st.metrics if st else {}
        row = {"seed": k, "button_world": list(pos), "status": res.status.value,
               "decision": [f"{d.skill_id}({d.object_id})" for d in res.decisions],
               "success": m.get("success"), "max_travel_mm": m.get("max_travel_mm"), "ee_err_world_mm_at_contact": m.get("ee_err_world_mm_at_contact"),
               "approach_iterations": m.get("approach_iterations"), "errors": [e.code.value for e in res.errors],
               "error_reasons": [(e.detail or {}).get("reason") for e in res.errors],
               "escalation": (st.provenance.extra.get("escalation") if st else None),
               "approach_final": (st.provenance.extra.get("approach_final") if st else None),
               "condition": (st.provenance.extra.get("condition") if st else None), "attempts": len(res.step_results),
               "error_split_mm": (st.provenance.extra.get("error_split_mm") if st else None),
               "perceived_button_rb": [g.target.position for g in res.grounded_targets],
               "timings": res.timings.model_dump(), "wall_s": round(time.time() - t1, 1)}  # fmt: skip
        rows.append(row)
        print(json.dumps(row), flush=True)
    unreach = [r for r in rows if r["status"] != "SUCCEEDED" and any(e in UNREACHABLE for e in r["error_reasons"])]
    scored = [r for r in rows if r not in unreach]
    n = len(scored)
    ks = sum(1 for r in scored if r["status"] == "SUCCEEDED")
    decisions = sorted({tuple(r["decision"]) for r in rows})
    summ = {"instruction": a.instruction, "agent_source": "replay (pre-built outputs)", "mode": "mock/replay-only",
            "replay_case_id": a.case_id, "perception_tier": getattr(perceiver, "tier", "gt (privileged simulator state)"),
            "conditions": sorted({r["condition"] for r in rows if r.get("condition")}), "retry_benchmark_mode": bool(a.benchmark),
            "config_set": a.set, "condition_requested": a.condition, "n_total": len(rows), "n_unreachable": len(unreach), "unreachable_seeds": [r["seed"] for r in unreach],
            "n": n, "succeeded": ks,
            "rate": round(ks / max(n, 1), 3), "wilson95": [round(x, 3) for x in wilson_ci(ks, n)],
            "identical_decisions": len(decisions) == 1, "decisions": [list(d) for d in decisions], "rows": rows,
            "wall_s": round(time.time() - t0, 1), "fake_sim": bool(a.fake)}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    if hasattr(orch.sim, "close"):
        orch.sim.close()
    print(json.dumps({"event": "done", **{k: summ[k] for k in ("n_total", "n_unreachable", "n", "succeeded", "rate", "wilson95",
                                                               "identical_decisions")}}), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
