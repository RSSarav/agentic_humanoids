#!/usr/bin/env python3
"""Smoke runs of the API-2 / API-3 switches added in stream 1 (sonic env, one GPU, one Isaac process per group).

Groups (cases run in order; ``--cases`` picks a subset by name):
  main  (simulator pelvis): default condition (C3+S2) vs named C3; high buttons z 1.25 / 1.30 / 1.33 (reach escalation:
        0.30 m radius, then API-1) and 1.40 (out of workspace: answered before anything moves); API-1 clip forced (z 1.25); C5 IK-only (issue 147, 2 targets); E2 candidate_index
        (arm H = B settings); E4 target noise + true target (C3 and C1b); walk-up approach cases bp_11 seed 1 and
        bp_12 seed 2 (issue 140); API-3 seeds 2, 3 (approach failures before) and 5, 6 (high buttons before).
  c3p   (live Isaac RTX torso camera; run with AH_ISOLATE=bwrap): C3p, C3p+S2 (perception's pelvis estimator) and
        target_source=perception on a walk-up (the button is perceived from the start pose, 1.6 m away; at the 0.47 m
        press stance it is outside the torso camera's view).
  api1  (API-1 service running, ``--api1-url``): z 1.30 with ``motion_source=api1`` over HTTP (live diffusion, best-of-K).

Stand targets are button faces in the world frame of the nominal spawn (robot at the origin facing +x, wall facing it).
One JSON line per run on stdout (-> log); ``<out>/rows.jsonl`` and ``<out>/summary.json``.

Run:
    OMP_NUM_THREADS=4 scripts/remote/clifford/run_job.sh 4 logs/orch_s1_smoke_main.log .envs/sonic/bin/python \\
        scripts/orchestrator/smoke_stream1.py --group main --out runs/orchestrator/stream1/main
    AH_ISOLATE=bwrap OMP_NUM_THREADS=4 scripts/remote/clifford/run_job.sh 4 logs/orch_s1_smoke_c3p.log .envs/sonic/bin/python \\
        scripts/orchestrator/smoke_stream1.py --group c3p --out runs/orchestrator/stream1/c3p
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "orchestrator" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def S(z: float, y: float = -0.20, x: float = 0.47) -> list[float]:
    return [x, y, z]


TRUE = S(1.00)
CASES = {
    "main": [
        {"name": "default_z100", "kind": "stand", "face": S(1.00)},
        {"name": "c3_z100", "kind": "stand", "face": S(1.00), "condition": "C3"},
        {"name": "default_z125", "kind": "stand", "face": S(1.25)},
        {"name": "default_z130", "kind": "stand", "face": S(1.30)},
        {"name": "default_z133", "kind": "stand", "face": S(1.33)},
        {"name": "api1_z125", "kind": "stand", "face": S(1.25), "options": {"motion_source": "api1"}},
        {"name": "default_z140", "kind": "stand", "face": S(1.40)},
        {"name": "c5_z110", "kind": "stand", "face": S(1.10), "condition": "C5", "options": {"motion_source": "ik"}},
        {"name": "c5_z095", "kind": "stand", "face": S(0.95, -0.25), "condition": "C5", "options": {"motion_source": "ik"}},
        {"name": "e2_k3of8", "kind": "stand", "face": S(1.00), "condition": "C3", "num_candidates": 8, "options": {"candidate_index": 3}},
        {"name": "e4_c3_sig2", "kind": "stand", "face": TRUE, "condition": "C3",
         "options": {"eval_target_robot_base": TRUE, "target_noise": {"sigma_m": 0.02, "axis": "iso", "seed": 7}}},
        {"name": "e4_c1b_sig2", "kind": "stand", "face": TRUE, "condition": "C1b",
         "options": {"eval_target_robot_base": TRUE, "target_noise": {"sigma_m": 0.02, "axis": "iso", "seed": 7}}},
        {"name": "walk_bp_11_s1", "kind": "walkup", "target": "bp_11", "seed": 1},
        {"name": "walk_bp_12_s2", "kind": "walkup", "target": "bp_12", "seed": 2},
        {"name": "nl_seed2", "kind": "nl", "seed": 2},
        {"name": "nl_seed3", "kind": "nl", "seed": 3},
        {"name": "nl_seed5", "kind": "nl", "seed": 5},
        {"name": "nl_seed6", "kind": "nl", "seed": 6},
    ],
    "c3p": [
        {"name": "c3p_z100", "kind": "stand", "face": S(1.00), "condition": "C3p"},
        {"name": "c3p_s2_z110", "kind": "stand", "face": S(1.10), "condition": "C3p+S2"},
        {"name": "perc_target_walk", "kind": "walk_face", "face": [1.6, -0.1, 1.0], "options": {"target_source": "perception"}},
    ],
    "api1": [
        {"name": "api1_live_z130", "kind": "stand", "face": S(1.30), "options": {"motion_source": "api1"}},
    ],
}


def _row(name: str, res, wall: float) -> dict:
    m, pe = res.metrics, res.provenance.extra
    esc = pe.get("escalation") or []
    err = res.error
    return {"name": name, "condition": pe.get("condition"), "status": res.status.value, "error": None if err is None else err.code.value,
            "reason": None if err is None else (err.detail or {}).get("reason"),
            **{k: m.get(k) for k in ("success", "max_travel_mm", "ee_err_world_mm_at_contact", "ee_err_true_mm_at_contact",
                                     "tracking_err_mm", "drift_mm", "predicted_error_mm", "pre_ik_error_mm", "approach_iterations",
                                     "fell", "candidate_index", "cand_feasible", "score_s1", "score_s2")},
            "motion_source": pe.get("motion_source"), "online_correction": pe.get("online_correction"),
            "escalation": [{k: e.get(k) for k in ("step", "ran", "ok", "reason")} for e in esc],
            "workspace": {k: (pe.get("workspace") or {}).get(k) for k in ("reachable", "reason", "margin_m", "stance")},
            "approach_final": pe.get("approach_final"), "target_noise_delta": (pe.get("target_noise") or {}).get("delta"),
            "planned_minus_true_mm": (pe.get("true_target") or {}).get("planned_minus_true_mm"),
            "perception_pose": (pe.get("perception_pose") or {}).get("landmark") if isinstance(pe.get("perception_pose"), dict) else pe.get("perception_pose"),
            "perceived_target": pe.get("perceived_target"), "notes": pe.get("notes"), "run_dir": res.run_dir, "wall_s": round(wall, 1)}  # fmt: skip


def _save_frame(f, stem: Path) -> None:
    """Debug: rgb / instance ids / depth (npz) + labels and pixel counts (json) of one live camera frame."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    ids = np.asarray(f.obs.instance_ids)
    np.savez_compressed(f"{stem}.npz", rgb=np.asarray(f.obs.rgb), ids=ids, depth=np.asarray(f.obs.depth, dtype=np.float16))
    counts = {str(f.labels.get(int(k), k)): int(v) for k, v in zip(*np.unique(ids, return_counts=True))}
    stem.with_suffix(".json").write_text(json.dumps({"labels": {str(k): v for k, v in f.labels.items()}, "pixel_counts": counts,
                                                     "raw_id_labels": f.extra.get("raw_id_labels"),
                                                     "extrinsics_dev": f.extra.get("extrinsics_dev"),
                                                     "depth_valid_frac": float(np.mean(np.asarray(f.obs.depth) > 0)),
                                                     "rgb_mean": float(np.asarray(f.obs.rgb).mean())}, indent=1, default=str))  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--group", choices=sorted(CASES), required=True)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--api1-url", default=None)
    ap.add_argument("--fake", action="store_true", help="CPU dry run on the kinematic fake simulator (control flow only)")
    a = ap.parse_args()

    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime, execute_instruction
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime, execute_skill
    from agentic_humanoids.orchestrator.retry import load_retry_policy
    from agentic_humanoids.schemas import SkillRequest

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = [c for c in CASES[a.group] if not a.cases or c["name"] in a.cases]
    sets = list(a.set) + ([f"api1.transport=http", f"api1.url={a.api1_url}", "api1.mode=live"] if a.api1_url else [])
    cfg = load_orchestrator_config(sets)
    (out / "config_snapshot.json").write_text(json.dumps(cfg.model_dump(mode="json"), indent=1))
    t0 = time.time()
    if a.group == "c3p":
        if os.environ.get("AH_ISOLATE") == "bwrap" or "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # the bwrap namespace exposes exactly one GPU (ordinal 0)
        from agentic_humanoids.orchestrator.live_perception import make_c3p_runtime

        orch, pcfg = make_c3p_runtime(cfg, backend="oracle", runs_dir=out, target_perception=True)
        from agentic_humanoids.perception.capture.live import LiveTorsoCamera

        dbg_cam = LiveTorsoCamera(orch.sim.tr, pcfg)
    elif a.fake:
        from agentic_humanoids.orchestrator.fakes import KinematicRuntime

        orch = OrchestratorRuntime.from_config(cfg, sim=KinematicRuntime(walk_gain=0.65), runs_dir=out)
    else:
        orch = OrchestratorRuntime.from_config(cfg, runs_dir=out)
    print(json.dumps({"event": "launched", "s": round(time.time() - t0, 1), "cases": [c["name"] for c in cases]}), flush=True)
    rbx = _load("run_button_experiment")
    nlb = _load("run_nl_button")
    walk = {t["name"]: t for t in rbx.walkup_targets()}
    ex = cfg.experiment
    rows = []
    for c in cases:
        t1 = time.time()
        try:
            if c["kind"] == "nl":
                k = int(c["seed"])
                orch.sim.reset(seed=k)
                orch.sim.hold(cfg.regrounding.settle_s, name="settle")
                orch.sim.place_button(list(nlb.POSITIONS[k]), 0.0)
                rt = InstructionRuntime.from_orchestrator(orch, runs_dir=out / c["name"], retry=load_retry_policy(["benchmark_mode=true"]),
                                                          condition=c.get("condition"))  # fmt: skip
                tr = execute_instruction("Press the elevator button", None, rt, {"case_id": "direct_001"}, run_dir=out / c["name"], seed=k)
                st = tr.step_results[-1] if tr.step_results else None
                row = _row(c["name"], st, time.time() - t1) if st is not None else {"name": c["name"], "status": tr.status.value}
                row |= {"task_status": tr.status.value, "button_world": list(nlb.POSITIONS[k]),
                        "task_errors": [(e.code.value, (e.detail or {}).get("reason")) for e in tr.errors]}  # fmt: skip
            else:
                seed = int(c.get("seed", 0))
                spawn = rbx.spawn_for(seed, ex.spawn_jitter_xy_m, ex.spawn_jitter_yaw_rad)
                orch.sim.reset(seed=seed, spawn_xy_yaw=spawn)
                orch.sim.hold(cfg.regrounding.settle_s, name="settle")
                if c["kind"] == "walk_face":  # walk-up toward a wall facing the start pose (button perceived from there)
                    target = {"position": c["face"], "frame": "world", "approach_normal": [-1.0, 0.0, 0.0]}
                    skill = "press_button"
                elif c["kind"] == "walkup":
                    t = walk[c["target"]]
                    target = {"position": t["face"], "frame": "world", "approach_normal": [-np.cos(t["yaw"]), -np.sin(t["yaw"]), 0.0]}
                    skill = "press_button"
                else:
                    target = {"position": c["face"], "frame": "robot_base", "approach_normal": [-1.0, 0.0, 0.0],
                              "frame_pose_world": {"pos": [0.0, 0.0, 0.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}}  # fmt: skip
                    skill = "press_button_stand"
                opts = {"place_button": True} | dict(c.get("options") or {})
                req = SkillRequest(skill_id=skill, target=target, seed=seed, request_id=c["name"], options=opts,
                                   num_candidates=int(c.get("num_candidates", 4)))  # fmt: skip
                res = execute_skill(req, orch, condition=c.get("condition"))
                row = _row(c["name"], res, time.time() - t1)
        except Exception as e:  # noqa: BLE001 - a smoke run reports, it does not stop the group
            row = {"name": c["name"], "status": "SCRIPT_ERROR", "error": f"{type(e).__name__}: {e}"[:300], "wall_s": round(time.time() - t1, 1)}
        if a.group == "c3p" and row.get("status") != "SUCCEEDED":  # debug frame of a failed perception case
            try:
                _save_frame(dbg_cam.grab(f"post_{c['name']}", gt=[]), out / c["name"] / "post_frame")
            except Exception as e:  # noqa: BLE001
                row["dbg_frame_error"] = f"{type(e).__name__}: {e}"[:200]
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)
        with (out / "rows.jsonl").open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
    if hasattr(orch.sim, "close"):
        orch.sim.close()
    (out / "summary.json").write_text(json.dumps({"group": a.group, "set": sets, "rows": rows, "wall_s": round(time.time() - t0, 1)},
                                                 indent=1, default=str))  # fmt: skip
    print(json.dumps({"event": "done", "n": len(rows), "s": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
