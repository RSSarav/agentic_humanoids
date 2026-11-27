#!/usr/bin/env python3
"""Closed- vs open-loop button presses through API-2 (``execute_skill``) on SONIC + Isaac Lab (sonic env, one GPU).

Scenarios
  walkup6  : the six 060.1 open-loop targets (``runs/sim/clips_v1/targets.json``: button face + wall yaw, world frame),
             robot standing at the origin, skill ``press_button`` (approach + re-grounded reach). Baseline: 1/6 (060.1).
             ``--walkup-points x y z wall_yaw ...`` appends world targets (e.g. the demo button 1.6 -0.1 1.0 0).
  stand    : stand-in-place grid in the request-time robot_base frame, skill ``press_button_stand``.
  stand    : stand-in-place targets given in the world frame of the nominal spawn (robot at the origin facing +x; wall
             facing the robot), skill ``press_button_stand``.
Conditions (``--conds``, H1 labels of issue 139 in brackets): ``open`` [C1 walk-up / C1b stand: nominal pelvis, one
approach from the request pose], ``closed`` [C3: re-ground on the simulator pelvis + arm IK, plan once; approach loop],
``closed_s2`` [C3+S2: C3 + online arm servo during the pre-press hold], ``warp_arm`` / ``warp_heading`` [C2: open-loop
plan + drift warp 152 (arm re-IK / heading), no re-grounding], ``closed_noik`` [C4], ``closed_hold12`` [C3 with a 12 s
generation hold], ``c3p`` / ``c3p_s2`` [C3p / C3p+S2: perceived pelvis; ``--runtime c3p``, under ``AH_ISOLATE=bwrap``]. ``--dr on|off``
sets the tracker's domain randomization (re-drawn per reset; push events off, as eval runs it). Seeds: seed 0 = nominal spawn; seed s >= 1 perturbs the spawn (``configs/orchestrator.yaml``
``experiment``: xy in a 5 cm disc, yaw +-0.1 rad, rng 1000 + s); every condition sees the same spawn per seed.

Stalls: ``--run-timeout-s S`` ends the process with exit code 75 when one run takes longer than S seconds (a simulator
step stuck in native code; ``agentic_humanoids.common.watchdog``), after appending a ``TIMEOUT`` row to
``<out>/rows.jsonl``. ``--resume`` skips every (condition, target, seed) already in ``rows.jsonl``, so relaunching with
``--resume`` while the exit code is 75 finishes the grid without repeating a hung run.

Run (one JSON line per run on stdout -> log; summary in <out>/summary.json):
    OMP_NUM_THREADS=4 scripts/remote/clifford/run_job.sh 6 logs/orch_m2e_walkup.log .envs/sonic/bin/python \
        scripts/orchestrator/run_button_experiment.py --scenario walkup6 --conds open closed closed_s2 --seeds 0 1 2 \
        --out runs/integration/closed_loop_button/walkup_v4
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

COND_OVERRIDES = {
    "open": [],                                                                      # C1 / C1b (closed_loop=False)
    "closed": ["servo.enabled=false"],                                               # C3 (pre-registered: plan once)
    "closed_s2": ["servo.enabled=true"],                                             # C3+S2 (online arm servo)
    "warp_arm": ["servo.enabled=false", "drift_warp.enabled=true", "drift_warp.mode=arm_reik"],   # C2 (152 a)
    "warp_heading": ["servo.enabled=false", "drift_warp.enabled=true", "drift_warp.mode=heading"],  # C2 (152 b)
    "closed_noik": ["servo.enabled=false", "regrounding.ik_postpass=false", "regrounding.max_contact_error_m=1.0"],  # C4
    "closed_hold12": ["servo.enabled=false", "regrounding.generation_hold_s=12.0"],  # C3 with a 12 s generation hold
    "c3p": ["servo.enabled=false", "regrounding.pose_source=perception"],            # C3p (needs --runtime c3p)
    "c3p_s2": ["servo.enabled=true", "regrounding.pose_source=perception"],          # C3p+S2 (needs --runtime c3p)
}
COND_OVERRIDES["closed_noservo"] = COND_OVERRIDES["closed"]  # old name


def spawn_for(seed: int, xy_m: float, yaw_rad: float) -> tuple[float, float, float] | None:
    """Seed 0 -> None (nominal spawn); seed s >= 1 -> (x, y, yaw) drawn from ``default_rng(1000 + s)``."""
    if seed == 0 or (xy_m <= 0 and yaw_rad <= 0):
        return None
    rng = np.random.default_rng(1000 + int(seed))
    r, a = xy_m * np.sqrt(rng.uniform()), rng.uniform(-np.pi, np.pi)
    return (float(r * np.cos(a)), float(r * np.sin(a)), float(rng.uniform(-yaw_rad, yaw_rad)))


def walkup_targets() -> list[dict]:
    t = json.loads((REPO / "runs/sim/clips_v1/targets.json").read_text())
    return [{"name": k, "face": v["button_face_center"], "yaw": v["wall_yaw"], "frame": "world"} for k, v in t.items()]


def stand_targets(xs, ys, zs, points=None) -> list[dict]:
    pts = [tuple(points[i : i + 3]) for i in range(0, len(points), 3)] if points else list(itertools.product(xs, ys, zs))
    return [{"name": f"s_x{x:.2f}_y{y:+.2f}_z{z:.2f}", "face": [x, y, z], "yaw": 0.0, "frame": "world"} for x, y, z in pts]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", choices=["walkup6", "stand"], required=True)
    ap.add_argument("--conds", nargs="+", default=["closed", "open"], choices=sorted(COND_OVERRIDES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--targets", nargs="*", default=None, help="subset of target names")
    ap.add_argument("--xs", nargs="+", type=float, default=[0.50])
    ap.add_argument("--ys", nargs="+", type=float, default=[-0.25, -0.15])
    ap.add_argument("--zs", nargs="+", type=float, default=[0.90, 1.00, 1.10])
    ap.add_argument("--points", nargs="+", type=float, default=None, help="stand targets as x y z triples (overrides the grid)")
    ap.add_argument("--walkup-points", nargs="+", type=float, default=None,
                    help="walkup6: extra world targets as x y z wall_yaw quadruples (e.g. the demo button 1.6 -0.1 1.0 0)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="extra config overrides a.b=v for every condition")
    ap.add_argument("--fake", action="store_true", help="CPU smoke run on the kinematic fake runtime (no Isaac)")
    ap.add_argument("--runtime", choices=["isaac", "c3p"], default="isaac",
                    help="c3p = live_perception.make_c3p_runtime (RTX torso camera + wall fiducial; run with AH_ISOLATE=bwrap)")
    ap.add_argument("--dr", choices=["on", "off"], default=None,
                    help="tracker domain randomization (re-drawn per reset), push events off (eval's setting); default: the config")
    ap.add_argument("--fake-walk-gain", type=float, default=0.6)
    ap.add_argument("--run-timeout-s", type=float, default=0.0,
                    help="end the process (exit 75) when one run exceeds this many seconds; 0 = off")
    ap.add_argument("--resume", action="store_true", help="skip (cond, target, seed) already recorded in <out>/rows.jsonl")
    a = ap.parse_args()

    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    targets = walkup_targets() if a.scenario == "walkup6" else stand_targets(a.xs, a.ys, a.zs, a.points)
    if a.scenario == "walkup6" and a.walkup_points:
        wp = a.walkup_points
        targets += [{"name": f"w_x{x:.2f}_y{y:+.2f}_z{z:.2f}", "face": [x, y, z], "yaw": w, "frame": "world"}
                    for x, y, z, w in (tuple(wp[i : i + 4]) for i in range(0, len(wp) - 3, 4))]
    if a.targets:
        targets = [t for t in targets if t["name"] in a.targets]
    skill = "press_button" if a.scenario == "walkup6" else "press_button_stand"
    t0 = time.time()
    sim = None
    if a.fake:
        from agentic_humanoids.orchestrator.fakes import KinematicRuntime

        sim = KinematicRuntime(walk_gain=a.fake_walk_gain)
    import copy

    from agentic_humanoids.common.config import apply_overrides, load_config_dict
    from agentic_humanoids.orchestrator.config import OrchestratorConfig

    base = load_config_dict("orchestrator", a.set)  # snapshot: later edits of the yaml do not affect this run
    (out / "config_snapshot.json").write_text(json.dumps(base, indent=1))

    def cfg_for(cond: str) -> OrchestratorConfig:
        return OrchestratorConfig.model_validate(apply_overrides(copy.deepcopy(base), COND_OVERRIDES[cond]))

    over = None if a.dr is None else {"domain_randomization": a.dr == "on", "push_events": False}
    if a.runtime == "c3p":
        import os

        if os.environ.get("AH_ISOLATE") == "bwrap" or "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # the bwrap namespace exposes one GPU (ordinal 0)
        from agentic_humanoids.orchestrator.live_perception import make_c3p_runtime

        rt, _pcfg = make_c3p_runtime(cfg_for(a.conds[0]), backend="oracle", tracker_overrides=over, runs_dir=out)
    else:
        rt = OrchestratorRuntime.from_config(cfg_for(a.conds[0]), sim=sim, runs_dir=out, tracker_overrides=over)
    print(json.dumps({"event": "launched", "s": round(time.time() - t0, 1), "n_targets": len(targets)}), flush=True)
    from agentic_humanoids.common.runs import read_jsonl

    rows = read_jsonl(out / "rows.jsonl") if a.resume else []
    done = {(x["cond"], x["target"], x["seed"]) for x in rows}
    from agentic_humanoids.common.watchdog import RunWatchdog

    def on_timeout(key: str, elapsed_s: float) -> None:
        cond_, tgt_, seed_ = key.split("|")
        row_ = {"cond": cond_, "condition": None, "target": tgt_, "seed": int(seed_), "status": "TIMEOUT", "error": "TIMEOUT",
                "error_reason": f"no progress for {elapsed_s:.0f} s", "wall_s": round(elapsed_s, 1), "success": False}  # fmt: skip
        print(json.dumps(row_), flush=True)
        with (out / "rows.jsonl").open("a") as fh:
            fh.write(json.dumps(row_) + "\n")

    watchdog = RunWatchdog(a.run_timeout_s, on_timeout=on_timeout)
    ex = rt.cfg.experiment
    for cond, tgt, seed in itertools.product(a.conds, targets, a.seeds):
        if (cond, tgt["name"], seed) in done:
            continue
        with watchdog.guard(f"{cond}|{tgt['name']}|{seed}"):
            row = run_one(rt, cfg_for, cond, tgt, seed, skill, ex)
        rows.append(row)
        print(json.dumps(row), flush=True)
        with (out / "rows.jsonl").open("a") as fh:
            fh.write(json.dumps(row) + "\n")
    if hasattr(rt.sim, "close"):
        rt.sim.close()
    summ = {cond: summarize([x for x in rows if x["cond"] == cond]) for cond in a.conds}
    (out / "summary.json").write_text(json.dumps({"scenario": a.scenario, "skill": skill, "seeds": a.seeds, "summary": summ, "rows": rows,
                                                   "wall_s": round(time.time() - t0, 1)}, indent=1))  # fmt: skip
    print(json.dumps({"event": "done", "summary": summ, "s": round(time.time() - t0, 1)}), flush=True)
    if a.runtime == "c3p":
        import os

        os._exit(0)  # the RTX kit under bwrap does not exit after close (known issue)


def run_one(rt, cfg_for, cond: str, tgt: dict, seed: int, skill: str, ex) -> dict:
    """One API-2 run of the grid; returns its row (the JSON line written to stdout and ``rows.jsonl``)."""
    from agentic_humanoids.frames import quat_yaw
    from agentic_humanoids.orchestrator.execute_skill import execute_skill
    from agentic_humanoids.orchestrator.geometry import robot_base_pose
    from agentic_humanoids.schemas import SkillRequest

    rt.cfg = cfg_for(cond)
    if hasattr(rt.sim, "cfg"):
        rt.sim.cfg = rt.cfg
    spawn = spawn_for(seed, ex.spawn_jitter_xy_m, ex.spawn_jitter_yaw_rad)
    rt.sim.reset(seed=seed, spawn_xy_yaw=spawn)
    rt.sim.hold(rt.cfg.regrounding.settle_s, name="settle")
    p = rt.sim.pelvis_pose()
    rb = robot_base_pose(p)
    target = {"position": tgt["face"], "frame": "world", "approach_normal": [-np.cos(tgt["yaw"]), -np.sin(tgt["yaw"]), 0.0]}
    req = SkillRequest(skill_id=skill, target=target, seed=seed, closed_loop=not cond.startswith("open"),
                       request_id=f"{cond}_{tgt['name']}_s{seed}", options={"place_button": True})  # fmt: skip
    t1 = time.time()
    res = execute_skill(req, rt)
    m, pe = res.metrics, res.provenance.extra
    row = {"cond": cond, "condition": pe.get("condition"), "target": tgt["name"], "seed": seed, "status": res.status.value,
           "error": None if res.error is None else res.error.code.value, "wall_s": round(time.time() - t1, 1),
           "error_reason": None if res.error is None else (res.error.detail or {}).get("reason", (res.error.detail or {}).get("guard")),
           "spawn": None if spawn is None else [round(v, 4) for v in spawn], "yaw0": round(float(quat_yaw(rb.quat)), 4),
           **{k: m.get(k) for k in (
               "success", "max_travel_mm", "ee_err_world_mm_at_contact", "depth_err_mm", "lateral_err_mm", "ee_err_pelvis_mm",
               "tracking_err_mm", "drift_mm", "min_ee_face_dist_mm", "predicted_error_mm", "pre_ik_error_mm",
               "approach_iterations", "fell", "mpjpe_l_mm", "warp_swaps")},
           "gate_rejections": pe.get("gate_rejections"), "plan_wall_s": res.timings.generation_s,
           "generation_hold": pe.get("generation_hold"), "approach_final": pe.get("approach_final"),
           "online_correction": pe.get("online_correction"), "source": pe.get("motion_source"), "run_dir": res.run_dir,
           "hand": (pe.get("press_hand") or {}).get("side"), "activating_link": (pe.get("detector") or {}).get("activating_link"),
           "perception_landmark": (pe.get("perception_pose") or {}).get("landmark") if isinstance(pe.get("perception_pose"), dict) else None,
           "perception_tried": ((res.error.detail or {}).get("tried") if res.error is not None else None)}  # fmt: skip
    return row


def summarize(r: list[dict]) -> dict:
    """Per-condition summary: success (Wilson 95%), median world error and its split, falls, gate rejections, waits."""
    from agentic_humanoids.orchestrator.metrics import wilson_ci

    def med(key):
        v = [x[key] for x in r if x.get(key) is not None]
        return None if not v else round(float(np.median(v)), 1)

    k = sum(1 for x in r if x["success"])
    gate_runs = sum(1 for x in r if x["error"] == "TARGET_UNREACHABLE" and x.get("error_reason") == "predicted_contact_error")
    ik_reach_runs = sum(1 for x in r if x["error"] == "TARGET_UNREACHABLE" and x.get("error_reason") != "predicted_contact_error")
    holds = [x["generation_hold"]["hold_s"] for x in r if x.get("generation_hold")]
    waits = [x["plan_wall_s"] for x in r if x.get("plan_wall_s") is not None]
    fin = [x["approach_final"] for x in r if x.get("approach_final")]
    return {"condition": sorted({x["condition"] for x in r if x.get("condition")}), "n": len(r), "success": k,
            "rate": round(k / max(len(r), 1), 3), "wilson95": [round(v, 3) for v in wilson_ci(k, len(r))],
            "median_ee_err_world_mm": med("ee_err_world_mm_at_contact"), "median_predicted_error_mm": med("predicted_error_mm"),
            "median_tracking_err_mm": med("tracking_err_mm"), "median_drift_mm": med("drift_mm"),
            "falls": sum(1 for x in r if x.get("fell") or x["error"] == "ROBOT_FELL"), "gate_rejected_runs": gate_runs,
            "ik_reach_rejected_runs": ik_reach_runs,
            "gate_rejected_candidates": sum(int(x.get("gate_rejections") or 0) for x in r),
            "max_generation_hold_s": max(holds) if holds else None, "max_plan_wall_s": round(max(waits), 2) if waits else None,
            "approach_in_reach": None if not fin else f"{sum(1 for f in fin if f['in_reach'])}/{len(fin)}",
            "median_standoff_residual_m": None if not fin else round(float(np.median([f["standoff_residual_m"] for f in fin])), 3),
            "errors": sorted({x["error"] for x in r if x["error"]})}  # fmt: skip


if __name__ == "__main__":
    main()
