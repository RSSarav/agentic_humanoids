#!/usr/bin/env python3
"""Chair push in ONE MuJoCo session with the real deploy binary and a physical chair (real.sim_objects), each trial
scored from the simulator's TRUE state: where the chair ended relative to the marker, whether it tipped, whether the
robot fell, whether the hands stayed on the backrest.

The robot stands free (same session as scripts/real/touch_sim.py: elastic band released, deploy in --input-type
zmq_manager). Per trial: read the true stance; teleport the trial's chair in front of the robot (headless_sim.py
--object-place; the suite's other chairs go back to their parking spots); read the chair's true pose and turn it into
what push_chair.perceive would report (sim_objects.seen_from_truth: a perfect camera); plan (push_chair.plan_push, the
robot's planner; hand point = push_chair.sim.hand_point_offset_m, the sim robot's hand); run the walk with the arms
held (sonic_planner.py walk --upper-body, closed-loop leg odometry, as on the robot); score (sim_objects.score_push).

The chair is a stand-in: casters are low-friction sliders and every dimension and mass is an assumption
(configs/real/g1_real.yaml push_chair.sim.chair). One chair object per distinct mass in the suite; chairs are re-placed
by teleporting them in the running sim, not by restarting it.

Usage (planning machine, repo root; GPU + sim as scripts/real/touch_sim.py, configs/real/hosts.env):
  $AH_PY scripts/real/push_sim.py --suite base --out runs/real/push_sim/base
  $AH_PY scripts/real/push_sim.py --suite base --only 0 --out runs/real/push_sim/one --set push_chair.sim.chair.slide_friction=0.15
Suites: push_chair.sim.suites. --set key.sub=value overrides configs/real/g1_real.yaml (any depth; value parsed as YAML).
Optional hosts.env key AH_SIM_MESHDIR: the robot meshes, if not in <AH_GR00T_WBC_DIR>/gear_sonic/.../g1/meshes.
Output: <out>/trial_<k>/{plan.json, walk.json, upper_body.json, odom.json, result.json}, <out>/summary.json,
<out>/sim/{sim.log, deploy.log, state.csv, objects.csv, scene_objects.json, scene_objects.xml}.
Line format (the values below are made up: this bench has not been run):
  trial 0: OK  chair 0.05 m from the marker (start 1.00)  moved [+0.96, +0.01] planned [+1.00, +0.00]  yaw +2.0 deg  tilt 0.5 deg  contact 0.95  robot [+1.02, +0.01]  pelvis z min 0.74
  summary: 4 trials, 4 planned, 3 ok, 3 reached, 0 tipped, 0 fell, 3 kept contact; chair to marker mean 0.08 max 0.21 m
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from touch_sim import Session, boot_reference, overrides  # noqa: E402  (same folder)

from agentic_humanoids.real import sim_objects as so  # noqa: E402
from agentic_humanoids.real.config import DEFAULT_CONFIG, load_real_config, parse_env_file  # noqa: E402
from agentic_humanoids.real.touch_bench import load_state  # noqa: E402


def deep_merge(base: dict, over: dict) -> dict:
    """``over`` merged into ``base`` at any depth, e.g. ``deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}})`` ->
    ``{"a": {"b": 3, "c": 2}}`` (load_real_config merges one level only)."""
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(sets: list[str]):
    """The real config with ``--set`` overrides merged at any depth, and no encoder offsets: the sim's encoders read
    true (the YAML's ``encoders.offsets_deg`` are the robot's), e.g. ``load_config(["push_chair.sim.tip_deg=10"])``."""
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    ov = {k: deep_merge(raw.get(k, {}), v) if isinstance(v, dict) else v for k, v in overrides(sets).items()}
    ov["encoders"] = {**ov.get("encoders", raw.get("encoders", {})), "offsets_deg": {}}
    return load_real_config(overrides=ov)


def chair_name(mass_kg: float) -> str:
    """Object name of the chair of this mass, e.g. ``chair_name(12.0)`` -> ``"chair_12kg"``, 12.5 -> ``"chair_12p5kg"``."""
    return "chair_" + f"{float(mass_kg):g}".replace(".", "p") + "kg"


def scene_objects(cfg, trials) -> list[dict]:
    """One chair per distinct mass among ``trials``, each on its parking spot."""
    sim = cfg.push_chair.sim
    masses = sorted({float(t.mass_kg or sim.chair.mass_kg) for t in trials})
    return [{"name": chair_name(m), "type": "chair", "spec": {**sim.chair.model_dump(), "mass_kg": m},
             "pose": so.place_pose([sim.park_xy_m[0] + i * sim.park_spacing_m, sim.park_xy_m[1]], 0.0)} for i, m in enumerate(masses)]  # fmt: skip


def new_session(hosts: dict, logs: Path, boot_ref: Path, hand_flag: str, restart: int = 0) -> Session:
    """touch_sim's Session with the object flags added to the sim command; ``ses.objects`` = this session's object log."""
    sfx = f"_r{restart}" if restart else ""
    flags = f"{hand_flag} --scene-objects {logs}/scene_objects.json --object-log {logs}/objects{sfx}.csv --object-place {logs}/place.json"
    (logs / "place.json").unlink(missing_ok=True)  # a placement the last session never took
    ses = Session(hosts, logs, boot_ref, flags, restart=restart)
    ses.objects, ses.place_file, ses.base_flag = logs / f"objects{sfx}.csv", logs / "place.json", hand_flag
    return ses


def place(ses: Session, poses: dict, wait_s: float = 5.0) -> None:
    """Teleport objects in the running sim (headless_sim.py --object-place) and wait until it has taken the file."""
    done = Path(str(ses.place_file) + ".done")
    done.unlink(missing_ok=True)
    tmp = Path(str(ses.place_file) + ".tmp")
    tmp.write_text(json.dumps(poses))
    os.replace(tmp, ses.place_file)
    t = time.time() + wait_s
    while time.time() < t:
        if done.exists():
            return
        time.sleep(0.05)
    raise RuntimeError(f"the sim did not take {ses.place_file} within {wait_s} s (sim stalled?)")


def run_trial(k: int, trial, suite, cfg, ses: Session, out: Path, objects: list[dict]) -> dict:
    from agentic_humanoids.real.push_chair import plan_push

    sim = cfg.push_chair.sim
    td = out / f"trial_{k}"
    td.mkdir(parents=True, exist_ok=True)
    st = ses.now_state()
    frame = so.stance_frame(st["q"], st["root_pos"], st["root_quat"])
    name = chair_name(trial.mass_kg or sim.chair.mass_kg)
    pose = so.place_pose([trial.backrest_x_m + sim.chair.backrest_face_m, trial.chair_y_m], math.radians(trial.chair_yaw_deg), frame)
    marker = so.place_pose([trial.marker_x_m, trial.marker_y_m], 0.0, frame)[:2]
    place(ses, {o["name"]: pose if o["name"] == name else o["pose"] for o in objects})
    time.sleep(sim.place_settle_s)
    obj = so.load_object_log(ses.objects, time.time() - 0.5)["objects"][name]
    if len(obj["pos"]) == 0 or np.linalg.norm(obj["pos"][-1, :2] - pose[:2]) > sim.place_tolerance_m:
        raise RuntimeError(f"{name} is not where it was placed ({obj['pos'][-1].round(3).tolist() if len(obj['pos']) else 'no rows'} "
                           f"vs {np.round(pose[:3], 3).tolist()})")  # fmt: skip
    true_pose = np.r_[obj["pos"][-1], obj["quat"][-1]]
    rec: dict = {"trial": k, "spec": trial.model_dump(), "chair": name, "marker_xy_world": [round(float(v), 4) for v in marker],
                 "chair_pose_world": np.round(true_pose, 4).tolist(), "stance": {"origin": np.round(frame[0], 4).tolist(),
                                                                                 "yaw_deg": round(math.degrees(frame[1]), 2)},
                 "hand_point_offset_m": cfg.push_chair.hand_point_offset_m}  # fmt: skip
    p = plan_push(so.seen_from_truth(true_pose, marker, frame, cfg), cfg)
    (td / "plan.json").write_text(json.dumps(p, indent=1, default=float))
    rec.update(planned=bool(p["ok"]), plan_error=p.get("error"))
    if not p["ok"]:
        return rec
    (td / "walk.json").write_text(json.dumps(p["walk"], indent=1))
    (td / "upper_body.json").write_text(json.dumps(p["upper_body"]))
    ub = p["upper_body"]
    rec["plan"] = {"chair_displacement_m": p["chair_displacement_m"], "walk_displacement_m": p["walk"]["displacement_m"],
                   "hand_targets_m": p["hand_targets_m"], "com_support_margin_m": p["com_support_margin_m"]}  # fmt: skip
    t_send = time.time()
    walk_s = float((p["walk"].get("closed_loop") or {}).get("max_s") or p["walk"]["duration_s"])
    rec["tool_rc"] = ses.tool("sonic_planner.py", "walk", str(td / "walk.json"), "--upper-body", str(td / "upper_body.json"),
                              "--odom-iface", "lo", "--log", str(td / "odom.json"),
                              timeout=30.0 + 2.0 * float(ub["ramp_s"]) + float(ub["hold_s"]) + 2.0 * walk_s)  # fmt: skip
    time.sleep(suite.settle_s)
    t_end = time.time()
    res = so.score_push(so.load_object_log(ses.objects, t_send - 0.5, t_end), load_state(ses.state, t_send - 0.5, t_end),
                        marker, cfg, name=name, frame_yaw=frame[1])  # fmt: skip
    rec.update(res)
    rec.update(t_send_wall=round(t_send, 3), t_end_wall=round(t_end, 3))
    if (td / "odom.json").exists():
        od = json.loads((td / "odom.json").read_text())
        rec["odom"] = {key: od.get(key) for key in ("target_m", "after_settle_m", "stop_reason", "corrections", "steps")}
    time.sleep(suite.between_s)
    return rec


def line(rec: dict) -> str:
    if rec.get("plan_status") == "BENCH_ERROR":
        return f"trial {rec['trial']}: BENCH ERROR ({str(rec.get('plan_error'))[:160]})"
    if not rec.get("planned"):
        return f"trial {rec['trial']}: NOT PLANNED ({str(rec.get('plan_error'))[:160]})"
    if rec.get("error"):
        return f"trial {rec['trial']}: NOT SCORED ({rec['error']})"
    why = [w for w, bad in (("short", not rec["reached"]), ("CHAIR TIPPED", rec["chair_tipped"]), ("ROBOT FELL", rec["robot_fell"])) if bad]
    c = "n/a" if rec["contact_fraction"] is None else f"{rec['contact_fraction']:.2f}"
    v = lambda d: f"[{d[0]:+.2f}, {d[1]:+.2f}]"  # noqa: E731
    return (f"trial {rec['trial']}: {'OK' if rec['ok'] else 'FAIL (' + ', '.join(why) + ')'}  chair {rec['marker_dist_m']:.2f} m from the "
            f"marker (start {rec['marker_dist_start_m']:.2f})  moved {v(rec['chair_displacement_m'])} planned "
            f"{v(rec['plan']['chair_displacement_m'])}  yaw {rec['chair_yaw_change_deg']:+.1f} deg  tilt {rec['chair_max_tilt_deg']:.1f} deg  "
            f"contact {c}  robot {v(rec['robot_displacement_m'])}  pelvis z min {rec['min_pelvis_z_m']:.2f}")  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suite", default="base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="comma-separated trial indices of the suite to run (e.g. 0,2)")
    ap.add_argument("--set", action="append", default=[], help="config override key.sub=value (repeatable)")
    a = ap.parse_args()
    hosts = parse_env_file((REPO / "configs/real/hosts.env").read_text())
    hosts.update({k: v for k, v in os.environ.items() if k.startswith("AH_")})
    first, last = (int(v) for v in hosts["AH_SIM_CORES"].split("-"))
    if hasattr(os, "sched_setaffinity"):  # planning must not starve the sim / deploy loops
        os.sched_setaffinity(0, os.sched_getaffinity(0) - set(range(first, last + 1)))
    cfg = load_config(a.set)
    sim = cfg.push_chair.sim
    if sim.hand_point_offset_m is not None:  # plan and score with the hand the sim robot has
        cfg = cfg.model_copy(update={"push_chair": cfg.push_chair.model_copy(update={"hand_point_offset_m": sim.hand_point_offset_m})})
    if a.suite not in sim.suites:
        sys.exit(f"push_sim: no suite {a.suite!r} in push_chair.sim.suites ({sorted(sim.suites)})")
    suite = sim.suites[a.suite]
    only = None if a.only is None else {int(v) for v in a.only.split(",")}
    trials = [(k, t) for k, t in enumerate(suite.trials) if only is None or k in only]
    out = REPO / a.out if not Path(a.out).is_absolute() else Path(a.out)
    logs = out / "sim"
    logs.mkdir(parents=True, exist_ok=True)
    objects = scene_objects(cfg, [t for _, t in trials])
    (logs / "scene_objects.json").write_text(json.dumps({"objects": objects, "meshdir": hosts.get("AH_SIM_MESHDIR") or None}, indent=1))
    (out / "config.json").write_text(json.dumps({"suite": a.suite, "set": a.set, "only": a.only, "push_chair": cfg.push_chair.model_dump()},
                                                indent=1))  # fmt: skip
    from agentic_humanoids.real.export import load_writer

    writer = load_writer(hosts["AH_SONIC_DEPLOY_DIR"])
    hm = logs / "hand_mass.json"  # the Inspire hands' mass on the wrists, as touch_sim.py
    subprocess.run([hosts["AH_PY"], "-m", "agentic_humanoids.real.hand_model", "--sim-payload", str(hm)], check=True,
                   env={**os.environ, "PYTHONPATH": str(REPO / "src")})  # fmt: skip
    ses = new_session(hosts, logs, boot_reference(cfg, writer, out / "boot"), f"--hand-mass {hm}" if hm.exists() else "")
    print(f"push_sim: suite {a.suite}, {len(trials)} trials, chairs {[o['name'] for o in objects]}, GPU {ses.gpu}, port {ses.port}, "
          f"logs {logs}", flush=True)
    results = []
    try:
        ses.start(suite.stand_s)
        for k, trial in trials:
            try:
                rec = run_trial(k, trial, suite, cfg, ses, out, objects)
            except (RuntimeError, subprocess.TimeoutExpired) as e:  # sim stalled / robot down / tool hung
                rec = {"trial": k, "spec": trial.model_dump(), "planned": False, "plan_status": "BENCH_ERROR", "plan_error": str(e)}
            (out / f"trial_{k}").mkdir(parents=True, exist_ok=True)
            (out / f"trial_{k}" / "result.json").write_text(json.dumps(rec, indent=1, default=float))
            print(line(rec), flush=True)
            results.append(rec)
            if (rec.get("robot_fell") or rec.get("plan_status") == "BENCH_ERROR") and k != trials[-1][0]:
                print("push_sim: the robot fell or the bench failed; restarting the sim session", flush=True)
                ses.stop()
                ses = new_session(hosts, logs, ses.boot_ref, ses.base_flag, restart=ses.restarts + 1)
                ses.start(suite.stand_s)
    finally:
        ses.stop()
    summ = so.summarize_pushes(results)
    summ.update(suite=a.suite, set=a.set, chair=sim.chair.model_dump(), pass_tolerance_m=sim.pass_tolerance_m)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    d = summ["marker_dist_m"] or {}
    print(f"summary: {summ['n']} trials, {summ['planned']} planned, {summ['ok']} ok, {summ['reached']} reached, {summ['chair_tipped']} "
          f"tipped, {summ['robot_fell']} fell, {summ['contact_kept']} kept contact; chair to marker mean {d.get('mean')} max {d.get('max')} m",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
