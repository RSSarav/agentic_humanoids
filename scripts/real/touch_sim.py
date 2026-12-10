#!/usr/bin/env python3
"""Touch bench: many touches in ONE MuJoCo session with the real deploy binary, each scored against a virtual box on
a table from the simulator's TRUE state (real.touch_eval): contact-point error, collisions before the touch, depth.

The robot stands free (elastic band released, deploy in --input-type zmq_manager, the real WALK=1 procedure). Per
trial: read the true stance, place the trial's box relative to it (real.touch_bench scene spec), in walk mode first
walk toward it (sonic_planner.py walk, closed-loop leg odometry, as on the robot) and re-perceive (the same world box
in the new stance's frame: a perfect camera), plan the press (real.executor.plan_press, the planner the robot uses),
stream it (stream_motion.py --manager), score it, back to planner standing (sonic_planner.py idle). The virtual world
needs no reset: each trial's box is placed relative to where the robot stands then.

Usage (planning machine, repo root; GPU + sim as scripts/real/sim_gate.sh, configs/real/hosts.env):
  $AH_PY scripts/real/touch_sim.py --suite stand --n 12 --out runs/real/touch_bench/stand_base
  $AH_PY scripts/real/touch_sim.py --suite walk --n 6 --out runs/real/touch_bench/walk_base --set executor.press_depth_m=0.01
Suites: configs/real/touch_bench.yaml. --set key.sub=value overrides configs/real/g1_real.yaml (value parsed as YAML).
Output: <out>/trial_<k>/{plan.json, reference/, result.json}, <out>/summary.json, <out>/sim/{sim.log,deploy.log,state.csv}.
Sample output (one line per trial, then the summary):
  trial 0: valid  err 0.012 m [left -0.004, up +0.011]  aim 0.015 m  depth 0.041 m  t 6.62 s
  summary: 12 trials, 12 planned, 12 touched, 11 valid, 1 with collisions; err mean 0.014 median 0.012 p90 0.024 m
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
HERE = Path(__file__).resolve().parent

from agentic_humanoids.real.config import load_real_config, parse_env_file  # noqa: E402
from agentic_humanoids.real.touch_bench import load_state, plan_geometry, rebase_scene, scene_from_spec, scene_grid, summarize  # noqa: E402
from agentic_humanoids.real.touch_eval import evaluate_trajectory, motion_frame, to_motion_frame  # noqa: E402


def overrides(sets: list[str]) -> dict:
    """``["executor.approach.enabled=true"]`` -> ``{"executor": {"approach": {"enabled": True}}}`` (any depth; YAML
    values)."""
    out: dict = {}
    for s in sets:
        k, v = s.split("=", 1)
        *path, key = k.split(".")
        d = out
        for p in path:
            d = d.setdefault(p, {})
        d[key] = yaml.safe_load(v)
    return out


class Session:
    """The sim + deploy processes of one bench run (tmux session, as scripts/real/sim_gate.sh)."""

    def __init__(self, hosts: dict, logs: Path, boot_ref: Path, hand_flag: str, restart: int = 0):
        self.h, self.L, self.boot_ref, self.hand_flag, self.restarts = hosts, logs, boot_ref, hand_flag, restart
        sfx = f"_r{restart}" if restart else ""
        self.name = f"ah_touch_{os.getpid()}{sfx}"
        self.port = 20000 + (os.getpid() + 7 * restart) % 10000
        self.state = logs / f"state{sfx}.csv"
        for f in ("release_band", "release_band.lower"):
            (logs / f).unlink(missing_ok=True)
        gpu = hosts.get("AH_SIM_GPU") or self._idle_gpu()
        first, last = (int(v) for v in hosts["AH_SIM_CORES"].split("-"))
        t1 = "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"
        self.sim_cmd = (f"cd {hosts['AH_GR00T_WBC_DIR']} && {t1} MUJOCO_GL=egl taskset -c {first} {hosts['AH_SIM_PY']} "
                        f"{HERE}/sim/headless_sim.py --band-trigger {logs}/release_band --interface lo --print-every 5 "
                        f"--stand-z 0.70 --slack-m 0.03 --state-log {self.state} {hand_flag} > {logs}/sim{sfx}.log 2>&1")
        self.dep_cmd = (f"cd {hosts['AH_SONIC_DEPLOY_DIR']} && source {hosts['AH_DEPLOY_ENV_SH']} && {t1} "
                        f"{hosts.get('AH_BENCH_DEPLOY_ENV', '')} CUDA_VISIBLE_DEVICES={gpu} taskset -c {first + 1}-{last} "
                        f"./target/release/g1_deploy_onnx_ref lo "
                        f"policy/release/model_decoder.onnx {boot_ref}/ --obs-config policy/release/observation_config.yaml "
                        f"--encoder-file policy/release/model_encoder.onnx --planner-file planner/target_vel/V2/planner_sonic.onnx "
                        f"--input-type zmq_manager --zmq-port {self.port} --output-type zmq --disable-crc-check "
                        f"--soft-stop-seconds 3 --enable-csv-logs --logs-dir {logs}/deploy{sfx} > {logs}/deploy{sfx}.log 2>&1")
        self.gpu, self.sfx = gpu, sfx

    @staticmethod
    def _idle_gpu() -> str:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout  # fmt: skip
        for line in out.splitlines():
            i, u, m = (v.strip() for v in line.split(","))
            if float(u) < 5 and float(m) < 2000:
                return i
        sys.exit("touch_sim: no GPU under 5 % utilisation and 2000 MiB; set AH_SIM_GPU")

    def _tmux(self, *a: str) -> None:
        subprocess.run(["tmux", *a], check=True)

    def _wait(self, f: Path, text: str, s: float) -> bool:
        t = time.time() + s
        while time.time() < t:
            if f.exists() and text in f.read_text(errors="replace"):
                return True
            time.sleep(0.5)
        return False

    def tool(self, script: str, *args: str, log: str = "tools.log", timeout: float = 120.0) -> int:
        with open(self.L / log, "a") as f:
            f.write(f"\n$ {script} {' '.join(args)}\n")
            f.flush()
            env = {**os.environ, "AH_JOINT_OFFSETS": self.h.get("AH_BENCH_JOINT_OFFSETS", "")}  # leg odometry
            return subprocess.run([self.h["AH_SIM_PY"], str(HERE / "robot" / script), *args, "--port", str(self.port)],
                                  stdout=f, stderr=subprocess.STDOUT, timeout=timeout, env=env).returncode  # fmt: skip

    def start(self, stand_s: float) -> None:
        self._tmux("new-session", "-d", "-s", self.name, "-n", "sim", "-x", "200", "-y", "50")
        self._tmux("send-keys", "-t", f"{self.name}:sim", self.sim_cmd, "Enter")
        if not self._wait(self.L / f"sim{self.sfx}.log", "[sim] t=", 60):
            raise RuntimeError(f"sim did not start (see {self.L}/sim{self.sfx}.log)")
        (self.L / "release_band.lower").touch()
        if not self._wait(self.L / f"sim{self.sfx}.log", "band lowered", 60):
            raise RuntimeError("band never lowered")
        self._tmux("new-window", "-t", self.name, "-n", "deploy")
        self._tmux("send-keys", "-t", f"{self.name}:deploy", self.dep_cmd, "Enter")
        if not self._wait(self.L / f"deploy{self.sfx}.log", "Init Done", 120):
            raise RuntimeError(f"deploy did not initialise (see {self.L}/deploy{self.sfx}.log)")
        time.sleep(2)
        self.tool("sonic_planner.py", "start")
        time.sleep(4)
        (self.L / "release_band").touch()
        self._wait(self.L / f"sim{self.sfx}.log", "band released", 20)
        time.sleep(stand_s)

    def stop(self) -> None:
        subprocess.run(["tmux", "send-keys", "-t", f"{self.name}:deploy", "C-c"], check=False)
        time.sleep(4)
        subprocess.run(["tmux", "kill-session", "-t", self.name], check=False)

    def now_state(self, window_s: float = 0.3) -> dict:
        """Mean of the last ``window_s`` of true state (the stance the planner sees)."""
        t = time.time()
        s = load_state(self.state, t - window_s - 0.2, t)
        if len(s["q"]) == 0:
            raise RuntimeError("no state rows (sim stalled?)")
        q = s["root_quat"][-1]
        if s["root_pos"][:, 2].min() < 0.6:
            raise RuntimeError(f"robot down (pelvis z {s['root_pos'][:, 2].min():.2f} m)")
        return {"q": s["q"].mean(0), "root_pos": s["root_pos"].mean(0), "root_quat": q / np.linalg.norm(q)}


def boot_reference(cfg, writer, out: Path) -> Path:
    """A standing reference folder for the deploy's start-up argument (zmq_manager never plays it)."""
    from agentic_humanoids.real.export import sonic_arrays, write_reference_folder
    from agentic_humanoids.schemas import CanonicalMotion

    arrays, _ = sonic_arrays(CanonicalMotion.standing(40, fps=20.0), cfg.export)
    write_reference_folder(arrays, out, "stand", writer)
    return out


def with_bias(cfg, bias):
    """``cfg`` with ``executor.target_bias_m`` replaced (per-target iterations)."""
    return cfg.model_copy(update={"executor": cfg.executor.model_copy(update={"target_bias_m": [float(v) for v in bias]})})


def next_bias(rec: dict, bias) -> list[float] | None:
    """Per-target iterative learning: the bias minus this touch's error (real.touch_bench.touch_error). None when the
    trial gives no error (not planned)."""
    from agentic_humanoids.real.touch_bench import touch_error

    e = touch_error(rec, rec["press_depth_target_m"], float(rec.get("scene", {}).get("box_yaw", 0.0))) if rec.get("planned") else None
    return None if e is None else (np.asarray(bias, float) - e).round(4).tolist()


def run_trial(k: int | str, spec: dict, suite: dict, cfg, writer, ses: Session, out: Path) -> dict:
    from agentic_humanoids.real.executor import plan_press

    td = out / f"trial_{k}"
    td.mkdir(parents=True, exist_ok=True)
    st = ses.now_state()
    frame = motion_frame(st["q"], st["root_pos"], st["root_quat"])
    scene = scene_from_spec(spec, cfg)
    rec: dict = {"trial": k, "spec": spec, "suite": suite["name"], "walk": None,
                 "press_depth_target_m": cfg.executor.press_depth_m, "target_bias_m": list(cfg.executor.target_bias_m)}
    if suite.get("walk"):
        from agentic_humanoids.orchestrator.walk import load_walk_config, plan_walk

        plan = plan_walk(plan_geometry(scene, cfg)["hand_target"], load_walk_config(list(cfg.walk.overrides)))
        (td / "walk.json").write_text(json.dumps(plan, indent=1, default=float))
        rec["walk"] = {"commanded_m": plan.get("displacement_m"), "error": plan.get("error")}
        if plan.get("needed") and not plan.get("error"):
            ses.tool("sonic_planner.py", "walk", str(td / "walk.json"), "--odom-iface", "lo", "--log", str(td / "odom.json"),
                     timeout=60.0)  # fmt: skip
            time.sleep(float(suite.get("settle_s", 2.0)))
            st2 = ses.now_state()
            frame2 = motion_frame(st2["q"], st2["root_pos"], st2["root_quat"])
            moved = to_motion_frame(np.r_[frame2[0][:2], frame[0][2]], *frame)[:2]
            rec["walk"].update(measured_m=np.round(moved, 4).tolist(), heading_change_deg=round(float(np.degrees(frame2[1] - frame[1])), 2))
            scene, frame, st = rebase_scene(scene, frame, frame2), frame2, st2
    pelvis_xy = to_motion_frame(st["root_pos"], *frame)[:2]
    rec["scene"] = scene.to_dict()
    rec["pelvis_xy_at_plan_m"] = np.round(pelvis_xy, 4).tolist()
    r = plan_press(plan_geometry(scene, cfg, bool(suite.get("edge_known", True))), cfg, td, writer, pelvis_xy=pelvis_xy.tolist(),
                   aim_from_pelvis=cfg.executor.aim_from_measured_pelvis, request_id=f"touch{k}")  # fmt: skip
    rec["plan_status"] = r["status"]
    if r["status"] != "SUCCEEDED":
        err = r.get("reason") or r["plan"].get("api1", {}).get("error") or r["plan"].get("safety", {}).get("failures")
        rec.update(planned=False, plan_error=err)
        return rec
    dur = float(r["info"]["duration_s"])
    rec["plan"] = {k_: r["plan"].get(k_) for k_ in ("press_point", "hand_target", "aim", "aim_shift_m", "lean", "approach",
                                                    "touch_check", "table_edge_x_m", "table_edge_perceived")}
    rec["plan"]["press_time_s"] = r["info"].get("press_time_s")
    t_send = time.time()
    mdir = td / "reference" / cfg.export.motion_name
    sv = ["--servo", str(mdir / "servo.json"), "--servo-iface", "lo", "--servo-log", str(td / "servo_log.json")] \
        if (mdir / "servo.json").exists() else []  # the reach servo, as on the robot (scripts/real/robot/reach_servo.py)
    ses.tool("stream_motion.py", str(mdir), "--manager", *sv, timeout=60.0 + dur)
    time.sleep(max(0.0, dur + 2.0 - (time.time() - t_send)))
    s = load_state(ses.state, t_send - 0.5, time.time())
    res = evaluate_trajectory(s["wall"] - t_send, s["q"], s["root_pos"], s["root_quat"], frame, scene, cfg,
                              side=r["plan"].get("api1", {}).get("arm") or "right")  # fmt: skip
    pel = to_motion_frame(s["root_pos"], *frame)
    rec["t_send_wall"] = round(t_send, 3)
    if (td / "servo_log.json").exists():
        rec["servo"] = json.loads((td / "servo_log.json").read_text())
    rec["plan"]["servo"] = r["plan"].get("servo")
    rec["trace"] = trace(s, t_send, frame, cfg, r["plan"].get("api1", {}).get("arm") or "right")
    rec.update(res)
    rec.update(planned=True, pelvis_max_shift_m=round(float(np.linalg.norm(pel[:, :2] - pelvis_xy, axis=1).max()), 4),
               min_pelvis_z_m=round(float(s["root_pos"][:, 2].min()), 4), fell=bool(s["root_pos"][:, 2].min() < 0.5))  # fmt: skip
    ses.tool("sonic_planner.py", "idle")
    time.sleep(float(suite.get("between_s", 3.0)))
    return rec


def trace(s: dict, t_send: float, frame, cfg, side: str, every: int = 5) -> dict:
    """The tool through the trial at 10 Hz (motion frame): time, centre, lowest point, and the tool's normal-axis
    direction (wrist-yaw x axis), for diagnosing collisions and sag."""
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies
    from agentic_humanoids.real.touch_eval import arm_points, tool_geometry

    k = np.arange(0, len(s["q"]), every)
    tw, hw = tool_geometry(cfg, side)
    pts = arm_points(s["q"][k], s["root_pos"][k], s["root_quat"][k], side, tw, hw, 1)["tool"]
    pts = to_motion_frame(pts, *frame)
    _, rot = fk_bodies(s["q"][k], s["root_pos"][k], s["root_quat"][k])
    ax = rot[:, BODY_NAMES.index(f"{side}_wrist_yaw_link"), :, 0]
    c, sy = np.cos(frame[1]), np.sin(frame[1])
    ax = np.stack([c * ax[:, 0] + sy * ax[:, 1], -sy * ax[:, 0] + c * ax[:, 1], ax[:, 2]], 1)
    return {"t_s": np.round(s["wall"][k] - t_send, 2).tolist(), "center": np.round(pts.mean(1), 4).tolist(),
            "min_z": np.round(pts[..., 2].min(1), 4).tolist(), "axis": np.round(ax, 3).tolist()}


def line(rec: dict) -> str:
    it = ""  # the trial name carries the iteration (<k>_it<i>)
    if not rec.get("planned"):
        return f"trial {rec['trial']}{it}: NOT PLANNED ({rec.get('plan_status')}: {str(rec.get('plan_error'))[:120]})"
    w = "" if not rec.get("walk") else f"  walk cmd {rec['walk'].get('commanded_m')} meas {rec['walk'].get('measured_m')}"
    if not rec["touched"]:
        return f"trial {rec['trial']}{it}: NO TOUCH  short {rec['shortfall_m']:.3f} m  aim {rec['tool_center_err_face_m']}{w}"
    e, c = rec["err_face_m"], rec["tool_center_err_face_m"]
    col = "" if not rec["collisions"] else "  COLLISION " + ", ".join(f"{x['what']}:{x['set']}@{x['t_s']}s" for x in rec["collisions"])
    return (f"trial {rec['trial']}{it}: {'valid' if rec['valid'] else 'INVALID'}  err {rec['err_m']:.3f} m [left {e[0]:+.3f}, "
            f"up {e[1]:+.3f}]  aim {float(np.linalg.norm(c)):.3f} m  depth {rec['press_depth_m']:.3f} m  t {rec['t_touch_s']:.2f} s"
            f"  entry {rec['first_entry']['set']}/{rec['first_entry']['where']}{col}{w}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suite", default="stand")
    ap.add_argument("--n", type=int, default=None, help="trials (default: the suite's n)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[], help="config override key.sub=value (repeatable)")
    ap.add_argument("--extra-hand-kg", type=float, default=0.0,
                    help="robustness test: add this mass (kg) to each wrist in the SIM only (the planner does not know)")
    ap.add_argument("--correct-offsets", action="store_true", help="the real fix under --sensor-offsets: the deploy gets "
                    "AH_JOINT_OFFSETS (needs --deploy-dir with the joint-offset patch build), the servo / odometry "
                    "encoders.offsets_deg, both = the injected joint offsets")
    ap.add_argument("--deploy-dir", default=None, help="gear_sonic_deploy tree instead of hosts.env AH_SONIC_DEPLOY_DIR")
    ap.add_argument("--sensor-offsets", default=None, help="JSON for headless_sim.py --sensor-offsets: the sim's lowstate "
                    "reads truth + offset (encoder zero / IMU tilt), to test what such an offset does to a touch")
    ap.add_argument("--only", default=None, help="comma-separated trial indices of the suite to run (e.g. 1,5,6)")
    ap.add_argument("--iterations", type=int, default=1, help="touches per target; each subtracts the previous error "
                    "from executor.target_bias_m (per-target iterative learning, e.g. a sim twin before the robot)")
    a = ap.parse_args()
    hosts = parse_env_file((REPO / "configs/real/hosts.env").read_text())
    hosts.update({k: v for k, v in os.environ.items() if k.startswith("AH_")})
    first, last = (int(v) for v in hosts["AH_SIM_CORES"].split("-"))
    if hasattr(os, "sched_setaffinity"):  # planning (arm IK per frame) must not starve the sim / deploy loops
        os.sched_setaffinity(0, os.sched_getaffinity(0) - set(range(first, last + 1)))
    suites = yaml.safe_load((REPO / "configs/real/touch_bench.yaml").read_text())["suites"]
    suite = {"name": a.suite, **suites[a.suite]}
    ov = overrides(a.set)
    injected = json.loads(Path(a.sensor_offsets).read_text()).get("joint_offsets_deg", {}) if a.sensor_offsets else {}
    # our lowstate readers (servo, odometry) correct by what the sim injects when --correct-offsets, else not at all
    ov.setdefault("encoders", {})["offsets_deg"] = injected if a.correct_offsets else {}
    cfg = load_real_config(overrides=ov)
    if a.deploy_dir:
        hosts["AH_SONIC_DEPLOY_DIR"] = str(Path(a.deploy_dir).resolve())
    if a.correct_offsets:
        from agentic_humanoids.real.encoder_offsets import deploy_env_value

        v = deploy_env_value(cfg)
        hosts["AH_BENCH_DEPLOY_ENV"], hosts["AH_BENCH_JOINT_OFFSETS"] = (f"AH_JOINT_OFFSETS={v}" if v else ""), v
        print(f"touch_sim: correcting encoder offsets {injected} in the deploy ({hosts['AH_SONIC_DEPLOY_DIR']}) and "
              "in the servo / odometry", flush=True)
    out = REPO / a.out if not Path(a.out).is_absolute() else Path(a.out)
    logs = out / "sim"
    logs.mkdir(parents=True, exist_ok=True)
    from agentic_humanoids.real.export import load_writer

    writer = load_writer(hosts["AH_SONIC_DEPLOY_DIR"])
    specs = scene_grid(a.n or int(suite["n"]), a.seed if a.seed is not None else int(suite.get("seed", 0)), suite["ranges"])
    (out / "config.json").write_text(json.dumps({"suite": suite, "set": a.set, "specs": specs}, indent=1))
    hm = logs / "hand_mass.json"
    subprocess.run([hosts["AH_PY"], "-m", "agentic_humanoids.real.hand_model", "--sim-payload", str(hm)], check=True,
                   env={**os.environ, "PYTHONPATH": str(REPO / "src")})  # fmt: skip
    if a.extra_hand_kg and hm.exists():  # a wrong sim on purpose: heavier hands lean the robot and sag the arm more
        d = json.loads(hm.read_text())
        for b in d["bodies"].values():
            k = (b["mass_kg"] + a.extra_hand_kg) / b["mass_kg"]
            b["mass_kg"], b["inertia_kgm2"] = b["mass_kg"] * k, [v * k for v in b["inertia_kgm2"]]
        d["extra_kg_robustness_test"] = a.extra_hand_kg
        hm.write_text(json.dumps(d, indent=1))
    flags = (f"--hand-mass {hm}" if hm.exists() else "") + (f" --sensor-offsets {Path(a.sensor_offsets).resolve()}"
                                                              if a.sensor_offsets else "")
    ses = Session(hosts, logs, boot_reference(cfg, writer, out / "boot"), flags)
    print(f"touch_sim: suite {a.suite}, {len(specs)} trials, GPU {ses.gpu}, port {ses.port}, logs {logs}", flush=True)
    results = []
    try:
        ses.start(float(suite.get("stand_s", 8.0)))
        only = None if a.only is None else {int(v) for v in a.only.split(",")}
        for k, spec in enumerate(specs):
            if only is not None and k not in only:
                continue
            bias = list(cfg.executor.target_bias_m)
            for it in range(a.iterations):
                name = k if a.iterations == 1 else f"{k}_it{it}"
                try:
                    rec = run_trial(name, spec, suite, with_bias(cfg, bias), writer, ses, out)
                except (RuntimeError, subprocess.TimeoutExpired) as e:  # sim stalled / tool hung: fresh session
                    rec = {"trial": name, "spec": spec, "planned": False, "plan_status": "BENCH_ERROR", "plan_error": str(e)}
                    print(f"touch_sim: trial {name}: {e}; restarting the sim session", flush=True)
                    ses.stop()
                    ses = Session(hosts, logs, ses.boot_ref, ses.hand_flag, restart=ses.restarts + 1)
                    ses.start(float(suite.get("stand_s", 8.0)))
                rec["iteration"] = it
                (out / f"trial_{name}" / "result.json").write_text(json.dumps(rec, indent=1, default=float))
                print(line(rec), flush=True)
                if rec.get("fell") or rec.get("plan_status") == "BENCH_ERROR":
                    break
                bias = next_bias(rec, bias)
                if bias is None:
                    break
            results.append(rec)  # the last iteration of each target is what the summary counts
            if rec.get("fell"):  # counted as a failure; a fresh session for the rest
                print("touch_sim: the robot fell; restarting the sim session", flush=True)
                ses.stop()
                ses = Session(hosts, logs, ses.boot_ref, ses.hand_flag, restart=ses.restarts + 1)
                ses.start(float(suite.get("stand_s", 8.0)))
    finally:
        ses.stop()
    summ = summarize(results)
    summ.update(suite=a.suite, set=a.set, walk_err_m=None)
    walks = [r["walk"] for r in results if r.get("walk") and r["walk"].get("measured_m") is not None]
    if walks:
        summ["walk_err_m"] = round(float(np.mean([np.linalg.norm(np.subtract(w["measured_m"], w["commanded_m"])) for w in walks])), 4)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    e, c, d = summ["err_m"] or {}, summ["aim_err_m"] or {}, summ["press_depth_m"] or {}
    print(f"summary: {summ['n']} trials, {summ['planned']} planned, {summ['touched']} touched, {summ['valid']} valid, "
          f"{summ['collisions']} with collisions; tool centre err mean {c.get('mean')} median {c.get('median')} "
          f"p90 {c.get('p90')} max {c.get('max')} m, bias [left, up] {summ['aim_bias_face_m']}; first-contact err mean "
          f"{e.get('mean')} m; depth mean {d.get('mean')} m", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
