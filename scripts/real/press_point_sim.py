#!/usr/bin/env python3
"""press_point bench: the scripted press-what-the-camera-sees skill (real.press_point) in MuJoCo with the real deploy
binary, called through API-2 (``execute_skill(SkillRequest(skill_id="press_point"), runtime)``) against a SOLID button:
a spring-loaded cap on a housing, optionally on a table, and hands that are boxes of the Inspire hand's size
(real.press_sim, scripts/real/sim/press_scene.py). A press is scored from the sim's contacts.

One sim session for all trials (the robot stands free, deploy in --input-type zmq_manager: scripts/real/touch_sim.py).
Per trial the button is placed relative to the robot's stance and then stays fixed in the world. The skill's runtime here:
  observe   the head camera's view of the button from the true pose: pixel + depth (real.press_point.observe_point; a
            point outside the image is not seen), with the trial's pixel / depth noise; joints and IMU as the robot reads them
  walk      scripts/real/robot/sonic_planner.py walk (closed-loop leg odometry, as on the robot)
  play      scripts/real/robot/stream_motion.py --manager with the reach servo, then the contact score
The skill is not told where the robot is or how far it walked: every look is a new camera observation.

Per trial: PRESSED = the cap travelled press_point.sim.pressed_fraction of its stroke; hand-centre err = the centre of
the pressing hand's front face to the point when it first met the cap; other contacts = anything else that met the cap,
the housing or the table. result.json keeps the old geometric score of the planned tool path as ``planned_path``.

Usage (planning machine, repo root; GPU + sim stack as scripts/real/touch_sim.py, configs/real/hosts.env):
  $AH_PY scripts/real/press_point_sim.py --suites heights,lateral,distance --out runs/real/press_point/bench
Suites: configs/real/press_point_bench.yaml. --set key.sub=value overrides configs/real/g1_real.yaml.
Output: <out>/<suite>_<k>/{press_point.json, result.json, look<i>/, walk<i>/}, <out>/summary.json, <out>/sim/.
Sample output:
  heights 2 (0.41, -0.15, 0.94): PRESSED  hand-centre err 0.011 m  travel 15.2 mm  peak 9.8 N  walks 0  right hand
  refuse 1 (0.41, -0.15, 1.20): not pressed (PERCEPTION_FAILED: look 0: the point is not in the camera's view)
  summary heights: 5 trials, 5 played, 5 pressed (cap travelled), 5 with no other contact; hand-centre error mean 0.012 max 0.018 m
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
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from touch_sim import Session, boot_reference, overrides, trace  # noqa: E402

from agentic_humanoids.frames import Pose  # noqa: E402
from agentic_humanoids.real.config import load_real_config, parse_env_file  # noqa: E402
from agentic_humanoids.real.press_point import button_geometry, observe_point, register_press_point, skill_config  # noqa: E402
from agentic_humanoids.real.press_sim import load_press_log, placement, scene_spec, score_press  # noqa: E402
from agentic_humanoids.real.touch_bench import load_state, rebase_scene  # noqa: E402
from agentic_humanoids.real.touch_eval import TouchScene, evaluate_trajectory, motion_frame, to_motion_frame  # noqa: E402
from agentic_humanoids.schemas import SkillRequest  # noqa: E402


class SimRuntime:
    """real.press_point.PressPointRuntime on the bench session: one button, fixed in the world."""

    extra: dict = {}

    def __init__(self, ses: Session, cfg, spec: dict, opts: dict, rng):
        self.ses, self.cfg, self.spec, self.opts, self.rng = ses, cfg, spec, opts, rng
        st = ses.now_state()
        self.frame0 = motion_frame(st["q"], st["root_pos"], st["root_quat"])
        g = button_geometry(spec["point"], cfg, 0.0, spec.get("table_z"), spec.get("table_edge_dx_m"))
        edge = g["table_edge_x"] if g["table_edge_x"] is not None else float(spec["point"][0])
        self.scene0 = TouchScene(np.round(g["center"], 4).tolist(), g["extents"], g["table_z"], edge, list(map(float, spec["point"])))
        o, yaw = self.frame0
        c, s = np.cos(yaw), np.sin(yaw)
        self.point_world = o + np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.asarray(spec["point"], float)
        self.looks: list[dict] = []
        self.score: dict | None = None
        # the solid button (and table) of this trial: placed in the sim's world, fixed from here on
        self.place = placement(self.frame0, spec["point"], cfg, 0.0, spec.get("table_z"), spec.get("table_edge_dx_m"))
        pf = Path(str(ses.press_spec) + ".place")
        Path(str(pf) + ".done").unlink(missing_ok=True)
        pf.write_text(json.dumps(self.place))
        t_end = time.time() + 10.0
        while pf.exists():
            if time.time() > t_end:
                raise RuntimeError("the sim did not place the button (headless_sim.py --press-scene not running?)")
            time.sleep(0.05)

    def _frame(self) -> tuple[dict, tuple]:
        st = self.ses.now_state()
        return st, motion_frame(st["q"], st["root_pos"], st["root_quat"])

    def observe(self):
        st, frame = self._frame()
        obs = observe_point(self.point_world, Pose(st["root_pos"], st["root_quat"]), st["q"], self.cfg,
                            pixel_noise_px=float(self.spec.get("pixel_noise_px", 0.0)),
                            depth_noise_m=float(self.spec.get("depth_noise_m", 0.0)),
                            rng=self.rng if self.spec.get("pixel_noise_px") or self.spec.get("depth_noise_m") else None)  # fmt: skip
        self.looks.append({"true_point": np.round(to_motion_frame(self.point_world, *frame), 4).tolist(), "seen": obs is not None})
        return obs

    def walk(self, plan: dict, step_dir: Path) -> dict:
        _, f0 = self._frame()
        self.ses.tool("sonic_planner.py", "walk", str(step_dir / "walk.json"), "--odom-iface", "lo", "--log",
                      str(step_dir / "odom.json"), timeout=90.0)  # fmt: skip
        time.sleep(float(self.opts["settle_s"]))
        _, f1 = self._frame()
        moved = to_motion_frame(np.r_[f1[0][:2], f0[0][2]], *f0)[:2]
        return {"measured_m": np.round(moved, 4).tolist(), "heading_change_deg": round(float(np.degrees(f1[1] - f0[1])), 2)}

    def play(self, reference_dir: Path, servo_json: Path | None, step_dir: Path) -> dict:
        cfg, ses = self.cfg, self.ses
        plan = json.loads((step_dir / "plan.json").read_text()) if (step_dir / "plan.json").exists() else {}
        side = (plan.get("api1") or {}).get("arm") or "right"
        dur = float((plan.get("export") or {}).get("duration_s") or 0.0) or _duration(reference_dir / cfg.export.motion_name)
        st, frame = self._frame()
        scene = rebase_scene(self.scene0, self.frame0, frame)
        pelvis_xy = to_motion_frame(st["root_pos"], *frame)[:2]
        sv = [] if servo_json is None else ["--servo", str(servo_json), "--servo-iface", "lo", "--servo-log", str(step_dir / "servo_log.json")]
        t_send = time.time()
        ses.tool("stream_motion.py", str(reference_dir / cfg.export.motion_name), "--manager", *sv, timeout=60.0 + dur)
        time.sleep(max(0.0, dur + 2.0 - (time.time() - t_send)))
        t_done = time.time()
        s = load_state(ses.state, t_send - 0.5, t_done)
        res = evaluate_trajectory(s["wall"] - t_send, s["q"], s["root_pos"], s["root_quat"], frame, scene, skill_config(cfg), side=side)
        phys = score_press(load_press_log(ses.press_log, t_send - 0.5, t_done), side, self.place["button"], cfg, t_send)
        pel = to_motion_frame(s["root_pos"], *frame)
        self.score = {"contact": phys, "planned_path": res, "scene": scene.to_dict(), "arm": side, "t_send_wall": round(t_send, 3), "duration_s": dur,
                      "frame": {"origin": np.round(frame[0], 4).tolist(), "yaw": round(float(frame[1]), 5)},
                      "pelvis_max_shift_m": round(float(np.linalg.norm(pel[:, :2] - pelvis_xy, axis=1).max()), 4),
                      "min_pelvis_z_m": round(float(s["root_pos"][:, 2].min()), 4), "fell": bool(s["root_pos"][:, 2].min() < 0.5),
                      "trace": trace(s, t_send, frame, cfg, side)}  # fmt: skip
        ses.tool("sonic_planner.py", "idle")
        return {"metrics": {"touched": phys["touched"], "valid": phys["valid"], "pressed": phys["pressed"], "fell": self.score["fell"],
                            "n_collisions": float(len(phys["collisions"])), "travel_max_m": phys["travel_max_m"],
                            "peak_force_n": phys["peak_force_n"], "tool_center_err_m": phys["err_m"]}}  # fmt: skip


def _duration(mdir: Path) -> float:
    """Seconds of a reference folder (50 Hz rows of its joint_pos.csv)."""
    return max(0, sum(1 for _ in open(mdir / "joint_pos.csv")) - 1) / 50.0


def line(rec: dict) -> str:
    p = rec["spec"]["point"]
    head = f"{rec['suite']} {rec['k']} ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}):"
    if rec["status"] != "SUCCEEDED":
        e = rec.get("error") or {}
        return f"{head} not pressed ({e.get('code')}: {str(e.get('message'))[:150]})"
    m = rec["metrics"]
    what = ("PRESSED" if m.get("pressed") else "TOUCHED, NOT PRESSED" if m.get("touched") else "NO TOUCH") + (
        "" if m.get("valid") or not m.get("touched") else " (something else touched first)")
    err = "-" if m.get("tool_center_err_m") is None else f"{m['tool_center_err_m']:.3f} m"
    return (f"{head} {what}  hand-centre err {err}  travel {1000 * m.get('travel_max_m', 0.0):.1f} mm  peak {m.get('peak_force_n', 0.0):.1f} N"
            f"  walks {int(m['n_walks'])}  {rec.get('arm')} hand" + ("  FELL" if m.get("fell") else "")
            + (f"  other contacts {int(m['n_collisions'])}" if m.get("n_collisions") else ""))


def summarize(results: list[dict]) -> dict:
    """Per suite: trials, pressed (the skill played a press), valid (the tool's first contact is the button's face,
    nothing hit before), and the tool-centre error over the touches."""
    out: dict = {}
    for name in dict.fromkeys(r["suite"] for r in results):
        rs = [r for r in results if r["suite"] == name]
        pressed = [r for r in rs if r["status"] == "SUCCEEDED"]  # the skill played a press
        errs = [r["metrics"]["tool_center_err_m"] for r in pressed if r["metrics"].get("tool_center_err_m") is not None]
        out[name] = {"n": len(rs), "played": len(pressed), "pressed": sum(bool(r["metrics"].get("pressed")) for r in pressed),
                     "clean": sum(bool(r["metrics"].get("pressed")) and bool(r["metrics"].get("valid")) and not r["metrics"].get("n_collisions") for r in pressed),
                     "touched": sum(bool(r["metrics"].get("touched")) for r in pressed),
                     "valid": sum(bool(r["metrics"].get("valid")) for r in pressed), "fell": sum(bool(r["metrics"].get("fell")) for r in pressed),
                     "walks": sum(int(r["metrics"]["n_walks"]) for r in pressed),
                     "tool_center_err_m": None if not errs else {"mean": round(float(np.mean(errs)), 4), "max": round(float(np.max(errs)), 4)},
                     "not_pressed": {f"{r['k']}": (r.get("error") or {}).get("code") for r in rs if r["status"] != "SUCCEEDED"}}  # fmt: skip
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suites", default="heights", help="comma-separated suite names of configs/real/press_point_bench.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0, help="camera-noise seed")
    ap.add_argument("--set", action="append", default=[], help="config override key.sub=value (repeatable)")
    ap.add_argument("--only", default=None, help="comma-separated trial indices to run of each suite (e.g. 3,4)")
    a = ap.parse_args()
    hosts = parse_env_file((REPO / "configs/real/hosts.env").read_text())
    hosts.update({k: v for k, v in os.environ.items() if k.startswith("AH_")})
    first, last = (int(v) for v in hosts["AH_SIM_CORES"].split("-"))
    if hasattr(os, "sched_setaffinity"):  # planning must not starve the sim / deploy loops
        os.sched_setaffinity(0, os.sched_getaffinity(0) - set(range(first, last + 1)))
    bench = yaml.safe_load((REPO / "configs/real/press_point_bench.yaml").read_text())
    opts = bench["defaults"]
    ov = overrides(a.set)
    ov.setdefault("encoders", {}).setdefault("offsets_deg", {})  # the sim's encoders have no zero offsets
    cfg = load_real_config(overrides=ov)
    out = REPO / a.out if not Path(a.out).is_absolute() else Path(a.out)
    logs = out / "sim"
    logs.mkdir(parents=True, exist_ok=True)
    from agentic_humanoids.orchestrator.execute_skill import execute_skill
    from agentic_humanoids.real.export import load_writer

    writer = load_writer(hosts["AH_SONIC_DEPLOY_DIR"])
    register_press_point(cfg, writer, out_root=out)
    only = None if a.only is None else {int(v) for v in a.only.split(",")}
    trials = [(s, k, spec) for s in a.suites.split(",") for k, spec in enumerate(bench["suites"][s]["trials"])
              if only is None or k in only]  # fmt: skip
    (out / "config.json").write_text(json.dumps({"suites": a.suites, "set": a.set, "trials": trials}, indent=1))
    hm = logs / "hand_mass.json"
    subprocess.run([hosts["AH_PY"], "-m", "agentic_humanoids.real.hand_model", "--sim-payload", str(hm)], check=True,
                   env={**os.environ, "PYTHONPATH": str(REPO / "src")})  # fmt: skip
    ps = logs / "press_scene.json"  # the solid button, table and hand boxes (real.press_sim, sim/press_scene.py)
    ps.write_text(json.dumps(scene_spec(cfg), indent=1))
    Session.press_spec, Session.press_log = ps, logs / "press_scene.csv"
    ses = Session(hosts, logs, boot_reference(cfg, writer, out / "boot"), (f"--hand-mass {hm} " if hm.exists() else "") + f"--press-scene {ps}")
    print(f"press_point_sim: {len(trials)} trials, GPU {ses.gpu}, port {ses.port}, logs {logs}", flush=True)
    rng, results = np.random.default_rng(a.seed), []

    def fresh(ses: Session) -> Session:
        ses.stop()
        ses = Session(hosts, logs, ses.boot_ref, ses.hand_flag, restart=ses.restarts + 1)
        ses.start(float(opts["stand_s"]))
        return ses

    try:
        ses.start(float(opts["stand_s"]))
        for suite, k, spec in trials:
            td = out / f"{suite}_{k}"
            rec: dict = {"suite": suite, "k": k, "spec": spec, "state_csv": str(ses.state), "t_start_wall": round(time.time(), 3)}
            try:
                rt = SimRuntime(ses, cfg, spec, opts, rng)
                req = SkillRequest(skill_id=cfg.press_point.skill_id, request_id=f"{suite}_{k}",
                                   options={key: spec[key] for key in ("table_z", "table_edge_dx_m") if key in spec})  # fmt: skip
                res = execute_skill(req, rt, run_dir=td)
                pp = (res.provenance.extra or {}).get("press_point", {}) if res.provenance else {}
                rec.update(status=res.status.value, error=None if res.error is None else {"code": res.error.code.value, "message": res.error.message},
                           metrics=res.metrics, arm=pp.get("arm"), looks=pp.get("looks"), walks=pp.get("walks"),
                           true_looks=rt.looks, score=rt.score, point_world=np.round(rt.point_world, 4).tolist(), placement=rt.place)  # fmt: skip
            except (RuntimeError, subprocess.TimeoutExpired) as e:  # sim stalled / tool hung / robot down
                rec.update(status="ERROR", error={"code": "BENCH_ERROR", "message": str(e)}, metrics={})
                print(f"press_point_sim: {suite} {k}: {e}; restarting the sim session", flush=True)
                ses = fresh(ses)
            rec["t_end_wall"] = round(time.time(), 3)
            td.mkdir(parents=True, exist_ok=True)
            (td / "result.json").write_text(json.dumps(rec, indent=1, default=float))
            print(line(rec), flush=True)
            results.append(rec)
            if rec.get("metrics", {}).get("fell"):
                print("press_point_sim: the robot fell; restarting the sim session", flush=True)
                ses = fresh(ses)
            else:
                time.sleep(float(opts["between_s"]))
    finally:
        ses.stop()
    summ = summarize(results)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    for name, s in summ.items():
        e = s["tool_center_err_m"] or {}
        print(f"summary {name}: {s['n']} trials, {s['played']} played, {s['pressed']} pressed (cap travelled), {s['clean']} with no "
              f"other contact; hand-centre error mean {e.get('mean')} max {e.get('max')} m"
              + (f"; not played {s['not_pressed']}" if s["not_pressed"] else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
