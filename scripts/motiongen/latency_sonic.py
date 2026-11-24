#!/usr/bin/env python3
"""Issue 033.2 (optional part): downstream check of the latency study's saved API-1 motions with pretrained SONIC.

Open loop, physics: each selected ``motion.npz`` of the quality arm (``runs/gen_latency/v2/requests/<id>/``) is tracked
by SONIC in the button scene (Isaac headless, DR off): reset (seed 0) -> stand 1 s -> the motion -> hold 1 s. The
button is placed at the REFERENCE hand contact (same placement as ``scripts/tracking/validate_tracking.py`` stage g2d;
after the 130 IK this is the requested target within 1 mm), so the check isolates how well SONIC tracks motions made
with each sampling config. Per motion: status (ok / fell / ...), press success (sim ButtonDetector), max button travel,
mpjpe_l (mm), pelvis drift. sonic env, one GPU:

  scripts/remote/clifford/run_job.sh <gpu> logs/gen_latency_v2_sonic.log .envs/sonic/bin/python \
      scripts/motiongen/latency_sonic.py --configs 1000/default ddim100/default ddim25/noburst --targets 0 1 2 --seeds 0

Writes ``<out>/sonic.csv`` (resumable) and prints a per-config summary; ``--summarize`` only reads the CSV (any env).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

FIELDS = ["config", "target_index", "seed", "request_id", "status", "pressed", "pressed_travel", "max_travel_mm",
          "min_hand_button_dist_mm", "mpjpe_l_mm", "pelvis_drift_m", "episode_s"]


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def summarize(rows: list[dict]) -> dict[str, dict]:
    """Per-config press rate, fall count and median tracking error of :data:`FIELDS` rows (CSV strings accepted).

    Example:
        >>> summarize([{"config": "a", "status": "ok", "pressed": "True", "mpjpe_l_mm": "30"},
        ...            {"config": "a", "status": "fell", "pressed": "False", "mpjpe_l_mm": "80"}])["a"]
        {'n': 2, 'pressed': 0.5, 'fell': 1, 'mpjpe_l_med_mm': 55.0}
    """
    out: dict[str, dict] = {}
    for c in dict.fromkeys(r["config"] for r in rows):
        rs = [r for r in rows if r["config"] == c]
        mp = [float(r["mpjpe_l_mm"]) for r in rs if r.get("mpjpe_l_mm") not in ("", None, "nan")]
        out[c] = {"n": len(rs), "pressed": sum(str(r["pressed"]) == "True" for r in rs) / len(rs),
                  "fell": sum(r["status"] == "fell" for r in rs),
                  "mpjpe_l_med_mm": float(np.median(mp)) if mp else float("nan")}
    return out


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/gen_latency/v2")
    ap.add_argument("--configs", nargs="+", default=["1000/default", "ddim100/default"])
    ap.add_argument("--targets", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args(argv)
    out = REPO / a.out
    csv_p = out / "sonic.csv"
    rows = list(csv.DictReader(open(csv_p))) if csv_p.exists() else []
    if not a.summarize:
        rows += run(a, out, csv_p, {(r["config"], int(r["target_index"]), int(r["seed"])) for r in rows})
    s = summarize([r for r in rows if r["config"] in a.configs and int(r["target_index"]) in a.targets
                   and int(r["seed"]) in a.seeds])
    for c, v in s.items():
        log("sonic", c, v)
    (out / "sonic_summary.json").write_text(json.dumps(s, indent=1))
    return s


def run(a, out: Path, csv_p: Path, done: set) -> list[dict]:
    from agentic_humanoids.motiongen.latency_study import config_slug
    from agentic_humanoids.schemas.motion import load_npz
    from agentic_humanoids.sim.config import ButtonSceneConfig
    from agentic_humanoids.tracking import SonicTracker, TrackerConfig, mpjpe_l

    spec = importlib.util.spec_from_file_location("validate_tracking", REPO / "scripts/tracking/validate_tracking.py")
    vt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vt)      # reuse its button placement + in-loop detector helpers (read-only)
    todo = [(c, t, s) for t in a.targets for s in a.seeds for c in a.configs if (c, t, s) not in done]
    if not todo:
        return []
    scene = "configs/scenes/button.yaml"
    tr = SonicTracker(TrackerConfig.load(overrides={"scene": scene}))
    dcfg = ButtonSceneConfig.from_yaml(str(REPO / scene)).detector
    log(f"tracker launched {tr.launch_seconds:.0f}s")
    new = []
    for c, t, s in todo:
        rid = f"{config_slug(c)}_t{t:02d}_s{s}"
        p = out / "requests" / rid / "motion.npz"
        row = {"config": c, "target_index": t, "seed": s, "request_id": rid}
        if not p.exists():
            row.update(status="missing")
        else:
            t0 = time.time()
            m = load_npz(str(p))
            tr.set_button([0.0, 0.0, -40.0], 0.0)
            tr.reset(seed=0)
            tr.step(50)
            seg = tr.set_motion(m, name=rid, source=str(p.relative_to(REPO)))
            placement = vt._place_button_for(tr, m)
            det, cb = vt._press_detector(tr, placement["side"])
            tr._callbacks = [cb]
            st = tr.run_until_ref_done(max_s=30, extra_hold_s=1.0)
            tr._callbacks = []
            tel = tr.telemetry_arrays()
            sel = tel["segment_id"] == seg["segment_id"]
            travel = tel.get("button_travel", np.zeros(len(tel["time_s"])))[sel]
            dr = det.result()
            rp = tel["robot_root_pos"][sel]
            row.update(status="ok" if st["status"] == "running" else st["status"], pressed=bool(dr["success"]),
                       pressed_travel=bool(vt._pressed(travel, dcfg.press_threshold_m, dcfg.min_consecutive_steps)),
                       max_travel_mm=round(1000 * float(travel.max()), 2) if len(travel) else float("nan"),
                       min_hand_button_dist_mm=None if dr["min_hand_button_dist_m"] is None
                       else round(1000 * dr["min_hand_button_dist_m"], 1),
                       mpjpe_l_mm=round(float(mpjpe_l(tel, seg=seg["segment_id"])), 2),
                       pelvis_drift_m=round(float(np.linalg.norm(rp[-1, :2] - rp[0, :2])), 4) if len(rp) else float("nan"),
                       episode_s=round(time.time() - t0, 1))
        new.append(row)
        newf = not csv_p.exists()
        with open(csv_p, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if newf:
                w.writeheader()
            w.writerow(row)
        log("sonic", row)
    tr.close()
    return new


if __name__ == "__main__":
    main()
