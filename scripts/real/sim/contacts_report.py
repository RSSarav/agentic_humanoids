#!/usr/bin/env python
"""Numbers of one contact-settings run (``scripts/real/sim/contacts_probe.sh``) from the sim record and sim log.

Phases are cut at the probe's marks (``stand 60 s``, ``walk 1.0 m``, ``turn +90 deg``, ``squat 0.40 m``,
``stand up``, ``end``); every number is ground truth from the recorded ``qpos`` (pelvis = free joint):

* stand: pelvis z mean / min, xy drift and yaw drift over the phase;
* walk: displacement in the robot's heading at the walk's start (forward, lateral) against the command, yaw change;
* turn: yaw change against +90 deg, xy drift;
* squat: min pelvis z; stand up: pelvis z at the end;
* rtf mean / min per phase (``[sim]`` status lines, by sim time); gantry catches after the release (a fall or a lost
  controller).

Run with the sim interpreter::

    $AH_SIM_PY scripts/real/sim/contacts_report.py logs/sim_robot/contacts/stock_a/record.npz \\
        --sim-log logs/sim_robot/contacts/stock_a/sim.log --walk logs/sim_robot/contacts/stock_a/walk.json --label stock_a

Example (the pure helpers)::

    >>> round(yaw_deg([0.7071068, 0.0, 0.0, 0.7071068]), 1)
    90.0
    >>> parse_status("[sim] t=42.0 rtf=1.00 pelvis_z=0.792 xy=(+0.004,-0.002) yaw=+0.3 band=off cmd=policy box_z=0.1")
    (42.0, 1.0)
"""

from __future__ import annotations

import argparse
import json
import math
import re

import numpy as np

PHASES = ["stand 60 s", "walk 1.0 m", "turn +90 deg", "squat 0.40 m", "stand up", "end"]


def yaw_deg(q) -> float:
    """Yaw (deg) of a wxyz quaternion (example: module docstring)."""
    w, x, y, z = (float(v) for v in q)
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def parse_status(line: str) -> tuple[float, float] | None:
    """``(sim t, rtf)`` of a ``[sim]`` status line, else None (example: module docstring)."""
    m = re.search(r"\[sim\] t=([\d.]+) rtf=([\d.]+)", line)
    return (float(m.group(1)), float(m.group(2))) if m else None


def track(t: np.ndarray, Q: np.ndarray, marks: list[tuple[float, str]], record: str) -> list[dict]:
    """Walk-tracking rows: each ``track <k> [dx, dy]`` mark to the next mark; ground truth (pelvis xy in the heading at
    the walk's start) against the command and the odometry log ``track_<k>_odom.json`` next to the record."""
    import os

    rows = []
    for i, (t0, txt) in enumerate(marks):
        if not txt.startswith("track "):
            continue
        t1 = next((tm for tm, tx in marks[i + 1:] if not tx.startswith("cmd ")), float(t[-1]))  # planner's own marks: "cmd ..."
        k = np.nonzero((t >= t0) & (t < t1))[0]
        if len(k) < 2:
            continue
        n = txt.split()[1]
        y0 = math.radians(yaw_deg(Q[k[0], 3:7]))
        d = Q[k[-1], :2] - Q[k[0], :2]
        gt = [math.cos(y0) * d[0] + math.sin(y0) * d[1], -math.sin(y0) * d[0] + math.cos(y0) * d[1]]
        dyaw = (yaw_deg(Q[k[-1], 3:7]) - yaw_deg(Q[k[0], 3:7]) + 180.0) % 360.0 - 180.0
        row = {"cmd_m": json.loads(txt.split(" ", 2)[2]), "truth_m": [round(v, 3) for v in gt], "time_s": round(t1 - t0, 1),
               "truth_yaw_deg": round(dyaw, 1), "pelvis_z_min": round(float(Q[k, 2].min()), 3)}
        pf = os.path.join(os.path.dirname(record), f"track_{n}.json")
        if os.path.exists(pf):
            pj = json.load(open(pf))
            if pj.get("kind") == "turn":
                row["cmd_yaw_deg"] = float(pj["turn_deg"])
            elif "closed_loop" not in pj:   # open-loop sweep: the commands sent (speed, seconds, direction)
                row.update({"speed_m_s": pj["segments"][0]["speed"], "cmd_s": round(float(pj["segments"][0]["duration_s"]), 2),
                            "sweep": pj.get("sweep")})
        f = os.path.join(os.path.dirname(record), f"track_{n}_odom.json")
        if os.path.exists(f):
            o = json.load(open(f))
            row.update({"odom_m": [round(v, 3) for v in o.get("after_settle_m", [])], "steps": o.get("steps"),
                        "mode": o.get("mode", "closed loop"), "stop_reason": o.get("stop_reason"),
                        "corrections": o.get("corrections"), "pulses": len([s for s in o.get("stops", []) if
                                                                            str(s.get("after", "")).startswith("pulse")])})
            if "facing_deg" in o or "target_deg" in o:
                row.update({"mode": "turn", "imu_stops": o.get("stops")})
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("record")
    ap.add_argument("--sim-log", required=True)
    ap.add_argument("--walk", default=None, help="the walk.json the probe sent (commanded displacement)")
    ap.add_argument("--track-only", action="store_true", help="only the walk rows (AH_PROBE_SWEEP=1 runs)")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = np.load(a.record, allow_pickle=True)
    t, Q = r["t"], r["qpos"].astype(float)
    mt = {str(x): float(tm) for tm, x in zip(r["mark_t"], r["mark_text"])}
    if a.track_only:
        rows = track(t, Q, list(zip((float(x) for x in r["mark_t"]), (str(x) for x in r["mark_text"]))), a.record)
        print(json.dumps(rows, indent=1))
        if a.out:
            with open(a.out, "w") as fh:
                json.dump({"label": a.label, "track": rows}, fh, indent=1)
        return
    missing = [p for p in PHASES if p not in mt]
    if missing:
        raise SystemExit(f"marks missing in {a.record}: {missing}")
    log = open(a.sim_log).read().splitlines()
    st = [s for s in (parse_status(ln) for ln in log) if s]
    caught = [ln for ln in log if "gantry caught" in ln]
    after = False  # catches logged after the first "gantry released"
    n_caught = 0
    for ln in log:
        after = after or "gantry released" in ln
        n_caught += after and "gantry caught" in ln

    tm = sorted(float(x) for x in r["mark_t"])

    def nxt(p0: str) -> float:  # the next mark after p0 (the walk-tracking marks follow "stand up")
        return next((x for x in tm if x > mt[p0]), float(t[-1]))

    def sl(p0: str, p1: str) -> np.ndarray:
        return np.nonzero((t >= mt[p0]) & (t < (nxt(p0) if p1 == "next" else mt[p1])))[0]

    def rtf(p0: str, p1: str) -> dict:
        v = [x for tt, x in st if mt[p0] <= tt < mt[p1]]
        return {"mean": round(float(np.mean(v)), 3), "min": round(float(np.min(v)), 3)} if v else {}

    rep: dict = {"label": a.label, "gantry_catches_after_release": n_caught, "catch_lines": caught[-3:],
                 "release_logged": any("gantry released" in ln for ln in log)}
    k = sl("stand 60 s", "walk 1.0 m")
    z = Q[k, 2]
    rep["stand"] = {"s": round(float(t[k[-1]] - t[k[0]]), 1), "pelvis_z_mean": round(float(z.mean()), 4),
                    "pelvis_z_min": round(float(z.min()), 4),
                    "xy_drift_m": round(float(np.linalg.norm(Q[k[-1], :2] - Q[k[0], :2])), 4),
                    "yaw_drift_deg": round(yaw_deg(Q[k[-1], 3:7]) - yaw_deg(Q[k[0], 3:7]), 2),
                    "rtf": rtf("stand 60 s", "walk 1.0 m")}
    k = sl("walk 1.0 m", "turn +90 deg")
    y0 = math.radians(yaw_deg(Q[k[0], 3:7]))
    dxy = Q[k[-1], :2] - Q[k[0], :2]
    fwd = math.cos(y0) * dxy[0] + math.sin(y0) * dxy[1]
    lat = -math.sin(y0) * dxy[0] + math.cos(y0) * dxy[1]
    cmd = json.load(open(a.walk))["displacement_m"]
    rep["walk"] = {"cmd_m": cmd, "forward_m": round(fwd, 4), "lateral_m": round(lat, 4),
                   "yaw_change_deg": round(yaw_deg(Q[k[-1], 3:7]) - yaw_deg(Q[k[0], 3:7]), 2),
                   "pelvis_z_min": round(float(Q[k, 2].min()), 4), "rtf": rtf("walk 1.0 m", "turn +90 deg")}
    k = sl("turn +90 deg", "squat 0.40 m")
    dyaw = (yaw_deg(Q[k[-1], 3:7]) - yaw_deg(Q[k[0], 3:7]) + 180.0) % 360.0 - 180.0
    rep["turn"] = {"cmd_deg": 90.0, "yaw_change_deg": round(dyaw, 2),
                   "xy_drift_m": round(float(np.linalg.norm(Q[k[-1], :2] - Q[k[0], :2])), 4),
                   "pelvis_z_min": round(float(Q[k, 2].min()), 4), "rtf": rtf("turn +90 deg", "squat 0.40 m")}
    k = sl("squat 0.40 m", "stand up")
    k2 = sl("stand up", "next")
    rep["squat"] = {"cmd_height_m": 0.40, "pelvis_z_min": round(float(Q[k, 2].min()), 4),
                    "pelvis_z_after_stand_up": round(float(Q[k2[-1], 2]), 4), "rtf": rtf("squat 0.40 m", "stand up")}
    rep["pelvis_z_min_overall"] = round(float(Q[sl("stand 60 s", "end"), 2].min()), 4)
    rep["track"] = track(t, Q, list(zip((float(x) for x in r["mark_t"]), (str(x) for x in r["mark_text"]))), a.record)
    print(json.dumps(rep, indent=1))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rep, fh, indent=1)


if __name__ == "__main__":
    main()
