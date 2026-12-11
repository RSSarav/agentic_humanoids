#!/usr/bin/env python
"""Grasp evaluation of recorded pick -> place cells (``pick_run.py --task t_sort_probe``), CPU only.

Per cell (``<out>/<run_id>/{pick,place}/telemetry.npz`` + ``result.json``), from the recorded simulator state:

* ``lift_hold``: the target was >= ``--lift-m`` (0.10 m) above its rest height for >= ``--hold-s`` (2 s) without a
  break (physics grasp: no attachment exists, so the cube can only be up there by finger contact + friction);
* ``slip_mm``: displacement of the cube in the palm frame (wrist pose @ palm offset) from the first lifted step to
  the end of that hold window;
* ``hand_pen_mm`` / ``hand_pen_body``: deepest hand-hull vertex inside the table-top slab over the whole cell (per-link
  Dex3 hulls, ``sim.penetration``); ``cube_pen_mm``: deepest corner of ANY cube inside the slab;
* pick / place success (detectors), fall, ``tracking_err_mm`` (pick result), ``joint_track_err_deg`` (SONIC body
  tracking over the pick: mean ``|q - q_ref|`` over the 29 joints and all steps), ``pelvis_z_min_m``, finger closure +
  contact force at the hold start (physics).

A cell whose pick ended before execution (no telemetry, e.g. approach ``out_of_workspace``) is reported as
``{"not_executed": <failure_mode>}`` and counted separately (``not_executed`` in the summary): no grasp was attempted.

Usage (sonic env; or any env with numpy/pydantic/scipy-free imports):
    .envs/sonic/bin/python scripts/orchestrator/grasp_eval_report.py runs/orchestrator/pick/real_grasp_physics_v1 \
        runs/orchestrator/pick/real_grasp_attach_v1 --json runs/orchestrator/pick/real_grasp_report.json

Example output line per cell:
    {"run": "physics_v1/t_sort_probe_L0_s0", "grasp_mode": "physics", "lift_hold": true, "slip_mm": 3.1, "hand_pen_mm": 0.6, ...}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.frames import Pose  # noqa: E402


def longest_run(mask: np.ndarray) -> tuple[int, int]:
    """(start, length) of the longest run of True.

    Example:
        >>> longest_run(np.array([0, 1, 1, 0, 1, 1, 1], bool))
        (4, 3)
    """
    best, start, cur, s0 = (0, 0), None, 0, 0
    for i, m in enumerate(np.asarray(mask, bool)):
        if m:
            if cur == 0:
                s0 = i
            cur += 1
            if cur > best[1]:
                best = (s0, cur)
        else:
            cur = 0
    del start
    return best


def cell_metrics(cell: Path, slab, sizes: dict, lift_m: float, hold_s: float, palm_off) -> dict:
    """Measured grasp numbers of one cell directory (see module docstring).

    Example (needs a recorded cell)::

        cell_metrics(Path("runs/.../t_sort_probe_L0_s0"), slab, sizes, 0.10, 2.0, (0.0415, -0.003, 0.0))["lift_hold"]
    """
    from agentic_humanoids.sim.penetration import box_corners, hand_hulls, hand_penetration

    pick = json.loads((cell / "pick" / "result.json").read_text())
    tel_p = cell / "place" / "telemetry.npz"
    tel_p = tel_p if tel_p.exists() else cell / "pick" / "telemetry.npz"
    ex = pick["provenance"]["extra"]
    if not tel_p.exists():  # the pick ended before execution (e.g. approach out_of_workspace): no grasp to measure
        gm = "physics" if str(ex.get("grasp_mode", "")).startswith("physics") else "attach"
        return {"run": f"{cell.parent.name}/{cell.name}", "grasp_mode": gm, "not_executed": ex.get("failure_mode") or pick.get("status")}
    z = np.load(tel_p, allow_pickle=False)
    oid = ex.get("object_id")
    ids = [str(x) for x in z["object_ids"]]
    j = ids.index(oid)
    side_i = 0 if ex.get("hand") == "left" else 1
    obj = z["obj_pos"][:, j]
    n0 = 0
    rest = float(obj[n0, 2])
    lifted = obj[:, 2] - rest >= lift_m
    s, n = longest_run(lifted)
    dt = float(np.median(np.diff(z["time_s"]))) if len(z["time_s"]) > 1 else 0.02
    need = int(round(hold_s / dt))
    ok = n >= need
    slip = None
    if n > 0:
        e = s + min(n, need) - 1
        def in_palm(k):
            w = Pose(z["wrist_pos"][k, side_i], z["wrist_quat"][k, side_i]) @ Pose(np.asarray(palm_off, float))
            return w.inverse().apply(obj[k])
        slip = round(1000 * float(np.linalg.norm(in_palm(e) - in_palm(s))), 1)
    names = [str(x) for x in z["hand_body_names"]] if "hand_body_names" in z.files else ["left_wrist_yaw_link", "right_wrist_yaw_link"]
    if "hand_body_pos" in z.files:
        hp, hq = z["hand_body_pos"], z["hand_body_quat"]
    else:
        hp, hq = z["wrist_pos"], z["wrist_quat"]
    hulls = hand_hulls(names)
    hand_pen, body = 0.0, None
    for k in range(len(hp)):
        d, b = hand_penetration(hulls, names, hp[k], hq[k], *slab)
        if d > hand_pen:
            hand_pen, body = d, b
    from agentic_humanoids.sim.penetration import slab_depth

    cube_pen, cube_who = 0.0, None
    for jj, o in enumerate(ids):
        if o not in sizes:
            continue
        for k in range(len(hp)):
            d = float(slab_depth(box_corners(z["obj_pos"][k, jj], z["obj_quat"][k, jj], sizes[o]), *slab).max())
            if d > cube_pen:
                cube_pen, cube_who = d, o
    m = pick.get("metrics") or {}
    place = json.loads((cell / "place" / "result.json").read_text()) if (cell / "place" / "result.json").exists() else {}
    gm = str(z["grasp_mode"]) if "grasp_mode" in z.files else "attach"
    out = {"run": f"{cell.parent.name}/{cell.name}", "grasp_mode": gm, "object": oid, "hand": ex.get("hand"),
           "pick_status": pick.get("status"), "pick_success": m.get("success"), "place_success": (place.get("metrics") or {}).get("success"),
           "fell": bool(m.get("fell")) or bool((place.get("metrics") or {}).get("fell")), "failure_mode": ex.get("failure_mode"),
           "max_lift_m": round(float((obj[:, 2] - rest).max()), 4), "lift_hold": bool(ok), "lifted_s": round(n * dt, 2),
           "slip_mm": slip, "hand_pen_mm": round(1000 * hand_pen, 1), "hand_pen_body": body, "cube_pen_mm": round(1000 * cube_pen, 1),
           "cube_pen_obj": cube_who, "tracking_err_mm": m.get("tracking_err_mm"),
           "ever_weld": bool(gm == "attach" and (z["attached"] >= 0).any())}  # fmt: skip
    if "q_ref" in z.files:  # SONIC body tracking over the whole pick: mean |q - q_ref| over the 29 joints and all steps
        zp = np.load(cell / "pick" / "telemetry.npz", allow_pickle=False)
        out["joint_track_err_deg"] = round(float(np.degrees(np.abs(zp["q"] - zp["q_ref"]).mean())), 2)
        out["pelvis_z_min_m"] = round(float(zp["root_pos"][:, 2].min()), 3)
    if "finger_contact_n" in z.files and n > 0:
        out["finger_contact_n_at_lift"] = round(float(z["finger_contact_n"][s]), 2)
        out["finger_closure_at_lift"] = round(float(z["finger_closure"][s, side_i]), 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("outs", nargs="+")
    ap.add_argument("--lift-m", type=float, default=0.10)
    ap.add_argument("--hold-s", type=float, default=2.0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.sim.grasp import GraspConfig
    from agentic_humanoids.sim.penetration import table_slab

    pc = load_pick_config()
    t = pc.scenes.table
    slab = table_slab(t["center_xy"], t["top_size"], t["height_m"], t["top_thickness_m"])
    sizes = {k: v["size"] for k, v in pc.scenes.objects.items() if v.get("shape") == "box"}
    palm = GraspConfig.from_yaml().palm_offset_m
    rows = []
    for o in a.outs:
        for cell in sorted(p.parent.parent for p in Path(o).glob("*/pick/result.json")):
            try:
                r = cell_metrics(cell, slab, sizes, a.lift_m, a.hold_s, palm)
            except Exception as e:  # noqa: BLE001 - report the cell as unreadable
                r = {"run": f"{cell.parent.name}/{cell.name}", "error": f"{type(e).__name__}: {e}"}
            rows.append(r)
            print(json.dumps(r), flush=True)
    summ = {}
    for gm in sorted({r.get("grasp_mode") for r in rows if "grasp_mode" in r}):
        rn = [r for r in rows if r.get("grasp_mode") == gm and "not_executed" in r]
        rr = [r for r in rows if r.get("grasp_mode") == gm and "not_executed" not in r]
        def mx(k):
            v = [r[k] for r in rr if r.get(k) is not None]
            return max(v) if v else None
        summ[gm] = {"cells": len(rr), "not_executed": len(rn), "lift_hold_2s": sum(r["lift_hold"] for r in rr), "pick_success": sum(bool(r["pick_success"]) for r in rr),
                    "place_success": sum(bool(r["place_success"]) for r in rr), "falls": sum(r["fell"] for r in rr),
                    "slip_mm_max": mx("slip_mm"), "hand_pen_mm_max": mx("hand_pen_mm"), "cube_pen_mm_max": mx("cube_pen_mm"),
                    "tracking_err_mm_mean": round(float(np.mean([r["tracking_err_mm"] for r in rr if r.get("tracking_err_mm") is not None])), 1)
                    if any(r.get("tracking_err_mm") is not None for r in rr) else None,
                    "joint_track_err_deg_mean": round(float(np.mean([r["joint_track_err_deg"] for r in rr if "joint_track_err_deg" in r])), 2)
                    if any("joint_track_err_deg" in r for r in rr) else None,
                    "pelvis_z_min_m": min((r["pelvis_z_min_m"] for r in rr if "pelvis_z_min_m" in r), default=None)}  # fmt: skip
    print(json.dumps({"summary": summ}, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps({"rows": rows, "summary": summ, "lift_m": a.lift_m, "hold_s": a.hold_s}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
