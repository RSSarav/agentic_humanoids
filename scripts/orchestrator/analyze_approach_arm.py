#!/usr/bin/env python3
"""Approach-arm diagnostics of walk-up press runs (API-2 run directories with ``telemetry.npz`` + ``result.json``).

Per run: right-wrist height above the pelvis (world z difference) while the robot stands between the last approach
walk and the reach (settle + generation hold), the wrist drop and the pelvis displacement along the press axis in
the reach lead-in, the press events (cap travel > 0.5 mm, gaps <= 5 steps merged) with their phase relative to the
planned stroke (``before_stroke`` / ``stroke`` / ``retract``), whether the detector's first activation lies in the
planned stroke window, success and the hand error at contact. Telemetry row ``i`` is control step ``i + 1`` (50 Hz).

Reach lead-in diagnostics (``internal/results/phase2_M2E_reach_leadin_fix.md``): the stance at the hand-over (end of
the generation hold) as pelvis-over-feet (forward / lateral offset of the pelvis from the ankle midpoint, height,
pitch, foot stagger) for the measured robot, the hold reference (last approach frame) and the reach clip's first
frame; the reference pitch / height / leg changes the lead-in commands; the pelvis displacement along the press axis
over the whole lead-in (from the generation hold end, including a whole-body ``reach_leadin`` pre-pose segment) and
*after the executed plan was measured* (what the plan does not know), both up to the reach rise. ``--summary`` adds per
label the counts of the task table and the correlation of each stance factor with the lead-in displacement.

Executed clearance (verifier finding on the reach lead-in fix): the hand's front-most collision vertex at the *measured*
right-wrist pose against the button face plane, from the reach start to the arrival at the pre-press point and to the
*actual* stroke start. Actual = the clip-frame -> telemetry-row mapping rebuilt from the reach segment's hot-swaps (S2
servo updates and clearance-guard retreats; each restarts the reference at the current frame after
``drift_warp.lead_in_s``), see :func:`frame_rows`. The press events are also classified against that exact stroke
window (``phase_exact``; ``phase`` keeps the earlier approximation: planned frames + 0.1 s per swap at the end).

Run (CPU, sonic env):
    .envs/sonic/bin/python scripts/orchestrator/analyze_approach_arm.py \
        --rows fixed=runs/orchestrator/approach_arm_fix/fixed/rows.jsonl legacy=runs/orchestrator/approach_arm_fix/legacy/rows.jsonl \
        --out runs/orchestrator/approach_arm_fix/analysis.json --summary
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

STEP_S = 0.02


def press_events(travel_m: np.ndarray, force_n: np.ndarray, min_mm: float = 0.5, gap: int = 5) -> list[dict[str, Any]]:
    """Contiguous telemetry rows with cap travel > ``min_mm`` (gaps of <= ``gap`` rows merged).

    Example:
        >>> tr = np.zeros(40); tr[5:9] = 0.008; tr[11:13] = 0.002; tr[30:33] = 0.01
        >>> [(e["start"], e["end"], e["max_mm"]) for e in press_events(tr, np.zeros(40))]
        [(5, 12, 8.0), (30, 32, 10.0)]
    """
    idx = np.nonzero(np.asarray(travel_m) * 1000.0 > min_mm)[0]
    out: list[list[int]] = []
    for i in idx:
        if out and i - out[-1][1] <= gap + 1:
            out[-1][1] = int(i)
        else:
            out.append([int(i), int(i)])
    return [{"start": s, "end": e, "max_mm": round(float(np.max(travel_m[s : e + 1]) * 1000.0), 1),
             "max_n": round(float(np.max(force_n[s : e + 1])), 2), "steps_ge_5mm": int(np.sum(travel_m[s : e + 1] >= 0.005))}
            for s, e in out]  # fmt: skip


def _pitch_deg(q) -> float:
    from agentic_humanoids.orchestrator.motion_ops import pelvis_pitch_deg

    return pelvis_pitch_deg(q)


def stance(q, root_pos, root_quat) -> dict[str, float]:
    """Pelvis over the feet (mm / deg) from forward kinematics: offset of the pelvis from the ankle-roll midpoint along
    its heading (``fwd``) and to the left (``lat``), pelvis height above that midpoint (``h``), pelvis world height
    (``z``), pitch (+ = forward), stagger of the left foot ahead of the right (``stagger``).

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(1)
        >>> st = stance(m.q[0], m.root_pos[0], m.root_quat[0]); round(st["pitch"], 1), abs(st["stagger"]) < 1.0, st["h"] > 600
        (0.0, True, True)
    """
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies
    from agentic_humanoids.frames import quat_yaw

    pos, _ = fk_bodies(np.asarray(q, dtype=np.float64)[None], np.asarray(root_pos, dtype=np.float64)[None],
                       np.asarray(root_quat, dtype=np.float64)[None])  # fmt: skip
    pos = pos[0]
    la, ra = pos[BODY_NAMES.index("left_ankle_roll_link")], pos[BODY_NAMES.index("right_ankle_roll_link")]
    mid, rel = 0.5 * (la + ra), pos[0] - 0.5 * (la + ra)
    y = float(quat_yaw(np.asarray(root_quat, dtype=np.float64)))
    c, s_ = np.cos(y), np.sin(y)
    df = la - ra
    return {"fwd": round(1000 * float(c * rel[0] + s_ * rel[1]), 1), "lat": round(1000 * float(-s_ * rel[0] + c * rel[1]), 1),
            "h": round(1000 * float(rel[2]), 1), "z": round(1000 * float(np.asarray(root_pos)[2]), 1),
            "pitch": round(_pitch_deg(root_quat), 2), "stagger": round(1000 * float(c * df[0] + s_ * df[1]), 1),
            "mid": [round(float(x), 4) for x in mid]}  # fmt: skip


def _extreme(v: np.ndarray) -> float:
    """Signed value of largest magnitude (0 for an empty array).

    Example:
        >>> _extreme(np.array([0.01, -0.03, 0.02]))
        -0.03
    """
    v = np.asarray(v, dtype=np.float64)
    return 0.0 if v.size == 0 else float(v[int(np.argmax(np.abs(v)))])


def analyze_run(run_dir: str | Path, contact_window_s: float = 0.3, swap_lead_s: float = 0.1) -> dict[str, Any]:
    """Diagnostics of one walk-up run directory (see the module docstring).

    Example (needs a run directory)::

        analyze_run("runs/orchestrator/approach_arm_fix/fixed/closed_s2_bp_0_s0")["events"]   # [{'start': 1460, ...}]
    """
    from agentic_humanoids.schemas import load_npz

    d = Path(run_dir)
    res = json.loads((d / "result.json").read_text())
    t = np.load(d / "telemetry.npz")
    ex, met = res["provenance"]["extra"], res["metrics"]
    seg = ex["segment"]
    s0, n_lead = int(seg["start_step"]), int(seg["n_lead_in"])
    plan_j = json.loads((d / "plan.json").read_text()) if (d / "plan.json").exists() else {}
    side = str(plan_j.get("side") or (ex.get("press_hand") or {}).get("side") or "right")
    hi = 1 if side == "right" else 0
    root, wrist = t["root_pos"], t["wrist_pos"][:, hi]  # pressing wrist (telemetry order: left, right)
    dz = wrist[:, 2] - root[:, 2]
    yaw = float(t["button_yaw"]) if "button_yaw" in t else 0.0
    d_press = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    appr = json.loads((d / "approach.json").read_text()) if (d / "approach.json").exists() else []
    walks = [a["segment"] for a in appr if isinstance(a, dict) and a.get("segment")]
    hold = slice(int(walks[-1]["start_step"] + walks[-1]["steps"]) if walks else 0, s0)
    m = load_npz(d / "motion_reach.npz")
    ps = m.provenance.get("press_stroke", {})
    fr = 50.0 / m.fps

    def idx(f: float) -> int:
        return int(s0 + n_lead + round(f * fr))

    r_ph = next((p for p in m.phases if p.name == "reach"), None)
    rise_i = idx(r_ph.start) if r_ph is not None else s0 + n_lead
    c = int(ps.get("contact_frame", m.contact_frame or 0))
    win = (idx(c - int(ps.get("stroke_frames", 0))),
           idx(c + int(ps.get("dwell_frames", 0))) + int(round((contact_window_s + swap_lead_s * int(seg.get("swaps", 0))) / STEP_S)))
    lead_end = min(s0 + n_lead, len(root) - 1)
    disp = (root[s0 : rise_i + 1] - root[s0 - 1]) @ d_press
    # whole-body lead-in: the pre-pose segment (if any) starts at g0; the executed plan was measured at plan_row
    pre = (ex.get("reach_body_leadin") or {}).get("segment") or {}
    g0 = int(pre["start_step"]) if pre.get("start_step") is not None else s0
    late = ex.get("late_reground") or {}
    plan_row = s0 - 1 if (g0 == s0 or late.get("replanned")) else g0 - 1
    lead_all = (root[g0 : rise_i + 1] - root[g0 - 1]) @ d_press
    post = (root[plan_row + 1 : rise_i + 1] - root[plan_row]) @ d_press
    st_meas = stance(t["q"][g0 - 1], root[g0 - 1], t["root_quat"][g0 - 1])
    st_meas_rise = stance(t["q"][rise_i], root[rise_i], t["root_quat"][rise_i])
    f_ref = int(((m.provenance.get("body_lead_in") or m.provenance.get("arm_lead_in") or {}).get("frames") or 0))
    f_ref = min(f_ref, int(r_ph.start) if r_ph is not None else f_ref)
    st_clip = stance(m.q[f_ref], m.root_pos[f_ref], m.root_quat[f_ref])
    sw = reach_swaps(ex)
    pre_f = int(ps.get("pre_press_frame", 0))
    n_st = int((ex.get("clearance_guard") or {}).get("stroke_frames") or ps.get("stroke_frames", 0))  # a guard retreat lengthens it
    rows_x = frame_rows(seg, sw, m.fps, [pre_f, c - n_st, c + int(ps.get("dwell_frames", 0))])
    win_x = (rows_x[1], rows_x[2] + int(round(contact_window_s / STEP_S)))
    ev = press_events(t["button_travel"], t["button_force"])
    for e in ev:
        e["phase"] = "before_stroke" if e["start"] < win[0] else ("stroke" if e["start"] <= win[1] else "retract")
        e["phase_exact"] = "before_stroke" if e["start"] < win_x[0] else ("stroke" if e["start"] <= win_x[1] else "retract")
        e["t_s"] = [round((e["start"] + 1) * STEP_S, 2), round((e["end"] + 1) * STEP_S, 2)]
    face_t = np.asarray((ex.get("true_target") or {}).get("face_world", t["button_pos"]), dtype=np.float64)
    req_m = float(((ex.get("clearance_guard") or {}).get("required_mm") or 30.0)) / 1000.0
    clr = executed_clearance(t, face_t, d_press, s0, rows_x[1], side=side)
    clr_pre = clr[: max(1, rows_x[0] - s0 + 1)]
    xc = {"stroke_start_idx": rows_x[1], "prepress_arrival_idx": rows_x[0], "stroke_window_exact_idx": list(win_x), "reach_swaps": len(sw),
          "stroke_frames": n_st,
          "exec_clear_min_mm": None if clr.size == 0 else round(1000 * float(clr.min()), 1),
          "exec_clear_min_to_prepress_mm": None if clr_pre.size == 0 else round(1000 * float(clr_pre.min()), 1),
          "exec_clear_at_stroke_mm": None if clr.size == 0 else round(1000 * float(clr[-1]), 1),
          "exec_clear_min_before_stroke_s": None if clr.size == 0 else round((len(clr) - int(np.argmin(clr))) * STEP_S, 2),
          "exec_clear_rows_below_req": int(np.count_nonzero(clr < req_m)), "exec_clear_rows_crossing": int(np.count_nonzero(clr < 0.0)),
          "exec_clear_required_mm": round(1000 * req_m, 1), "clearance_guard": ex.get("clearance_guard")}  # fmt: skip
    xc |= stroke_depths(t, plan_j, side, face_t, d_press, win_x, hi)
    det = ex.get("detector", {})
    fa = det.get("first_activation_step")
    fa_i = None if fa is None or int(fa) < 0 else int(fa) - 1  # the detector reports -1 when nothing activated
    am = sorted(d.glob("motion_approach*.npz"), key=lambda f: int("".join(ch for ch in f.stem if ch.isdigit()) or 0))
    am_last = load_npz(am[-1]) if am else None
    arm = (am_last.provenance.get("approach_prefix") or {}) if am_last is not None else {}
    st_hold = stance(am_last.q[-1], am_last.root_pos[-1], am_last.root_quat[-1]) if am_last is not None else None
    feet_mv = None
    if rise_i < len(root):
        feet_mv = round(float(np.linalg.norm(np.asarray(st_meas_rise["mid"]) - np.asarray(st_meas["mid"]))) * 1000.0, 1)
    legs = np.arange(12)
    moved = [a.get("moved_m") for a in appr if isinstance(a, dict) and a.get("walk")]
    cmd = [float(np.linalg.norm(a["commanded_xy"])) for a in appr if isinstance(a, dict) and a.get("walk")]
    return {
        "run_dir": str(d.relative_to(REPO)) if d.is_absolute() and REPO in d.parents else str(d),
        "status": res["status"], "success": bool(met.get("success")),
        "approach_walks": len(walks), "approach_arm_last_walk": arm,
        "walk_gain": [None if mv is None else round(mv / max(c, 1e-9), 3) for mv, c in zip(moved, cmd)],
        "hold_s": round((hold.stop - hold.start) * STEP_S, 2),
        "hold_wrist_dz_max_m": None if hold.stop <= hold.start else round(float(np.max(dz[hold])), 3),
        "hold_wrist_dz_mean_m": None if hold.stop <= hold.start else round(float(np.mean(dz[hold])), 3),
        "leadin_wrist_drop_m": round(float(dz[s0 - 1] - dz[lead_end]), 3), "leadin_end_wrist_dz_m": round(float(dz[lead_end]), 3),
        "leadin_pelvis_press_mm": round(float((root[lead_end] - root[s0 - 1]) @ d_press) * 1000.0, 1),
        "prerise_pelvis_press_max_mm": round(float(np.max(disp)) * 1000.0, 1),
        "reach_arm_lead_in": ex.get("reach_arm_lead_in"),
        "stroke_window_idx": list(win), "events": ev, "n_events": len(ev),
        "phases": [e["phase"] for e in ev], "first_activation_idx": fa_i,
        "first_activation_in_stroke": None if fa_i is None else bool(win[0] <= fa_i <= win[1]),
        "first_activation_phase": None if fa_i is None else next((e["phase"] for e in ev if e["start"] <= fa_i <= e["end"]), "none"),
        "first_activation_phase_exact": None if fa_i is None else next((e["phase_exact"] for e in ev if e["start"] <= fa_i <= e["end"]), "none"),
        "prestroke_events_exact": [e for e in ev if e["phase_exact"] == "before_stroke"],
        "ee_err_world_mm_at_contact": met.get("ee_err_world_mm_at_contact"), "drift_mm": met.get("drift_mm"),
        "max_travel_mm": met.get("max_travel_mm"), "servo_swaps": seg.get("swaps"),
        # reach lead-in diagnostics (all mm / deg; press axis = button yaw)
        "reach_leadin_mode": ex.get("reach_leadin", "arms"), "late_reground": late or None,
        "corrective_steps": len(ex.get("corrective_steps") or []), "detector_rule": det.get("rule"),
        "leadin_pelvis_press_extreme_mm": round(_extreme(lead_all) * 1000.0, 1),
        "postplan_pelvis_press_extreme_mm": round(_extreme(post) * 1000.0, 1),
        "leadin_feet_shift_mm": feet_mv,
        "stance_measured": {k: v for k, v in st_meas.items() if k != "mid"},
        "stance_hold_ref": None if st_hold is None else {k: v for k, v in st_hold.items() if k != "mid"},
        "stance_reach_ref": {k: v for k, v in st_clip.items() if k != "mid"},
        "cmd_dpitch_ref_deg": None if st_hold is None else round(st_clip["pitch"] - st_hold["pitch"], 2),
        "cmd_dpitch_meas_deg": round(st_clip["pitch"] - st_meas["pitch"], 2),
        "cmd_dz_mm": round(st_clip["z"] - st_meas["z"], 1),
        "cmd_dfwd_mm": round(st_clip["fwd"] - st_meas["fwd"], 1),
        "cmd_dlegs_max_rad": round(float(np.abs(np.asarray(m.q[f_ref, legs]) - np.asarray(t["q"][g0 - 1, legs])).max()), 3),
        "hold_ref_dlegs_max_rad": None if am_last is None else round(float(np.abs(np.asarray(m.q[f_ref, legs]) - np.asarray(am_last.q[-1, legs])).max()), 3),
        "measured_dpitch_deg": round(st_meas_rise["pitch"] - st_meas["pitch"], 2),
        "prebefore_events": [e for e in ev if e["phase"] == "before_stroke"],
        # pre-freeze round: pressing hand + contacting link, stroke follow, corrective-step feet
        "side": side, "activating_link": det.get("activating_link"), "activating_body": det.get("activating_body"),
        "stroke_follow": ex.get("stroke_follow"), "press_hand": ex.get("press_hand"),
        "corrective_feet_moved_m": [c.get("feet_moved_m") for c in (ex.get("corrective_steps") or [])],
        "corrective_pelvis_moved_m": [c.get("moved_m") for c in (ex.get("corrective_steps") or [])],
    } | xc  # fmt: skip


def stroke_depths(t, plan_j: dict[str, Any], side: str, face_w, press_dir_w, win: tuple[int, int], hi: int) -> dict[str, Any]:
    """Press depth past the cap face in the exact stroke window (mm, + = past the face): the REFERENCE hand tip (tracker
    ``q_ref``) evaluated on the MEASURED pelvis (yaw-only, the plan convention; ``_full_`` = full orientation) = the
    commanded depth SONIC is asked for, the measured hand
    tip (telemetry ``hand_tip``), and the pelvis movement along the press axis from the stroke start to the deepest
    reference row. Empty dict when the telemetry has no ``q_ref`` / the plan no ``tip_local``.

    Example (needs a run)::

        stroke_depths(np.load(run / "telemetry.npz"), json.load(open(run / "plan.json")), "right", face, d, (900, 960), 1)
    """
    from agentic_humanoids.frames import quat_to_mat
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    if "q_ref" not in t or not plan_j.get("tip_local"):
        return {}
    a, b = max(0, int(win[0])), min(int(win[1]), len(t["q_ref"]) - 1)
    if b <= a:
        return {}
    rr = np.arange(a, b + 1)
    ch = ArmChain(side, tuple(float(x) for x in plan_j["tip_local"]))
    from agentic_humanoids.frames import quat_from_yaw, quat_yaw

    tip_p = ch.tip_pos(np.asarray(t["q_ref"][rr], dtype=np.float64))
    rq = np.asarray(t["root_quat"][rr], dtype=np.float64)
    R = np.stack([quat_to_mat(q) for q in rq])
    Ry = np.stack([quat_to_mat(quat_from_yaw(float(quat_yaw(q)))) for q in rq])  # plan / servo convention (yaw-only)
    tip_w = np.einsum("nij,nj->ni", R, tip_p) + np.asarray(t["root_pos"][rr], dtype=np.float64)
    tip_y = np.einsum("nij,nj->ni", Ry, tip_p) + np.asarray(t["root_pos"][rr], dtype=np.float64)
    dv = np.asarray(press_dir_w, dtype=np.float64)
    dv = dv / np.linalg.norm(dv)
    f0 = float(np.asarray(face_w, dtype=np.float64) @ dv)
    ref_full = tip_w @ dv - f0
    ref_dep = tip_y @ dv - f0
    hand_dep = np.asarray(t["hand_tip"][rr, hi], dtype=np.float64) @ dv - f0
    front = -executed_clearance(t, face_w, press_dir_w, a, b + 1, side=side)  # hand's front-most collision vertex
    j = int(np.argmax(ref_dep))
    pel = (np.asarray(t["root_pos"][rr[j]], dtype=np.float64) - np.asarray(t["root_pos"][rr[0]], dtype=np.float64)) @ dv
    return {"cmd_depth_on_measured_max_mm": round(1000 * float(ref_dep.max()), 1),
            "cmd_depth_on_measured_full_max_mm": round(1000 * float(ref_full.max()), 1), "hand_depth_max_mm": round(1000 * float(hand_dep.max()), 1),
            "hand_front_depth_max_mm": None if front.size == 0 else round(1000 * float(front.max()), 1),
            "pelvis_press_stroke_mm": round(1000 * float(pel), 1) + 0.0}  # fmt: skip


def frame_rows(seg: dict[str, Any], swaps: list[tuple[int, int]], fps: float, frames, lead_steps: int = 5,
               time_scale: float = 1.0) -> list[int]:
    """Telemetry row at which the reach segment first tracks each clip frame in ``frames``, given its hot-swaps
    ``(segment step, clip frame)`` (the swapped reference restarts at that frame after ``lead_steps``; same mapping as
    ``ArmServo``: ``frame = base + floor((k - k0 - n_lead) * fps * time_scale / 50)``).

    Example:
        >>> seg = {"start_step": 100, "n_lead_in": 0}
        >>> frame_rows(seg, [], 20.0, [0, 10, 40])                    # no swap: 2.5 rows per frame
        [100, 125, 200]
        >>> frame_rows(seg, [(60, 24)], 20.0, [10, 40])               # a swap at step 60 delays later frames by ~5 rows
        [125, 206]
    """
    maps = [(0, 0, int(seg.get("n_lead_in", 0)))]  # (base frame, k0, n_lead)
    for k_s, f_s in sorted(swaps):
        maps.append((int(f_s), int(k_s) + 1, int(lead_steps)))
    out = []
    for f in frames:
        k_best = None
        for j, (base, k0, nl) in enumerate(maps):
            k = k0 + nl + max(0, int(np.ceil((f - base) * 50.0 / (fps * time_scale) - 1e-9)))
            k_end = maps[j + 1][1] - 1 if j + 1 < len(maps) else None
            if k_end is None or k <= k_end:
                if f >= base or j == 0:
                    k_best = k
                    break
        out.append(int(seg["start_step"]) + int(k_best if k_best is not None else maps[-1][1] + maps[-1][2]))
    return out


def reach_swaps(ex: dict[str, Any], min_update_mm: float = 5.0) -> list[tuple[int, int]]:
    """Hot-swaps of the reach segment from ``provenance.extra``: S2 servo updates (logged shift >= ``min_update_mm``)
    and clearance-guard retreats, as ``(segment step, clip frame)``.

    Example:
        >>> reach_swaps({"online_correction_log": [{"step": 10, "frame": 40, "cmd_shift_mm": 2.0}, {"step": 25, "frame": 42, "cmd_shift_mm": 30.0}],
        ...              "clearance_guard_log": [{"step": 5, "frame": 20, "swap": True}, {"step": 25, "frame": 42, "swap": True}]})
        [(5, 20), (25, 42)]
    """
    sw = {(int(e["step"]), int(e["frame"])) for e in ex.get("online_correction_log") or []
          if (e["swap"] if "swap" in e else float(e.get("cmd_shift_mm", 0.0)) >= min_update_mm)}  # fmt: skip
    sw |= {(int(e["step"]), int(e["frame"])) for e in ex.get("clearance_guard_log") or [] if e.get("swap")}
    sw |= {(int(e["step"]), int(e["frame"])) for e in ex.get("stroke_follow_log") or [] if e.get("swap")}
    return sorted(sw)


def executed_clearance(t, face_world, press_dir_world, rows_from: int, rows_to: int, side: str = "right") -> np.ndarray:
    """Clearance (m) of the hand's front-most collision vertex at the *measured* wrist pose behind the face plane, per
    telemetry row in ``[rows_from, rows_to)`` (< 0 = past the plane).

    Example (needs a run)::

        executed_clearance(np.load(run / "telemetry.npz"), face, d, 1100, 1250).min()
    """
    from agentic_humanoids.frames import quat_to_mat
    from agentic_humanoids.orchestrator.press_clip import _DECIMATE, load_hand_vertices_cached

    i = 0 if side == "left" else 1
    v = load_hand_vertices_cached(side)[::_DECIMATE]
    rr = np.arange(max(0, rows_from), min(rows_to, len(t["wrist_pos"])))
    if len(rr) == 0:
        return np.zeros(0)
    R = np.stack([quat_to_mat(q) for q in t["wrist_quat"][rr, i]])
    pts = np.einsum("nij,kj->nki", R, v) + t["wrist_pos"][rr, i][:, None, :]
    d = np.asarray(press_dir_world, dtype=np.float64)
    d = d / np.linalg.norm(d)
    return float(np.asarray(face_world, dtype=np.float64) @ d) - (pts @ d).max(axis=1)


def _median(xs: list[float]) -> float | None:
    xs = [float(x) for x in xs if x is not None]
    return None if not xs else round(float(np.median(xs)), 1)


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-condition counts of the task table: success (contact-verified detector), first activation in the planned
    stroke, runs with a pre-stroke event (count, max travel), pelvis displacement along the press axis (lead-in total
    and post-plan, median / max of |.|), hand error at contact (median), falls, refusals, corrective steps, and the
    correlation of each commanded stance change with the lead-in displacement.

    Example:
        >>> it = [{"status": "SUCCEEDED", "success": True, "first_activation_in_stroke": True, "events": [], "prebefore_events": [],
        ...        "leadin_pelvis_press_extreme_mm": 20.0, "postplan_pelvis_press_extreme_mm": 2.0, "ee_err_world_mm_at_contact": 15.0},
        ...       {"status": "ERROR", "error": "TARGET_UNREACHABLE", "error_reason": "predicted_contact_error"}]
        >>> s = summarize(it); s["success"], s["refusals"], s["postplan_pelvis_press_abs_max_mm"]
        ('1/2', 1, 2.0)
    """
    ex = [x for x in items if "events" in x]
    pre = [x for x in ex if x.get("prebefore_events")]
    fa = [x for x in ex if x.get("first_activation_in_stroke") is not None]
    ab = lambda k: [abs(x[k]) for x in ex if x.get(k) is not None]  # noqa: E731
    out: dict[str, Any] = {
        "runs": len(items), "executed": len(ex), "success": f"{sum(1 for x in items if x.get('success'))}/{len(items)}",
        "first_activation_in_stroke": f"{sum(1 for x in fa if x['first_activation_in_stroke'])}/{len(ex)}",
        "first_activation_before_stroke": sum(1 for x in ex if x.get("first_activation_phase") == "before_stroke"),
        "runs_with_prestroke_event": len(pre),
        "prestroke_travel_mm": [max(e["max_mm"] for e in x["prebefore_events"]) for x in pre],
        "leadin_pelvis_press_abs_median_mm": _median(ab("leadin_pelvis_press_extreme_mm")),
        "leadin_pelvis_press_abs_max_mm": max(ab("leadin_pelvis_press_extreme_mm"), default=None),
        "postplan_pelvis_press_abs_median_mm": _median(ab("postplan_pelvis_press_extreme_mm")),
        "postplan_pelvis_press_abs_max_mm": max(ab("postplan_pelvis_press_extreme_mm"), default=None),
        "ee_err_median_mm": _median([x.get("ee_err_world_mm_at_contact") for x in ex]),
        "falls": sum(1 for x in items if x.get("status") == "ABORTED"),
        "refusals": sum(1 for x in items if x.get("status") == "ERROR"),
        "refusal_reasons": [x.get("error_reason") or x.get("error") for x in items if x.get("status") == "ERROR"],
        "corrective_steps": sum(int(x.get("corrective_steps") or 0) for x in items),
        "runs_with_corrective_step": sum(1 for x in items if x.get("corrective_steps")),
        "first_activation_phases": {ph: sum(1 for x in ex if x.get("first_activation_phase") == ph)
                                    for ph in ("before_stroke", "stroke", "retract", "none")},
        # exact stroke window (hot-swap delays included) and executed clearance (measured hand front vs face plane)
        "first_activation_phases_exact": {ph: sum(1 for x in ex if x.get("first_activation_phase_exact") == ph)
                                          for ph in ("before_stroke", "stroke", "retract", "none")},
        "runs_with_prestroke_event_exact": sum(1 for x in ex if x.get("prestroke_events_exact")),
        "prestroke_travel_exact_mm": [max(e["max_mm"] for e in x["prestroke_events_exact"]) for x in ex if x.get("prestroke_events_exact")],
        "exec_clear_min_median_mm": _median([x.get("exec_clear_min_mm") for x in ex]),
        "exec_clear_min_min_mm": min([x["exec_clear_min_mm"] for x in ex if x.get("exec_clear_min_mm") is not None], default=None),
        "exec_clear_runs_below_req": sum(1 for x in ex if x.get("exec_clear_min_mm") is not None
                                         and x["exec_clear_min_mm"] < x.get("exec_clear_required_mm", 30.0)),
        "exec_clear_runs_crossing": sum(1 for x in ex if x.get("exec_clear_rows_crossing")),
        "exec_clear_to_prepress_median_mm": _median([x.get("exec_clear_min_to_prepress_mm") for x in ex]),
        "exec_clear_to_prepress_min_mm": min([x["exec_clear_min_to_prepress_mm"] for x in ex if x.get("exec_clear_min_to_prepress_mm") is not None], default=None),
        "exec_clear_to_prepress_runs_below_req": sum(1 for x in ex if x.get("exec_clear_min_to_prepress_mm") is not None
                                                     and x["exec_clear_min_to_prepress_mm"] < x.get("exec_clear_required_mm", 30.0)),
        "exec_clear_at_stroke_median_mm": _median([x.get("exec_clear_at_stroke_mm") for x in ex]),
        "cmd_depth_on_measured_median_mm": _median([x.get("cmd_depth_on_measured_max_mm") for x in ex]),
        "cmd_depth_on_measured_min_mm": min([x["cmd_depth_on_measured_max_mm"] for x in ex if x.get("cmd_depth_on_measured_max_mm") is not None], default=None),
        "hand_front_depth_median_mm": _median([x.get("hand_front_depth_max_mm") for x in ex]),
        "hand_front_depth_min_mm": min([x["hand_front_depth_max_mm"] for x in ex if x.get("hand_front_depth_max_mm") is not None], default=None),
        "hand_depth_median_mm": _median([x.get("hand_depth_max_mm") for x in ex]),
        "hand_depth_min_mm": min([x["hand_depth_max_mm"] for x in ex if x.get("hand_depth_max_mm") is not None], default=None),
        "stroke_follow_swaps": sum(int((x.get("stroke_follow") or {}).get("swaps") or 0) for x in ex),
        "events_by_phase": {ph: sum(1 for x in ex for e in x.get("events", []) if e.get("phase_exact") == ph)
                            for ph in ("before_stroke", "stroke", "retract")},
        "guard_swaps_median": _median([(x.get("clearance_guard") or {}).get("swaps") for x in ex]),
        "guard_retreat_mm": [(x.get("clearance_guard") or {}).get("retreat_mm") for x in ex if (x.get("clearance_guard") or {}).get("enabled")],
    }  # fmt: skip
    y = np.array([x.get("leadin_pelvis_press_extreme_mm") for x in ex if x.get("cmd_dpitch_ref_deg") is not None], dtype=float)
    corr = {}
    if len(y) >= 3:
        for k in ("cmd_dpitch_ref_deg", "cmd_dpitch_meas_deg", "cmd_dz_mm", "cmd_dfwd_mm", "cmd_dlegs_max_rad", "measured_dpitch_deg"):
            xv = np.array([x.get(k) for x in ex if x.get("cmd_dpitch_ref_deg") is not None], dtype=float)
            if np.all(np.isfinite(xv)) and np.std(xv) > 1e-9 and np.std(y) > 1e-9:
                corr[k] = {"r": round(float(np.corrcoef(xv, y)[0, 1]), 2), "slope_mm_per_unit": round(float(np.polyfit(xv, y, 1)[0]), 1)}
    out["leadin_predictors"] = corr
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", nargs="+", required=True,
                    help="label=path/to/rows.jsonl[,more/rows.jsonl] (run_button_experiment output; several files are pooled)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", action="store_true", help="also write per-label counts (<out> key '_summary') and print them")
    a = ap.parse_args()
    out: dict[str, list[dict[str, Any]]] = {}
    for spec in a.rows:
        label, paths = spec.split("=", 1)
        rows = [json.loads(x) for path in paths.split(",") for x in Path(path).read_text().splitlines() if x.strip()]
        out[label] = []
        for r in rows:
            item = {"target": r["target"], "seed": r["seed"], "status": r["status"], "error": r.get("error"), "success": r.get("success")}
            res_p = Path(r["run_dir"]) / "result.json" if r.get("run_dir") else None
            if res_p is not None and res_p.exists() and r["status"] == "ERROR":
                rj = json.loads(res_p.read_text())
                item["error_reason"] = ((rj.get("error") or {}).get("detail") or {}).get("reason")
                item["corrective_steps"] = len(rj["provenance"]["extra"].get("corrective_steps") or [])
                item["corrective_decision"] = rj["provenance"]["extra"].get("corrective_decision")
            if r.get("run_dir") and (Path(r["run_dir"]) / "telemetry.npz").exists():
                try:
                    item |= analyze_run(r["run_dir"])
                except Exception as e:  # noqa: BLE001 - report, keep the others
                    item["analysis_error"] = f"{type(e).__name__}: {e}"
            out[label].append(item)
    summ = {label: summarize(items) for label, items in out.items()} if a.summary else None
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out | ({"_summary": summ} if summ else {}), indent=1))
    for label, items in out.items():
        for x in items:
            print(label, x["target"], x["seed"], x["status"], x.get("hold_wrist_dz_max_m"), x.get("leadin_pelvis_press_extreme_mm"),
                  x.get("postplan_pelvis_press_extreme_mm"), x.get("n_events"), x.get("phases"), x.get("first_activation_in_stroke"),
                  x.get("ee_err_world_mm_at_contact"))
    for label, sm in (summ or {}).items():
        print("SUMMARY", label, json.dumps(sm))


if __name__ == "__main__":
    main()
