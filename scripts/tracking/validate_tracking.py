#!/usr/bin/env python3
"""GPU validation of the SONIC closed-loop runtime (M2D: issues 136/051/053/054/017/016/056/058/137/138).

One process = one Isaac launch (Isaac cannot be launched twice in a process), so each ``--stage`` is a separate
run.  Results go to ``runs/tracking/validation/<stage>[_<tag>].json`` (+ telemetry ``.npz``).  Run through the GPU
wrapper (it pins one idle GPU, sets the headless env and logs to a file), from the repo root:

    scripts/remote/clifford/run_job.sh 1 logs/tracking_validate_main.log .envs/sonic/bin/python scripts/tracking/validate_tracking.py --stage main

Stages
  main       stand 2 s | native examples mpjpe_l vs guide | chain squat->kick without reset | reset restores stand
  g2d        EXIT GATE G2D: button scene, stand -> Kick -> Button_Press chained without reset, telemetry saved, and an
             in-process repeat; run with --tag A and --tag B (two fresh processes) for the bitwise determinism check
  guards     058: raw-height DC motion (no ground fix) must give ROBOT_FELL within 1.5 s; sunk CanonicalMotion is rejected;
             the telemetry saved after the fall is a valid telemetry/1 file (056 abort).  --tag noterm: SONIC terminations
             off (136 switch), so ROBOT_FELL must come from our own fall guard
  dc14       054: the 14 DreamControl motions (raw arrays + 0.035 m), mean mpjpe_l, zero guard false positives
  chain3     137: stand 2 s -> A -> hold 5 s -> B on 3 motion triples, no fall
  hold300    137/017: 300 s standing hold (auto-extended), pelvis drift
  sanity     016: runtime physics sanity (joints, limits, mass, PD gains, fixed fingers, 10 s stand, foot contacts)
  analytic   native motions with velocity_source=analytic
  dr         domain randomization on: launches and tracks; DR-on minus DR-off (dc14.json) for Button_Press_0 (054)
  drseeds    DR re-drawn on every reset(seed) (eval request 1): DR on, seeds 0,1,2 then 0,1,2 again in ONE process
             (stand 1 s -> Kick 11); same seed -> bitwise-identical telemetry + draw, different seeds -> different
             draws, nominal properties identical before every draw (nothing accumulates).  --tag B in a second process
             also compares each seed with --tag A's saved telemetry (cross-process)
  slowdown   053: Button_Press_0 (215 frames, 20 Hz) at slow-down 1.5 (time_scale 1/1.5): playback duration in sim
  numenvs    138: same seed/config episode with --tag 1 and --tag 2 (num_envs); telemetry in runs/tracking/determinism/
  parity     136: actions of our step() vs SONIC's own evaluate_policy loop, and our motion-lib entry vs SONIC's PKL entry
  reset      017: spawn pose + 1 s settle (z, tilt, foot drift), props/button back to configured poses, history cleared
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))
import numpy as np  # noqa: E402

from agentic_humanoids.tracking import SonicTracker, TrackerConfig, compare_runs, mpjpe_g, mpjpe_l  # noqa: E402
from agentic_humanoids.tracking.native import load_motion  # noqa: E402

OUT = REPO / "runs/tracking/validation"
NATIVE = REPO / "runs/tracking/motions/deploy_examples.pkl"
DC14 = REPO / "runs/compat_investigation/experiment/motions/dc_full29.pkl"
IMPORT_DC = REPO / "runs/import_dc"
SCENE = "configs/scenes/button.yaml"
# guide internal/03_sonic_isaacsim_deployment.md section 5.2 (mpjpe_l mm, DR off, num_envs=13 eval)
GUIDE = {"neutral_kick_R_001__A543": 25.2, "squat_001__A359": 36.3}
NATIVE_SET = ["neutral_kick_R_001__A543", "squat_001__A359", "walking_quip_360_R_002__A428"]


def log(*a):
    print(*a, flush=True)


def _cm(rel: str):
    from agentic_humanoids.schemas.motion import load_npz

    return load_npz(str(IMPORT_DC / rel))


def track_native(tr, names, tag):
    res = {}
    for n in names:
        m = load_motion(str(NATIVE), n)
        m.update(ground_fix_m=0.0, end_hold_s=2.0)
        tr.reset(seed=0, reference=m)
        t = time.time()
        s = tr.run_until_ref_done(max_s=60)
        tel = tr.telemetry_arrays()
        res[n] = dict(frames=int(len(tel["time_s"])), status=s["status"], terminated=bool(s["terminated"]),
                      mpjpe_l=round(mpjpe_l(tel), 2), mpjpe_g=round(mpjpe_g(tel), 2), wall_s=round(time.time() - t, 1),
                      guide_mpjpe_l=GUIDE.get(n))
        log(tag, n, res[n])
        if n == "squat_001__A359":
            tr.save_telemetry(str(REPO / f"runs/tracking/native_squat_{tag}.npz"))
    return res


def stage_main(_tag):
    tr = SonicTracker()
    out = {"launch_s": round(tr.launch_seconds, 1)}
    tr.reset(seed=0)
    s = tr.step(100)
    tel = tr.telemetry_arrays()
    out["stand"] = dict(status=s["status"], terminated=bool(s["terminated"]), pelvis_z=round(float(s["root_pos"][2]), 4),
                        pelvis_z_min=float(tel["robot_root_pos"][:, 2].min()),
                        pelvis_z_max=float(tel["robot_root_pos"][:, 2].max()),
                        max_joint_err_rad=round(float(np.abs(tel["robot_q"] - tel["ref_q"]).max()), 4),
                        drift_xy_m=round(float(np.linalg.norm(tel["robot_root_pos"][-1, :2] - tel["robot_root_pos"][0, :2])), 4),
                        n_steps=int(len(tel["time_s"])), time_monotonic=bool(np.all(np.diff(tel["time_s"]) > 0)),
                        any_nan=bool(any(np.isnan(v).any() for v in tel.values() if isinstance(v, np.ndarray)
                                         and v.dtype.kind == "f")))
    log("stand", out["stand"])
    out["native"] = track_native(tr, NATIVE_SET, "loader")
    sq, kk = load_motion(str(NATIVE), "squat_001__A359"), load_motion(str(NATIVE), "neutral_kick_R_001__A543")
    tr.reset(seed=0)
    tr.step(100)
    tr.set_reference(sq["q"], sq["root_pos"], sq["root_quat"], sq["fps"], ground_fix_m=0.0, end_hold_s=3.0, name="squat")
    tr.step(250)
    pre = tr.robot_state()
    seg2 = tr.set_reference(kk["q"], kk["root_pos"], kk["root_quat"], kk["fps"], ground_fix_m=0.0, end_hold_s=3.0,
                            name="kick")
    post = tr.robot_state()
    s = tr.run_until_ref_done(max_s=30, extra_hold_s=1.0)
    tel = tr.telemetry_arrays()
    sw = seg2["start_step"]
    win = slice(max(sw - 50, 0), sw + 100)
    out["chain"] = dict(
        status=s["status"], terminated=bool(s["terminated"]),
        segments=[(g["name"], g["start_step"], g["n_lead_in"], g["n_motion"]) for g in tel["segments"]],
        swap_pelvis_jump_m=float(np.linalg.norm(post["root_pos"] - pre["root_pos"])),
        swap_joint_jump_rad=float(np.abs(post["q"] - pre["q"]).max()),
        pelvis_z_min_window=float(tel["robot_root_pos"][win, 2].min()),
        mpjpe_l_seg_squat=round(mpjpe_l(tel, seg=1), 2), mpjpe_l_seg_kick=round(mpjpe_l(tel, seg=2), 2))
    log("chain", out["chain"])
    tr.save_telemetry(str(REPO / "runs/tracking/chain_squat_kick.npz"))
    s = tr.reset(seed=0)
    out["reset_after_run"] = dict(pelvis_z=round(float(s["root_pos"][2]), 4), knee=round(float(s["q"][3]), 4))
    import torch

    out["gpu_mem_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return out


def _place_button_for(tr, motion) -> dict:
    """Button at the re-grounded reference's hand contact point (as sim's open-loop runs do, but chained)."""
    from agentic_humanoids.sim.hand_geometry import load_hand_vertices
    from agentic_humanoids.sim.placement import place_button_from_hand_vertices, transform_points
    from agentic_humanoids.tracking.reference import yaw_of

    side = "left" if (motion.end_effector or "right").startswith("left") else "right"
    f = tr.segment_frame(motion.contact_frame, motion.fps)
    wp, wq = tr.reference_body_pose(f"{side}_wrist_yaw_link", f)
    _, pq = tr.reference_body_pose("pelvis", f)
    yaw = yaw_of(pq)
    pl = place_button_from_hand_vertices(transform_points(load_hand_vertices(side), wp, wq), yaw)
    tr.set_button(pl.face_center, pl.yaw)
    return dict(side=side, contact_lib_frame=f, face_center=np.round(pl.face_center, 4).tolist(), yaw=round(pl.yaw, 4))


def _press_detector(tr, side: str):
    """In-loop sim.ButtonDetector via add_step_callback (hand contact point from the Dex3 collision geometry)."""
    from agentic_humanoids.sim.config import ButtonSceneConfig
    from agentic_humanoids.sim.detector import ButtonDetector, SimState
    from agentic_humanoids.sim.hand_geometry import load_hand_vertices
    from agentic_humanoids.sim.placement import contact_patch, transform_points, yaw_to_press_dir

    det = ButtonDetector(ButtonSceneConfig.from_yaml(str(REPO / SCENE)).detector)
    V = load_hand_vertices(side)
    wi = tr.body_names.index(f"{side}_wrist_yaw_link")

    def cb(t, row):
        if t._button is None or "button_travel" not in row:
            return
        face, yaw = t._button
        hv = transform_points(V, row["robot_body_pos"][wi], row["robot_body_quat"][wi])
        c, _ = contact_patch(hv, yaw_to_press_dir(yaw))
        det.update(SimState(int(round(row["time_s"] / 0.02)), float(row["button_travel"]), face, list(t.body_names),
                            row["robot_body_pos"], {"hand_contact": c}, {"hand_contact": f"{side}_wrist_yaw_link"}))

    return det, cb


def _g2d_episode(tr, seed: int) -> dict:
    """stand 1 s -> Kick (in place) -> Button_Press (walk-up press, button at its reference contact) -> hold."""
    from agentic_humanoids.sim.config import ButtonSceneConfig

    tr.set_button([0.0, 0.0, -40.0], 0.0)  # parked below the floor while the robot kicks
    tr.reset(seed=seed)
    tr.step(50)
    kick, press = _cm("Kick/11_n.npz"), _cm("Button_Press/12_n.npz")
    s1 = tr.execute(kick, name="kick", max_s=30, source="runs/import_dc/Kick/11_n.npz")
    seg = tr.set_motion(press, name="press", source="runs/import_dc/Button_Press/12_n.npz")
    placement = _place_button_for(tr, press)
    det, cb = _press_detector(tr, placement["side"])
    tr._callbacks = [cb]  # fresh in-loop detector for this press segment
    s = tr.run_until_ref_done(max_s=30, extra_hold_s=1.0)
    tr._callbacks = []
    tel = tr.telemetry_arrays()
    dcfg = ButtonSceneConfig.from_yaml(str(REPO / SCENE)).detector
    travel = tel.get("button_travel", np.zeros(len(tel["time_s"])))
    sel = tel["segment_id"] == seg["segment_id"]
    pressed = bool(_pressed(travel[sel], dcfg.press_threshold_m, dcfg.min_consecutive_steps))
    return dict(
        seed=seed, kick=dict(status=s1["status"], mpjpe_l=round(s1["mpjpe_l_mm"], 2), drift_m=round(s1["pelvis_drift_m"], 4)),
        press=dict(status="ok" if s["status"] == "running" else s["status"], mpjpe_l=round(mpjpe_l(tel, seg=seg["segment_id"]), 2),
                   max_travel_mm=round(float(travel[sel].max()) * 1000, 2), pressed_threshold_only=pressed,
                   detector={k: (round(v, 4) if isinstance(v, float) else v) for k, v in det.result().items()},
                   placement=placement),
        segments=[(g["name"], g["segment_id"], g["start_step"], g["n_lead_in"], g["n_motion"]) for g in tel["segments"]],
        n_steps=int(len(tel["time_s"])), status=s["status"])


def _pressed(travel: np.ndarray, thr: float, n: int) -> bool:
    run = 0
    for v in travel:
        run = run + 1 if v >= thr else 0
        if run >= n:
            return True
    return False


def stage_g2d(tag):
    tr = SonicTracker(TrackerConfig.load(overrides={"scene": SCENE}))
    d = REPO / f"runs/tracking/g2d/{tag}"
    ep1 = _g2d_episode(tr, seed=0)
    tr.save_telemetry(str(d / "telemetry.npz"), meta={"stage": "g2d", "tag": tag, "episode": 1})
    tel1 = tr.telemetry_arrays()
    log("g2d ep1", ep1)
    ep2 = _g2d_episode(tr, seed=0)  # same seed, same process (PhysX hidden state is not reset)
    tel2 = tr.telemetry_arrays()
    tr.save_telemetry(str(d / "telemetry_repeat.npz"), meta={"stage": "g2d", "tag": tag, "episode": 2})
    rep = compare_runs(tel1, tel2)
    log("g2d in-process repeat", rep)
    return {"launch_s": round(tr.launch_seconds, 1), "episode1": ep1, "episode2": ep2, "in_process_repeat": rep,
            "telemetry": str((d / "telemetry.npz").relative_to(REPO))}


def stage_guards(tag):
    import joblib

    from agentic_humanoids.common.errors import AHError
    from agentic_humanoids.tracking.telemetry import validate_file

    noterm = tag == "noterm"
    tr = SonicTracker(TrackerConfig.load(overrides={"sonic_terminations": not noterm}))
    lib = joblib.load(DC14)
    out: dict = {"sonic_terminations": not noterm}
    for k in ["dc_Button_Press_0_n", "dc_Kick_11_n"]:
        e = lib[k]
        ref = dict(q=np.asarray(e["dof"], float), root_pos=np.asarray(e["root_trans_offset"], float),
                   root_quat=np.asarray(e["root_rot"], float)[:, [3, 0, 1, 2]], fps=float(e["fps"]), name=k,
                   ground_fix_m=0.0, end_hold_s=2.0)  # raw DC height: known to fall within 0.8-1.0 s
        tr.reset(seed=0, reference=ref)
        s = tr.run_until_ref_done(max_s=5)
        # 056 abort: the run stopped on a guard / termination; the telemetry must still save as a valid file
        fp = OUT / f"guards{'_' + tag if tag else ''}_{k}.npz"
        tr.save_telemetry(str(fp), meta={"stage": "guards", "tag": tag, "motion": k})
        chk = validate_file(str(fp))
        out[k] = dict(status=s["status"], guard=s["guard"], time_s=round(s["time_s"], 2),
                      min_pelvis_z=round(float(tr.telemetry_arrays()["robot_root_pos"][:, 2].min()), 3),
                      abort_file=dict(path=str(fp.relative_to(REPO)), **chk))
        log("guard", k, out[k])
    m = _cm("Kick/11_n.npz")
    sunk = m.copy(root_pos=m.root_pos - np.array([0, 0, 0.036], dtype=np.float32))
    tr.reset(seed=0)
    try:
        tr.set_motion(sunk)
        out["sunk_rejected"] = False
    except AHError as e:
        out["sunk_rejected"] = e.code.value
    r = tr.execute(sunk)
    out["sunk_execute"] = dict(status=r["status"], code=(r["error"] or {}).get("code"))
    log("guard sunk", out["sunk_rejected"], out["sunk_execute"])
    return out


def stage_dc14(_tag):
    import joblib

    lib = joblib.load(DC14)
    tr = SonicTracker()
    res = {}
    for k, e in lib.items():
        q = np.asarray(e["dof"], dtype=np.float64)
        pos = np.asarray(e["root_trans_offset"], dtype=np.float64)
        quat = np.asarray(e["root_rot"], dtype=np.float64)[:, [3, 0, 1, 2]]
        tr.reset(seed=0, reference=dict(q=q, root_pos=pos, root_quat=quat, fps=float(e["fps"]), name=k,
                                        ground_fix_m=0.035, end_hold_s=2.0))
        s = tr.run_until_ref_done(max_s=60)
        tel = tr.telemetry_arrays()
        res[k] = dict(status=s["status"], guard=(s["guard"] or {}).get("guard"), terminated=bool(s["terminated"]),
                      mpjpe_l=round(mpjpe_l(tel), 2), frames=int(len(tel["time_s"])))
        log("dc", k, res[k])
    ok = [v["mpjpe_l"] for v in res.values() if v["status"] == "running"]
    return {"dc": res, "n": len(res), "survived": len(ok), "guard_trips": sum(v["guard"] is not None for v in res.values()),
            "mean_mpjpe_l_mm": round(float(np.mean(ok)), 2) if ok else None}


def stage_chain3(_tag):
    from agentic_humanoids.tracking import SegmentQueue

    tr = SonicTracker()
    triples = [("Kick/11_n.npz", "Button_Press/12_n.npz"), ("Pick/10_n.npz", "Kick/12_n.npz"),
               ("Button_Press/0_n.npz", "Pick/13_n.npz")]
    out = {}
    for a, b in triples:
        tr.reset(seed=0)
        tr.step(100)
        q = SegmentQueue(tr, max_s_per_segment=40)
        q.push(_cm(a), name=a, hold_s=5.0)
        q.push(_cm(b), name=b)
        sums = q.run()
        tel = tr.telemetry_arrays()
        sw = [g["start_step"] for g in tel["segments"] if not g["auto_hold"]][1:]
        qd_peak = [float(np.abs(tel["robot_qd"][max(i - 5, 0):i + 50]).max()) for i in sw]
        key = f"stand>{a}>hold5>{b}"
        out[key] = dict(statuses=[s["status"] for s in sums], mpjpe_l=[round(s["mpjpe_l_mm"], 2) for s in sums],
                        drift_m=[round(s["pelvis_drift_m"], 3) for s in sums], n_steps=int(len(tel["time_s"])),
                        boundary_qd_peak_rad_s=[round(v, 2) for v in qd_peak],
                        segments=[(g["name"], g["start_step"]) for g in tel["segments"]])
        log("chain3", key, out[key])
    out["all_ok"] = all(all(s == "ok" for s in v["statuses"]) and len(v["statuses"]) == 2 for v in out.values())
    return out


def stage_hold300(_tag):
    tr = SonicTracker()
    tr.reset(seed=0)
    s = tr.step(int(300 / 0.02))
    tel = tr.telemetry_arrays()
    p = tel["robot_root_pos"]
    out = dict(status=s["status"], steps=int(len(p)), drift_xy_m=round(float(np.linalg.norm(p[-1, :2] - p[0, :2])), 4),
               max_drift_xy_m=round(float(np.linalg.norm(p[:, :2] - p[0, :2], axis=1).max()), 4),
               pelvis_z_min=round(float(p[:, 2].min()), 4), pelvis_z_max=round(float(p[:, 2].max()), 4),
               n_hold_extensions=sum(1 for g in tel["segments"] if g["auto_hold"]),
               drift_after_10s_m=round(float(np.linalg.norm(p[499, :2] - p[0, :2])), 4))
    log("hold300", out)
    return out


def stage_sanity(_tag):
    """016: runtime articulation vs asset assumptions."""
    from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES, JOINT_LOWER, JOINT_UPPER

    tr = SonicTracker()
    tr.reset(seed=0)
    r, d = tr.robot, tr.robot.data
    out: dict = {}

    def check(name, fn):
        try:
            out[name] = fn()
        except Exception as e:  # noqa: BLE001 - report, do not abort the suite
            out[name] = {"pass": False, "error": repr(e)[:300]}
        log("sanity", name, out[name])

    il_names = list(tr.joint_names_il)
    check("joints", lambda: {"pass": len(il_names) == 29 and all(il_names[k] == G1_JOINT_NAMES[tr._mj2il[k]] for k in range(29)),
                             "num_joints": len(il_names)})

    def limits():
        lim = d.joint_pos_limits[0].detach().cpu().numpy()[tr._il2mj]
        err = float(max(np.abs(lim[:, 0] - JOINT_LOWER).max(), np.abs(lim[:, 1] - JOINT_UPPER).max()))
        return {"pass": err < 1e-3, "max_abs_diff_rad": round(err, 6)}

    check("limits", limits)

    def mass():
        m = float(r.root_physx_view.get_masses().sum())
        return {"pass": abs(m - 34.394) < 0.1, "total_kg": round(m, 3), "expected_kg": 34.394}

    check("mass", mass)

    def gains():
        arm = d.joint_armature[0].detach().cpu().numpy()
        kp = d.joint_stiffness[0].detach().cpu().numpy()
        kd = d.joint_damping[0].detach().cpu().numpy()
        w = 10 * 2.0 * 3.1415926535
        ekp = float(np.abs(kp - arm * w ** 2).max() / max(kp.max(), 1e-9))
        ekd = float(np.abs(kd - 2.0 * 2.0 * arm * w).max() / max(kd.max(), 1e-9))
        return {"pass": ekp < 1e-3 and ekd < 1e-3, "kp_rel_err": round(ekp, 6), "kd_rel_err": round(ekd, 6),
                "kp_range": [round(float(kp.min()), 2), round(float(kp.max()), 2)]}

    check("pd_gains", gains)
    check("fingers_fixed", lambda: {"pass": r.num_joints == 29 and not any("hand" in n for n in il_names),
                                    "num_joints": int(r.num_joints)})

    def stand10():
        s = tr.step(500)
        tel = tr.telemetry_arrays()
        p = tel["robot_root_pos"]
        drift = float(np.linalg.norm(p[-1, :2] - p[0, :2]))
        return {"pass": s["status"] == "running" and drift < 0.02 and abs(float(p[-1, 2]) - 0.76) < 0.03,
                "status": s["status"], "drift_xy_m": round(drift, 4), "pelvis_z_end": round(float(p[-1, 2]), 4)}

    check("stand_10s", stand10)

    def feet():
        cs = tr._isaac_scene["contact_forces"]
        names = list(cs.body_names)
        f = cs.data.net_forces_w[0].detach().cpu().numpy()
        idx = [i for i, n in enumerate(names) if "ankle_roll" in n]
        fz = [round(float(f[i, 2]), 1) for i in idx]
        return {"pass": len(idx) == 2 and all(v > 1.0 for v in fz), "ankle_roll_fz_N": fz,
                "bodies": [names[i] for i in idx]}

    check("foot_contacts", feet)
    out["all_pass"] = all(v.get("pass") for v in out.values() if isinstance(v, dict))
    return out


def stage_analytic(_tag):
    tr = SonicTracker(TrackerConfig.load(overrides={"velocity_source": "analytic"}))
    return {"native": track_native(tr, NATIVE_SET, "analytic")}


def stage_dr(_tag):
    """DR on: native clips + DC Button_Press_0 (issue 054 test (a): R2 value 16.0 +- 3.0 mm with startup DR on)."""
    import joblib

    tr = SonicTracker(TrackerConfig.load(overrides={"domain_randomization": True}))
    out = {"native": track_native(tr, ["neutral_kick_R_001__A543", "squat_001__A359"], "dr_on")}
    e = joblib.load(DC14)["dc_Button_Press_0_n"]
    tr.reset(seed=0, reference=dict(q=np.asarray(e["dof"], float), root_pos=np.asarray(e["root_trans_offset"], float),
                                    root_quat=np.asarray(e["root_rot"], float)[:, [3, 0, 1, 2]], fps=float(e["fps"]),
                                    ground_fix_m=0.035, end_hold_s=2.0, name="dc_Button_Press_0_n"))
    s = tr.run_until_ref_done(max_s=60)
    on = round(mpjpe_l(tr.telemetry_arrays()), 2)
    off = None
    if (OUT / "dc14.json").exists():  # DR-off value of the same motion/seed (run dc14 first)
        off = json.loads((OUT / "dc14.json").read_text())["dc"]["dc_Button_Press_0_n"]["mpjpe_l"]
    out["dc_Button_Press_0_n"] = dict(status=s["status"], mpjpe_l=on, r2_dr_on_mm=16.0, dr_off_mpjpe_l=off,
                                      dr_on_minus_off_mm=None if off is None else round(on - off, 2))
    log("dr", out["dc_Button_Press_0_n"])
    return out


DR_SEEDS = (0, 1, 2)


def _numeric_keys(tel: dict) -> tuple:
    return tuple(k for k, v in tel.items() if isinstance(v, np.ndarray) and v.dtype.kind in "fiub")


def _dr_bounds_ok(draw: dict, c) -> dict:
    """Each drawn value inside its configured range (tracking.yaml dr + SONIC's base_com / restitution ranges)."""
    ms = list(draw["mass_scale"].values())
    com = draw["com_offset_m"].get("torso_link", [0.0, 0.0, 0.0])
    jo = list(draw["joint_default_offset_rad"].values())
    r = dict(
        mass=bool(ms) and all(c.dr["mass_scale"][0] - 1e-6 <= v <= c.dr["mass_scale"][1] + 1e-6 for v in ms),
        com=abs(com[0]) <= 0.025 + 1e-6 and abs(com[1]) <= 0.05 + 1e-6 and abs(com[2]) <= 0.05 + 1e-6,
        joint=max(abs(v) for v in jo) <= max(abs(x) for x in c.dr["joint_default_pos"]) + 1e-6,
        friction_static=c.dr["friction_static"][0] - 1e-6 <= draw["friction_static_range"][0]
        and draw["friction_static_range"][1] <= c.dr["friction_static"][1] + 1e-6,
        friction_dynamic=c.dr["friction_dynamic"][0] - 1e-6 <= draw["friction_dynamic_range"][0]
        and draw["friction_dynamic_range"][1] <= c.dr["friction_dynamic"][1] + 1e-6,
        restitution=0.0 <= draw["restitution_range"][0] and draw["restitution_range"][1] <= 0.5 + 1e-6,
        action_offset=draw["action_offset_err_rad"] is not None and draw["action_offset_err_rad"] <= 1e-6)
    r["all"] = all(r.values())
    return r


def stage_drseeds(tag):
    """DR re-drawn on every reset(seed): 3 seeds x 2 repeats, interleaved, one process (eval request 1)."""
    from agentic_humanoids.tracking import load_telemetry

    tag = tag or "A"
    tr = SonicTracker(TrackerConfig.load(overrides={"domain_randomization": True}))
    c = tr.cfg
    d = REPO / f"runs/tracking/drseeds/{tag}"
    kick = _cm("Kick/11_n.npz")
    eps, tels = [], []
    for rep in (1, 2):
        for s in DR_SEEDS:
            t0 = time.time()
            tr.reset(seed=s)
            draw = tr.dr_draw()
            tr.step(50)
            r = tr.execute(kick, name="kick", max_s=30, source="runs/import_dc/Kick/11_n.npz")
            tel = tr.telemetry_arrays()
            if rep == 1:
                tr.save_telemetry(str(d / f"seed{s}.npz"), meta={"stage": "drseeds", "tag": tag, "seed": s})
            jo = np.array(list(draw["joint_default_offset_rad"].values()))
            ep = dict(seed=s, rep=rep, status=r["status"], kick_mpjpe_l=round(r["mpjpe_l_mm"], 3),
                      mpjpe_l_all=round(mpjpe_l(tel), 3), n_steps=int(len(tel["time_s"])),
                      draw_hash=draw["draw_hash"], nominal_hash=draw["nominal_hash"], mass_scale=draw["mass_scale"],
                      com_offset_m=draw["com_offset_m"], joint_offset_absmax_rad=round(float(np.abs(jo).max()), 6),
                      friction_static_range=draw["friction_static_range"],
                      friction_dynamic_range=draw["friction_dynamic_range"],
                      restitution_range=draw["restitution_range"], n_shapes=len(draw["friction_static"]),
                      action_offset_err_rad=draw["action_offset_err_rad"], terms=draw["terms"],
                      in_range=_dr_bounds_ok(draw, c), wall_s=round(time.time() - t0, 1))
            log("drseeds", {k: v for k, v in ep.items() if k not in ("mass_scale", "com_offset_m", "terms")})
            eps.append(ep)
            tels.append(tel)
    n = len(DR_SEEDS)
    keys = _numeric_keys(tels[0])
    same = {str(s): compare_runs(tels[i], tels[i + n], keys=keys) for i, s in enumerate(DR_SEEDS)}
    diff = {}
    for i in range(n):
        for j in range(i + 1, n):
            cr = compare_runs(tels[i], tels[j], keys=("robot_q", "robot_root_pos", "robot_body_pos", "actions"))
            diff[f"{DR_SEEDS[i]}-{DR_SEEDS[j]}"] = dict(
                draw_differs=eps[i]["draw_hash"] != eps[j]["draw_hash"], telemetry_bitwise_equal=cr["bitwise_equal"],
                max_body_pos_diff_m=cr.get("robot_body_pos"), max_action_diff=cr.get("actions"))
    out = dict(launch_s=round(tr.launch_seconds, 1), seeds=list(DR_SEEDS), n_channels=len(keys), episodes=eps,
               same_seed_repeat=same,
               same_seed_all_bitwise=all(v["bitwise_equal"] for v in same.values()),
               same_seed_same_draw=all(eps[i]["draw_hash"] == eps[i + n]["draw_hash"] for i in range(n)),
               different_seeds=diff,
               different_seeds_all_differ=all(v["draw_differs"] and not v["telemetry_bitwise_equal"]
                                              for v in diff.values()),
               nominal_identical_every_reset=len({e["nominal_hash"] for e in eps}) == 1,
               all_in_range=all(e["in_range"]["all"] for e in eps),
               telemetry={str(s): str((d / f"seed{s}.npz").relative_to(REPO)) for s in DR_SEEDS})
    meta = json.loads((d / f"seed{DR_SEEDS[0]}.meta.json").read_text())
    out["meta_has_draw"] = bool(meta.get("dr") and meta["dr"].get("draw_hash") == eps[0]["draw_hash"])
    other = "B" if tag == "A" else "A"
    od = REPO / f"runs/tracking/drseeds/{other}"
    if all((od / f"seed{s}.npz").exists() for s in DR_SEEDS):  # cross-process: same seed in the other process
        cross = {}
        for i, s in enumerate(DR_SEEDS):
            cr = compare_runs(load_telemetry(str(od / f"seed{s}.npz")), tels[i], keys=keys)
            om = json.loads((od / f"seed{s}.meta.json").read_text())
            cross[str(s)] = dict(bitwise_equal=cr["bitwise_equal"], same_draw=(om.get("dr") or {}).get("draw_hash")
                                 == eps[i]["draw_hash"], max_body_pos_diff_m=cr.get("robot_body_pos"))
        out["cross_process_vs_" + other] = cross
    log("drseeds summary", {k: v for k, v in out.items() if k not in ("episodes", "same_seed_repeat")})
    return out


def stage_slowdown(_tag):
    """053: a 215-frame 20 Hz clip at slow-down 1.5 must play for PlaybackClock.steps_for(215, 20) steps (+-1)."""
    from agentic_humanoids.tracking.clock import PlaybackClock

    tr = SonicTracker()
    m = _cm("Button_Press/0_n.npz")
    tr.reset(seed=0)
    tr.step(50)
    seg = tr.set_motion(m, name="bp0_slow", time_scale=1.0 / 1.5)
    s = tr.run_until_ref_done(max_s=60)
    tel = tr.telemetry_arrays()
    sel = tel["segment_id"] == seg["segment_id"]
    rows = np.nonzero(sel)[0]
    first = rows[np.argmax(tel["ref_idx"][rows] >= seg["n_lead_in"])]            # step showing source frame 0
    last = rows[np.argmax(tel["ref_idx"][rows] >= seg["n_motion"] - 1)]          # step showing the last source frame
    steps = int(last - first)
    expected = PlaybackClock(slow_down=1.5).steps_for(int(m.q.shape[0]), float(m.fps))
    out = dict(status=s["status"], source_frames=int(m.q.shape[0]), source_fps=float(m.fps), slow_down=1.5,
               lib_frames_motion=int(seg["n_motion"] - seg["n_lead_in"]), playback_steps=steps,
               playback_s=round(steps * 0.02, 3), expected_steps=expected, expected_s=round(expected * 0.02, 3),
               spec_s=16.1, diff_steps=steps - expected, mpjpe_l=round(mpjpe_l(tel, seg=seg["segment_id"]), 2),
               ref_time_end_s=round(float(tel["ref_time_s"][last]), 3))
    log("slowdown", out)
    return out


def _det_episode(tr) -> dict:
    """138 episode without a scene: stand 1 s -> Kick 11 -> Button_Press 12, chained, no reset."""
    tr.reset(seed=0)
    tr.step(50)
    a = tr.execute(_cm("Kick/11_n.npz"), name="kick", max_s=30)
    b = tr.execute(_cm("Button_Press/12_n.npz"), name="press", max_s=30, extra_hold_s=1.0)
    return dict(kick=dict(status=a["status"], mpjpe_l=round(a["mpjpe_l_mm"], 3)),
                press=dict(status=b["status"], mpjpe_l=round(b["mpjpe_l_mm"], 3)),
                n_steps=int(len(tr.telemetry_arrays()["time_s"])))


def stage_numenvs(tag):
    n = int(tag or 1)
    tr = SonicTracker(TrackerConfig.load(overrides={"num_envs": n}))
    ep = _det_episode(tr)
    d = REPO / f"runs/tracking/determinism/numenvs_{n}"
    tr.save_telemetry(str(d / "telemetry.npz"), meta={"stage": "numenvs", "num_envs": n})
    log("numenvs", n, ep)
    return {"num_envs": n, "episode": ep, "telemetry": str((d / "telemetry.npz").relative_to(REPO)),
            "launch_s": round(tr.launch_seconds, 1)}


def stage_parity(_tag):
    """136 step 3: max |action| difference (a) our step() vs SONIC's ImEvalCallback.evaluate_policy loop on the same
    library, (b) our motion-lib entry (Reference -> to_motionlib_entry) vs SONIC's own PKL entry, (c) control: our
    path twice.  Native squat clip (50 Hz), seed 0, K steps from frame 0, one process (reset_physics)."""
    import joblib
    import torch

    from agentic_humanoids.tracking import sonic_tracker as st_mod

    K = 200
    name = "squat_001__A359"
    tr = SonicTracker()
    m = load_motion(str(NATIVE), name)
    m.update(ground_fix_m=0.0, end_hold_s=2.0)

    def ours():
        tr.reset(seed=0, reference=m)
        tr.step(K)
        return tr.telemetry_arrays()["actions"].astype(np.float64)

    def sonic_loop():
        # gear_sonic/trl/callbacks/im_eval_callback.py evaluate_policy(): reset_all + init_rollout (done by reset()),
        # then _pre_eval_env_step once before the loop and once per iteration, env.step(actor_state)
        tr.reset(seed=0, reference=m)
        env, pol = tr.env, tr.policy
        dones = torch.zeros(env.num_envs, device=env.device)
        st = {"obs": tr._obs, "actions": torch.zeros(env.num_envs, 29, device=env.device)}
        acts = []
        with torch.no_grad():
            st["actions"] = pol.act_inference(obs_dict=st["obs"], cur_dones=dones, skip_episode_attnmask=True)
            for _ in range(K):
                st["actions"] = pol.act_inference(obs_dict=st["obs"], cur_dones=st.get("dones", dones),
                                                  skip_episode_attnmask=True)
                acts.append(st["actions"][0].detach().float().cpu().numpy().astype(np.float64)[tr._il2mj])
                obs, rew, dn, ex = env.step(st)
                dn = dn.clone()
                dn[ex["time_outs"].bool()] = False
                st.update(obs=obs, dones=dn)
        tr._need_reset = True  # telemetry/obs of the tracker are stale after the manual loop
        return np.asarray(acts, np.float32).astype(np.float64)

    def native_entry():
        raw = joblib.load(NATIVE)[name]
        orig = st_mod.to_motionlib_entry
        st_mod.to_motionlib_entry = lambda ref: raw
        try:
            return ours()
        finally:
            st_mod.to_motionlib_entry = orig

    a0 = ours()
    a_loop = sonic_loop()
    a_native = native_entry()
    a_ctrl = ours()
    out = dict(motion=name, steps=K,
               loop_max_abs_diff=float(np.abs(a0 - a_loop).max()),
               loop_first_step_diff=float(np.abs(a0[0] - a_loop[0]).max()),
               native_entry_max_abs_diff=float(np.abs(a0 - a_native).max()),
               native_entry_first_step_diff=float(np.abs(a0[0] - a_native[0]).max()),
               control_max_abs_diff=float(np.abs(a0 - a_ctrl).max()), action_abs_max=float(np.abs(a0).max()),
               threshold=1e-5)
    # entry-level comparison (what the policy difference above rests on)
    from agentic_humanoids.tracking.reference import resample_reference, to_motionlib_entry

    raw = joblib.load(NATIVE)[name]
    ours_e = to_motionlib_entry(resample_reference(m["q"], m["root_pos"], m["root_quat"], m["fps"]))
    n = min(len(raw["pose_aa"]), len(ours_e["pose_aa"]))
    out["entry_frames"] = [int(len(raw["pose_aa"])), int(len(ours_e["pose_aa"]))]
    out["entry_pose_aa_max_abs_diff"] = float(np.abs(np.asarray(raw["pose_aa"])[:n, :30] - ours_e["pose_aa"][:n]).max())
    out["entry_root_trans_max_abs_diff"] = float(np.abs(np.asarray(raw["root_trans_offset"])[:n] -
                                                        ours_e["root_trans_offset"][:n]).max())
    out["pass_loop"] = out["loop_max_abs_diff"] < 1e-5
    out["pass_native_entry"] = out["native_entry_max_abs_diff"] < 1e-5
    log("parity", out)
    return out


def stage_reset(_tag):
    """017: spawn pose + settle checks, props and button back to their configured poses, obs history cleared."""
    import torch

    from agentic_humanoids.tracking.guards import tilt_deg

    box = dict(name="box", shape="box", size=[0.2, 0.2, 0.2], pos=[1.2, 0.9, 0.1], static=False, mass=2.0)
    tr = SonicTracker(TrackerConfig.load(overrides={"scene": SCENE, "props": [box]}))
    face, yaw = np.array([0.7, -0.6, 1.0]), 0.3
    tr.set_button(face, yaw)
    out: dict = {}
    spawn = (0.3, -0.2, 0.5)
    st = tr.reset(seed=0, spawn_xy_yaw=spawn, settle_s=1.0)
    tel = tr.telemetry_arrays()
    ib = [tr.body_names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    feet = tel["robot_body_pos"][:, ib, :2]
    from agentic_humanoids.tracking.reference import yaw_of

    out["settle"] = dict(
        steps=int(len(tel["time_s"])), pelvis_z_end=round(float(st["root_pos"][2]), 4),
        pelvis_z_range=[round(float(tel["robot_root_pos"][:, 2].min()), 4), round(float(tel["robot_root_pos"][:, 2].max()), 4)],
        tilt_max_deg=round(max(tilt_deg(q) for q in tel["robot_root_quat"]), 3),
        foot_drift_max_m=round(float(np.linalg.norm(feet - feet[:1], axis=-1).max()), 4),
        spawn_xy_err_m=round(float(np.linalg.norm(st["root_pos"][:2] - np.array(spawn[:2]))), 4),
        spawn_yaw_err_rad=round(float(abs((yaw_of(st["root_quat"]) - spawn[2] + np.pi) % (2 * np.pi) - np.pi)), 4),
        foot_contact_all=bool(tel["foot_contact"].all()))
    out["settle"]["pass"] = (abs(out["settle"]["pelvis_z_end"] - 0.76) <= 0.03 and out["settle"]["tilt_max_deg"] < 3.0
                             and out["settle"]["foot_drift_max_m"] < 0.01)
    log("reset settle", out["settle"])
    # perturb the props: push the box away (and tip it), move the button assembly and press its cap 8 mm, simulate 0.5 s
    sc = tr.isaac_scene
    obj = sc["prop_box"]
    pose = obj.data.root_state_w[:, :7].clone()
    pose[:, :3] += torch.tensor([0.4, -0.3, 0.3], device=pose.device)
    pose[:, 3:7] = torch.tensor([0.92388, 0.38268, 0.0, 0.0], device=pose.device)
    obj.write_root_pose_to_sim(pose)
    tr.scene.set_button([0], (face + np.array([0.2, 0.1, -0.1]))[None], np.array([yaw + 0.5]))  # not tr.set_button
    art = tr.scene.art
    jp = torch.zeros(1, art.num_joints, device=art.device)
    jp[:, tr.scene.joint_idx] = 0.008
    art.write_joint_state_to_sim(jp, torch.zeros_like(jp))
    travel_written = tr.button_travel()
    tr.step(25)
    hist_before = _history_spread(tr)
    moved = tr.telemetry_arrays()
    out["perturbed"] = dict(box_pose=np.round(moved["prop_pose"][-1, 0], 4).tolist(),
                            button_pose=np.round(moved["button_pose"][-1], 4).tolist(),
                            button_pos_err_mm=round(float(np.linalg.norm(moved["button_pose"][-1, :3] - face)) * 1000, 2),
                            button_travel_written_mm=round(travel_written * 1000, 3),
                            button_travel_after_0p5s_mm=round(float(moved["button_travel"][-1]) * 1000, 3),
                            obs_history_max_spread=hist_before)
    st2 = tr.reset(seed=0)
    hist_after = _history_spread(tr)
    snap = tr._last_snap
    cfg_box = np.array(box["pos"])
    out["after_reset"] = dict(
        box_pos_err_mm=round(float(np.linalg.norm(snap["prop_pose"][0, :3] - cfg_box)) * 1000, 4),
        box_quat_err=round(float(np.abs(snap["prop_pose"][0, 3:] - np.array([1.0, 0, 0, 0])).max()), 6),
        button_pos_err_mm=round(float(np.linalg.norm(snap["button_pose"][:3] - face)) * 1000, 4),
        button_yaw_err_rad=round(float(abs(yaw_of(snap["button_pose"][3:]) - yaw)), 6),
        button_travel_mm=round(snap["button_travel"] * 1000, 4),
        obs_history_max_spread=hist_after, pelvis_z=round(float(st2["root_pos"][2]), 4))
    tr.step(50)
    snap = tr._last_snap
    out["after_reset_1s"] = dict(  # information: the free box then evolves under physics (not part of the 017 check)
        box_pos_err_mm=round(float(np.linalg.norm(snap["prop_pose"][0, :3] - cfg_box)) * 1000, 4),
        box_delta_xyz_mm=np.round((snap["prop_pose"][0, :3] - cfg_box) * 1000, 3).tolist(),
        button_pos_err_mm=round(float(np.linalg.norm(snap["button_pose"][:3] - face)) * 1000, 4),
        button_travel_mm=round(snap["button_travel"] * 1000, 4))
    a = out["after_reset"]
    out["props_pass"] = a["box_pos_err_mm"] <= 1.0 and a["button_pos_err_mm"] <= 1.0 and a["button_travel_mm"] <= 1.0
    out["history_cleared"] = hist_after is not None and hist_after <= 1e-6 < (hist_before or 0.0)
    # same seed twice -> identical settled state
    s_a = tr.reset(seed=0, settle_s=1.0)
    s_b = tr.reset(seed=0, settle_s=1.0)
    out["same_seed_settled_bitwise"] = bool(all(np.array_equal(s_a[k], s_b[k]) for k in ("q", "qd", "root_pos", "root_quat")))
    log("reset", out)
    return out


def _history_spread(tr):
    """Max over observation-history buffers of |slot - newest slot| (0 = every slot holds the reset observation)."""
    try:
        om = tr.mc._env.observation_manager
        spread = 0.0
        found = False
        for terms in om._group_obs_term_history_buffer.values():
            for buf in terms.values():
                b = buf.buffer[:1]  # env 0, (1, L, ...) oldest -> newest
                found = True
                spread = max(spread, float((b - b[:, -1:]).abs().max()))
        return round(spread, 8) if found else None
    except Exception as e:  # noqa: BLE001 - report
        log("history check failed", repr(e))
        return None


STAGES = {"main": stage_main, "g2d": stage_g2d, "guards": stage_guards, "dc14": stage_dc14, "chain3": stage_chain3,
          "hold300": stage_hold300, "sanity": stage_sanity, "analytic": stage_analytic, "dr": stage_dr,
          "slowdown": stage_slowdown, "numenvs": stage_numenvs, "parity": stage_parity, "reset": stage_reset,
          "drseeds": stage_drseeds}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=sorted(STAGES))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = STAGES[a.stage](a.tag)
    res["stage_wall_s"] = round(time.time() - t0, 1)
    name = a.stage + (f"_{a.tag}" if a.tag else "")
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    log("WROTE", (OUT / f"{name}.json").relative_to(REPO))
    os._exit(0)
