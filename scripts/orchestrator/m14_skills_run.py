#!/usr/bin/env python
"""Isaac acceptance of the M14 data-only skills: ``squat``, ``punch``, ``press_table``, ``place_generated``.

Each skill is a catalogue entry (``configs/skills.yaml``) + a constraint preset + a ``profiles.yaml`` bundle; nothing in
this file is specific to how a skill is generated. Per skill and seed (``configs/orchestrator_m14_skills.yaml``), one
Isaac process (SONIC + the ``t_sort_probe`` props, ``IsaacPickRuntime``):

1. reset at the skill's spawn (perturbed per seed), hold ``settle_s``; ``place_generated`` first picks a cube with the
   existing IK pick (API-2 ``pick_side_table``, right hand), so it starts holding one;
2. API-1 over HTTP (DreamControl generates): ``MotionRequest(skill_id, target in world, options.pelvis_pose_world =
   the measured pelvis)``; target-free ``squat`` sends no target. K candidates; the row records how many passed the
   adapter's validation (``validation_passed``) and how many API-1 kept (not gated);
3. SONIC tracks the selected motion from the measured pelvis (``align=True``, lead-in, hold), no reset;
   ``place_generated`` opens the grasp at the motion's contact frame (``open_at_contact``: the motion's grasp window
   closes there);
4. the skill's detector, from the simulator state of this segment:
   ``squat`` SquatDetector (pelvis drop and recovery), ``punch`` PunchDetector on a virtual pad at the target (no
   physical pad), ``press_table`` hand_contact (palm point within ``contact_tol_m`` of the table top and
   ``contact_xy_tol_m`` of the press point: geometric, not a force sensor), ``place_generated`` the sort's container
   rest detector (cube at rest inside the basket).

These skills are not on API-2 yet (executor kinds arrive with M4), so this runner does the executor's work and every
row says so (``executor: "m14_skills_run (no API-2 executor yet)"``). Writes ``<out>/rows.jsonl``, ``<out>/summary.json``
and, with ``--video``, Isaac RTX videos under ``<out>/<run>/video/`` for the ``video_seeds`` runs.

Usage (GPU; the launcher starts the API-1 service on the same GPU first):
    scripts/orchestrator/run_m14_skills.sh <gpu> [port]

Example output line:
    {"run": "punch_s0", "skill": "punch", "seed": 0, "status": "SUCCEEDED", "adapter_valid": 6, "k": 8, ...}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))

EXECUTOR = "m14_skills_run (no API-2 executor yet; M4)"
SKILLS = ("squat", "punch", "press_table", "place_generated")


def log(**kw) -> None:
    """One JSON line on stdout."""
    print(json.dumps({"event": kw.pop("event", "row"), **kw}, default=str), flush=True)


def r3(v) -> list[float] | None:
    """Rounded list of a vector (None passes through).

    Example:
        >>> r3([0.12345, 1, 2])
        [0.1235, 1.0, 2.0]
    """
    return None if v is None else [round(float(x), 4) for x in np.asarray(v, dtype=float).ravel()]


def press_gap_y(objs_xy: list[tuple[float, float]], x: float, y_lo: float, y_hi: float, step: float = 0.01) -> tuple[float, float]:
    """World y of the press point (at world ``x``) farthest (xy) from every cube centre, and that distance.

    Example:
        >>> press_gap_y([(0.6, 0.0), (0.6, 0.3)], 0.6, -0.3, 0.3)
        (-0.3, 0.3)
    """
    ys = np.arange(y_lo, y_hi + 1e-9, step)
    d = np.array([min([np.hypot(x - ox, y - oy) for ox, oy in objs_xy] or [np.inf]) for y in ys])
    i = int(np.argmax(d))
    return round(float(ys[i]), 4), round(float(d[i]), 4)


def hand_contact(palm: np.ndarray, top_z: float, point_xy, tol_m: float, xy_tol_m: float) -> dict[str, Any]:
    """``hand_contact`` for a tabletop press: the first step whose palm point is within ``tol_m`` above the top and within
    ``xy_tol_m`` of the press point; plus the closest approach.

    Example:
        >>> p = np.array([[0.4, 0.0, 1.10], [0.4, 0.0, 0.90], [0.4, 0.0, 1.0]])
        >>> r = hand_contact(p, 0.86, (0.42, 0.0), 0.05, 0.10); r["contact"], r["contact_step"], r["min_gap_m"]
        (True, 1, 0.04)
    """
    gap = palm[:, 2] - float(top_z)
    dxy = np.linalg.norm(palm[:, :2] - np.asarray(point_xy, dtype=float)[None], axis=1)
    ok = np.flatnonzero((gap <= tol_m) & (dxy <= xy_tol_m))
    k = int(np.argmin(gap)) if len(gap) else None
    return {"contact": bool(len(ok)), "contact_step": int(ok[0]) if len(ok) else None,
            "min_gap_m": None if k is None else round(float(gap[k]), 4),
            "xy_err_at_min_gap_m": None if k is None else round(float(dxy[k]), 4),
            "thresholds": {"contact_tol_m": tol_m, "contact_xy_tol_m": xy_tol_m}}


def summarize(rows: list[dict]) -> dict:
    """Per skill: runs, adapter-valid candidates / K, API-1 successes, tracking survival (reference finished, no SONIC
    termination), falls and detector successes.

    Example:
        >>> rows = [{"skill": "squat", "k": 8, "adapter_valid": 6, "api1_state": "SUCCEEDED", "tracked": True, "fell": False,
        ...          "detector_success": True}, {"skill": "squat", "k": 8, "adapter_valid": 0, "api1_state": "FAILED",
        ...          "tracked": False, "fell": None, "detector_success": False}]
        >>> s = summarize(rows)["squat"]; s["adapter_valid"], s["survival"], s["detector"]
        ({'n': 6, 'of': 16, 'rate': 0.375}, {'n': 1, 'of': 2, 'rate': 0.5}, {'n': 1, 'of': 2, 'rate': 0.5})
    """

    def frac(n: int, of: int) -> dict:
        return {"n": n, "of": of, "rate": round(n / of, 4) if of else None}

    out: dict[str, Any] = {}
    for sk in dict.fromkeys(r["skill"] for r in rows):
        rs = [r for r in rows if r["skill"] == sk]
        out[sk] = {"runs": len(rs),
                   "adapter_valid": frac(sum(int(r.get("adapter_valid") or 0) for r in rs), sum(int(r.get("k") or 0) for r in rs)),
                   "api1_succeeded": frac(sum(r.get("api1_state") == "SUCCEEDED" for r in rs), len(rs)),
                   "survival": frac(sum(bool(r.get("tracked")) for r in rs), len(rs)),
                   "falls": sum(bool(r.get("fell")) for r in rs),
                   "detector": frac(sum(bool(r.get("detector_success")) for r in rs), len(rs)),
                   "pick_failed": sum(r.get("status") == "PICK_FAILED" for r in rs)}  # fmt: skip
    return out


def main() -> None:  # noqa: C901 - one linear Isaac session
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--api1-url", default=None)
    ap.add_argument("--skills", nargs="*", default=list(SKILLS), choices=SKILLS)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--video", action="store_true", help="Isaac RTX run videos (AH_ISOLATE=bwrap on clifford)")
    ap.add_argument("--video-set", nargs="*", default=[], help="configs/ui.yaml video overrides")
    ap.add_argument("--hard-exit", action="store_true", help="os._exit(0) after close() (the RTX camera under bwrap may not exit)")
    a = ap.parse_args()
    os.chdir(REPO)

    import yaml

    from agentic_humanoids.adapter.fk import effector_pos
    from agentic_humanoids.motiongen.service.client import MotionGenClient, local_motion_path
    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.geometry import robot_base_pose
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime, execute_pick_skill
    from agentic_humanoids.orchestrator.pick.scenes import spawn_for_seed, task_scene
    from agentic_humanoids.schemas import SkillRequest, load_npz
    from agentic_humanoids.schemas.api import JobState, MotionRequest
    from agentic_humanoids.sim.detectors import DetectorsConfig, PunchDetector, SquatDetector
    from agentic_humanoids.sim.grasp import primitive_half_extents
    from agentic_humanoids.tracking.telemetry import mpjpe_g, mpjpe_l

    cfg = yaml.safe_load((REPO / "configs/orchestrator_m14_skills.yaml").read_text())
    seeds = a.seeds if a.seeds is not None else list(cfg["seeds"])
    ex, ac = cfg["execution"], cfg["api1"]
    pcfg = load_pick_config()
    task = cfg["scene"]["task"]
    tc = pcfg.tasks[task]
    spec = task_scene(pcfg, task, layout=int(cfg["scene"]["layout"]))
    dcfg = DetectorsConfig.from_yaml()
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "config_snapshot.json").write_text(json.dumps({"m14": cfg, "skills": a.skills, "seeds": seeds, "video": a.video}, indent=1))
    t0 = time.time()
    from agentic_humanoids.orchestrator.pick.runtime import IsaacPickRuntime

    if os.environ.get("AH_ISOLATE") == "bwrap" or "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # bwrap namespace: the one visible GPU is ordinal 0
    kw: dict = {}
    if a.video:
        from agentic_humanoids.orchestrator.video import make_video_session

        kw["video"] = make_video_session(tc.scene, overrides=a.video_set)
    ocfg = load_orchestrator_config()
    sim = IsaacPickRuntime(ocfg, pcfg, spec, tracker_overrides={"gpu": 0}, **kw)
    rt = PickRuntime.from_config(sim, pcfg=pcfg, ocfg=ocfg, walk=True)
    client = MotionGenClient(base_url=a.api1_url or ac.get("url"), timeout_s=float(ac["timeout_s"]))
    log(event="launched", s=round(time.time() - t0, 1), video=a.video, api1=client.base_url, health=str(client.health())[:300])
    ext = spec.extras or {}
    rows: list[dict] = []
    rows_f = (out / "rows.jsonl").open("a")
    videos: list[str] = []

    def write(row: dict) -> None:
        rows.append(row)
        rows_f.write(json.dumps(row, default=str) + "\n")
        rows_f.flush()
        log(**{k: v for k, v in row.items() if k not in ("api1_candidates",)})

    def seg_mpjpe() -> dict:
        try:
            tel = sim.tracker_telemetry()
            sid = int(np.asarray(tel["segment_id"]).max())
            v = {"mpjpe_l_mm": float(mpjpe_l(tel, seg=sid)), "mpjpe_g_mm": float(mpjpe_g(tel, seg=sid))}
            return {k: (round(x, 2) if np.isfinite(x) else None) for k, x in v.items()}
        except Exception as e:  # noqa: BLE001
            return {"mpjpe_l_mm": None, "mpjpe_g_mm": None, "mpjpe_error": f"{type(e).__name__}: {e}"[:120]}

    def pelvis_dict() -> dict:
        st = sim.robot_state()
        return {"pos": [float(v) for v in st["root_pos"]], "quat_wxyz": [float(v) for v in st["root_quat"]]}

    def request(sk: str, seed: int, name: str, target_w=None) -> tuple[Any, dict]:
        opts: dict[str, Any] = {"mode": ac["mode"], "pelvis_pose_world": pelvis_dict()}
        body: dict[str, Any] = {"request_id": f"m14_{name}", "skill_id": sk, "seed": int(seed),
                                "num_candidates": int(ac["num_candidates"]), "options": opts}
        if target_w is not None:
            body["target"] = {"position": [float(v) for v in target_w], "frame": "world"}
            body["end_effector"] = "right_rubber_hand"
        tg = time.time()
        mres = client.generate_motion(MotionRequest.model_validate(body), timeout_s=float(ac["timeout_s"]))
        cands = mres.candidates or []
        info = {"api1_state": mres.state.value, "api1_error": None if mres.error is None else mres.error.code.value,
                "api1_error_message": None if mres.error is None else mres.error.message[:200],
                "k": len(cands), "adapter_valid": sum(bool((c.metrics or {}).get("validation_passed")) for c in cands),
                "api1_valid": sum(bool(c.valid) for c in cands), "selected": mres.selected_index,
                "generation_s": round(time.time() - tg, 2),
                "api1_candidates": [{"i": c.index, "valid": c.valid, "reasons": c.rejection_reasons,
                                     "adapter_errors": (c.metrics or {}).get("validation_errors"),
                                     "ee_error_mm": c.ee_error_mm} for c in cands]}  # fmt: skip
        if mres.selected_index is not None:
            sel = next(c for c in cands if c.index == mres.selected_index)
            info["selected_ee_error_mm"] = sel.ee_error_mm
        return mres, info

    def track(motion, name: str) -> tuple[Any, int]:
        n0 = len(sim.recorder)
        dur = len(motion.q) / float(motion.fps)
        seg = sim.execute(motion, name=name, align=True, lead_in_s=float(ex["lead_in_s"]), extra_hold_s=float(ex["extra_hold_s"]),
                          max_s=dur + float(ex["lead_in_s"]) + float(ex["extra_hold_s"]) + float(ex["max_extra_s"]))  # fmt: skip
        return seg, n0

    def episode(name: str, seed: int, spawn, record: bool, label: str) -> None:
        sim.reset(seed, spawn)
        rt.last_reference = None
        if record and a.video:
            sim.start_video(out / name / "video", run=name)
            sim.set_video_label("skill", label)
        sim.hold(float(ex["settle_s"]), name="settle")

    def stop_video(record: bool, **extra) -> dict | None:
        if not (record and a.video):
            return None
        v = (sim.stop_video(**extra) or {}).get("mp4") or {}
        mp4 = {k: str(Path(p).relative_to(REPO)) if Path(p).is_absolute() else str(p) for k, p in v.items()}
        videos.extend(mp4.values())
        return mp4 or None

    try:
        for sk in a.skills:
            scfg = cfg["skills"][sk]
            for s in seeds:
                name = f"{sk}_s{s}"
                te = time.time()
                rec = s in cfg["video_seeds"]
                row: dict[str, Any] = {"run": name, "skill": sk, "seed": s, "executor": EXECUTOR, "status": None,
                                       "tracked": False, "fell": None, "detector_success": False}  # fmt: skip
                try:
                    target_w = None
                    if sk in ("squat", "punch"):
                        spawn = spawn_for_seed(pcfg, scfg["spawn_xy_yaw"], s)
                        episode(name, s, spawn, rec, f"{sk} (DreamControl -> SONIC)")
                        if sk == "punch":
                            target_w = robot_base_pose(sim.pelvis_pose()).apply(np.asarray(scfg["target_rb"], dtype=float))
                    elif sk == "press_table":
                        front, top = float(ext["front_edge_x"]), float(ext["table_top_z"])
                        px = front + float(scfg["target_behind_edge_m"])
                        cubes = [(float(o.pos[0]), float(o.pos[1])) for o in spec.objects if getattr(o, "class_name", None) == "cube"]
                        gy, gd = press_gap_y(cubes, px, -0.35, 0.35)
                        row.update(press_point_xy=[round(px, 4), gy], press_gap_to_cubes_m=gd)
                        if gd < float(scfg["gap_min_m"]):
                            row.update(status="SETUP_FAILED", error="no_free_press_point")
                            write(row)
                            continue
                        spawn = spawn_for_seed(pcfg, (front - float(scfg["stand_off_edge_m"]), gy - float(scfg["target_y_rb"]), 0.0), s)
                        episode(name, s, spawn, rec, "press_table (DreamControl -> SONIC)")
                        target_w = np.array([px, gy, top + float(scfg["hand_above_top_m"])])
                        cubes0 = {k: np.asarray(v["pos"], dtype=float) for k, v in sim.objects().items()}
                    else:  # place_generated: hold a cube first (the IK pick), then the generated place
                        spawn = spawn_for_seed(pcfg, tc.spawn_xy_yaw, s)
                        episode(name, s, spawn, rec, "pick_side_table (IK pick) then place_generated")
                        sim.hold(pcfg.execution.object_settle_s, name="object_settle")
                        objs = sim.objects()
                        cubes = {k: v for k, v in objs.items() if v.get("class_name") == "cube"}
                        oid = min(cubes, key=lambda k: robot_base_pose(sim.pelvis_pose()).inverse().apply(np.asarray(cubes[k]["pos"]))[1])
                        o = cubes[oid]
                        pk = execute_pick_skill(SkillRequest(skill_id="pick_side_table", object_id=oid, seed=s, request_id=f"m14_{name}_pick",
                                                             target={"position": list(o["pos"]), "frame": "world"},
                                                             options={"hand": "right"}), rt, run_dir=out / name / "pick")  # fmt: skip
                        held = sim.attached()
                        row.update(pick_object=oid, pick_status=pk.status.value, pick_success=bool(pk.metrics.get("success")),
                                   pick_failure_mode=(pk.provenance.extra or {}).get("failure_mode"), holding=held)
                        if held is None:
                            row.update(status="PICK_FAILED")
                            row["video"] = stop_video(rec, status="PICK_FAILED")
                            row["wall_s"] = round(time.time() - te, 1)
                            write(row)
                            continue
                        if rec and a.video:
                            sim.set_video_label("skill", "place_generated (DreamControl -> SONIC, open at contact)")
                        aabb = ext.get("basket_inner_aabb")
                        lo, hi = np.asarray(aabb[0], dtype=float), np.asarray(aabb[1], dtype=float)
                        st = sim.robot_state()
                        hand_now = effector_pos(np.asarray(st["q"], dtype=float)[None], np.asarray(st["root_pos"], dtype=float)[None],
                                                np.asarray(st["root_quat"], dtype=float)[None])[0]  # fmt: skip
                        ho = sim.objects()[held]
                        d = np.asarray(ho["pos"], dtype=float) - hand_now          # held object relative to the hand, world
                        want = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2] + float(scfg["release_clearance_m"])])
                        target_w = want - d
                        half = primitive_half_extents(ho["shape"], ho["size"])
                        sim.start_container_detector([lo.tolist(), hi.tolist()], held, half.tolist())
                        row.update(container_inner_aabb=[r3(lo), r3(hi)], object_target_w=r3(want), hand_to_object_w=r3(d))
                    row["target_w"] = r3(target_w)
                    rb_req = robot_base_pose(sim.pelvis_pose())
                    if target_w is not None:
                        row["target_rb"] = r3(rb_req.inverse().apply(target_w))
                    mres, info = request(sk, s, name, target_w)
                    row.update(info)
                    if mres.state is not JobState.SUCCEEDED:
                        row["status"] = "ERROR"
                        row["video"] = stop_video(rec, status="API1_FAILED")
                        row["wall_s"] = round(time.time() - te, 1)
                        write(row)
                        continue
                    motion = load_npz(local_motion_path(mres))
                    if sk == "place_generated":   # open_at_contact: the grasp window closes at the motion's contact frame
                        motion = motion.copy(provenance={**(motion.provenance or {}),
                                                         "grasp_window": {"open_frame": None, "release_frame": int(motion.contact_frame)}})
                    seg, n0 = track(motion, sk)
                    row.update(tracked=bool(seg.ref_done and not seg.terminated), fell=bool(seg.terminated), steps=int(seg.steps),
                               duration_s=round(len(motion.q) / float(motion.fps), 3), motion_path=mres.motion_path, **seg_mpjpe())
                    arr = sim.recorder.arrays()
                    sl = slice(n0, len(arr["step"]))
                    if sk == "squat":
                        det = SquatDetector(dcfg.squat, dt_s=sim.step_s)
                        for i, p in enumerate(np.asarray(arr["root_pos"])[sl]):
                            det.update(i, p)
                        dr = det.result()
                    elif sk == "punch":
                        from agentic_humanoids.frames import quat_to_mat

                        fwd = quat_to_mat(rb_req.quat)[:, 0]        # heading at request time: the pad faces the robot
                        det = PunchDetector({"center": target_w, "normal": -fwd, "size_yz": scfg["pad_size_yz"]}, dcfg.punch, dt_s=sim.step_s)
                        palm = np.asarray(arr["palm"])[sl][:, 1]
                        vel = np.vstack([np.zeros((1, 3)), np.diff(palm, axis=0) / sim.step_s])
                        for i in range(len(palm)):
                            det.update(i, palm[i], vel[i])
                        dr = det.result() | {"min_palm_to_target_m": round(float(np.min(np.linalg.norm(palm - target_w[None], axis=1))), 4),
                                             "pad": "virtual (no physical pad in the scene)"}  # fmt: skip
                        dr["success"] = bool(dr.get("hit"))
                    elif sk == "press_table":
                        palm = np.asarray(arr["palm"])[sl][:, 1]
                        dr = hand_contact(palm, float(ext["table_top_z"]), target_w[:2], float(scfg["contact_tol_m"]), float(scfg["contact_xy_tol_m"]))
                        dr["success"] = dr["contact"]
                        moved = {k: round(float(np.linalg.norm(np.asarray(v["pos"], dtype=float) - cubes0[k])), 4) for k, v in sim.objects().items()}
                        dr["object_displacement_m"] = moved
                        dr["kind"] = "geometric (palm point vs table top), not a contact-force sensor"
                    else:
                        if not seg.terminated:
                            ct = float(sim.container_result().get("thresholds", {}).get("timeout_s", 5.0)) + float(scfg["settle_extra_s"])
                            waited = 0.0
                            while waited < ct:
                                h = sim.hold(float(scfg["settle_poll_s"]), name="place_settle")
                                waited += float(scfg["settle_poll_s"])
                                if h.terminated:
                                    row["fell"] = True
                                    break
                                if sim.container_result().get("done"):
                                    break
                        arr = sim.recorder.arrays()
                        att = np.asarray(arr["attached"])[n0:]
                        rel = np.flatnonzero(att < 0)
                        ids = list(sim.objects())
                        held_i = ids.index(row["holding"])
                        cr = sim.container_result()
                        dr = {"success": bool(cr.get("success")), "reason": cr.get("reason"), "released": bool(len(rel)),
                              "release_step_in_segment": int(rel[0]) if len(rel) else None, "detector": "container rest (sort place detector)"}  # fmt: skip
                        if len(rel):
                            p_rel = np.asarray(arr["obj_pos"])[n0 + int(rel[0])][held_i]
                            dr["release_object_w"] = r3(p_rel)
                            dr["release_from_centre_mm"] = round(1000 * float(np.linalg.norm(p_rel[:2] - 0.5 * (lo[:2] + hi[:2]))), 1)
                            dr["release_above_rim_m"] = round(float(p_rel[2] - hi[2]), 3)
                        dr["final_object_w"] = r3(np.asarray(arr["obj_pos"])[-1][held_i])
                    row["detector"] = dr
                    row["detector_success"] = bool(dr.get("success"))
                    row["status"] = "ABORTED" if row["fell"] else ("SUCCEEDED" if row["tracked"] and row["detector_success"] else "TASK_FAILED")
                    row["video"] = stop_video(rec, status=row["status"])
                except Exception as e:  # noqa: BLE001 - one failed run never ends the session
                    import traceback

                    row.update(status="EXCEPTION", error=f"{type(e).__name__}: {e}"[:300], traceback=traceback.format_exc()[-1500:])
                    try:
                        row["video"] = stop_video(rec, status="EXCEPTION")
                    except Exception:  # noqa: BLE001
                        pass
                row["wall_s"] = round(time.time() - te, 1)
                write(row)
    finally:
        rows_f.close()
        summ = {"summary": summarize(rows), "videos": videos, "api1_url": client.base_url, "executor": EXECUTOR,
                "wall_s_total": round(time.time() - t0, 1)}  # fmt: skip
        (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
        log(event="done", **summ)
        if hasattr(sim, "close"):
            sim.close()
    if a.hard_exit:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
