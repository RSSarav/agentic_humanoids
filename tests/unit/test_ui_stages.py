"""Pipeline stages of a skill call (``skill_stage`` events): builders, live emit path, back-fill, server pictures, page
helpers (CPU only).

Run: .envs/sonic/bin/python -m pytest -q tests/unit/test_ui_stages.py   (server tests need fastapi + httpx)
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.common.events import EventEmitter, MemorySink
from agentic_humanoids.orchestrator.stages import (FrameIndex, perception_stages, place_stages, pick_stages, stages_for_result,
                                                   track_numbers)  # fmt: skip
from agentic_humanoids.schemas.ui_events import STAGES, parse_event
from agentic_humanoids.ui.backfill import add_stages, write_backfilled_run

ROOT = Path(__file__).resolve().parents[2]

# a pick result as orchestrator.pick.execute records it (numbers from a recorded clifford sort run, trimmed)
PICK = {"request_id": "call0_pick_side_table", "skill_id": "pick_side_table", "status": "SUCCEEDED",
        "metrics": {"success": True, "executed": True, "fell": False, "duration_s": 17.28, "attached": True, "max_lift_m": 0.31,
                    "hold_time_s": 5.3, "servo_updates": 10.0, "drift_mm": 12.1, "attach_dist_mm": 72.6, "snap_mm": 9.1,
                    "snap_deg": 10.35, "plan_table_penetration_mm": 0.0, "clearance_replans": 0.0, "hand_yaw_deg": 3.0},
        "timings": {"generation_s": 1.67},
        "provenance": {"extra": {
            "object_id": "cube_red", "planned_center_w": [0.6132, -0.1238, 0.91], "true_center_w": [0.6132, -0.1238, 0.91],
            "target_error_mm": 0.0, "hand": "right", "grasp_mode": "attach (attachment abstraction: fixed Dex3 fingers)",
            "approach_final": {"object_rb": [0.31, -0.12, 0.91], "target_rb": [0.3, -0.1], "yaw_err": 0.0168, "in_band": True, "reason": "ok"},
            "approach_walks": 0, "grasp_plan": {"side": "right", "style": "side_palm", "grasp_w": [0.53, -0.19, 0.93]},
            "api1": {"state": "SUCCEEDED", "source": "bank", "profile": "side_stand", "bank_distance_m": 0.0787,
                     "target_rb": [0.2313, -0.1873, 0.929], "generation_s": 1.667},
            "pick_block": {"reach_mode": "cut_transit", "ik_err_max_mm": 0.0, "counts": {"settle": 24, "stroke": 30}},
            "clearance": {"object_contact_frames": 0},
            "servo": [{"step": 3, "err_mm": [3.4, -8.7, 12.3]}, {"step": 6, "err_mm": [0.3, 4.6, 1.6]}],
            "grasp_events": [{"kind": "attach", "object_id": "cube_red", "step": 6, "distance_m": 0.0726}],
            "pick_detector": {"success": True, "thresholds": {"lift_m": 0.1}}}}}  # fmt: skip


def _telemetry(n: int = 10, side: int = 1) -> dict[str, np.ndarray]:
    q = np.zeros((n, 29))
    qr = q.copy()
    qr[:, 22:29] = np.radians(np.linspace(2.0, 0.5, n))[:, None]  # right arm error 2 -> 0.5 deg
    palm = np.zeros((n, 2, 3))
    palm[:, side, 2] = np.linspace(0.9, 1.1, n)
    return {"step": np.arange(1, n + 1), "time_s": np.arange(1, n + 1) * 0.02, "segment": np.array(["pick"] * n),
            "q": q, "q_ref": qr, "palm": palm}  # fmt: skip


def test_stage_vocabulary_is_the_schema_literal():
    from agentic_humanoids.schemas.ui_events import SkillStage

    assert set(SkillStage.model_fields["stage"].annotation.__args__) == set(STAGES)


def test_pick_stages_in_pipeline_order_with_sources_and_numbers():
    fi = FrameIndex([{"t_sim": 0.02 * k} for k in range(1, 11)])
    st = pick_stages(PICK, _telemetry(), fi, cameras=["world", "closeup", "hand"])
    assert [s["stage"] for s in st] == ["approach", "plan", "generate", "refine", "track", "grasp", "verify"]
    by = {s["stage"]: s for s in st}
    assert by["generate"]["source"] == "bank" and by["generate"]["numbers"]["bank_distance_m"] == 0.0787
    assert "7.9 cm" in by["generate"]["summary"]
    tr = by["track"]
    assert tr["numbers"]["arm_err_rms_deg_max"] == 2.0 and tr["numbers"]["arm_err_rms_deg_final"] == 0.5
    assert len(tr["series"]["arm_err_rms_deg"]) == 10 and tr["series"]["servo_err_mm"] == [15.4, 4.9]
    assert (tr["frame_start"], tr["frame_end"]) == (0, 9)
    assert by["grasp"]["frame_start"] == 5 and by["grasp"]["images"][0] == {"camera": "hand", "video_frame": 5, "caption": "hand camera at the grasp step"}
    assert "attach" in by["grasp"]["title"] and by["verify"]["source"].startswith("detector (sim privileged")
    assert any(im.get("placeholder") for im in by["verify"]["images"])          # camera completion check: not in this run
    for s in st:                                                                  # every stage is a valid event
        parse_event({"kind": "skill_stage", "run_id": "r", "seq": 0, "t_wall": 0.0, **s})


def _cumulative_telemetry() -> dict[str, np.ndarray]:
    """A later call's telemetry as the runtimes save it: every row since reset, ``segment`` a counter. Rows 1-6: two
    earlier calls (segments 0, 1; 20 deg error); rows 7-9: this call's approach walk (segment 2); rows 10-17: its pick
    (segment 3; 2 -> 0.5 deg); rows 18-19: the hold (segment 4)."""
    n = 19
    q, qr = np.zeros((n, 29)), np.zeros((n, 29))
    qr[:6, 22:29] = np.radians(20.0)
    qr[9:17, 22:29] = np.radians(np.linspace(2.0, 0.5, 8))[:, None]
    seg = np.array([str(x) for x in [0] * 3 + [1] * 3 + [2] * 3 + [3] * 8 + [4] * 2])
    return {"step": np.arange(1, n + 1), "time_s": np.arange(1, n + 1) * 0.02, "segment": seg, "q": q, "q_ref": qr,
            "palm": np.zeros((n, 2, 3)), "body_names": np.array(["pelvis"])}  # fmt: skip


@pytest.mark.parametrize("how", ["events", "attach_step", "pick_segment"])
def test_pick_stages_use_only_the_calls_rows_of_a_cumulative_telemetry(how):
    res = json.loads(json.dumps(PICK))
    ex = res["provenance"]["extra"]
    ex["approach"] = [{"iteration": 0, "walk": True}]
    # an earlier call attached the same object at step 2: this call's attach is step 13 (pick row 4, servo k = 3)
    ex["grasp_events"] = [{"kind": "attach", "object_id": "cube_red", "step": 2}, {"kind": "detach", "object_id": "cube_red", "step": 5},
                          {"kind": "attach", "object_id": "cube_green", "step": 12}, {"kind": "attach", "object_id": "cube_red", "step": 13}]
    ex["servo"] = [{"step": 0, "err_mm": [3.0, 4.0, 0.0]}, {"step": 3, "err_mm": [0.0, 0.0, 1.0]}]
    if how == "attach_step":
        res["metrics"]["attach_step"] = 13
    if how == "pick_segment":
        ex["pick_segment"] = {"start_step": 9, "steps": 8}
    fi = FrameIndex([{"t_sim": 0.02 * k} for k in range(1, 20)])  # video frame k-1 at row k
    by = {s["stage"]: s for s in pick_stages(res, _cumulative_telemetry(), fi, ["world", "hand"], t_start=0.12)}
    tr = by["track"]
    assert (tr["frame_start"], tr["frame_end"]) == (9, 18)                      # the pick + hold rows 10..19, not row 1
    assert tr["numbers"]["steps"] == 10 and tr["numbers"]["arm_err_rms_deg_max"] == 2.0   # the earlier 20 deg excluded
    assert tr["series"]["servo_t_s"] == [0.2, 0.26]                             # servo k -> row 10 + k
    assert (by["approach"]["frame_start"], by["approach"]["frame_end"]) == (6, 8)
    assert by["grasp"]["frame_start"] == 12                                     # this call's attach (step 13), not step 2


def test_failed_generation_stops_the_pipeline():
    res = json.loads(json.dumps(PICK))
    res["status"] = "ERROR"
    res["provenance"]["extra"]["api1"] = {"state": "FAILED", "source": "none", "error": {"code": "GENERATION_FAILED",
                                          "detail": {"reason": "bank_miss"}}}  # fmt: skip
    st = stages_for_result(res)
    assert [s["stage"] for s in st][-1] == "generate" and st[-1]["status"] == "failed" and "bank_miss" in st[-1]["summary"]


def test_place_stages_show_the_release_corrections():
    res = {"request_id": "call1_place", "skill_id": "place", "status": "SUCCEEDED",
           "metrics": {"success": True, "executed": True, "released": True, "release_err_xy_mm": 10.8, "place_xy_err_mm": 15.9},
           "provenance": {"extra": {"container_id": "bucket_red", "held_object": "cube_red", "hand": "right",
                                    "place_plan": {"ik_err_mm": 0.0},
                                    "release_corrections": [{"iteration": 0, "err_xy_mm": 78.5, "ok": False, "correction": {"step_max_deg": 14.3}},
                                                            {"iteration": 1, "err_xy_mm": 39.8, "ok": False},
                                                            {"iteration": 2, "err_xy_mm": 10.8, "ok": True}],
                                    "release_correction_stop": "gate_ok",
                                    "container_detector": {"success": True, "reason": "inside", "release_time_s": 0.2}}}}  # fmt: skip
    st = {s["stage"]: s for s in place_stages(res, _telemetry(), FrameIndex([{"t_sim": 0.05}, {"t_sim": 0.15}]), ["hand"])}
    assert list(st) == ["plan", "track", "refine", "release", "verify"]
    assert st["refine"]["series"] == {"check": [0, 1, 2], "err_xy_mm": [78.5, 39.8, 10.8]}
    assert st["refine"]["summary"].startswith("78.5 mm -> 39.8 mm -> 10.8 mm")
    assert st["release"]["frame_start"] == 1 and st["verify"]["numbers"]["reason"] == "inside"


def test_track_numbers_without_reference_or_telemetry():
    assert track_numbers(None, "right") == ({}, None)
    t = _telemetry()
    t.pop("q_ref")
    nums, ser = track_numbers(t, "left")
    assert "arm_err_rms_deg_mean" not in nums and nums["steps"] == 10 and "palm_z_m" in ser


def test_perception_stages_gt_and_camera_contract():
    p = {"backend": "gt", "frame": "robot_base", "n_objects": 1,
         "objects": [{"id": "cube_red", "class": "cube", "color": "red", "xyz": [0.31, -0.12, 0.91], "reachable": True}]}
    gt = {s["stage"]: s for s in perception_stages(p, None, cameras=["world"], video_frame=4)}
    assert gt["segment"]["status"] == "skipped" and gt["segment"]["images"][0]["placeholder"]
    assert gt["perceive"]["images"][0] == {"camera": "world", "video_frame": 4, "caption": "world camera (observer view, not the robot's camera)"}
    assert gt["localize"]["numbers"]["cube_red"]["robot_base"] == [0.31, -0.12, 0.91]
    info = {"camera": "head", "images": {"rgb": "perception/p0/01_rgb.png", "mask": "perception/p0/02_mask.png"},
            "objects": {"cube_red": {"pixel_uv": [412, 300], "depth_m": 0.52, "p_cam": [0.1, 0.2, 0.52], "mask_px": 900,
                                     "err_mm_vs_sim": 0.6}}}  # fmt: skip
    cam = {s["stage"]: s for s in perception_stages(p | {"backend": "hsv_ransac"}, info)}
    assert cam["perceive"]["source"] == "camera (hsv_ransac)" and cam["perceive"]["images"][0]["path"] == "perception/p0/01_rgb.png"
    assert cam["segment"]["status"] == "ok" and cam["segment"]["numbers"]["cube_red"]["mask_px"] == 900
    assert cam["localize"]["numbers"]["cube_red"]["pixel_uv"] == [412, 300]


def test_execute_skill_emits_stages_before_the_result():
    from agentic_humanoids.orchestrator.execute_skill import execute_skill
    from agentic_humanoids.orchestrator.fakes import make_fake_runtime
    from agentic_humanoids.schemas import SkillRequest

    rt = make_fake_runtime()
    em = rt.extra["events"] = EventEmitter(MemorySink(), "r1", strict=True)
    execute_skill(SkillRequest(skill_id="make_sandwich", target={"position": [1, 0, 1]}), rt)
    kinds = [e.kind for e in em.sink.events]
    assert kinds == ["skill_start", "skill_stage", "skill_result"] and em.sink.events[1].stage == "execute"


def _recorded_run(d: Path) -> Path:
    """A run folder like a recorded clifford sort run: events, one pick call folder, video index."""
    rid = PICK["request_id"]
    (d / "calls" / rid).mkdir(parents=True)
    (d / "calls" / rid / "result.json").write_text(json.dumps(PICK))
    np.savez_compressed(d / "calls" / rid / "telemetry.npz", **_telemetry())
    (d / "video").mkdir()
    (d / "video" / "index.jsonl").write_text("".join(json.dumps({"step": 2 * k, "t_sim": 0.02 * k, "file": f"f{2 * k:06d}.jpg"}) + "\n"
                                                     for k in range(1, 11)))  # fmt: skip
    (d / "video" / "provenance.json").write_text(json.dumps({"frames": {"world": 10, "hand": 10}}))
    env = {"run_id": "r", "t_wall": 1.0}
    evs = [{"kind": "perception_result", "seq": 0, **env, "backend": "gt", "source": "perceive", "frame": "robot_base",
            "objects": [{"id": "cube_red", "class": "cube", "xyz": [0.3, -0.1, 0.9]}], "n_objects": 1, "video_frame": 3},
           {"kind": "tool_call_start", "seq": 1, **env, "call_id": "c1_0", "turn": 1, "skill": "pick_side_table", "tool_kind": "skill"},
           {"kind": "skill_start", "seq": 2, **env, "call_id": "c1_0", "request_id": rid, "skill": "pick_side_table"},
           {"kind": "detector_status", "seq": 3, **env, "call_id": "c1_0", "name": "pick", "request_id": rid, "passed": True},
           {"kind": "skill_result", "seq": 4, **env, "call_id": "c1_0", "request_id": rid, "skill": "pick_side_table",
            "status": "SUCCEEDED", "duration_s": 17.3},
           {"kind": "tool_call_result", "seq": 5, **env, "call_id": "c1_0", "turn": 1, "skill": "pick_side_table", "status": "ok",
            "duration_s": 17.3},
           {"kind": "task_complete", "seq": 6, **env, "status": "done"}]  # fmt: skip
    (d / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))
    return d


def test_backfill_inserts_stages_where_a_live_run_writes_them(tmp_path):
    src = _recorded_run(tmp_path / "rec")
    out, info = add_stages([json.loads(x) for x in (src / "events.jsonl").read_text().splitlines()], src)
    kinds = [e["kind"] for e in out]
    assert kinds[:4] == ["perception_result", "skill_stage", "skill_stage", "skill_stage"]
    i = kinds.index("skill_start")
    assert kinds[i + 1 : i + 8] == ["skill_stage"] * 7 and kinds[i + 8] == "detector_status"
    assert [e["seq"] for e in out] == list(range(len(out))) and info["calls"] == ["call0_pick_side_table"]
    st = [e for e in out if e["kind"] == "skill_stage" and e["stage"] == "track"][0]
    assert st["call_id"] == "c1_0" and st["series"]["arm_err_rms_deg"][0] == 2.0
    again, info2 = add_stages(out, src)                                           # idempotent
    assert len(again) == len(out) and info2["added"] == 0


def test_backfilled_run_folder_leaves_the_source_alone_and_replays(tmp_path):
    from agentic_humanoids.common.events import check_invariants, read_events

    src = _recorded_run(tmp_path / "rec")
    before = (src / "events.jsonl").read_text()
    info = write_backfilled_run(src, tmp_path / "new")
    assert info["added"] == 10 and (src / "events.jsonl").read_text() == before
    assert (tmp_path / "new" / "calls").is_symlink() and (tmp_path / "new" / "video" / "index.jsonl").is_file()
    assert check_invariants(read_events(tmp_path / "new" / "events.jsonl")) == []


def test_add_stages_script(tmp_path):
    src = _recorded_run(tmp_path / "rec")
    import sys

    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "ui" / "add_stages.py"), "--run", str(src), "--out", str(tmp_path / "o")],
                       capture_output=True, text=True, cwd=ROOT)  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout.splitlines()[-1])["added"] == 10


# ---------------------------------------------------------------------------------------------------------- server
def test_server_serves_stage_pictures_and_frames(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from agentic_humanoids.ui import load_ui_config
    from agentic_humanoids.ui.server import create_app

    src = _recorded_run(tmp_path / "rec")
    (src / "calls" / "call0_pick_side_table" / "steps.png").write_bytes(b"\x89PNG fake")
    fr = src / "video" / "frames" / "hand"
    fr.mkdir(parents=True)
    (fr / "f000008.jpg").write_bytes(b"\xff\xd8four\xff\xd9")
    c = TestClient(create_app(src, load_ui_config(["replay.speed=0"])))
    assert c.get("/api/file/calls/call0_pick_side_table/steps.png").content == b"\x89PNG fake"
    for bad in ("/api/file/calls/../../etc/passwd", "/api/file/events.jsonl", "/api/file/calls/nothere.png"):
        assert c.get(bad).status_code == 404, bad
    r = c.get("/api/frame/hand/3")                                               # index row 3 = f000008.jpg
    assert r.status_code == 200 and r.content == b"\xff\xd8four\xff\xd9" and r.headers["content-type"] == "image/jpeg"
    assert c.get("/api/frame/hand/7").status_code == 404 and c.get("/api/frame/..%2Fx/1").status_code == 404


# ------------------------------------------------------------------------------------------------------------ page
@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_frontend_stage_helpers_in_node():
    js = ROOT / "src" / "agentic_humanoids" / "ui" / "static" / "app.js"
    code = (f"const H = require({json.dumps(str(js))}); const s = {{}};"
            "H.mergeStage(s, {stage: 'track', status: 'running'}); H.mergeStage(s, {stage: 'generate', status: 'ok'});"
            "H.mergeStage(s, {stage: 'track', status: 'ok'}); const order = H.mergeStage(s, {stage: 'track', status: 'running'});"
            "console.log(JSON.stringify([order, s.track.status, H.stageImageUrl({camera: 'hand', video_frame: 5}),"
            "H.stageImageUrl({placeholder: true, caption: 'x'}), H.sourceBadge('sim_privileged').cls, H.sourceBadge('bank').text,"
            "H.sparkPoints([0, 1], [0, 2], 10, 10).points, H.seriesPlots({t_s: [0, 1], a: [1, 2], servo_t_s: [0.5], servo_err_mm: [3]}).map(p => p.x + ':' + p.y)]));")  # fmt: skip
    out = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert out == [["generate", "track"], "ok", "/api/frame/hand/5", None, "src-priv", "DreamControl bank", "0.0,10.0 10.0,0.0",
                   ["t_s:a", "servo_t_s:servo_err_mm"]]


# ------------------------------------------------------------------ physics (finger) grasp, wave6/real-grasp keys
def _physics_pick() -> tuple[dict, dict]:
    """A physics-mode pick as wave6/real-grasp records it (fixture: its telemetry keys, cumulative rows; this call's
    pick = rows 10..19, the right hand closes at step 12 and holds cube_red from step 14)."""
    res = json.loads(json.dumps(PICK))
    ex = res["provenance"]["extra"]
    ex["grasp_mode"] = "physics (articulated Dex3 fingers closed by PD at the grasp; friction-only hold, no attachment)"
    ex["pick_segment"] = {"start_step": 9, "steps": 10}
    ex["grasp_events"] = [{"kind": "close", "object_id": "cube_green", "step": 3}, {"kind": "held", "object_id": "cube_green", "step": 4},
                          {"kind": "close", "object_id": "cube_red", "step": 12}, {"kind": "held", "object_id": "cube_red", "step": 14,
                                                                                    "obj_in_palm_m": [0.07, 0.0, -0.01]}]
    res["metrics"] = {**res["metrics"], "attach_dist_mm": None, "snap_mm": None}
    tel = _cumulative_telemetry()
    n = len(tel["step"])
    cl = np.zeros((n, 2)); cl[11:, 1] = np.linspace(0.1, 0.95, n - 11)
    fq = np.zeros((n, 2, 7)); fq[:, 1, :] = cl[:, 1:2] * 1.2
    cn = np.zeros(n); cn[13:] = 7.5
    tel |= {"finger_closure": cl, "finger_q": fq, "finger_contact_n": cn, "grasp_mode": np.asarray("physics"),
            "hand_body_names": np.array(["left_wrist_yaw_link", "right_wrist_yaw_link"]),
            "hand_body_pos": np.zeros((n, 2, 3)), "hand_body_quat": np.tile([1.0, 0, 0, 0], (n, 2, 1))}
    return res, tel


def test_physics_grasp_stage_reads_the_finger_rows():
    res, tel = _physics_pick()
    fi = FrameIndex([{"t_sim": 0.02 * k} for k in range(1, 20)])
    by = {s["stage"]: s for s in pick_stages(res, tel, fi, ["hand"], t_start=0.12)}
    g = by["grasp"]
    assert g["title"] == "Grasp: fingers (physics)" and g["status"] == "ok" and g["source"].startswith("sim (finger contact")
    assert g["numbers"]["held_step"] == 14 and g["numbers"]["close_step"] == 12      # this call's events, not cube_green's
    assert g["numbers"]["contact_n_max"] == 7.5 and g["numbers"]["closure_max"] == 0.95
    assert g["frame_start"] == 13 and len(g["series"]["finger_closure"]) == 10      # the pick rows 10..19 only
    assert len(g["numbers"]["finger_q_deg (at held)"]) == 7
    assert by["track"]["numbers"]["steps"] == 10                                    # hand_body_names not sliced as rows


def test_attach_grasp_path_unchanged():
    st = {s["stage"]: s for s in pick_stages(PICK, _telemetry(), FrameIndex([{"t_sim": 0.02 * k} for k in range(1, 11)]), ["hand"])}
    assert st["grasp"]["title"].startswith("Grasp (attach") and st["grasp"]["numbers"]["attach_dist_mm"] == 72.6


def test_physics_place_release_shows_the_fingers_opening():
    tel = _telemetry()
    n = len(tel["step"])
    tel |= {"finger_closure": np.c_[np.zeros(n), np.r_[np.full(5, 0.9), np.zeros(n - 5)]], "grasp_mode": np.asarray("physics")}
    res = {"request_id": "c1", "skill_id": "place", "status": "SUCCEEDED", "metrics": {"success": True, "executed": True, "released": True},
           "provenance": {"extra": {"container_id": "bucket_red", "hand": "right", "place_plan": {"ik_err_mm": 0.0},
                                    "grasp_events": [{"kind": "open", "object_id": "cube_red", "step": 6}]}}}
    rel = {s["stage"]: s for s in place_stages(res, tel, FrameIndex([{"t_sim": 0.02 * k} for k in range(1, 11)]))}["release"]
    assert rel["title"] == "Release: fingers open (physics)" and rel["numbers"]["fingers_open_step"] == 6 and rel["frame_start"] == 5
    assert rel["series"]["finger_closure"][:6] == [0.9] * 5 + [0.0]


# ------------------------------------------------------------------ camera completion check (wave6/perception-loop contract)
def test_camera_check_fills_the_verify_stage_or_leaves_the_placeholder():
    from agentic_humanoids.orchestrator.stages import camera_check_stage

    res = {"request_id": "c1", "skill_id": "place", "status": "SUCCEEDED", "metrics": {"success": True, "executed": True, "released": True},
           "provenance": {"extra": {"container_id": "bucket_red", "hand": "right", "container_detector": {"reason": "inside"}}}}
    v0 = {s["stage"]: s for s in place_stages(res)}["verify"]
    assert any(i.get("placeholder") for i in v0["images"]) and "camera" not in v0["title"]
    res["provenance"]["extra"]["camera_check"] = {"verdict": "not_inside", "success": False, "backend": "hsv_ransac",
                                                  "frame_path": "calls/c1/check.jpg", "mask_path": "calls/c1/mask.png",
                                                  "numbers": {"mask_px": 812}}
    v = {s["stage"]: s for s in place_stages(res)}["verify"]
    assert not any(i.get("placeholder") for i in v["images"]) and [i["path"] for i in v["images"]] == ["calls/c1/check.jpg", "calls/c1/mask.png"]
    assert v["numbers"]["camera_agrees_with_detector"] is False and v["numbers"]["camera_mask_px"] == 812
    assert "DISAGREES" in v["summary"] and v["status"] == "ok" and v["source"].endswith("+ camera check")   # the detector stays the verdict
    st = camera_check_stage({"verdict": "inside", "success": True, "camera": "closeup", "video_frame": 40}, "check_placed", "c2")
    assert st["source"] == "camera" and st["images"][0] == {"camera": "closeup", "video_frame": 40, "caption": "camera check: frame"}
    parse_event({"kind": "skill_stage", "run_id": "r", "seq": 0, "t_wall": 0.0, **st})
    parse_event({"kind": "skill_stage", "run_id": "r", "seq": 0, "t_wall": 0.0, **v})


# ------------------------------------------------------------------------------------------------- review fixes
def test_backfill_refuses_to_write_into_the_source_or_an_existing_run(tmp_path):
    """--out = the source run (or a folder that already holds events.jsonl) is refused before anything is written:
    the source events.jsonl stays byte-identical and no scene.json / stages_backfill.json appears in it."""
    import sys

    src = _recorded_run(tmp_path / "rec")
    before = sorted(p.name for p in src.iterdir()), (src / "events.jsonl").read_bytes()
    for dst in (src, tmp_path / "rec" / ".." / "rec"):
        with pytest.raises(ValueError, match="source run"):
            write_backfilled_run(src, dst)
    other = tmp_path / "other"
    other.mkdir()
    (other / "events.jsonl").write_text("x\n")
    with pytest.raises(ValueError, match="already holds"):
        write_backfilled_run(src, other)
    assert (other / "events.jsonl").read_text() == "x\n"
    assert (sorted(p.name for p in src.iterdir()), (src / "events.jsonl").read_bytes()) == before
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "ui" / "add_stages.py"), "--run", str(src), "--out", str(src)],
                       capture_output=True, text=True, cwd=ROOT)  # fmt: skip
    assert r.returncode == 2 and "add_stages:" in r.stderr
    assert (sorted(p.name for p in src.iterdir()), (src / "events.jsonl").read_bytes()) == before


def test_backfill_without_call_folder_takes_status_from_the_calls_skill_result(tmp_path):
    """A failed call whose first event is a passing detector_status still shows failed (the skill_result decides)."""
    env = {"run_id": "r", "t_wall": 1.0, "call_id": "c0"}
    evs = [{"kind": "skill_start", "seq": 0, **env, "request_id": "q", "skill": "make_sandwich"},
           {"kind": "detector_status", "seq": 1, **env, "request_id": "q", "name": "pick", "passed": True},
           {"kind": "skill_result", "seq": 2, **env, "request_id": "q", "skill": "make_sandwich", "status": "TASK_FAILED",
            "duration_s": 1.0, "error_code": "GRASP_FAILED", "message": "no attach"}]  # fmt: skip
    out, info = add_stages(evs, None)
    st = [e for e in out if e["kind"] == "skill_stage"]
    assert info["calls_without_folder"] == ["q"] and st[-1]["status"] == "failed"
    assert "TASK_FAILED" in st[-1]["summary"] and "GRASP_FAILED" in st[-1]["summary"]


def test_perception_wording_follows_the_backend():
    p = {"backend": "hsv_ransac", "frame": "robot_base", "n_objects": 2,
         "objects": [{"id": "cube_red", "class": "cube", "xyz": [0.31, -0.12, 0.91]},
                     {"id": "bucket_red", "class": "basket", "xyz": [0.0, -0.4, 0.58]}]}  # fmt: skip
    cam = {s["stage"]: s for s in perception_stages(p)}
    text = json.dumps(cam)
    assert "no pixels" not in text and "gt perception" not in text and "simulator's (privileged)" not in text
    assert cam["perceive"]["source"] == "camera (hsv_ransac)" and cam["perceive"]["numbers"]["fixtures_from_layout"] == ["basket"]
    assert cam["localize"]["numbers"]["cube_red"]["source"] == "camera (hsv_ransac)"
    assert cam["localize"]["numbers"]["bucket_red"]["source"] == "sim_privileged (layout fixture)"
    orc = perception_stages(p | {"backend": "oracle"})
    assert all("privileged" in s["source"] and "segmentation" in s["source"] for s in orc)
    gt = perception_stages(p | {"backend": "gt"})
    assert {s["source"] for s in gt} == {"sim_privileged"} and "no pixels" in gt[2]["summary"]
    assert "source" not in gt[2]["numbers"]["bucket_red"]
    no_fx = perception_stages(p, fixture_classes=())
    assert no_fx[2]["numbers"]["bucket_red"]["source"] == "camera (hsv_ransac)"


def test_backfill_of_a_camera_run_labels_its_perception(tmp_path):
    src = _recorded_run(tmp_path / "rec")
    evs = [json.loads(x) for x in (src / "events.jsonl").read_text().splitlines()]
    evs[0] = evs[0] | {"backend": "hsv_ransac", "objects": evs[0]["objects"] + [{"id": "bucket_red", "class": "basket", "xyz": [0, -0.4, 0.58]}]}
    out, _ = add_stages(evs, src)
    loc = [e for e in out if e["kind"] == "skill_stage" and e["stage"] == "localize"][0]
    assert loc["source"] == "camera (hsv_ransac)" and loc["numbers"]["bucket_red"]["source"] == "sim_privileged (layout fixture)"


def test_pick_plan_source_is_privileged_under_gt():
    plan = [s for s in pick_stages(PICK) if s["stage"] == "plan"][0]
    assert plan["source"] == "sim_privileged target"
    noisy = json.loads(json.dumps(PICK))
    noisy["provenance"]["extra"]["target_error_mm"] = 12.0
    assert [s for s in pick_stages(noisy) if s["stage"] == "plan"][0]["source"] == "perception target"


def test_a_call_that_raises_after_a_running_marker_closes_it_failed():
    """pick/execute emits generate "running" before API-1; if the call raises before generate's final stage, execute_skill
    emits a failed generate stage before the ERROR skill_result (the UI chip would spin forever otherwise)."""
    from agentic_humanoids.orchestrator.execute_skill import execute_skill
    from agentic_humanoids.orchestrator.fakes import make_fake_runtime
    from agentic_humanoids.orchestrator.pick.execute import _running
    from agentic_humanoids.orchestrator.skill_executors import register_skill_executor, unregister_skill_executor
    from agentic_humanoids.schemas import SkillRequest

    def boom(req, rt, *, run_dir=None):
        _running(rt, req, "generate", "API-1 generating")
        raise RuntimeError("diffusion server went away")

    register_skill_executor("boom_pick", boom)
    try:
        rt = make_fake_runtime()
        em = rt.extra["events"] = EventEmitter(MemorySink(), "r1", strict=True)
        res = execute_skill(SkillRequest(skill_id="boom_pick", request_id="c9"), rt)
    finally:
        unregister_skill_executor("boom_pick")
    assert res.status.value == "ERROR"
    evs = em.sink.events
    gen = [(e.status, e.summary) for e in evs if e.kind == "skill_stage" and e.stage == "generate"]
    assert gen[0][0] == "running" and gen[-1][0] == "failed" and "ERROR" in gen[-1][1]
    assert evs[-1].kind == "skill_result"
    assert [e.kind for e in evs].index("skill_result") > max(i for i, e in enumerate(evs) if e.kind == "skill_stage")


def test_stage_caps_come_from_the_events_config():
    from agentic_humanoids.common.events import default_events_config

    c = default_events_config()
    assert (c.stage_candidates_max, c.stage_reasons_max, c.stage_numbers_max) == (16, 3, 24)
    res = {"request_id": "g", "skill_id": "wave", "status": "SUCCEEDED", "metrics": {f"m{i}": i for i in range(40)}}
    ex = stages_for_result(res)[-1]
    assert ex["stage"] == "execute" and len(ex["numbers"]) == c.stage_numbers_max


def test_generate_stage_shows_the_dreamcontrol_text_when_recorded():
    """live-DC records extra.api1.text + prompt_source; without them the generate stage is as before."""
    plain = [s for s in pick_stages(PICK) if s["stage"] == "generate"][0]
    assert "text" not in plain["numbers"] and not plain["summary"].startswith("text")
    dc = json.loads(json.dumps(PICK))
    dc["provenance"]["extra"]["api1"] |= {"text": "a person reaches for the red cube", "prompt_source": "skill_template"}
    g = [s for s in pick_stages(dc) if s["stage"] == "generate"][0]
    assert g["summary"].startswith('text "a person reaches for the red cube" (skill_template); ')
    assert (g["numbers"]["text"], g["numbers"]["prompt_source"]) == ("a person reaches for the red cube", "skill_template")
    gen = {"request_id": "q", "skill_id": "free_motion", "status": "SUCCEEDED",
           "provenance": {"extra": {"api1": {"state": "SUCCEEDED", "source": "live", "text": "a person waves"}}}}
    s = [x for x in stages_for_result(gen) if x["stage"] == "generate"][0]
    assert s["summary"] == 'text "a person waves"; source live' and "prompt_source" not in s["numbers"]
    ev = parse_event({"kind": "generation_status", "run_id": "r", "seq": 0, "t_wall": 0.0, "skill": "free_motion",
                      "stage": "sampling", "elapsed_s": 2.0, "text": "a person waves", "prompt_source": "agent"})
    assert ev.text == "a person waves"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_generation_progress_line_in_node():
    js = ROOT / "src" / "agentic_humanoids" / "ui" / "static" / "app.js"
    code = (f"const H = require({json.dumps(str(js))});"
            "console.log(JSON.stringify([H.generationLine({stage: 'sampling', elapsed_s: 12.4}),"
            "H.generationLine({stage: 'sampling', elapsed_s: 3, text: 'a person waves', prompt_source: 'agent'})]));")  # fmt: skip
    out = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert out == ["generating motion: sampling (12 s)", 'generating motion "a person waves" (agent): sampling (3 s)']
