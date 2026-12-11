"""Tests for the real-G1 glue (``agentic_humanoids.real``): config, capture -> perception, agent, press target, export,
safety checks, sim-gate evaluation, and API-3 end to end on a rendered capture (needs the dc_real_v1 bank).

Run (CPU; the repo env):
    .envs/sonic/bin/python -m pytest -m "not sim and not gpu" tests/unit/test_real_pipeline.py \
        --doctest-modules src/agentic_humanoids/real -q
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.real.capture import synthetic_capture
from agentic_humanoids.real.config import REPO_ROOT, load_real_config, parse_env_file
from agentic_humanoids.schemas import CanonicalMotion

CFG = load_real_config(overrides={"agent": {"provider": "mock"}})  # CPU tests: no claude calls
BANK = REPO_ROOT / "runs/motiongen/bank/dc_real_v1/index.json"


def test_hosts_template_lists_every_key_the_scripts_use():
    keys = set(parse_env_file((REPO_ROOT / "configs/real/hosts.example.env").read_text()))
    used = set()
    for p in (REPO_ROOT / "scripts/real").rglob("*.sh"):
        used |= {w for w in __import__("re").findall(r"\$\{?(AH_[A-Z0-9_]+)", p.read_text())}
    optional = {"AH_SIM_GPU", "AH_SIM_SLACK_M", "AH_SIM_SLACK_AFTER_START", "AH_ROBOT_NET", "AH_INIT_FROM_REF",
                "AH_SIM_STREAM", "AH_SIM_ZMQ_PORT", "AH_SIM_STAND_S", "AH_ROBOT_ZMQ_PORT", "AH_VIEW_GPU", "AH_SKIP_GATE",
                "AH_WALK", "AH_SIM_WALK", "AH_REPLAN_AFTER_WALK", "AH_RUN_DEPTH",
                "AH_WALK_ODOM", "AH_SIM_WALK_ODOM", "AH_SIM_FREE",
                "AH_GROUND_GATE", "AH_GROUND_REPLAN", "AH_GROUND_CLOSE_WIDTH", "AH_GROUND_CLOSE_LEAD",
                "AH_PROBE_STEPS", "AH_PROBE_TOL", "AH_PROBE_MAXCORR", "AH_PLANNER_STATE"}  # sim_planner_probe.sh options
    assert used - optional <= keys, sorted(used - optional - keys)


@pytest.mark.parametrize("face", [(0.32, -0.15, 0.95), (0.30, -0.22, 0.90), (0.36, -0.08, 1.0)])
def test_perceiver_finds_the_box_and_table(face):
    from agentic_humanoids.real.runtime import RealTabletopPerceiver

    p = RealTabletopPerceiver(synthetic_capture(face, size_m=0.10), CFG)
    g = p.perceive()
    assert g.ids() == ["box_1"]
    c = np.asarray(g.objects[0].centroid)
    assert np.allclose(c, [face[0] + 0.05, face[1], face[2]], atol=0.01)
    assert abs(p.last_result.table.height_m - (face[2] - 0.05)) < 0.01
    assert not p.last_result.errors


def test_agent_selects_press_for_touch_words_and_refuses_pick():
    from agentic_humanoids.real.runtime import RealTabletopPerceiver, driver_factory, rewrite_instruction

    g = RealTabletopPerceiver(synthetic_capture(), CFG).perceive()
    drv = driver_factory(CFG)(None)
    r = drv.run(rewrite_instruction("touch the orange thing", CFG), g)
    assert r.status.value == "PLAN" and r.plan.steps[0].skill_id == "press_button_stand"
    assert r.plan.steps[0].object_id == "box_1"
    assert drv.run("pick up the box", g).status.value != "PLAN"
    assert drv.run("walk to the table", g).status.value != "PLAN"


def test_press_and_hand_target_geometry():
    from agentic_humanoids.real.executor import hand_target, press_point

    p = press_point([0.37, -0.15, 0.95], 0.0, [0.10, 0.10, 0.10], 1.0, CFG)
    assert np.allclose(p, [0.32, -0.15, 1.0 - CFG.perception.press_below_top_m])
    h = hand_target(p, CFG)
    assert np.isclose(h[0], 0.32 + CFG.executor.press_depth_m - CFG.executor.hand_contact_offset_m)
    # a 4 cm tall object is pressed at its middle, not below its bottom
    assert np.isclose(press_point([0.4, 0, 0.92], 0.0, [0.1, 0.1, 0.04], 0.94, CFG)[2], 0.92)


def test_export_ends_where_it_starts_and_passes_checks():
    from agentic_humanoids.real.export import FPS, safety_check, sonic_arrays

    m = CanonicalMotion.standing(60, fps=20.0)
    q = m.q.copy()
    q[20:40, 22] = np.linspace(0.0, -0.4, 20)  # right shoulder pitch moves and does not come back
    q[40:, 22] = -0.4
    m = m.copy(q=q, contact_frame=30)
    a, info = sonic_arrays(m, CFG.export)
    e = CFG.export
    n = int(round((e.start_hold_s + e.end_blend_s + e.end_hold_s + 2 * e.pose_blend_s) * FPS)) \
        + int(round(59 / 20.0 * e.slow_down_factor * FPS))
    assert abs(a["joint_pos"].shape[0] - n) <= 3
    # starts and ends at the controller's default pose (what the deploy holds before "]")
    from agentic_humanoids.schemas.g1 import MJ_FROM_IL

    assert np.allclose(a["joint_pos"][0][MJ_FROM_IL], e.controller_default_q_mj, atol=1e-6)
    assert np.abs(a["joint_pos"][-1] - a["joint_pos"][0]).max() == 0.0
    assert a["body_quat_w"].shape[1:] == (14, 4) and np.allclose(np.linalg.norm(a["body_quat_w"], axis=-1), 1.0, atol=1e-5)
    assert info["press_frame"] == info["task_frames"][0] + int(round(30 / 20.0 * e.slow_down_factor * FPS))
    assert info["task_frames"][0] == int(round((e.start_hold_s + e.pose_blend_s) * FPS))
    s = safety_check(a, info, CFG.safety)
    assert s["passed"], s["failures"]


def test_safety_check_rejects_leg_motion():
    from agentic_humanoids.real.export import safety_check, sonic_arrays

    m = CanonicalMotion.standing(60, fps=20.0)
    q = m.q.copy()
    q[20:40, 3] = 0.1  # left knee
    a, info = sonic_arrays(m.copy(q=q), CFG.export)
    s = safety_check(a, info, CFG.safety)
    assert not s["passed"] and any("legs move" in f for f in s["failures"])


def test_check_robot_state_flags_lifted_foot_and_low_pelvis():
    from agentic_humanoids.real.plan import check_robot_state

    assert check_robot_state({"pelvis_height_m": 0.77, "tilt_deg": 3.0, "feet_height_diff_m": 0.0}, CFG) == []
    probs = check_robot_state({"pelvis_height_m": 0.5, "tilt_deg": 3.0, "feet_height_diff_m": 0.06}, CFG)
    assert len(probs) == 2


def _write_log(path: Path, data: np.ndarray, col: str) -> None:
    n = len(data)
    head = "index,time_ms,time_realtime_ms,time_monotonic_ms,ros_timestamp," + ",".join(f"{col}_{i}" for i in range(data.shape[1]))
    rows = [",".join([str(i), f"{20.0 * i:.3f}", "0", "0", "0"] + [f"{v:.6f}" for v in data[i]]) for i in range(n)]
    path.write_text(head + "\n" + "\n".join(rows) + "\n")


def test_sim_gate_eval_on_a_perfect_and_a_bad_log(tmp_path):
    from agentic_humanoids.real.export import sonic_arrays
    from agentic_humanoids.real.sim_gate import evaluate_gate
    from agentic_humanoids.schemas.g1 import MJ_FROM_IL

    a, info = sonic_arrays(CanonicalMotion.standing(60, fps=20.0), CFG.export)
    ref_mj = a["joint_pos"][:, MJ_FROM_IL].astype(float)
    lead = 30
    q = np.concatenate([np.repeat(ref_mj[:1], lead, 0), ref_mj, np.repeat(ref_mj[-1:], 20, 0)])
    playing = np.zeros((len(q), 1))
    playing[lead:lead + len(ref_mj)] = 1.0
    _write_log(tmp_path / "q.csv", q, "q")
    _write_log(tmp_path / "motion_playing.csv", playing, "playing")
    pf, tf = info["task_frames"][0] + 10, info["task_frames"]
    ok = evaluate_gate(tmp_path, a["joint_pos"], pf, "[sim] pelvis_z=0.770\n", CFG.sim_gate, task_frames=tf)
    assert ok["passed"], ok["failures"]
    assert abs(ok["metrics"]["reach_shortfall_m"]) < 1e-6 and ok["metrics"]["aim_err_m"] < 1e-6
    bad = evaluate_gate(tmp_path, a["joint_pos"], pf, "[sim] pelvis_z=0.770\n[sim] pelvis_z=0.40\n", CFG.sim_gate,
                        task_frames=tf)
    assert not bad["passed"] and any("fall" in f for f in bad["failures"])


def test_check_image_projects_the_detected_box_onto_its_pixels():
    from agentic_humanoids.perception.visualize import project_world
    from agentic_humanoids.real.check_image import check_image
    from agentic_humanoids.real.runtime import RealTabletopPerceiver

    cfg = load_real_config()
    p = RealTabletopPerceiver(synthetic_capture((0.32, -0.15, 0.95), cfg=cfg), cfg)
    p.perceive()
    tgt = p.last_result.targets["box_1"]
    u, v = project_world(p.frame, [tgt.center_w])[0]
    r, g, b = p.frame.obs.rgb[int(round(v)), int(round(u))].astype(int)
    assert r > 150 and g < 100 and b < 100  # the projected centre lands on the red box
    img = check_image(p.frame, {"box_center": tgt.center_w, "box_extents_m": [0.1] * 3}, ["a", "b"])
    assert img.shape[0] == p.frame.obs.rgb.shape[0] + 8 + 36 and img.shape[1] == p.frame.obs.rgb.shape[1]


def test_history_pad_patch_is_idempotent_and_never_truncates(tmp_path):
    import subprocess
    import sys

    script = REPO_ROOT / "scripts/real/deploy_patches/apply_history_pad_patch.py"
    src = ("for (size_t i = 0; i < missing; ++i) { out.push_back(makeZeroEntry_()); }\n"
           + "for (size_t k = 0; k < missing; ++k) { out.push_back(makeZeroEntry_()); }\n" * 2)  # fmt: skip
    f = tmp_path / "state_logger.cpp"
    f.write_text(src)
    first = subprocess.run([sys.executable, str(script), str(f)], capture_output=True, text=True)
    assert first.returncode == 0 and "patched" in first.stdout
    patched = f.read_text()
    assert patched.count("out.push_back(pad)") == 3 and "makeZeroEntry_()); }" not in patched
    second = subprocess.run([sys.executable, str(script), str(f)], capture_output=True, text=True)
    assert second.returncode != 0 and f.read_text() == patched  # refused, file untouched
    f.write_text("unrelated source\n")
    assert subprocess.run([sys.executable, str(script), str(f)], capture_output=True).returncode != 0
    assert f.read_text() == "unrelated source\n"


@pytest.mark.skipif(not BANK.exists(), reason="bank dc_real_v1 not built (scripts/real/build_dc_stand_bank.py)")
def test_api3_end_to_end_on_a_rendered_capture(tmp_path, monkeypatch):
    from agentic_humanoids.real.plan import plan_instruction

    monkeypatch.chdir(REPO_ROOT)
    cfg = load_real_config(overrides={"agent": {"provider": "mock"}, "gripper": {"enabled": False}})  # rubber fist
    res, s = plan_instruction("touch the orange thing", synthetic_capture((0.32, -0.15, 0.95)), cfg, tmp_path, writer=None)
    assert res.status.value == "SUCCEEDED", s["errors"]
    p = s["plan"]
    assert np.allclose(p["hand_target"], [0.305, -0.15, 0.97], atol=0.005)
    assert np.allclose(p["export"]["hand_at_press"], p["hand_target"], atol=0.003)
    assert p["safety"]["passed"]
    assert json.loads((tmp_path / "summary.json").read_text())["status"] == "SUCCEEDED"
    assert res.step_results[0].provenance.extra["executed_on_robot"] is False


@pytest.mark.skipif(not BANK.exists(), reason="bank dc_real_v1 not built (scripts/real/build_dc_stand_bank.py)")
def test_api3_press_with_inspire_hands_needs_a_taller_box_further_out(tmp_path, monkeypatch):
    """gripper.enabled (hands mounted): the closed hand is aimed and checked against the table. A 10 cm box 0.32 m out
    is refused (the clip's retreat takes the fingertips below the table top); 12 cm tall, 0.34 m out plans."""
    from agentic_humanoids.real.plan import plan_instruction

    monkeypatch.chdir(REPO_ROOT)
    cfg = load_real_config(overrides={"agent": {"provider": "mock"}, "gripper": {"enabled": True}})
    res, s = plan_instruction("touch the box", synthetic_capture((0.32, -0.15, 0.95)), cfg, tmp_path / "a", writer=None)
    assert res.status.value != "SUCCEEDED" and any("above the table" in e for e in s["errors"])
    res, s = plan_instruction("touch the box", synthetic_capture((0.34, -0.15, 0.95), size_m=[0.10, 0.10, 0.12]), cfg,
                              tmp_path / "b", writer=None)
    assert res.status.value == "SUCCEEDED", s["errors"]
    assert s["plan"]["safety"]["metrics"]["min_hand_table_clearance_m"] >= cfg.gripper.table_clearance_m


@pytest.mark.skipif(not BANK.exists(), reason="bank dc_real_v1 not built")
def test_api3_reports_unreachable_box(tmp_path, monkeypatch):
    from agentic_humanoids.real.plan import plan_instruction

    monkeypatch.chdir(REPO_ROOT)
    res, s = plan_instruction("touch the box", synthetic_capture((0.50, -0.15, 0.95)), CFG, tmp_path, writer=None)
    assert res.status.value != "SUCCEEDED" and not s["ready"]
    assert any("TARGET_UNREACHABLE" in e for e in s["errors"])


def test_viewer_aligns_logs_and_writes_a_page_without_videos(tmp_path):
    """logged_motion lines log rows up with reference frames from "T"; build_viewer works with partial runs."""
    import json

    import numpy as np

    from agentic_humanoids.real.viewer import build_viewer
    from agentic_humanoids.real.viewer_data import logged_motion

    d = tmp_path / "deploy"
    d.mkdir()
    n, hdr = 200, "index,time_ms,time_realtime_ms,time_monotonic_ms,ros_timestamp"
    pre = np.zeros((n, 5))

    def csv(name, data):
        data = np.atleast_2d(data.T).T if data.ndim == 1 else data
        np.savetxt(d / name, np.c_[pre, data], delimiter=",", header=hdr + ",v" * data.shape[1], comments="")

    q = np.tile(np.arange(n, dtype=float)[:, None], (1, 29))
    csv("q.csv", q)
    csv("motion_playing.csv", (np.arange(n) >= 120).astype(float))
    csv("base_quat.csv", np.tile([1.0, 0, 0, 0], (n, 1)))
    ref = {"q": np.zeros((50, 29)), "root_pos": np.zeros((50, 3)), "root_quat": np.tile([1.0, 0, 0, 0], (50, 1)), "fps": 50.0}
    m = logged_motion(d, ref, pre_start_s=1.0)
    assert m["start_row"] == 120 and m["markers"]["T"] == 1.0
    assert m["executed"]["q"].shape == m["reference"]["q"].shape == (100, 29)
    assert m["executed"]["q"][0, 0] == 70.0
    (tmp_path / "summary.json").write_text(json.dumps({"instruction": "touch the box", "status": "FAILED", "ready": False}))
    page = build_viewer(tmp_path, video=False).read_text()
    assert "touch the box" in page and "not run yet" in page and "perception.objects" in page


def test_stream_motion_packs_the_deploy_wire_format(tmp_path):
    """stream_motion.py: [topic][1280-byte JSON header][fields], protocol v1 fields the deploy requires."""
    import importlib.util
    import json

    import numpy as np

    from agentic_humanoids.real.config import REPO_ROOT

    spec = importlib.util.spec_from_file_location("stream_motion", REPO_ROOT / "scripts/real/robot/stream_motion.py")
    sm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm)
    n = 5
    for name, cols in (("joint_pos.csv", 29), ("joint_vel.csv", 29), ("body_quat.csv", 56)):
        np.savetxt(tmp_path / name, np.ones((n, cols)), delimiter=",", header=",".join(f"c{i}" for i in range(cols)), comments="")
    jp, jv, bq = sm.load_reference(str(tmp_path))
    msg = sm.pack({"joint_pos": jp, "joint_vel": jv, "body_quat": bq, "frame_index": np.arange(n, dtype=np.int64),
                   "catch_up": np.array([False])}, "pose")
    head = json.loads(msg[4:4 + sm.HEADER_SIZE].rstrip(b"\x00"))
    assert msg[:4] == b"pose" and head["v"] == 1
    assert [f["name"] for f in head["fields"]] == ["joint_pos", "joint_vel", "body_quat", "frame_index", "catch_up"]
    assert head["fields"][2]["shape"] == [n, 1, 4] and head["fields"][3]["dtype"] == "i64"
    assert len(msg) == 4 + sm.HEADER_SIZE + n * 29 * 4 * 2 + n * 4 * 8 + n * 8 + 1
