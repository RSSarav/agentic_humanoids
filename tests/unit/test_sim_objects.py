"""Chair push in the sim (real.sim_objects): truth -> ``seen`` -> plan, the score on synthetic logs, the chair model
alone in MuJoCo, and the wrapper scene around the upstream robot (when the upstream checkout and meshes are there)."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from agentic_humanoids.real import sim_objects as so
from agentic_humanoids.real.config import REPO_ROOT, load_real_config, parse_env_file
from agentic_humanoids.real.push_chair import UPPER_BODY_MJ, plan_push

G = 9.81


def _sim_cfg():
    """The config push_sim.py plans with: the planner's hand point replaced by the sim hand's."""
    cfg = load_real_config()
    return cfg.model_copy(update={"push_chair": cfg.push_chair.model_copy(update={"hand_point_offset_m": cfg.push_chair.sim.hand_point_offset_m})})


def _chair_pose(trial, cfg, frame):
    ch = cfg.push_chair.sim.chair
    return so.place_pose([trial.backrest_x_m + ch.backrest_face_m, trial.chair_y_m], np.radians(trial.chair_yaw_deg), frame)


# ------------------------------------------------------------------------------------------- truth -> seen -> plan


def test_seen_from_truth_reports_what_perceive_would():
    cfg = load_real_config()
    ch = cfg.push_chair.sim.chair
    frame = (np.array([2.0, 1.0, 0.0]), np.radians(30.0))  # robot standing at (2, 1), heading 30 deg
    pose = so.place_pose([0.57 + ch.backrest_face_m, 0.05], 0.0, frame)
    marker = so.place_pose([1.82, 0.30], 0.0, frame)[:2]
    s = so.seen_from_truth(pose, marker, frame, cfg)
    assert s["error"] is None and not s["marker_cut_off"] and not s["marker_hidden"]
    assert s["backrest_x_m"] == pytest.approx(0.57, abs=1e-3) and s["backrest_top_m"] == pytest.approx(ch.backrest_z_m[1], abs=1e-3)
    half = ch.backrest_width_m / 2 * 0.96  # perceive's 2nd / 98th percentiles of the face
    assert s["backrest_y_m"] == pytest.approx([0.05 - half, 0.05 + half], abs=2e-3)
    assert s["marker_center_m"] == pytest.approx([1.82, 0.30], abs=1e-3)
    assert s["marker_extent_m"]["x"] == pytest.approx([1.82 - 0.25, 1.82 + 0.25], abs=1e-3)


def test_plan_from_truth_pushes_the_chair_onto_the_marker():
    cfg = _sim_cfg()
    frame = (np.array([-1.0, 0.5, 0.0]), np.radians(-20.0))
    trials = cfg.push_chair.sim.suites["base"].trials
    assert len(trials) >= 3
    for t in trials:
        pose = _chair_pose(t, cfg, frame)
        marker = so.place_pose([t.marker_x_m, t.marker_y_m], 0.0, frame)[:2]
        p = plan_push(so.seen_from_truth(pose, marker, frame, cfg), cfg)
        assert p["ok"], p["error"]
        # the planned chair displacement, turned back into the world, takes the TRUE chair centre onto the marker
        d = np.asarray(p["chair_displacement_m"])
        c, s = np.cos(frame[1]), np.sin(frame[1])
        end = np.asarray(pose[:2]) + [c * d[0] - s * d[1], s * d[0] + c * d[1]]
        assert np.linalg.norm(end - marker) < 0.01
        assert d[0] > 0.5 and p["walk"]["displacement_m"][0] == pytest.approx(d[0] + cfg.push_chair.contact_gap_m, abs=2e-3)
        hands = p["hand_targets_m"]  # short of the face by the gap, either side of the chair's centre line
        assert hands["left"][0] == pytest.approx(t.backrest_x_m - cfg.push_chair.contact_gap_m, abs=2e-3)
        assert (hands["left"][1] + hands["right"][1]) / 2 == pytest.approx(t.chair_y_m, abs=5e-3)


def test_no_chair_ahead_is_refused_like_perceive():
    cfg = load_real_config()
    s = so.seen_from_truth(so.place_pose([-1.0, 0.0], 0.0), [2.0, 0.0], (np.zeros(3), 0.0), cfg)  # chair behind the robot
    assert "no chair in front of the robot" in s["error"]
    p = plan_push(s, cfg)
    assert not p["ok"] and "no chair" in p["error"]


def test_stance_frame_is_under_the_pelvis():
    from agentic_humanoids.real.touch_eval import motion_frame, to_motion_frame

    cfg = load_real_config()
    q = np.asarray(cfg.export.controller_default_q_mj, float)
    quat = [np.cos(0.2), 0.0, 0.0, np.sin(0.2)]  # yaw 0.4 rad
    o, yaw = so.stance_frame(q, [3.0, -1.0, 0.757], quat)
    assert yaw == pytest.approx(0.4) and yaw == pytest.approx(motion_frame(q, [3.0, -1.0, 0.757], quat)[1])
    assert to_motion_frame(np.array([3.0, -1.0, 0.757]), o, yaw)[:2] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert abs(o[2]) < 2e-3  # the floor under the soles


# ------------------------------------------------------------------------------------------------------- the score


def _logs(cfg, robot_x, chair_x, chair_tilt_deg=None, pelvis_z=None, arms="push"):
    """Synthetic trial: the robot (arms in the plan's push pose) and the chair move along x; 50 Hz."""
    T = len(robot_x)
    ch = cfg.push_chair.sim.chair
    seen = so.seen_from_truth(so.place_pose([0.57 + ch.backrest_face_m, 0.0], 0.0), [1.82, 0.0], (np.zeros(3), 0.0), cfg)
    p = plan_push(seen, cfg)
    q = np.asarray(cfg.export.controller_default_q_mj, float).copy()
    if arms == "push":
        q[UPPER_BODY_MJ] = p["upper_body"]["push"]
    z = np.full(T, 0.757) if pelvis_z is None else np.asarray(pelvis_z, float)
    wall = 1000.0 + np.arange(T) * 0.02
    tilt = np.radians(np.zeros(T) if chair_tilt_deg is None else np.asarray(chair_tilt_deg, float))
    cq = np.stack([np.cos(tilt / 2), np.zeros(T), np.sin(tilt / 2), np.zeros(T)], 1)  # pitched forward about y
    state = {"wall": wall, "t": wall - 1000.0, "root_pos": np.stack([robot_x, np.zeros(T), z], 1),
             "root_quat": np.tile([1.0, 0, 0, 0], (T, 1)), "q": np.tile(q, (T, 1))}  # fmt: skip
    log = {"wall": wall, "t": wall - 1000.0,
           "objects": {"chair": {"pos": np.stack([chair_x, np.zeros(T), np.zeros(T)], 1), "quat": cq}}}  # fmt: skip
    return log, state


def _ramp(T, d):
    """0 for the first fifth, then a smooth move by d, then still."""
    s = np.clip((np.arange(T) - T // 5) / (T * 0.6), 0.0, 1.0)
    return d * s * s * (3 - 2 * s)


def test_score_reached_with_contact_kept():
    cfg = _sim_cfg()
    T, c0 = 300, 0.57 + cfg.push_chair.sim.chair.backrest_face_m
    walk = _ramp(T, 1.03)  # the robot closes the 3 cm gap, then the chair rides on the hands
    log, state = _logs(cfg, walk, c0 + np.maximum(walk - 0.03, 0.0))
    r = so.score_push(log, state, [1.82, 0.0], cfg)
    assert r["ok"] and r["reached"] and not r["chair_tipped"] and not r["robot_fell"]
    assert r["marker_dist_m"] == pytest.approx(0.0, abs=2e-3) and r["marker_dist_start_m"] == pytest.approx(1.0, abs=1e-3)
    assert r["chair_displacement_m"] == pytest.approx([1.0, 0.0], abs=2e-3) and r["robot_displacement_m"] == pytest.approx([1.03, 0.0], abs=2e-3)
    assert r["contact_kept"] and r["contact_fraction"] > 0.95 and abs(r["hand_gap_m"]["median"]) < 0.01
    assert abs(r["chair_yaw_change_deg"]) < 0.1 and r["chair_max_tilt_deg"] == 0.0


def test_score_short_of_the_marker():
    cfg = _sim_cfg()
    T, c0 = 300, 0.57 + cfg.push_chair.sim.chair.backrest_face_m
    walk = _ramp(T, 0.63)
    log, state = _logs(cfg, walk, c0 + np.maximum(walk - 0.03, 0.0))
    r = so.score_push(log, state, [1.82, 0.0], cfg)
    assert not r["ok"] and not r["reached"] and r["marker_dist_m"] == pytest.approx(0.40, abs=2e-3)
    assert r["contact_kept"] and not r["chair_tipped"] and not r["robot_fell"]


def test_score_chair_tipped_and_chair_lost():
    cfg = _sim_cfg()
    T, c0 = 300, 0.57 + cfg.push_chair.sim.chair.backrest_face_m
    walk = _ramp(T, 1.03)
    tilt = np.where(np.arange(T) > 200, 80.0, 0.0)  # the chair goes over near the end, on the marker
    log, state = _logs(cfg, walk, c0 + np.maximum(walk - 0.03, 0.0), chair_tilt_deg=tilt)
    r = so.score_push(log, state, [1.82, 0.0], cfg)
    assert r["chair_tipped"] and r["reached"] and not r["ok"] and r["chair_max_tilt_deg"] == pytest.approx(80.0, abs=0.1)
    log, state = _logs(cfg, walk, c0 + 1.0 * (walk > 0.05))  # the chair shoots 1 m ahead at the first touch
    r = so.score_push(log, state, [1.82, 0.0], cfg)
    assert r["reached"] and r["contact_kept"] is False and r["contact_fraction"] < 0.1


def test_score_robot_fell():
    cfg = _sim_cfg()
    T, c0 = 300, 0.57 + cfg.push_chair.sim.chair.backrest_face_m
    walk = _ramp(T, 0.5)
    z = np.where(np.arange(T) > 150, 0.25, 0.757)
    log, state = _logs(cfg, walk, c0 + np.maximum(walk - 0.03, 0.0), pelvis_z=z)
    r = so.score_push(log, state, [1.82, 0.0], cfg)
    assert r["robot_fell"] and not r["ok"] and r["min_pelvis_z_m"] == pytest.approx(0.25)


def test_score_without_rows_or_without_a_walk():
    cfg = _sim_cfg()
    log, state = _logs(cfg, np.zeros(50), np.full(50, 0.82))
    r = so.score_push(log, state, [1.82, 0.0], cfg)  # nobody moved
    assert not r["ok"] and r["contact_kept"] is None and r["marker_dist_m"] == pytest.approx(1.0)
    empty = {"wall": np.zeros(0), "objects": {"chair": {"pos": np.zeros((0, 3)), "quat": np.zeros((0, 4))}}}
    assert "no rows" in so.score_push(empty, state, [1.82, 0.0], cfg)["error"]


def test_summary_counts():
    s = so.summarize_pushes([{"planned": True, "ok": True, "reached": True, "marker_dist_m": 0.05, "contact_kept": True},
                             {"planned": True, "ok": False, "reached": True, "marker_dist_m": 0.10, "chair_tipped": True},
                             {"planned": False, "plan_status": "BENCH_ERROR"}])  # fmt: skip
    assert (s["n"], s["planned"], s["scored"], s["ok"], s["reached"], s["chair_tipped"], s["robot_fell"]) == (3, 2, 2, 1, 2, 1, 0)
    assert s["marker_dist_m"] == {"mean": 0.075, "max": 0.1} and so.summarize_pushes([])["marker_dist_m"] is None


# ------------------------------------------------------------- the bench driver's trial, on a stand-in for the session


def _push_sim():
    import importlib.util

    spec = importlib.util.spec_from_file_location("push_sim", REPO_ROOT / "scripts/real/push_sim.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeSession:
    """Writes the two logs the way headless_sim.py does; its "walk" moves robot and chair as the plan says (no physics)."""

    def __init__(self, logs: Path, cfg, lose_chair=False):
        self.state, self.objects, self.cfg, self.lose_chair = logs / "state.csv", logs / "objects.csv", cfg, lose_chair
        self.q = np.asarray(cfg.export.controller_default_q_mj, float)
        self.pos, self.yaw = np.array([1.0, 2.0, 0.757]), np.radians(30.0)
        self.quat = [np.cos(self.yaw / 2), 0.0, 0.0, np.sin(self.yaw / 2)]
        self.state.write_text("wall_s,sim_s,px,py,pz,qw,qx,qy,qz," + ",".join(f"j{i}" for i in range(29)) + "\n")
        self.poses, self.names, self.calls = {}, [], []

    def now_state(self):
        return {"q": self.q, "root_pos": self.pos.copy(), "root_quat": np.asarray(self.quat)}

    def placed(self, poses):
        if not self.names:
            self.names = list(poses)
            self.objects.write_text(so.object_log_header(self.names) + "\n")
        self.poses = {n: np.asarray(p, float) for n, p in poses.items()}
        self._rows(self.pos, self.q, 5)

    def _rows(self, pos, q, n, t0=None):
        t0 = time.time() if t0 is None else t0
        qpos = np.concatenate([self.poses[n_] for n_ in self.names])
        with open(self.state, "a") as fs, open(self.objects, "a") as fo:
            for k in range(n):
                w = t0 + 0.001 * k
                fs.write(",".join(f"{v:.5f}" for v in [w, w, *pos, *self.quat, *q]) + "\n")
                fo.write(so.object_log_row(w, w, qpos, [7 * i for i in range(len(self.names))]) + "\n")

    def tool(self, script, *args, timeout=0.0):
        self.calls.append((script, *args))
        walk, ub = json.loads(Path(args[1]).read_text()), json.loads(Path(args[3]).read_text())
        d = np.asarray(walk["displacement_m"], float)
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        dw = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], 0.0])
        gap = dw / np.linalg.norm(dw) * self.cfg.push_chair.contact_gap_m
        q = self.q.copy()
        q[UPPER_BODY_MJ] = ub["push"]
        chair = min(self.poses, key=lambda n: np.linalg.norm(self.poses[n][:2] - self.pos[:2]))  # the one in front
        start, c0, t0 = self.pos.copy(), self.poses[chair].copy(), time.time()
        for k, f in enumerate(np.linspace(0.0, 1.0, 60)):
            self.pos = start + f * dw
            moved = np.maximum(f * np.linalg.norm(dw) - self.cfg.push_chair.contact_gap_m, 0.0) * dw / np.linalg.norm(dw)
            self.poses[chair][:3] = c0[:3] + (moved if not self.lose_chair else 0.3 * moved)
            self._rows(self.pos, q, 2, t0 + 0.002 * k)
        assert np.allclose(self.poses[chair][:3], c0[:3] + dw - gap) or self.lose_chair
        Path(args[args.index("--log") + 1]).write_text(json.dumps({"target_m": d.tolist(), "after_settle_m": d.tolist(), "stop_reason": "reached",
                                                                   "corrections": 0, "steps": 9, "trace": {"rows": []}}))  # fmt: skip
        time.sleep(0.15)
        return 0


@pytest.mark.parametrize("lose_chair", [False, True])
def test_bench_trial_on_a_stand_in_session(tmp_path, monkeypatch, lose_chair):
    """run_trial's own steps (place, truth -> seen -> plan, the planner tool's arguments, score, record, summary line),
    with the sim session replaced by a stand-in that moves robot and chair as planned (or leaves the chair behind)."""
    ps = _push_sim()
    assert ps.chair_name(12.0) == "chair_12kg" and ps.chair_name(12.5) == "chair_12p5kg"
    assert ps.deep_merge({"a": {"b": 1, "c": {"d": 2}}}, {"a": {"c": {"d": 3}}}) == {"a": {"b": 1, "c": {"d": 3}}}
    c2 = ps.load_config(["push_chair.sim.chair.slide_friction=0.15"])  # a deep --set keeps the rest of the block
    assert c2.push_chair.sim.chair.slide_friction == 0.15 and len(c2.push_chair.sim.suites["base"].trials) >= 3
    assert c2.encoders.offsets_deg == {} and c2.push_chair.walk_overrides == load_real_config().push_chair.walk_overrides
    cfg = _sim_cfg()
    sim = cfg.push_chair.sim.model_copy(update={"place_settle_s": 0.02})
    cfg = cfg.model_copy(update={"push_chair": cfg.push_chair.model_copy(update={"sim": sim})})
    suite = sim.suites["base"].model_copy(update={"settle_s": 0.05, "between_s": 0.0})
    objects = ps.scene_objects(cfg, suite.trials)
    assert [o["name"] for o in objects] == ["chair_12kg", "chair_18kg"] and objects[1]["spec"]["mass_kg"] == 18.0
    assert objects[0]["pose"][1] == sim.park_xy_m[1] and objects[1]["pose"][0] - objects[0]["pose"][0] == sim.park_spacing_m
    ses = _FakeSession(tmp_path, cfg, lose_chair)
    monkeypatch.setattr(ps, "place", lambda s, poses, wait_s=5.0: s.placed(poses))
    rec = ps.run_trial(2, suite.trials[2], suite, cfg, ses, tmp_path, objects)  # chair off centre, marker to the left
    json.dumps(rec, default=float)  # the record is what result.json gets
    assert rec["planned"] and rec["chair"] == "chair_12kg" and rec["tool_rc"] == 0 and rec["odom"]["stop_reason"] == "reached"
    assert np.allclose(ses.poses["chair_18kg"][:2], objects[1]["pose"][:2])  # the other chair stays parked
    call = ses.calls[0]
    assert call[:2] == ("sonic_planner.py", "walk") and call[3] == "--upper-body" and call[5:7] == ("--odom-iface", "lo")
    for f in ("plan.json", "walk.json", "upper_body.json", "odom.json"):
        assert (tmp_path / "trial_2" / f).exists()
    assert rec["plan"]["chair_displacement_m"] == pytest.approx([1.5, 0.25], abs=2e-3)
    if lose_chair:
        assert not rec["ok"] and not rec["reached"] and rec["contact_kept"] is False and "FAIL (short)" in ps.line(rec)
    else:
        assert rec["ok"] and rec["marker_dist_m"] < 0.01 and rec["contact_kept"] and ps.line(rec).startswith("trial 2: OK")
        assert rec["chair_displacement_m"] == pytest.approx([1.5, 0.25], abs=0.01)  # in the stance frame, as planned
    assert "NOT PLANNED" in ps.line({"trial": 0, "planned": False, "plan_error": "no chair"})


# ------------------------------------------------------------------------- what headless_sim.py uses (no MuJoCo needed)


def test_robot_joints_leaves_the_objects_out():
    names = [f"m{i}_knee_joint" for i in range(15)] + [f"left_hand_f{i}_joint" for i in range(7)] \
        + [f"m{i}_elbow_joint" for i in range(14)] + [f"right_hand_f{i}_joint" for i in range(7)]
    joints = [("floating_base_joint", 0)] + [(n, 7 + i) for i, n in enumerate(names)] + [("chair_free", 50)]
    assert len(so.robot_joints(joints)) == 30  # the free joint of an object counted: the old filter's failure
    body = so.robot_joints(joints, [so.joint_name("chair")])
    assert len(body) == 29 and body[0] == ("m0_knee_joint", 7) and body[-1] == ("m13_elbow_joint", 42)
    assert so.robot_joints(joints[:-1]) == body  # no objects: the same list as before


def test_object_log_round_trip_and_placement(tmp_path):
    qpos, qvel = np.zeros(21), np.ones(18)
    adr = {"chair_a": (7, 6), "chair_b": (14, 12)}
    assert so.apply_placement(qpos, qvel, {"chair_b": [1.0, 2.0, 0.0, 2.0, 0.0, 0.0, 0.0]}, adr) == ["chair_b"]
    assert qpos[14:].tolist() == [1.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0] and not qvel[12:].any() and qvel[:12].all() and not qpos[:14].any()
    before = qpos.copy()
    with pytest.raises(KeyError):
        so.apply_placement(qpos, qvel, {"chair_a": [0, 0, 0, 1, 0, 0, 0], "table": [0, 0, 0, 1, 0, 0, 0]}, adr)
    assert (qpos == before).all()
    qpos[7:14] = [0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    p = tmp_path / "objects.csv"
    rows = [so.object_log_row(100.0 + 0.02 * k, 0.02 * k, qpos, [7, 14]) for k in range(3)]
    p.write_text(so.object_log_header(["chair_a", "chair_b"]) + "\n" + "\n".join(rows) + "\n100.06,0.06,0.5")  # cut-off line
    o = so.load_object_log(p)
    assert list(o["objects"]) == ["chair_a", "chair_b"] and o["wall"].tolist() == [100.0, 100.02, 100.04]
    assert o["objects"]["chair_b"]["pos"][-1].tolist() == [1.0, 2.0, 0.0] and o["objects"]["chair_a"]["quat"].shape == (3, 4)
    assert len(so.load_object_log(p, 100.01, 100.03)["wall"]) == 1


def test_object_names_that_upstream_would_take_for_motors_are_refused():
    spec = load_real_config().push_chair.sim.chair.model_dump()
    for bad in ("left_hand_chair", "chair_wrist", "Chair", "hipster"):
        with pytest.raises(ValueError):
            so.chair_mjcf(spec, bad)
    with pytest.raises(ValueError):
        so.wrapper_scene("/up/scene.xml", [{"name": "chair", "spec": spec}, {"name": "chair", "spec": spec}])


def test_module_loads_by_path_without_the_package(tmp_path):
    """headless_sim.py loads sim_objects.py by path in an interpreter that has no agentic_humanoids."""
    code = ("import importlib.util, sys; s = importlib.util.spec_from_file_location('so', sys.argv[1]); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "assert 'agentic_humanoids' not in sys.modules; print(m.robot_joints([('a', 7), ('c_free', 8)], ['c_free']))")
    out = subprocess.run([sys.executable, "-I", "-c", code, str(REPO_ROOT / "src/agentic_humanoids/real/sim_objects.py")],
                         capture_output=True, text=True, cwd=tmp_path)  # fmt: skip
    assert out.returncode == 0 and out.stdout.strip() == "[('a', 7)]", out.stderr


def test_headless_sim_object_flags_are_opt_in():
    py = (REPO_ROOT / "scripts/real/sim/headless_sim.py").read_text()
    for flag in ("--scene-objects", "--object-log", "--object-place"):
        assert f'ap.add_argument("{flag}", default=None' in py
    assert "if a.scene_objects:" in py and "so.robot_joints(jn, OBJECT_JOINTS)" in py


# ------------------------------------------------------------------------------------- MuJoCo: the chair on its own

FLOOR = """<mujoco><option timestep="0.005"/><default><geom friction="1.0"/></default><worldbody>
<geom name="floor" type="plane" size="0 0 0.05"/>
{bodies}
</worldbody></mujoco>"""


def _chair_model(spec, pose=(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)):
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_string(FLOOR.format(bodies=so.chair_mjcf(spec, "chair", pose)))  # floor friction as upstream's
    return mujoco, m, mujoco.MjData(m)


def _push(mujoco, m, d, force_n, seconds, spec, height=0.85):
    """Hold a horizontal force along the chair's +x on the backrest's rear face at ``height``; returns max tilt (deg)."""
    b = m.body("chair").id
    tilt = 0.0
    for _ in range(int(round(seconds / m.opt.timestep))):
        R = d.xmat[b].reshape(3, 3)
        d.qfrc_applied[:] = 0.0
        mujoco.mj_applyFT(m, d, R[:, 0] * force_n, np.zeros(3), d.xpos[b] + R @ [-spec["backrest_face_m"], 0.0, height], b, d.qfrc_applied)
        mujoco.mj_step(m, d)
        tilt = max(tilt, float(np.degrees(np.arccos(np.clip(d.xmat[b][8], -1, 1)))))
    d.qfrc_applied[:] = 0.0
    return tilt


def test_chair_model_mass_and_rest():
    cfg = load_real_config()
    spec = cfg.push_chair.sim.chair.model_dump()
    mujoco, m, d = _chair_model(spec)
    b = m.body("chair").id
    assert m.nq == 7 and m.body_mass[b] == pytest.approx(spec["mass_kg"])
    assert 0.2 < m.body_ipos[b][2] < 0.5 and abs(m.body_ipos[b][1]) < 1e-6  # centre of mass between floor and seat
    floor = m.geom("floor").id
    for k in range(spec["n_casters"]):  # the low friction wins over the floor's 1.0 only through the priority
        g = m.geom(f"chair_caster{k}").id
        assert m.geom_friction[g][0] == pytest.approx(spec["slide_friction"]) and m.geom_priority[g] > m.geom_priority[floor]
    for _ in range(400):
        mujoco.mj_step(m, d)
    assert np.abs(d.qpos[:2]).max() < 1e-3 and abs(d.qpos[2]) < 2e-3 and np.abs(d.qvel).max() < 1e-2  # stands still
    assert sum(1 for c in d.contact[: d.ncon]) == spec["n_casters"]


def test_chair_slides_under_a_push_on_the_backrest_without_tipping():
    cfg = load_real_config()
    spec = cfg.push_chair.sim.chair.model_dump()
    mu, mass = spec["slide_friction"], spec["mass_kg"]
    mujoco, m, d = _chair_model(spec)
    for _ in range(200):
        mujoco.mj_step(m, d)
    x0 = d.qpos[0]
    _push(mujoco, m, d, 0.5 * mu * mass * G, 1.0, spec)  # under the friction force: stays
    assert abs(d.qpos[0] - x0) < 5e-3
    force = 2.0 * mu * mass * G  # twice the friction force (18.8 N for 12 kg at 0.08): far below the floor's mu = 1.0
    tilt = _push(mujoco, m, d, force, 1.0, spec)
    moved = d.qpos[0] - x0
    expected = 0.5 * (force / mass - mu * G) * 1.0**2  # a point mass sliding with Coulomb friction
    assert moved == pytest.approx(expected, rel=0.15), (moved, expected)
    assert tilt < 3.0 and tilt < cfg.push_chair.sim.tip_deg and abs(d.qpos[1]) < 0.01
    yaw = np.degrees(np.arctan2(2 * (d.qpos[3] * d.qpos[6] + d.qpos[4] * d.qpos[5]), 1 - 2 * (d.qpos[5] ** 2 + d.qpos[6] ** 2)))
    assert abs(yaw) < 2.0
    for _ in range(600):  # released: friction stops it
        mujoco.mj_step(m, d)
    assert np.abs(d.qvel).max() < 1e-2


def test_placement_and_log_on_a_running_model():
    cfg = load_real_config()
    spec = cfg.push_chair.sim.chair.model_dump()
    mujoco, m, d = _chair_model(spec, so.place_pose([0.0, 30.0], 0.0))
    j = m.joint(so.joint_name("chair")).id
    adr = {"chair": (int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]))}
    for _ in range(100):
        mujoco.mj_step(m, d)
    pose = so.place_pose([0.82, 0.10], np.radians(15.0))
    assert so.apply_placement(d.qpos, d.qvel, {"chair": pose}, adr) == ["chair"]
    rows = []
    for k in range(200):
        mujoco.mj_step(m, d)
        rows.append(so.object_log_row(50.0 + k * 0.005, d.time, d.qpos, [adr["chair"][0]]))
    last = [float(v) for v in rows[-1].split(",")]
    assert np.allclose(last[2:5], pose[:3], atol=2e-3) and np.allclose(last[5:9], pose[3:], atol=2e-3)  # it stays where put


# ------------------------------------------------------------- MuJoCo: the wrapper around the upstream robot (if there)


def _upstream():
    """(upstream scene path, mesh dir), or skip: AH_GR00T_WBC_DIR (environment or configs/real/hosts.env) or
    submodules/GR00T-WholeBodyControl, with real meshes (not git-LFS pointers) there or in AH_SIM_MESHDIR."""
    hosts = REPO_ROOT / "configs/real/hosts.env"
    env = {**(parse_env_file(hosts.read_text()) if hosts.exists() else {}), **os.environ}
    root = Path(env.get("AH_GR00T_WBC_DIR") or REPO_ROOT / "submodules/GR00T-WholeBodyControl")
    scene = root / "gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml"
    meshdir = Path(env.get("AH_SIM_MESHDIR") or scene.parent / "meshes")
    if not scene.exists():
        pytest.skip(f"no upstream scene at {scene} (set AH_GR00T_WBC_DIR)")
    if not (meshdir / "pelvis.STL").exists() or (meshdir / "pelvis.STL").stat().st_size < 10_000:
        pytest.skip(f"no real robot meshes in {meshdir} (git-LFS pointers? set AH_SIM_MESHDIR)")
    return root, scene, meshdir


def _two_chairs(cfg):
    ch = cfg.push_chair.sim.chair.model_dump()
    return [{"name": "chair_12kg", "type": "chair", "spec": ch, "pose": so.place_pose([0.82, 0.0], 0.0)},
            {"name": "chair_18kg", "type": "chair", "spec": {**ch, "mass_kg": 18.0}, "pose": so.place_pose([0.0, 30.0], 0.0)}]  # fmt: skip


def test_wrapper_scene_leaves_the_robot_unchanged(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    _, scene, meshdir = _upstream()
    cfg = load_real_config()
    objs = _two_chairs(cfg)
    (tmp_path / "base.xml").write_text(so.wrapper_scene(scene, [], meshdir))
    (tmp_path / "with.xml").write_text(so.wrapper_scene(scene, objs, meshdir))
    m0 = mujoco.MjModel.from_xml_path(str(tmp_path / "base.xml"))
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "with.xml"))
    assert (m.nq, m.nv, m.nu, m.njnt) == (m0.nq + 14, m0.nv + 12, m0.nu, m0.njnt + 2) and m0.nu == 43
    jn = lambda mm: [(mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_JOINT, j), int(mm.jnt_qposadr[j]), int(mm.jnt_dofadr[j])) for j in range(mm.njnt)]  # noqa: E731
    assert jn(m)[: m0.njnt] == jn(m0)  # same joint ids, qpos and dof addresses
    assert (m.actuator_trnid[:, 0] == m0.actuator_trnid[:, 0]).all() and (m.qpos0[: m0.nq] == m0.qpos0).all()
    joints = [(n, a) for n, a, _ in jn(m)]
    body = so.robot_joints(joints, [so.joint_name(o["name"]) for o in objs])
    assert len(body) == 29 and body == so.robot_joints([(n, a) for n, a, _ in jn(m0)])  # the 29 motors, as without objects
    assert [a for _, a in body][0] == 7 and len(so.robot_joints(joints)) == 31  # the old filter would count the chairs
    floor = m.geom("floor").id
    assert m.geom_friction[floor][0] == 1.0 and m.geom_priority[floor] == 0  # what the casters' priority has to beat
    assert m.body_subtreemass[m.body("chair_12kg").id] == pytest.approx(12.0) and m.body_subtreemass[m.body("chair_18kg").id] == pytest.approx(18.0)


def test_planned_hands_stop_short_of_the_backrest_in_the_scene(tmp_path):
    """Robot posed in the plan's push pose in front of the chair: no robot-chair contact at the planned gap, contact
    once the chair is a gap closer; and the score's hand point is the model's (FK = MuJoCo)."""
    mujoco = pytest.importorskip("mujoco")
    from agentic_humanoids.real.capture import pelvis_pose_from_state
    from agentic_humanoids.real.push_chair import _hand_points

    _, scene, meshdir = _upstream()
    cfg = _sim_cfg()
    ch = cfg.push_chair.sim.chair
    objs = [{"name": "chair", "type": "chair", "spec": ch.model_dump(), "pose": so.place_pose([0.57 + ch.backrest_face_m, 0.0], 0.0)}]
    (tmp_path / "s.xml").write_text(so.wrapper_scene(scene, objs, meshdir))
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "s.xml"))
    d = mujoco.MjData(m)
    p = plan_push(so.seen_from_truth(objs[0]["pose"], [1.82, 0.0], (np.zeros(3), 0.0), cfg), cfg)
    assert p["ok"], p["error"]
    q = np.asarray(cfg.export.controller_default_q_mj, float).copy()
    q[UPPER_BODY_MJ] = p["upper_body"]["push"]
    z = float(pelvis_pose_from_state(q, [1.0, 0, 0, 0])[0].pos[2])
    jn = [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j), int(m.jnt_qposadr[j])) for j in range(m.njnt)]
    d.qpos[:3] = [0.0, 0.0, z]
    for (_, adr), v in zip(so.robot_joints(jn, [so.joint_name("chair")]), q):
        d.qpos[adr] = v
    chair_adr = int(m.jnt_qposadr[m.joint(so.joint_name("chair")).id])
    chair_body = m.body("chair").id

    def robot_chair_contacts():
        mujoco.mj_forward(m, d)
        pairs = [(m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]) for c in d.contact[: d.ncon]]
        return [pr for pr in pairs if chair_body in pr and 0 not in pr]

    assert robot_chair_contacts() == []
    hp = _hand_points(q[None], np.array([[0.0, 0.0, z]]), np.array([[1.0, 0, 0, 0]]), cfg.push_chair.hand_point_offset_m)
    for side in ("left", "right"):
        b = m.body(f"{side}_wrist_yaw_link").id
        assert np.allclose(hp[side][0], d.xpos[b] + d.xmat[b].reshape(3, 3)[:, 0] * cfg.push_chair.hand_point_offset_m, atol=2e-3)
    d.qpos[chair_adr] -= cfg.push_chair.contact_gap_m + 0.01  # the chair one gap (+ 1 cm) closer: the hands are on it
    touching = {m.body(b).name for pr in robot_chair_contacts() for b in pr} - {"chair"}
    assert touching and all("hand" in n or "wrist" in n for n in touching), touching


def test_upstream_env_loads_the_wrapper_and_steps_with_the_chairs(tmp_path, monkeypatch):
    """The real upstream ``DefaultEnv`` (unitree_sdk2py stubbed, no commands arriving) on the wrapper scene: its own
    joint bookkeeping holds (29 + 7 + 7), ``sim_step`` runs, a placed chair stays where it was put."""
    mujoco = pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    yaml = pytest.importorskip("yaml")
    root, scene, meshdir = _upstream()
    for mod in ("unitree_sdk2py", "unitree_sdk2py.core", "unitree_sdk2py.core.channel", "unitree_sdk2py.idl", "unitree_sdk2py.idl.default",
                "unitree_sdk2py.idl.unitree_go", "unitree_sdk2py.idl.unitree_go.msg", "unitree_sdk2py.idl.unitree_go.msg.dds_",
                "unitree_sdk2py.idl.unitree_hg", "unitree_sdk2py.idl.unitree_hg.msg", "unitree_sdk2py.idl.unitree_hg.msg.dds_",
                "mujoco.viewer"):  # fmt: skip
        if mod not in sys.modules:
            monkeypatch.setitem(sys.modules, mod, MagicMock())
    monkeypatch.syspath_prepend(str(root))
    try:
        from gear_sonic.utils.mujoco_sim import base_sim
    except ImportError as e:
        pytest.skip(f"upstream base_sim does not import here: {e}")
    cfg = load_real_config()
    objs = _two_chairs(cfg)
    wbc = yaml.safe_load((root / "gear_sonic/utils/mujoco_sim/wbc_configs/g1_29dof_sonic_model12.yaml").read_text())
    assert (base_sim.GEAR_SONIC_ROOT / wbc["ROBOT_SCENE"]).resolve() == scene.resolve()
    xml = tmp_path / "scene_objects.xml"
    xml.write_text(so.wrapper_scene(base_sim.GEAR_SONIC_ROOT / wbc["ROBOT_SCENE"], objs, meshdir))
    wbc["ROBOT_SCENE"] = str(xml)  # absolute: replaces upstream's path relative to its root (what headless_sim.py does)
    wbc["enable_waist"] = True  # upstream's SimLoopConfig default (its load_wbc_yaml adds it; tyro is not needed here)
    env = base_sim.DefaultEnv(wbc, "default", onscreen=False, offscreen=False)
    m, d = env.mj_model, env.mj_data
    assert len(env.body_joint_index) == 29 and len(env.left_hand_index) == 7 and len(env.right_hand_index) == 7 and m.nu == 43

    class Bridge:  # no deploy: nothing is published, no command arrives
        joystick = None
        low_cmd = left_hand_cmd = right_hand_cmd = None
        use_sensor, num_body_motor = False, 29

        def PublishLowState(self, obs):
            pass

    env.set_unitree_bridge(Bridge())
    adr = {o["name"]: (int(m.jnt_qposadr[m.joint(so.joint_name(o["name"])).id]), int(m.jnt_dofadr[m.joint(so.joint_name(o["name"])).id])) for o in objs}
    pose = so.place_pose([1.5, 0.3], np.radians(20.0))
    for k in range(400):  # 2 s: the robot hangs limp in upstream's elastic band, the chairs stand
        if k == 100:
            so.apply_placement(d.qpos, d.qvel, {"chair_12kg": pose}, adr)
        env.sim_step()
    assert np.asarray(env.obs["body_q"]).shape == (29,) and not env.fall and d.qpos[2] > 0.7
    qa = adr["chair_12kg"][0]
    assert np.allclose(d.qpos[qa : qa + 7], pose, atol=3e-3)
    qb = adr["chair_18kg"][0]
    assert np.allclose(d.qpos[qb : qb + 3], [0.0, 30.0, 0.0], atol=3e-3)
