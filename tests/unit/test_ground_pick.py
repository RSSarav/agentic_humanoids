"""Planted-feet ground pick (real.planted, real.ground_pick): feet fixed, crouch kept, walk + arm IK to the grasp."""

import numpy as np
import pytest

from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies
from agentic_humanoids.real.config import load_real_config
from agentic_humanoids.real.ground_pick import clip_aim_point, plan_ground_pick, planted_clip
from agentic_humanoids.real.planted import _demo_clip, plant_feet

Z3 = [0.0, 0.0, 0.0]
DEMO = {"ground_pick": {"clip_npz": "<demo>", "tracking_offset_m": Z3, "tracking_offset_grasp_center_m": Z3}}  # offset: own test


def _feet_xyz(m):
    pos, _ = fk_bodies(m.q.astype(float), m.root_pos.astype(float), m.root_quat.astype(float))
    return pos[:, [BODY_NAMES.index("left_ankle_roll_link"), BODY_NAMES.index("right_ankle_roll_link")]]


def test_planted_clip_keeps_both_feet_still_and_the_crouch():
    cfg = load_real_config()
    src = _demo_clip()
    plant = cfg.ground_pick.plant.model_copy(update={"balance": False})  # the crouch as the clip has it
    p = plant_feet(src, plant, cfg.export.controller_default_q_mj)
    assert np.ptp(_feet_xyz(p), axis=0).max() < 1e-3  # the source clip moves its feet 0.2 m
    assert np.ptp(_feet_xyz(src)[:, :, 0], axis=0).max() > 0.15
    rep = p.provenance["planted"]
    assert rep["min_pelvis_z_m"] == pytest.approx(rep["clip_min_pelvis_z_m"], abs=0.02)
    qd = np.asarray(cfg.export.controller_default_q_mj)
    assert np.allclose(p.q[0], qd, atol=1e-6) and np.allclose(p.q[-1], qd, atol=1e-6)
    hold = rep["grasp_hold_frames"]
    c = p.contact_frame
    assert np.allclose(p.q[c], p.q[c + hold - 1], atol=1e-4)  # held at the grasp


def test_plan_walks_until_the_grasp_point_is_where_the_clip_reaches():
    cfg = load_real_config(overrides=DEMO)
    goal = clip_aim_point(cfg)[0]
    p = plan_ground_pick(goal + [0.6, 0.05, 0.0], cfg)
    assert p["walk"]["needed"] and p["walk"]["displacement_m"] == pytest.approx([0.6, 0.05], abs=1e-3)
    assert p["ok"] and p["ik"]["delta_m"] < 1e-3


def test_plan_refuses_a_grasp_point_the_arm_cannot_reach_from_the_crouch():
    cfg = load_real_config(overrides=DEMO)
    goal = clip_aim_point(cfg)[0]
    p = plan_ground_pick(goal + [0.6, 0.0, -0.25], cfg)  # 25 cm lower than the clip's hand
    assert not p["ok"] and not p["ik"]["ok"] and "max_ik_correction_m" in p["ik"]["error"]


def _cli():
    import importlib.util

    from agentic_humanoids.real.config import REPO_ROOT

    spec = importlib.util.spec_from_file_location("plan_ground_pick", REPO_ROOT / "scripts/real/plan_ground_pick.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_in_place_writes_a_plan_without_a_walk(tmp_path):
    import json

    assert _cli().main(["--demo", "--in-place", "--hold", "3", "--no-reference", "--out", str(tmp_path)]) == 0
    plan = json.loads((tmp_path / "step1/plan.json").read_text())
    assert plan["ok"] and plan["in_place"] and plan["hold_s"] == 3.0 and plan["after_walk_m"] is None
    assert not (tmp_path / "step0/walk.json").exists() and (tmp_path / "step1/sonic_arrays.npz").exists()
    assert 0 < plan["grasp_time_s"] < plan["export"]["duration_s"]


def test_cli_walks_unless_told_not_to(tmp_path):
    import json

    cfg = load_real_config(overrides=DEMO)  # the CLI reads the yaml (with its tracking offset): aim where the hand lands
    gp = load_real_config().ground_pick
    g = clip_aim_point(cfg)[0] + gp.tracking_offset_grasp_center_m + [0.5, 0.0, 0.0]
    args = ["--demo", "--grasp", *map(str, g), "--no-reference"]
    assert _cli().main(args + ["--out", str(tmp_path / "a")]) == 0
    assert (tmp_path / "a/step0/walk.json").exists()
    # --no-walk: 0.5 m is far beyond the arm IK's reach -> refused
    assert _cli().main(args + ["--no-walk", "--out", str(tmp_path / "b")]) == 1
    assert not json.loads((tmp_path / "b/step1/plan.json").read_text())["ok"]


def test_balance_puts_the_centre_of_mass_over_the_feet():
    from agentic_humanoids.real.balance import com_positions, support_margin

    cfg = load_real_config(overrides=DEMO)
    m = planted_clip(cfg)
    pl = m.provenance["planted"]
    assert pl["balance"] is not None and abs(pl["balance"]["com_x_after_m"] - cfg.ground_pick.plant.com_target_x_m) < 0.01
    q, rp, rq = m.q.astype(float), m.root_pos, m.root_quat
    assert support_margin(com_positions(q, rp, rq, 0.5), q, rp, rq).min() > 0.02
    assert m.root_pos[:, 2].min() >= cfg.ground_pick.plant.min_pelvis_z_m - 1e-3


def test_hold_is_counted_in_robot_time():
    cfg = load_real_config(overrides={"ground_pick": {"clip_npz": "<demo>", "plant": {"grasp_hold_s": 3.0}}})
    assert planted_clip(cfg).provenance["planted"]["grasp_hold_s"] == 3.0


def test_whole_body_check_refuses_an_unbalanced_pose():
    from agentic_humanoids.real.export import safety_check, sonic_arrays

    cfg = load_real_config(overrides={"ground_pick": {"clip_npz": "<demo>", "plant": {"balance": False}}})
    m = planted_clip(cfg)
    m = m.copy(root_pos=m.root_pos + np.where(m.root_pos[:, 2:3] < 0.74, [0.25, 0.0, 0.0], 0.0))  # pelvis far forward
    a, i = sonic_arrays(m, cfg.export, whole_body=True)
    r = safety_check(a, i, cfg.safety)
    assert r["metrics"]["min_com_support_margin_m"] < 0 and any("min_com_support_margin_m" in f for f in r["failures"])


def test_tracking_offset_aims_the_reference_so_the_real_hand_lands_on_the_object():
    o = [0.0, 0.0, 0.2]
    cfg = load_real_config(overrides={"ground_pick": {**DEMO["ground_pick"], "tracking_offset_m": o, "tracking_offset_grasp_center_m": o}})
    goal = clip_aim_point(cfg)[0]
    p = plan_ground_pick(goal + [0.0, 0.0, 0.2], cfg, allow_walk=False)
    assert p["ok"] and p["ik"]["delta_m"] < 1e-6 and np.allclose(p["reference_hand_rb"], goal, atol=1e-4)
    assert not plan_ground_pick(goal, cfg, allow_walk=False)["ok"]  # 0.2 m below where the real hand can go
    assert plan_ground_pick(goal, cfg, allow_walk=False, tracking_offset=False)["ok"]  # the crouch-only test
