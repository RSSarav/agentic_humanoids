"""Touch scoring (real.touch_eval) and bench helpers (real.touch_bench): CPU only."""

from __future__ import annotations

import numpy as np

from agentic_humanoids.real.capture import dc_stance_q29
from agentic_humanoids.real.config import load_real_config
from agentic_humanoids.real.touch_bench import load_state, rebase_scene, scene_from_spec, scene_grid, summarize
from agentic_humanoids.real.touch_eval import (TouchScene, arm_points, evaluate_trajectory, motion_frame, score_touch,
                                               to_motion_frame, tool_geometry)  # fmt: skip

SCENE = TouchScene([0.40, -0.15, 0.95], [0.10, 0.10, 0.10], 0.90, 0.30, [0.35, -0.15, 0.97])


def _line(p0, p1, n=51):
    a = np.linspace(0.0, 1.0, n)[:, None]
    return np.asarray(p0, float) * (1 - a) + np.asarray(p1, float) * a


def test_straight_touch_interpolates_the_contact():
    tool = _line([0.25, -0.13, 0.98], [0.40, -0.13, 0.98])[:, None]
    r = score_touch(np.linspace(0, 1, 51), {"tool": tool}, {"tool": tool}, SCENE)
    assert r["valid"] and r["first_entry"]["where"] == "near"
    assert np.allclose(r["contact"], [0.35, -0.13, 0.98], atol=1e-6)
    assert np.allclose(r["err_face_m"], [0.02, 0.01], atol=1e-6)
    assert abs(r["press_depth_m"] - 0.05) < 1e-6


def test_entry_from_the_top_is_an_object_collision():
    tool = _line([0.40, -0.15, 1.10], [0.40, -0.15, 0.97])[:, None]  # coming down onto the box
    r = score_touch(np.linspace(0, 1, 51), {"tool": tool}, {"tool": tool}, SCENE)
    assert r["touched"] and not r["valid"] and r["first_entry"]["where"] == "top"


def test_forearm_hitting_the_box_first_is_a_collision():
    tool = _line([0.25, -0.15, 0.98], [0.36, -0.15, 0.98])[:, None]
    forearm = _line([0.30, -0.15, 0.98], [0.37, -0.15, 0.98])[:, None]  # ahead of the tool (nonsense, but first)
    r = score_touch(np.linspace(0, 1, 51), {"tool": tool}, {"tool": tool, "forearm": forearm}, SCENE)
    assert r["touched"] and not r["valid"] and r["collisions"][0]["set"] == "forearm"


def test_no_touch_reports_the_shortfall():
    tool = _line([0.20, -0.15, 0.97], [0.33, -0.15, 0.97])[:, None]
    r = score_touch(np.linspace(0, 1, 51), {"tool": tool}, {"tool": tool}, SCENE)
    assert not r["touched"] and abs(r["shortfall_m"] - 0.02) < 1e-6


def test_motion_frame_is_invariant_to_a_world_move():
    q = dc_stance_q29()
    o0, y0 = motion_frame(q, [0.0, 0.0, 0.7784], [1.0, 0.0, 0.0, 0.0])
    c, s = np.cos(0.3), np.sin(0.3)
    o1, y1 = motion_frame(q, [1.0, 2.0, 0.7784], [np.cos(0.15), 0.0, 0.0, np.sin(0.15)])
    assert abs(y1 - 0.3) < 1e-9 and np.allclose(o1[:2], [1.0, 2.0], atol=1e-9)
    p = np.array([0.4, -0.1, 0.9])
    pw = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ p + o1
    assert np.allclose(to_motion_frame(pw, o1, y1), p)


def test_tool_points_follow_the_wrist():
    cfg = load_real_config()
    tool, hand = tool_geometry(cfg, "left")
    assert tool[0, 1] > 0 and hand.shape[1] == 3  # mirrored for the left hand
    pts = arm_points(np.tile(dc_stance_q29(), (2, 1)), np.tile([0, 0, 0.7784], (2, 1)), np.tile([1.0, 0, 0, 0], (2, 1)),
                     "right", *tool_geometry(cfg, "right"))  # fmt: skip
    assert pts["tool"].shape == (2, 5, 3) and pts["forearm"].shape == (2, 5, 3)


def test_evaluate_trajectory_standing_still_is_clean():
    cfg = load_real_config()
    q = np.tile(dc_stance_q29(), (10, 1))
    rp, rq = np.tile([0.0, 0.0, 0.7784], (10, 1)), np.tile([1.0, 0.0, 0.0, 0.0], (10, 1))
    r = evaluate_trajectory(np.arange(10) * 0.02, q, rp, rq, motion_frame(q[0], rp[0], rq[0]), SCENE, cfg)
    assert not r["touched"] and r["collisions"] == []


def test_rebase_round_trip():
    a, b = (np.array([0.1, -0.2, 0.0]), 0.2), (np.array([0.6, 0.1, 0.0]), -0.1)
    back = rebase_scene(rebase_scene(SCENE, a, b), b, a)
    assert np.allclose(back.box_center, SCENE.box_center, atol=1e-3)
    assert np.allclose(back.press_point, SCENE.press_point, atol=1e-3)
    assert abs(back.box_yaw - SCENE.box_yaw) < 1e-4


def test_scene_grid_and_spec_agree():
    cfg = load_real_config()
    g = scene_grid(5, 3, {"face_x": [0.28, 0.36], "y": [-0.25, -0.10], "top_z": [0.93, 1.03], "table_gap": [0.0, 0.1]})
    for spec in g:
        sc = scene_from_spec(spec, cfg)
        assert abs(sc.press_point[0] - (spec["box_center"][0] - 0.05)) < 1e-6  # on the near face
        assert sc.table_near_x <= sc.press_point[0] + 1e-9


def test_load_state_and_summary(tmp_path):
    p = tmp_path / "s.csv"
    rows = ["wall_s,sim_s,px,py,pz,qw,qx,qy,qz," + ",".join(f"j{i}" for i in range(29))]
    rows += [",".join(str(v) for v in [10 + 0.02 * k, k * 0.02, 0, 0, 0.78, 1, 0, 0, 0] + [0.0] * 29) for k in range(5)]
    p.write_text("\n".join(rows) + "\n")
    s = load_state(p, 10.01, 10.05)
    assert len(s["q"]) == 2
    summ = summarize([{"planned": False}, {"touched": False, "shortfall_m": 0.02, "collisions": []}])
    assert summ["n"] == 2 and summ["planned"] == 1 and summ["shortfall_m"]["max"] == 0.02


def test_check_reference_flags_table_and_follows_aim_shift():
    """A reference whose hands are under the table is refused; the same scene moved away by the aim shift is clean."""
    from agentic_humanoids.real.touch_bench import check_reference
    from agentic_humanoids.schemas import CanonicalMotion

    cfg = load_real_config()
    m = CanonicalMotion.standing(5, pelvis_height_m=0.78)
    high = TouchScene([0.45, -0.15, 1.25], [0.1, 0.1, 0.1], 1.20, -0.5, [0.40, -0.15, 1.27], table_thickness=1.0)  # a cabinet
    r = check_reference(m, high, [0.0, 0.0, 0.0], cfg)
    assert not r["ok"] and {c["what"] for c in r["collisions"]} == {"table"}
    assert check_reference(m, high, [2.0, 0.0, 0.0], cfg)["ok"]


def test_touch_error_and_yawed_hand_target():
    from agentic_humanoids.real.executor import hand_target
    from agentic_humanoids.real.touch_bench import touch_error

    e = touch_error({"touched": False, "shortfall_m": 0.01, "tool_center_err_face_m": [0.0, 0.0]}, 0.02)
    assert np.allclose(e, [-0.03, 0.0, 0.0])
    e = touch_error({"touched": True, "press_depth_m": 0.02, "tool_center_err_face_m": [0.01, 0.0]}, 0.02, yaw=np.pi / 2)
    assert np.allclose(e, [-0.01, 0.0, 0.0], atol=1e-9)  # face turned to +y: "left" on it is -x
    assert touch_error({"touched": False, "shortfall_m": None, "tool_center_err_face_m": None}, 0.02) is None
    cfg = load_real_config(overrides={"gripper": {"enabled": False}})
    a, b = hand_target([0.3, 0.0, 1.0], cfg), hand_target([0.3, 0.0, 1.0], cfg, yaw_rad=0.3)
    assert np.isclose(np.linalg.norm(a - [0.3, 0.0, 1.0]), np.linalg.norm(b - [0.3, 0.0, 1.0]))
    assert b[1] < 0.0  # pulled back along the turned normal


def test_com_shift_of_a_forward_reach():
    from agentic_humanoids.real.balance import com_shift_xy
    from agentic_humanoids.schemas import CanonicalMotion

    m = CanonicalMotion.standing(2, pelvis_height_m=0.78)
    m.q[1, 22] = -1.4  # right shoulder pitch: arm forward
    d = com_shift_xy(m, 1, 0, 0.5)
    assert 0.005 < d[0] < 0.02 and np.allclose(com_shift_xy(m, 0, 0), 0.0)


def test_table_is_a_slab():
    """A hand hanging under the table's edge is free; one rising through the top between two samples hits it."""
    from agentic_humanoids.real.touch_eval import score_touch

    sc = TouchScene([0.60, -0.15, 0.95], [0.1, 0.1, 0.1], 0.90, 0.20, [0.55, -0.15, 0.97])
    t = np.linspace(0.0, 1.0, 11)
    hang = np.tile([0.30, -0.15, 0.60], (11, 1))[:, None]
    assert score_touch(t, {"tool": hang}, {"tool": hang}, sc)["collisions"] == []
    jump = hang.copy()
    jump[6:, 0, 2] = 0.95  # 0.60 -> 0.95 in one tick: through the 4 cm slab
    assert [c["what"] for c in score_touch(t, {"tool": jump}, {"tool": jump}, sc)["collisions"]] == ["table"]


def _reach_clip():
    from agentic_humanoids.schemas import CanonicalMotion, Phase

    m = CanonicalMotion.standing(80, fps=20.0, pelvis_height_m=0.78)
    m.q[:, 25] = 1.2
    m.q[:, 22] = -0.9 * np.sin(np.linspace(0, np.pi, 80)) ** 2
    return m.copy(contact_frame=40, end_effector="right_rubber_hand",
                  phases=[Phase("reach", 5, 40), Phase("contact", 40, 41), Phase("retract", 41, 80)])


def test_approach_pre_tilt_and_edge_standoff():
    """aim_model.tilt_deg turns the commanded hand nose-down / right by exactly that much; standoff_for starts the
    straight approach behind the table edge and the corridor keeps the rest of the clip out of the near zone."""
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.real.approach import shape_approach

    m = _reach_clip()
    tip = ArmChain("right").tip_pos(m.q[40:41])[0] + m.root_pos[40]
    target = tip + [-0.03, -0.02, 0.02]
    ax = lambda mm: ArmChain("right").tip_pos_rot(np.asarray(mm.q[40:41]))[1][0][:, 0]
    base = load_real_config(overrides={"executor": {"approach": {"enabled": True, "settle_s": 0.0}}})
    tilted = load_real_config(overrides={"executor": {"approach": {"enabled": True, "settle_s": 0.0},
                                                      "aim_model": {"tilt_deg": [8.0, 4.0]}}})
    a, ra = shape_approach(m, target, [-1.0, 0.0, 0.0], base)
    b, rb = shape_approach(m, target, [-1.0, 0.0, 0.0], tilted)
    assert ra["ok"] and rb["ok"]
    pa, pb = np.degrees(np.arcsin(ax(a)[2])), np.degrees(np.arcsin(ax(b)[2]))
    ya, yb = np.degrees(np.arctan2(ax(a)[1], ax(a)[0])), np.degrees(np.arctan2(ax(b)[1], ax(b)[0]))
    assert abs((pa - pb) - 8.0) < 0.5 and abs((ya - yb) - 4.0) < 0.5
    c, rc = shape_approach(m, target, [-1.0, 0.0, 0.0], base, standoff_m=0.10)
    assert rc["ok"] and rc["standoff_m"] == 0.1
    tips = ArmChain("right").tip_pos(np.asarray(c.q)) + np.asarray(c.root_pos)
    f = rc["frames"]
    outside = np.r_[0:f["blend_in"][0], f["blend_out"][1] + 1:len(tips)]
    assert ((target - tips[outside]) @ np.array([1.0, 0.0, 0.0]) >= 0.10 - 0.002).all()  # corridor held


def test_approach_pads_a_clip_too_short_for_the_window():
    """Long holds (the reach servo's) do not fit before the contact: their time is inserted at the contact (copies of
    its pose), so the clip's own reach keeps its timing; contact frame and phases move with it."""
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.real.approach import shape_approach

    m = _reach_clip()
    target = ArmChain("right").tip_pos(m.q[40:41])[0] + m.root_pos[40] + [-0.02, 0.0, 0.0]
    cfg = load_real_config(overrides={"executor": {"approach": {"enabled": True, "settle_s": 3.0, "corridor": False}}})
    out, rep = shape_approach(m, target, [-1.0, 0.0, 0.0], cfg, side="right")
    assert rep["ok"], rep
    pad = rep["padded_frames"]
    assert pad["start"] == 0 and pad["before_contact"] > 0
    assert out.num_frames == m.num_frames + sum(pad.values()) and out.contact_frame == 40 + pad["before_contact"]
    b0 = rep["frames"]["blend_in"][0]
    assert np.allclose(out.q[:b0], m.q[:b0])  # the clip's reach before the blend-in is untouched
    assert [p.start for p in out.phases] == [5, 40 + pad["before_contact"], 41 + pad["before_contact"]]
    assert rep["max_joint_speed_rad_s"] < 3.0
    short = load_real_config(overrides={"executor": {"approach": {"enabled": True, "settle_s": 3.0, "max_pad_s": 0.5}}})
    assert not shape_approach(m, target, [-1.0, 0.0, 0.0], short, side="right")[1]["ok"]


def test_approach_first_hold_at_a_clear_point():
    """With clear_back_m / clear_lift_m the settle hold sits that much behind and above the standoff point (the reach
    servo's first, unmeasured hold, out of the table's way), and the hand then moves to the standoff point."""
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.real.approach import shape_approach

    m = _reach_clip()
    target = ArmChain("right").tip_pos(m.q[40:41])[0] + m.root_pos[40] + [-0.02, 0.0, 0.0]
    ap = {"enabled": True, "settle_s": 3.0, "corridor": False, "standoff_m": 0.08}  # long: padded, as with the servo
    base = shape_approach(m, target, [-1.0, 0.0, 0.0], load_real_config(overrides={"executor": {"approach": ap}}))
    cfg = load_real_config(overrides={"executor": {"approach": {**ap, "clear_back_m": 0.03, "clear_lift_m": 0.04}}})
    out, rep = shape_approach(m, target, [-1.0, 0.0, 0.0], cfg, side="right")
    assert rep["ok"] and base[1]["ok"], rep
    fr = rep["frames"]
    assert fr["to_standoff"][0] == fr["settle"][1] and fr["to_standoff"][1] == fr["approach"][0]
    tips = ArmChain("right").tip_pos(out.q) + out.root_pos
    hold, standoff = tips[fr["settle"][1] - 1], tips[fr["approach"][0]]
    assert np.allclose(hold - standoff, [-0.03, 0.0, 0.04], atol=0.004), hold - standoff
    assert rep["max_joint_speed_rad_s"] < 3.0
