"""HD-14: the two-hand variant of ``pick_stand`` on the real planning path (``real.pick_bimanual``,
``real.pick_bimanual_step``). CPU only; nothing here talks to a robot or to an LLM, and the two-hand path needs no bank.

    <python> -m pytest -q tests/unit/test_real_pick_bimanual.py
"""
from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest

from agentic_humanoids.real import pick_bimanual as B
from agentic_humanoids.real.capture import synthetic_capture
from agentic_humanoids.real.config import REPO_ROOT, load_real_config
from agentic_humanoids.real.pick_bimanual_config import PickBimanualCfg

WIDE = [0.15, 0.28, 0.20]  # depth, width, height: too wide for one hand
ON = {"agent": {"provider": "mock"}, "gripper": {"enabled": True}, "pick": {"enabled": True}, "pick_bimanual": {"enabled": True},
      "perception": {"box_extents_m": WIDE}}  # fmt: skip
CFG = load_real_config(overrides=ON)
PB = CFG.pick_bimanual
TABLE, TOP = 0.90, 1.10
CENTER = [0.455, 0.0, 1.00]  # near face 0.38 m ahead of the feet


def _cfg(**pick_bimanual):
    return load_real_config(overrides={**ON, "pick_bimanual": {**PB.model_dump(), **pick_bimanual}})


def _geo(center=CENTER, yaw=0.0, ext=WIDE, top=TOP, table=TABLE, cfg=CFG):
    return B.clamp_geometry(center, yaw, ext, top, table, cfg)


@pytest.fixture(scope="module")
def made():
    geo = _geo()
    motion, info = B.clamp_motion(geo, CFG)
    return geo, motion, info


@pytest.fixture(scope="module")
def exported(made):
    geo, motion, info = made
    return (geo, *B.export_bimanual(motion, info, geo, CFG, TABLE))


def _pads(q, root, quat, cfg=CFG):
    from agentic_humanoids.real.pick import wrist_pose

    out = {}
    for s in B.SIDES:
        pos, rot = wrist_pose(q, root, quat, s)
        out[s] = (pos + rot @ B.paddle_frame(cfg, s)["offset"], pos, rot)
    return out


def _hand_points(motion, frames, cfg=CFG):
    """Every hand envelope point of both hands in the given frames, (F, 2 * N, 3)."""
    from agentic_humanoids.real.pick import wrist_pose

    rows = []
    for i in frames:
        pts = []
        for s in B.SIDES:
            pos, rot = wrist_pose(motion.q[i], motion.root_pos[i], motion.root_quat[i], s)
            pts.append(pos + B.paddle_frame(cfg, s)["points"] @ rot.T)
        rows.append(np.vstack(pts))
    return np.array(rows)


# ---------------------------------------------------------------------------------------------------- config, variant
def test_yaml_and_model_defaults_agree_and_the_variant_is_on():
    assert load_real_config().pick_bimanual.model_dump() == {**PickBimanualCfg().model_dump(), "enabled": True}
    assert PB.min_width_m > CFG.gripper.max_grasp_width_m  # between the two limits the one-hand pick still refuses
    assert PB.squeeze_depth_m < PB.min_width_m / 2 and PB.dwell_s >= 2 * CFG.sim_gate.window_s


@pytest.mark.parametrize("ext, yaw_deg, want", [
    ([0.15, 0.28, 0.20], 0.0, True), ([0.15, 0.18, 0.20], 0.0, True), ([0.15, 0.179, 0.20], 0.0, False),
    ([0.10, 0.10, 0.10], 0.0, False), ([0.06, 0.06, 0.14], 0.0, False),
    ([0.28, 0.15, 0.20], 90.0, True), ([0.28, 0.15, 0.20], 0.0, False), ([0.15, 0.28, 0.20], 80.0, False)])  # fmt: skip
def test_variant_rule_is_the_width_across_the_robot(ext, yaw_deg, want):
    assert B.two_hands_wanted(ext, np.radians(yaw_deg), CFG) is want
    assert B.two_hands_wanted(ext, np.radians(yaw_deg), _cfg(enabled=False)) is False


def test_box_axes_takes_the_turn_within_45_degrees():
    a = B.box_axes([0.28, 0.15, 0.2], np.radians(100.0))
    assert (a["width_m"], a["depth_m"]) == (0.28, 0.15) and np.isclose(np.degrees(a["yaw_rad"]), 10.0)
    assert np.allclose(a["w_hat"], [-np.sin(np.radians(10)), np.cos(np.radians(10)), 0.0]) and a["w_hat"] @ a["d_hat"] == 0.0
    assert B.box_axes([0.15, 0.28, 0.2], None)["yaw_rad"] == 0.0


# ---------------------------------------------------------------------------------------------------- geometry
def test_hands_go_on_the_two_side_faces_with_the_palms_facing():
    g = _geo()
    L, R = g["hands"]["left"], g["hands"]["right"]
    assert g["error"] is None and g["width_m"] == 0.28 and g["separation_m"] == round(0.28 - 2 * PB.squeeze_depth_m, 4)
    assert np.allclose(L["contact"] - R["contact"], [0.0, g["separation_m"], 0.0])
    assert np.allclose((L["contact"] + R["contact"]) / 2, g["grasp_point"]) and np.allclose(g["grasp_point"][:2], CENTER[:2], atol=0.003)
    # each pad plane is squeeze_depth_m inside its face at the contact and approach_clearance_m outside it before
    assert np.isclose(0.14 - L["contact"][1], PB.squeeze_depth_m) and np.isclose(L["open"][1] - 0.14, PB.approach_clearance_m)
    assert np.isclose(R["contact"][1] + 0.14, PB.squeeze_depth_m) and np.isclose(-0.14 - R["open"][1], PB.approach_clearance_m)
    # palms face each other, fingers forward, thumbs up
    for side, sign in (("left", -1.0), ("right", 1.0)):
        f = B.paddle_frame(CFG, side)
        assert np.allclose(g["rotation"] @ f["normal"], [0.0, sign, 0.0]) and np.allclose(g["rotation"][:, 0], [1.0, 0.0, 0.0])
        assert np.allclose(g["hands"][side]["hand_target"], g["hands"][side]["contact"] - (f["offset"] - f["origin"]))
    # the finger pads are on the face, the fingertips short of the far face, the thumb above the top edge
    assert np.isclose(g["contact_z_m"], TOP - PB.thumb_below_top_m)
    assert g["contact_z_m"] + 0.035 <= TOP and g["contact_z_m"] - 0.040 >= TABLE  # index and little finger pads
    assert L["contact"][0] + PB.fingertip_ahead_m <= CENTER[0] + WIDE[0] / 2 - PB.fingertip_inset_m + 1e-9


def test_a_deep_box_is_held_at_its_centre_and_a_shallow_one_from_behind():
    deep = _geo(center=[0.48, 0.0, 1.0], ext=[0.25, 0.28, 0.20])
    assert deep["hand_along_depth_m"] == 0.0 and np.isclose(deep["grasp_point"][0], 0.48)
    shallow = _geo(center=[0.42, 0.0, 1.0], ext=[0.08, 0.28, 0.20])
    assert shallow["hand_along_depth_m"] < 0 and np.isclose(shallow["grasp_point"][0] + PB.fingertip_ahead_m, 0.46 - PB.fingertip_inset_m)


def test_contact_height_is_raised_until_the_hand_clears_the_table():
    low = _geo(center=[0.455, 0.0, 0.95], ext=[0.15, 0.28, 0.10], top=1.00)
    need = CFG.gripper.table_clearance_m + CFG.pick.table_margin_m
    assert low["error"] is None and low["contact_z_m"] == low["min_contact_z_m"] > 1.00 - PB.thumb_below_top_m
    pts = B.paddle_frame(CFG, "right")["points"] + (low["hands"]["right"]["contact"] - B.paddle_frame(CFG, "right")["offset"])
    assert np.isclose(pts[:, 2].min() - TABLE, need)
    assert _geo(table=None)["min_contact_z_m"] is None and _geo(table=None)["edge_x"] is None


@pytest.mark.parametrize("ext, yaw_deg, top, reason", [
    ([0.15, 0.12, 0.20], 0.0, 1.10, "object_too_narrow"), ([0.15, 0.45, 0.20], 0.0, 1.10, "object_too_wide"),
    ([0.15, 0.28, 0.20], 30.0, 1.10, "object_turned"), ([0.15, 0.28, 0.08], 0.0, 0.98, "object_too_low")])  # fmt: skip
def test_refusals(ext, yaw_deg, top, reason):
    g = _geo(yaw=np.radians(yaw_deg), ext=ext, top=top)
    assert g["error"]["reason"] == reason and "pick_bimanual" in g["error"]["message"] or reason == "object_too_low"
    assert g["error"]["reason"] == reason


def test_the_lowest_box_taken_is_the_table_clearance_plus_the_hand_plus_the_top_margin():
    half = -np.asarray(CFG.pick.hand_points_open + CFG.gripper.points_open + CFG.gripper.points_closed)[:, 2].min()
    lowest = CFG.gripper.table_clearance_m + CFG.pick.table_margin_m + half + PB.top_margin_m  # hand `half` below the wrist axis
    assert _geo(ext=[0.15, 0.28, lowest + 0.001], top=TABLE + lowest + 0.001)["error"] is None
    assert _geo(ext=[0.15, 0.28, lowest - 0.001], top=TABLE + lowest - 0.001)["error"]["reason"] == "object_too_low"


def test_a_turned_box_turns_the_hands_with_it():
    g = _geo(yaw=np.radians(10.0))
    c, s = np.cos(np.radians(10.0)), np.sin(np.radians(10.0))
    assert g["error"] is None and np.allclose(g["hands"]["left"]["contact"] - g["hands"]["right"]["contact"], g["separation_m"] * np.array([-s, c, 0.0]))
    assert np.allclose(g["rotation"][:, 0], [c, s, 0.0])
    assert g["near_x_m"] < 0.38  # a corner comes closer than the face did
    far = _geo(center=[0.50, 0.0, 1.00], yaw=np.radians(10.0))  # near corner 0.40 m ahead
    motion, info = B.clamp_motion(far, CFG)
    safety = B.export_bimanual(motion, info, far, CFG, TABLE)[2]
    assert info["ik"]["passed"] and safety["passed"], safety["failures"]
    assert max(safety["metrics"]["palm_tilt_deg"].values()) <= PB.max_palm_tilt_deg


def test_raised_pose_is_wide_pitched_up_and_behind_the_table_edge():
    g = _geo()
    assert g["edge_x"] == round(g["near_x_m"] - CFG.gripper.table_edge_margin_m, 4) == 0.36
    for side, sign in (("left", 1.0), ("right", -1.0)):
        f = B.paddle_frame(CFG, side)
        wrist = g["hands"][side]["raised"] - g["raised_rotation"] @ f["offset"]
        assert np.isclose(sign * wrist[1], PB.pre_half_width_m) and np.isclose(wrist[2], g["contact_z_m"] + PB.approach_raise_m)
        assert (wrist + f["points"] @ g["raised_rotation"].T)[:, 0].max() <= g["edge_x"] - 2 * PB.raise_edge_gap_m + 1e-9
    assert np.isclose(np.degrees(np.arcsin(g["raised_rotation"][2, 0])), PB.pre_pitch_deg)
    wide = _geo(ext=[0.15, 0.56, 0.20], cfg=_cfg(max_width_m=0.6))  # wider than the raised pose: the hands start outside it
    assert wide["hands"]["left"]["open"][1] > PB.pre_half_width_m and wide["hands"]["left"]["raised"][1] >= wide["hands"]["left"]["open"][1]


# ---------------------------------------------------------------------------------------------------- IK, motion
def test_pose_ik_holds_position_and_orientation_and_reports_what_it_cannot_reach():
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.real.capture import dc_stance_q29

    q0 = dc_stance_q29()
    for side in B.SIDES:
        ch = ArmChain(side, tuple(B.paddle_frame(CFG, side)["offset"]))
        p, r = ch.tip_pos_rot(q0.reshape(1, -1))
        q, e_pos, e_rot = B.pose_ik(ch, q0, p[0] + [0.04, 0.0, 0.05], r[0] @ B._ry(-0.3), CFG)
        assert e_pos < 1e-4 and e_rot < 0.05
        assert np.array_equal(np.delete(q, ch.arm_idx), np.delete(q0, ch.arm_idx))  # only that arm moved
        assert (q[ch.arm_idx] >= ch.lower).all() and (q[ch.arm_idx] <= ch.upper).all()
        _, e_far, _ = B.pose_ik(ch, q0, p[0] + [1.0, 0.0, 0.5], r[0], CFG)
        assert e_far > 0.3


def test_motion_follows_the_keyframes_with_both_arms(made):
    geo, m, info = made
    mk = info["marks"]
    assert list(mk) == ["raised", "open", "contact", "rest_end", "lift_end"] and m.contact_frame == mk["contact"]
    assert info["ik"]["passed"] and info["ik"]["max_pos_err_m"] <= PB.ik_pos_tol_m and m.fps == PB.fps
    assert np.ptp(m.q[:, :15], axis=0).max() == 0.0 and np.ptp(m.root_pos, axis=0).max() == 0.0  # legs, waist, pelvis
    n_hold = round(PB.hold_s * PB.fps)
    assert np.ptp(m.q[:n_hold], axis=0).max() == 0.0 and np.abs(m.q[n_hold + 3] - m.q[0]).max() > 0.0
    for key, frame in (("raised", mk["raised"]), ("open", mk["open"]), ("contact", mk["contact"]), ("contact", mk["rest_end"])):
        pads = _pads(m.q[frame], m.root_pos[frame], m.root_quat[frame])
        for s in B.SIDES:
            assert np.linalg.norm(pads[s][0] - geo["hands"][s][key]) < PB.ik_pos_tol_m, (key, s)
    for frame in range(mk["open"], m.num_frames):  # from beside the box on: wrists level, palms facing
        pads = _pads(m.q[frame], m.root_pos[frame], m.root_quat[frame])
        for s in B.SIDES:
            assert np.allclose(pads[s][2], geo["rotation"], atol=0.02)
    assert np.ptp(m.q[mk["contact"]:mk["rest_end"] + 1], axis=0).max() == 0.0  # the rest


def test_squeeze_goes_sideways_and_the_lift_straight_up_with_the_squeeze_kept(made):
    geo, m, info = made
    mk = info["marks"]
    path = {s: np.array([_pads(m.q[i], m.root_pos[i], m.root_quat[i])[s][0] for i in range(mk["open"], mk["lift_end"] + 1)]) for s in B.SIDES}
    k = mk["contact"] - mk["open"]
    for s in B.SIDES:
        assert np.abs(path[s][: k + 1, [0, 2]] - geo["hands"][s]["open"][[0, 2]]).max() < PB.ik_pos_tol_m  # squeeze: y only
        assert np.abs(path[s][k:, :2] - geo["hands"][s]["contact"][:2]).max() < PB.ik_pos_tol_m  # lift: z only
        assert np.isclose(path[s][-1, 2] - path[s][k, 2], PB.lift_m, atol=PB.ik_pos_tol_m)
    sep = path["left"][k:, 1] - path["right"][k:, 1]
    assert np.abs(sep - geo["separation_m"]).max() < PB.max_separation_change_m
    gap = np.abs(path["left"][:k, 1]) - geo["width_m"] / 2
    assert (np.diff(gap) < 1e-9).all() and np.isclose(gap[0], PB.approach_clearance_m, atol=1e-3)  # closes steadily


def test_a_centred_box_gives_mirror_image_arms(made):
    from agentic_humanoids.motiongen.ik.mirror import mirror_q

    _, m, _ = made
    assert np.abs(mirror_q(m.q.astype(float)) - m.q).max() < 2e-3


def test_hands_come_up_in_front_of_the_table_edge(made):
    geo, m, info = made
    pts = _hand_points(m, range(info["marks"]["raised"] + 1))
    assert pts[..., 0].max() <= geo["edge_x"] - PB.raise_edge_gap_m + PB.ik_pos_tol_m  # nothing reaches the edge on the way up
    assert pts[0][:, 2].max() < TABLE < pts[-1][:, 2].min()  # they start below the table top and end above it
    later = _hand_points(m, range(info["marks"]["raised"], m.num_frames))
    over = later[..., 0] > geo["edge_x"]
    assert over.any() and later[..., 2][over].min() >= TABLE + CFG.gripper.table_clearance_m


def test_a_box_out_of_reach_fails_the_ik_and_is_not_exported():
    geo = _geo(center=[0.675, 0.0, 1.00])
    _, info = B.clamp_motion(geo, CFG)
    assert geo["error"] is None and info["ik"]["passed"] is False and info["ik"]["max_pos_err_m"] > PB.ik_pos_tol_m


# ---------------------------------------------------------------------------------------------------- set-down, export
def test_set_down_plays_the_lift_and_the_approach_backwards():
    from agentic_humanoids.schemas import CanonicalMotion

    m = CanonicalMotion.standing(63, fps=50.0)
    q = m.q.copy()
    q[:, 22] = np.r_[np.linspace(0.0, -1.0, 41), np.linspace(-1.0, -1.2, 21)[1:], [-1.2] * 2]
    r, info = B.with_set_down(m.copy(q=q, contact_frame=40), 60, 10, 5)
    a, b = info["lower_frames"]
    assert np.allclose(r.q[:61], q[:61]) and np.ptp(r.q[60:a, 22]) == 0.0  # as planned, then the lifted hold
    assert np.allclose(r.q[a:b + 1, 22], q[59:39:-1, 22])  # down the way it went up
    assert np.ptp(r.q[b:info["settle_frames"][1] + 1, 22]) == 0.0  # still, squeeze on
    assert np.allclose(r.q[info["retreat_frames"][0]:, 22], q[39::-1, 22]) and np.array_equal(r.q[-1], r.q[0])
    assert r.contact_frame == 40 and r.num_frames == info["retreat_frames"][1] + 1


def test_export_timeline_and_checks(exported):
    geo, arrays, info, safety = exported
    jp = arrays["joint_pos"]
    a, b = info["dwell_frames"]
    assert safety["passed"], safety["failures"]
    assert info["grasp_frame"] == a and b - a == round(PB.dwell_s * 50) and a < info["press_frame"] < b
    assert (info["task_frames"][0] < info["squeeze_frames"][0] < a < b < info["lift_end_frame"] < info["lower_frames"][0]
            < info["lower_frames"][1] < info["release_frame"] < info["retreat_frames"][0] < info["retreat_frames"][1] <= info["task_frames"][1])
    assert np.ptp(jp[a:b + 1], axis=0).max() == 0.0 and np.abs(jp[a - 30] - jp[a]).max() > 0.01  # still while the squeeze settles
    assert info["lower_frames"][0] - info["lift_end_frame"] == round(PB.hold_lifted_s * 50) + 1
    assert np.ptp(jp[info["lift_end_frame"]:info["lower_frames"][0]], axis=0).max() == 0.0  # the lifted hold
    assert info["retreat_frames"][0] - info["release_frame"] == round(PB.set_down_settle_s * 50)
    assert np.ptp(jp[info["release_frame"] - 1:info["retreat_frames"][0]], axis=0).max() == 0.0  # box down, hands still on it
    assert np.allclose(jp[info["release_frame"]], jp[a], atol=1e-6)  # set down where it was picked up
    assert np.array_equal(jp[0], jp[-1])
    mt = safety["metrics"]
    assert mt["max_joint_speed_rad_s"] <= CFG.safety.max_joint_speed_rad_s and mt["leg_motion_rad"] == 0.0
    assert mt["min_hand_table_clearance_m"] >= CFG.gripper.table_clearance_m
    assert mt["min_object_table_clearance_m"] >= CFG.pick.object_clearance_m
    assert max(mt["contact_err_m"].values()) <= CFG.pick.grasp_tol_m and max(mt["palm_tilt_deg"].values()) <= PB.max_palm_tilt_deg
    assert mt["separation_m"] == geo["separation_m"] and mt["separation_change_m"] <= PB.max_separation_change_m
    assert mt["min_side_gap_m"] >= PB.approach_clearance_m - CFG.pick.grasp_tol_m


def test_table_check_covers_both_hands(made):
    geo, motion, info = made
    _, _, safety = B.export_bimanual(motion, info, geo, CFG, TABLE + 0.12)  # a table top above the hands' lowest points
    assert not safety["passed"] and any("above the table" in f for f in safety["failures"])
    q = motion.q.copy()
    q[info["marks"]["raised"] + 1:, 18] += 0.6  # only the LEFT elbow straightens: only the left hand drops
    _, _, s2 = B.export_bimanual(motion.copy(q=q), info, geo, CFG, TABLE)
    assert any(f.startswith("left hand") for f in s2["failures"])


def test_clamp_checks_catch_a_bad_clamp(made, exported):
    geo, motion, info = made
    _, arrays, ex, _ = exported
    assert B.clamp_checks(arrays, ex, geo, CFG, TABLE)["failures"] == []
    wider = {**geo, "width_m": geo["width_m"] + 0.06}  # the box is wider than planned: the fingers come in too close to it
    assert any("beside the box face" in f for f in B.clamp_checks(arrays, ex, wider, CFG, TABLE)["failures"])
    moved = {**geo, "hands": {s: {**h, "contact": h["contact"] + [0.0, 0.01, 0.0]} for s, h in geo["hands"].items()}}
    assert sum("from its contact point" in f for f in B.clamp_checks(arrays, ex, moved, CFG, TABLE)["failures"]) == 2
    apart = {**geo, "separation_m": geo["separation_m"] + 0.01}
    assert any("distance between the hands" in f for f in B.clamp_checks(arrays, ex, apart, CFG, TABLE)["failures"])
    tall_table = B.clamp_checks(arrays, ex, geo, CFG, TABLE + PB.lift_m)  # as if the box were never lifted clear
    assert any(f.startswith("held object") for f in tall_table["failures"])
    q = motion.q.copy()
    q[info["marks"]["open"]:, 28] += 0.15  # right wrist yaw: the palm is no longer flat on the face
    _, _, s = B.export_bimanual(motion.copy(q=q), info, geo, CFG, TABLE)
    assert any("right palm" in f for f in s["failures"])


def test_a_fast_motion_is_slowed_down_instead_of_refused(made):
    geo, _, _ = made
    cfg = _cfg(raise_s=0.5, approach_s=0.4)
    motion, info = B.clamp_motion(geo, cfg)
    _, ex, safety = B.export_bimanual(motion, info, geo, cfg, TABLE)
    assert ex["slow_down_factor"] > cfg.export.slow_down_factor and "slow-down raised" in safety["note"]
    assert safety["metrics"]["max_joint_speed_rad_s"] <= cfg.safety.max_joint_speed_rad_s


# ---------------------------------------------------------------------------------------------------- squeeze, schedule
def test_squeeze_estimate_scales_with_the_depth_and_is_marked_as_an_estimate(made):
    geo, m, _ = made
    e = B.squeeze_estimate(m.q[m.contact_frame], geo, CFG)
    assert e["depth_m"] == PB.squeeze_depth_m and "not measured" in e["basis"]
    assert 0.0 < e["force_n"][0] < e["force_n"][1] < 10.0  # newtons per hand: a light squeeze
    for s in B.SIDES:
        assert 20.0 < e["stiffness_n_per_m"][s][0] <= e["stiffness_n_per_m"][s][1] < 300.0
    assert np.allclose(e["holds_kg"], 2 * PB.assumed_friction * np.array(e["force_n"]) / 9.81, atol=1e-3)
    half = B.squeeze_estimate(m.q[m.contact_frame], geo, _cfg(squeeze_depth_m=PB.squeeze_depth_m / 2))
    assert np.allclose(np.array(half["force_n"]) * 2, e["force_n"], atol=0.02)
    stiff = B.squeeze_estimate(m.q[m.contact_frame], geo, _cfg(arm_kp_nm_per_rad=[2 * v for v in PB.arm_kp_nm_per_rad]))
    assert np.allclose(np.array(stiff["force_n"]), 2 * np.array(e["force_n"]), atol=0.02)


def _hand_run():
    spec = importlib.util.spec_from_file_location("hand_run", REPO_ROOT / "scripts/real/robot/hand_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_schedule_has_the_agreed_shape_for_both_hands(tmp_path):
    info = {"num_frames": 1700, "duration_s": 34.0, "grasp_frame": 620, "release_frame": 1100}
    s = B.clamp_schedule(info, CFG)
    assert list(s) == ["version", "motion", "fps", "frames", "duration_s", "arm", "before", "actions"]
    assert (s["version"], s["motion"], s["fps"], s["frames"], s["duration_s"], s["arm"]) == (1, "pick_stand", 50, 1700, 34.0, "both")
    assert s["before"] == [{"hand": "left", "action": "open"}, {"hand": "right", "action": "open"}]
    assert s["actions"] == [
        {"t_s": 12.4, "frame": 620, "hand": "left", "action": "grasp", "grasp": "clamp"},
        {"t_s": 12.4, "frame": 620, "hand": "right", "action": "grasp", "grasp": "clamp"},
        {"t_s": 22.0, "frame": 1100, "hand": "left", "action": "release"},
        {"t_s": 22.0, "frame": 1100, "hand": "right", "action": "release"}]  # fmt: skip
    assert [a["action"] for a in B.clamp_schedule(info, _cfg(release=False))["actions"]] == ["grasp", "grasp"]
    assert B.clamp_schedule(info, _cfg(hand_actions=False))["actions"] == []
    # the robot-side loader reads it, and it fits the motion it was made for
    (tmp_path / "hand_schedule.json").write_text(json.dumps(s))
    run = _hand_run()
    loaded = run.load_schedule(tmp_path / "hand_schedule.json")
    assert loaded["before"] == [("left", "open"), ("right", "open")] and len(loaded["actions"]) == 4
    assert run.schedule_mismatch(loaded, 1700) is None


def test_the_clamp_grasp_type_exists_and_takes_these_widths():
    from agentic_humanoids.real.hand_skill_plan import build_hand_step

    step = build_hand_step("close_hand", grasp=PB.grasp_type, when="at_contact")
    assert step.status == "READY" and sorted(step.hands) == ["left", "right"]
    assert {a["grasp"] for a in step.schedule_actions} == {"clamp"}


# ---------------------------------------------------------------------------------------------------- end to end
def _perfect_log(tmp, joint_pos_il, lead=60):
    from agentic_humanoids.real.sim_gate import MJ_FROM_IL

    ref = np.asarray(joint_pos_il, float)[:, MJ_FROM_IL]
    q = np.concatenate([np.repeat(ref[:1], lead, 0), ref, np.repeat(ref[-1:], 20, 0)])
    playing = np.r_[np.zeros(lead), np.ones(len(ref)), np.zeros(20)]
    pad = np.zeros((len(q), 5))
    tmp.mkdir(parents=True, exist_ok=True)
    np.savetxt(tmp / "q.csv", np.c_[pad, q], delimiter=",", header="h", comments="")
    np.savetxt(tmp / "motion_playing.csv", np.c_[pad, playing], delimiter=",", header="h", comments="")
    return tmp


@pytest.mark.parametrize("y", [0.0, 0.05])
def test_two_hand_plan_end_to_end_on_a_rendered_capture(tmp_path, y):
    from agentic_humanoids.real.plan import plan_instruction
    from agentic_humanoids.real.sim_gate import evaluate_gate

    cap = synthetic_capture((0.40, y, 1.00), size_m=WIDE, cfg=CFG)
    res, s = plan_instruction("pick up the orange box", cap, CFG, tmp_path, writer=None)
    assert res.status.value == "SUCCEEDED", s["errors"]
    assert [d["skill_id"] for d in s["decisions"]] == ["pick_stand"]
    # the summary has the same keys as for a one-hand pick
    assert s["skill_id"] == "pick_stand" and s["press_step"] == "step0" and s["hand_schedule"] == "step0/hand_schedule.json"
    assert s["ready"] is False  # no writer: no reference folder
    plan, ex = s["plan"], s["plan"]["export"]
    on_disk = json.loads((tmp_path / "step0/plan.json").read_text())
    assert plan["variant"] == on_disk["variant"] == "two_hand" and plan["grasp"]["arm"] == "both" and plan["grasp"]["type"] == "clamp"
    assert plan["api1"]["arm"] == "right" and plan["api1"]["arms"] == ["left", "right"] and plan["api1"]["ik"]["passed"]
    assert {"box_center", "box_extents_m", "box_top_z_m", "table_z_m", "grasp_point", "hand_target", "grasp", "api1",
            "export", "safety", "hand_schedule", "hand_schedule_file"} <= set(plan)  # fmt: skip
    for name in ("plan.json", "sonic_arrays.npz", "hand_schedule.json"):
        assert (tmp_path / "step0" / name).exists()
    assert len(list((tmp_path / "step0/api1").glob("*/motion.npz"))) == 1
    # perception put the box where it was rendered, and the hands on its two faces
    assert np.allclose(plan["box_center"], [0.475, y, 1.00], atol=0.01) and plan["box_extents_m"] == WIDE
    g = plan["grasp"]
    assert np.isclose(g["hands"]["left"]["contact"][1] - g["hands"]["right"]["contact"][1], 0.28 - 2 * PB.squeeze_depth_m, atol=1e-3)
    assert np.isclose(np.mean([g["hands"][h]["contact"][1] for h in B.SIDES]), plan["box_center"][1], atol=1e-3)
    assert g["contact_z_m"] <= plan["box_top_z_m"] - PB.top_margin_m and g["contact_z_m"] >= g["min_contact_z_m"]
    assert np.linalg.norm(np.array(ex["grasp_center_at_grasp"]) - plan["grasp_point"]) <= CFG.pick.grasp_tol_m
    # schedule: the same in the three places, both hands, timed on the exported motion
    sched = json.loads((tmp_path / s["hand_schedule"]).read_text())
    assert sched == plan["hand_schedule"] == on_disk["hand_schedule"]
    assert sched["frames"] == ex["num_frames"] and sched["duration_s"] == ex["duration_s"] and sched["arm"] == "both"
    assert sched["before"] == [{"hand": h, "action": "open"} for h in B.SIDES]
    a, b = ex["dwell_frames"]
    assert sched["actions"][:2] == [{"t_s": round(a / 50, 3), "frame": a, "hand": h, "action": "grasp", "grasp": "clamp"} for h in B.SIDES]
    assert sched["actions"][2:] == [{"t_s": ex["release_time_s"], "frame": ex["release_frame"], "hand": h, "action": "release"} for h in B.SIDES]
    # the exported arrays: still during the dwell, moving before and after, back where they started
    jp = np.load(tmp_path / "step0/sonic_arrays.npz")["joint_pos"]
    assert len(jp) == ex["num_frames"] and np.ptp(jp[a:b + 1], axis=0).max() == 0.0 and np.array_equal(jp[0], jp[-1])
    assert np.abs(jp[a - 30] - jp[a]).max() > 0.01 and np.abs(jp[b + 60] - jp[b]).max() > 0.001
    sf = plan["safety"]
    assert sf["passed"] and sf["metrics"]["max_joint_speed_rad_s"] <= CFG.safety.max_joint_speed_rad_s
    assert sf["metrics"]["min_hand_table_clearance_m"] >= CFG.gripper.table_clearance_m
    assert sf["metrics"]["min_object_table_clearance_m"] >= CFG.pick.object_clearance_m
    assert plan["squeeze"]["depth_m"] == PB.squeeze_depth_m and 0.0 < plan["squeeze"]["force_n"][0] < plan["squeeze"]["force_n"][1]
    assert res.step_results[-1].provenance.extra["note"].startswith("planned + exported only")
    # sim gate arithmetic on a perfect log of this reference: nothing in it fails, for either arm
    for arm in B.SIDES:
        gate = evaluate_gate(_perfect_log(tmp_path / f"deploy_{arm}", jp), jp, ex["press_frame"], "", CFG.sim_gate, arm=arm,
                             press_depth_m=CFG.executor.press_depth_m, task_frames=ex["task_frames"])  # fmt: skip
        assert gate["passed"], gate["failures"]


@pytest.mark.parametrize("ext, face_x, code, text", [
    ([0.15, 0.45, 0.20], 0.40, "INVALID_REQUEST", "pick_bimanual.max_width_m"),
    ([0.15, 0.28, 0.07], 0.40, "INVALID_REQUEST", "above the lowest safe contact height"),
    ([0.15, 0.28, 0.20], 0.56, "TARGET_UNREACHABLE", "cannot hold the two-hand pose")])  # fmt: skip
def test_refusals_come_back_as_structured_errors(tmp_path, ext, face_x, code, text):
    from agentic_humanoids.real.plan import plan_instruction

    cfg = load_real_config(overrides={**ON, "perception": {"box_extents_m": ext}})
    cap = synthetic_capture((face_x, 0.0, 0.90 + ext[2] / 2), size_m=ext, cfg=cfg)
    res, s = plan_instruction("pick up the orange box", cap, cfg, tmp_path, writer=None)
    assert res.status.value != "SUCCEEDED" and s["skill_id"] == "pick_stand"
    assert any(e.startswith(code) and text in e for e in s["errors"]), s["errors"]
    assert s["hand_schedule"] is None and s["press_step"] is None and not (tmp_path / "step0/hand_schedule.json").exists()
    assert json.loads((tmp_path / "step0/plan.json").read_text())["variant"] == "two_hand"


def test_switched_off_the_wide_box_goes_to_the_one_hand_pick_and_is_refused_there(tmp_path):
    from agentic_humanoids.real.plan import plan_instruction

    cfg = load_real_config(overrides={**ON, "pick_bimanual": {"enabled": False}})
    res, s = plan_instruction("pick up the orange box", synthetic_capture((0.40, 0.0, 1.00), size_m=WIDE, cfg=cfg), cfg, tmp_path, writer=None)
    if any("bank has no" in e for e in s["errors"]):
        pytest.skip("no pick_stand bank entries (scripts/real/build_dc_pick_bank.py)")
    assert res.status.value != "SUCCEEDED" and any("gripper.max_grasp_width_m" in e for e in s["errors"]), s["errors"]
    assert "variant" not in json.loads((tmp_path / "step0/plan.json").read_text())
