"""Chair push (real.push_chair): perception on a ray-cast scene, arm pose, walk, and the planner's upper-body message."""

import importlib.util

import numpy as np

from agentic_humanoids.frames import quat_to_mat
from agentic_humanoids.real.capture import Capture, frame_from_capture
from agentic_humanoids.real.config import REPO_ROOT, load_real_config
from agentic_humanoids.real.push_chair import UPPER_BODY_MJ, perceive, plan_push, push_arm_pose, upper_body17

K = np.array([[607.0, 0.0, 323.7], [0.0, 607.6, 241.0], [0.0, 0.0, 1.0]])


def _scene(cfg, backrest_x=0.45, backrest_y=(-0.15, 0.25), top=0.97, square=((2.2, 2.7), (-0.05, 0.45))):
    """Ray-cast one frame: a vertical backrest at x = backrest_x (z 0.45..top) and a white square outline on the floor."""
    q = np.asarray(cfg.export.controller_default_q_mj, float)
    f0 = frame_from_capture(Capture(np.zeros((480, 640, 3), np.uint8), np.ones((480, 640)), K, q, np.array([1.0, 0, 0, 0])), cfg)
    T = f0.obs.T_robot_base_cam
    R, t = quat_to_mat(np.asarray(T.quat, float)), np.asarray(T.pos, float)
    v, u = np.mgrid[0:480, 0:640]
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)  # camera, z = 1
    dr = ray @ R.T
    depth = np.full((480, 640), np.inf)
    rgb = np.full((480, 640, 3), 90, np.uint8)
    s = -t[2] / dr[..., 2]  # floor
    pf = t + s[..., None] * dr
    floor = s > 0
    depth[floor] = s[floor]
    (x0, x1), (y0, y1) = square
    w = 0.05
    tape = floor & (pf[..., 0] > x0) & (pf[..., 0] < x1) & (pf[..., 1] > y0) & (pf[..., 1] < y1) & ~(
        (pf[..., 0] > x0 + w) & (pf[..., 0] < x1 - w) & (pf[..., 1] > y0 + w) & (pf[..., 1] < y1 - w))
    rgb[tape] = 245
    sb = (backrest_x - t[0]) / dr[..., 0]  # backrest plane
    pb = t + sb[..., None] * dr
    hit = (sb > 0) & (pb[..., 1] > backrest_y[0]) & (pb[..., 1] < backrest_y[1]) & (pb[..., 2] > 0.45) & (pb[..., 2] < top)
    hit &= sb < depth
    depth[hit] = sb[hit]
    rgb[hit] = 30
    return frame_from_capture(Capture(rgb, depth, K, q, np.array([1.0, 0, 0, 0])), cfg)


def test_perceive_finds_the_backrest_and_the_marker():
    cfg = load_real_config()
    s = perceive(_scene(cfg), cfg)
    assert s["error"] is None
    assert abs(s["backrest_x_m"] - 0.45) < 0.02 and abs(s["backrest_top_m"] - 0.97) < 0.03
    assert abs(s["backrest_y_m"][0] + 0.15) < 0.03 and abs(s["backrest_y_m"][1] - 0.25) < 0.03
    assert np.allclose(s["marker_center_m"], [2.45, 0.20], atol=0.04) and not s["marker_hidden"]


def test_plan_walks_the_chair_onto_the_marker():
    cfg = load_real_config()
    p = plan_push(perceive(_scene(cfg), cfg), cfg)
    assert p["ok"], p["error"]
    # chair centre (backrest + chair_depth) onto the marker centre; the robot walks that plus the contact gap
    d = np.asarray(p["chair_displacement_m"])
    assert np.allclose(d, [2.45 - cfg.push_chair.chair_depth_m - 0.45, 0.20 - 0.05], atol=0.05)
    assert abs(p["walk"]["displacement_m"][0] - d[0] - cfg.push_chair.contact_gap_m) < 1e-3
    hands = p["hand_targets_m"]
    assert abs((hands["left"][1] + hands["right"][1]) / 2 - 0.05) < 0.03  # centred on the backrest
    assert len(p["upper_body"]["push"]) == 17 and p["com_support_margin_m"] > 0.02


def test_refuses_without_a_chair():
    cfg = load_real_config()
    p = plan_push(perceive(_scene(cfg, backrest_x=9.0), cfg), cfg)
    assert not p["ok"] and "no chair" in p["error"]


def test_arm_pose_and_upper_body_order():
    cfg = load_real_config()
    q, res = push_arm_pose({"left": [0.38, 0.20, 0.82], "right": [0.38, -0.10, 0.82]}, cfg)
    assert max(res.values()) < 0.005
    ub = upper_body17(q)
    assert ub == [float(q[i]) for i in UPPER_BODY_MJ] and ub[3] == float(q[15]) and ub[4] == float(q[22])


def test_planner_message_carries_the_upper_body():
    spec = importlib.util.spec_from_file_location("sonic_planner", REPO_ROOT / "scripts/real/robot/sonic_planner.py")
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)
    assert b"upper_body_position" not in sp.planner_message(1, [1, 0, 0], [1, 0, 0], 0.2)
    sp.UPPER["q"] = [0.1] * 17
    try:
        msg = sp.planner_message(1, [1, 0, 0], [1, 0, 0], 0.2)
    finally:
        sp.UPPER["q"] = None
    assert b"upper_body_position" in msg and np.allclose(np.frombuffer(msg[-68:], np.float32), 0.1)


def test_marker_half_hidden_behind_the_chair_is_taken_from_its_far_edge():
    cfg = load_real_config()
    s = perceive(_scene(cfg, square=((1.7, 2.3), (-0.10, 0.50))), cfg)  # near part behind the backrest (~2.1 m)
    assert s["error"] is None and s["marker_hidden"] and abs(s["marker_center_m"][0] - 2.0) < 0.06
