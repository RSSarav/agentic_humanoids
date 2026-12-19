"""Task-loop ground reach / rise (src/agentic_humanoids/taskloop/motion/ground.py and the generator's ground_reach /
rise kinds) with a synthetic crouch clip standing in for DreamControl's pick_ground (no GPU, no network).

    PYTHONPATH=src .envs/sonic/bin/python -m pytest -q tests/unit/test_taskloop_ground_reach.py
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from agentic_humanoids.schemas import save_npz
from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.interfaces import DCMotionSpec
from agentic_humanoids.taskloop.motion import DreamControlGenerator, PoseTracker
from agentic_humanoids.taskloop.motion.config import load_motion_config
from agentic_humanoids.taskloop.motion.feasibility import ground_reach_limits
from agentic_humanoids.taskloop.motion.ground import (demo_dc_clip, dc_aim_rb, mirror_clip, palm_pose_rb, plan_ground_clip,
                                                      planted_palm, planted_pose, reach_part, rise_part, wrist_rotation_rb)  # fmt: skip
from agentic_humanoids.taskloop.vocab import MOTION_KINDS


class _ClipBackend:
    """Stands in for API-1: every request returns the same synthetic crouch clip; records the requests."""

    host = "fake"

    def __init__(self, path):
        self.path, self.requests = path, []

    async def ensure(self):
        return None

    async def generate(self, req, timeout_s=None):
        self.requests.append(req)
        return SimpleNamespace(state=SimpleNamespace(value="SUCCEEDED"), motion_path=str(self.path), request_id=req.request_id,
                               error=None)  # fmt: skip

    async def close(self):
        return None


def _gen(tmp_path):
    p = save_npz(demo_dc_clip(), tmp_path / "dc.npz")
    be = _ClipBackend(p)
    mc = load_motion_config()
    mc = mc.model_copy(update={"export": mc.export.model_copy(update={"writer": "builtin"})})
    g = DreamControlGenerator(TaskloopConfig(), mc, backend=be, out_dir=tmp_path / "motions", run_tag="t", hosts={},
                              tracker=PoseTracker.controller_default())  # fmt: skip
    return g, be


def test_vocab_has_the_new_kinds():
    assert "ground_reach" in MOTION_KINDS and "rise" in MOTION_KINDS


def _tilted(R, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R


TIP = (0.1953, 0.0486, 0.028)  # the grasp planner's measured pinch centre (right hand, wrist frame)


def test_plan_reaches_the_grasp_with_the_planned_wrist_orientation_and_stays_balanced():
    m = demo_dc_clip()
    g = load_motion_config().ground_reach
    p0, R0 = planted_pose(m, "right", tip=TIP)
    R = _tilted(R0, 10.0)
    goal = p0 + [0.03, -0.02, -0.04]
    plan = plan_ground_clip(m, goal, "right", R, g, tip=TIP)
    assert plan.ok, plan.reasons
    assert plan.report["tip_in_wrist_m"] == list(TIP)
    p, Rw = palm_pose_rb(plan.motion, plan.contact_frame, "right", tip=TIP)
    assert np.linalg.norm(p - goal) < g.ik_tol_m
    assert np.degrees(np.arccos(np.clip((np.trace(R.T @ Rw) - 1) / 2, -1, 1))) < g.rot_tol_deg
    assert plan.report["min_com_margin_m"] >= 0.02 and plan.report["max_foot_error_m"] < 1e-3
    # the grasp is held still for the hold window (the fingers close there)
    palms = np.array([palm_pose_rb(plan.motion, k, "right", tip=TIP)[0] for k in range(plan.contact_frame, plan.hold_end + 1)])
    assert np.linalg.norm(palms - goal, axis=1).max() < g.ik_tol_m


def test_plan_refuses_a_grasp_the_arm_cannot_reach_and_says_by_how_much():
    m = demo_dc_clip()
    g = load_motion_config().ground_reach
    p0, R0 = planted_pose(m, "right")
    plan = plan_ground_clip(m, p0 + [0.0, 0.0, -0.4], "right", R0, g)          # 0.4 m lower: below the crouched arm's reach
    assert not plan.ok and "cannot reach the grasp" in plan.reasons[0] and plan.report["ik_static_residual_m"] > g.ik_tol_m
    assert plan.report["ik_starts_converged"] == 0
    capped = plan_ground_clip(m, p0 + [0.0, 0.0, -0.4], "right", R0, g.model_copy(update={"max_ik_correction_m": 0.10}))
    assert not capped.ok and any("max_ik_correction_m" in r for r in capped.reasons)


def test_plan_comes_in_straight_along_the_fingers_over_the_standoff():
    m = demo_dc_clip()
    g = load_motion_config().ground_reach
    p0, R0 = planted_pose(m, "right", tip=TIP)
    goal = p0 + [0.03, -0.02, -0.04]
    plan = plan_ground_clip(m, goal, "right", R0, g, tip=TIP, approach_m=0.06)
    assert plan.ok, plan.reasons
    c0, c1 = plan.report["pregrasp_frame"], plan.contact_frame
    assert c1 > c0 and plan.report["approach_m"] == 0.06
    pts = np.array([palm_pose_rb(plan.motion, k, "right", tip=TIP)[0] for k in range(c0, c1 + 1)])
    along = (pts - goal) @ R0[:, 0]                                          # position along the fingers (wrist x)
    off = np.linalg.norm((pts - goal) - np.outer(along, R0[:, 0]), axis=1)   # distance from the approach line
    assert abs(along[0] + 0.06) < g.ik_tol_m and abs(along[-1]) < g.ik_tol_m and off.max() < g.ik_tol_m
    assert np.all(np.diff(along) > -1e-4)                                    # only ever toward the grasp
    for k in range(c0, c1 + 1):                                              # the planned wrist orientation throughout
        Rw = palm_pose_rb(plan.motion, k, "right", tip=TIP)[1]
        assert np.degrees(np.arccos(np.clip((np.trace(R0.T @ Rw) - 1) / 2, -1, 1))) < g.rot_tol_deg
    direct = plan_ground_clip(m, goal, "right", R0, g, tip=TIP, approach_m=0.0)
    assert direct.ok and direct.contact_frame == direct.report["pregrasp_frame"]


def test_plan_refuses_a_right_clip_for_the_left_hand_and_plans_its_mirror():
    m = demo_dc_clip()
    g = load_motion_config().ground_reach
    p0, R0 = planted_pose(m, "right")
    plan = plan_ground_clip(m, p0, "left", R0, g)
    assert not plan.ok and "left hand" in plan.reasons[0]
    ml = mirror_clip(m)
    pl, Rl = planted_pose(ml, "left")
    assert abs(pl[1] + p0[1]) < 1e-3 and abs(pl[0] - p0[0]) < 1e-3   # the y-mirror of the right hand's palm
    plan = plan_ground_clip(ml, pl + [0.02, 0.0, -0.02], "left", Rl, g)
    assert plan.ok, plan.reasons


def test_side_pinch_rotation_matches_the_grasp_planner():
    R = wrist_rotation_rb("side", -np.pi / 2, 0.0)          # what taskloop.grasp_plan returns for a box straight ahead
    assert np.allclose(R, [[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    aim, notes = dc_aim_rb((0.45, -0.12, 0.03), "right", R, load_motion_config().ground_reach, tip=TIP)
    assert aim[2] == 0.25 and "raised" in notes[0]          # API-1's gate; the arm IK has to cover the rest


def test_rise_starts_at_the_measured_pose_and_ends_standing():
    m = demo_dc_clip()
    plan = plan_ground_clip(m, *planted_pose(m, "right")[:1], "right", planted_pose(m, "right")[1], load_motion_config().ground_reach)
    meas = np.asarray(plan.motion.q[plan.hold_end], float).copy()
    meas[25] += 0.05  # elbow tracked 0.05 rad off
    r, rep = rise_part(plan, meas)
    assert np.allclose(r.q[0], meas, atol=1e-5) and rep["start_dev_rad"] == 0.05
    assert np.allclose(r.q[-1], plan.motion.q[-1]) and rep["leg_error_m"] < 1e-3
    assert reach_part(plan).num_frames == plan.hold_end + 1


def test_feasibility_limits():
    mc = load_motion_config()
    ok = DCMotionSpec(text="x", kind="ground_reach", target_rb=(0.35, -0.15, mc.ground_reach.min_grasp_z_m + 0.02), hand="right")
    g = mc.ground_reach
    ok = ok.model_copy(update={"target_rb": ((g.min_forward_m + g.max_forward_m) / 2, -(g.min_lateral_m + g.max_lateral_m) / 2,
                                             g.min_grasp_z_m + 0.02)})  # fmt: skip
    assert ground_reach_limits(ok, mc) == []
    floor = ok.model_copy(update={"target_rb": (ok.target_rb[0], ok.target_rb[1], 0.05)})
    assert "min_grasp_z_m" in ground_reach_limits(floor, mc)[0] and "needs a support" in ground_reach_limits(floor, mc)[0]
    wrong_side = ok.model_copy(update={"target_rb": (ok.target_rb[0], -ok.target_rb[1], ok.target_rb[2])})
    assert "use the other hand" in ground_reach_limits(wrong_side, mc)[0]
    assert ground_reach_limits(wrong_side.model_copy(update={"hand": "left"}), mc) == []   # the left hand's mirror


def test_ground_spec_fields_carry_the_planned_pinch_point_and_wrist():
    from types import SimpleNamespace

    from agentic_humanoids.taskloop.motion.ground import ground_spec_fields

    R = wrist_rotation_rb("side", -np.pi / 2, 0.0)
    gp = np.array([0.45, -0.12, 0.33])
    plan = SimpleNamespace(grasp_point_rb=tuple(gp), hand="right", approach="side", palm_yaw_rad=-np.pi / 2, approach_yaw_rad=0.0,
                           standoff_m=0.08, grasp_type="pinch", wrist_pos_rb=tuple(gp - R @ np.array(TIP)), wrist_rot_rb=R.tolist())  # fmt: skip
    spec = DCMotionSpec(text="x", kind="ground_reach", **ground_spec_fields(plan))
    assert np.allclose(spec.grasp_tip_m, TIP, atol=1e-5) and np.allclose(spec.wrist_rot_rb, R) and spec.standoff_m == 0.08
    assert spec.target_rb == tuple(gp) and spec.hand == "right" and spec.grasp_type == "pinch"


def test_generator_ground_reach_then_rise(tmp_path):
    g, be = _gen(tmp_path)
    p0, R0 = planted_pose(demo_dc_clip(), "right", tip=TIP)
    goal = tuple(float(v) for v in p0 + [0.02, 0.0, -0.03])
    spec = DCMotionSpec(text="pick up the box from the floor", kind="ground_reach", target_rb=goal, hand="right",
                        wrist_rot_rb=tuple(tuple(float(x) for x in row) for row in R0), grasp_tip_m=TIP)  # fmt: skip
    r = asyncio.run(g.generate(spec))
    assert r.ok, r.checks.messages
    req = be.requests[0]
    assert req.skill_id == "pick_ground" and req.options["variant"] == "approach"
    assert (r.npz_path and (tmp_path / "motions" / r.motion_id / "ground_full.npz").exists())
    # the executor would now hold the reach's last frame; the robot measures a slightly different crouch
    import json

    meta = json.loads(open(r.meta_path).read())
    g.tracker.hold(meta["final_q_mj"], meta["final_root_quat"], r.motion_id)
    meas = np.asarray(meta["final_q_mj"]) + 0.01
    rise = asyncio.run(g.generate(DCMotionSpec(text="stand up holding the box", kind="rise", hand="right",
                                               start_q_mj=tuple(float(x) for x in meas))))  # fmt: skip
    assert rise.ok, rise.checks.messages
    rmeta = json.loads(open(rise.meta_path).read())
    meas[13:15] = 0.0                                                       # waist roll / pitch: 0 in every reference
    assert np.allclose(rmeta["start_q_mj"], meas, atol=1e-5)               # starts at the measured crouch
    assert g.tracker.held.source.startswith("measured crouch")
    assert "min_com_margin_with_payload_m" in rmeta["rise"]


def test_generator_left_hand_requests_the_mirrored_aim(tmp_path):
    g, be = _gen(tmp_path)
    pl, Rl = planted_pose(mirror_clip(demo_dc_clip()), "left")
    spec = DCMotionSpec(text="x", kind="ground_reach", target_rb=tuple(float(v) for v in pl), hand="left",
                        wrist_rot_rb=tuple(tuple(float(x) for x in row) for row in Rl))  # fmt: skip
    r = asyncio.run(g.generate(spec))
    assert r.ok, r.checks.messages
    req = be.requests[0]
    assert req.end_effector == "right_rubber_hand"                         # DreamControl generates the right hand ...
    import json

    meta = json.loads(open(r.meta_path).read())
    assert meta["mirrored"] and np.isclose(meta["dc_aim_rb"][1], -meta["aim_rb"][1])   # ... at the mirrored aim


def test_generator_refuses_rise_without_reach(tmp_path):
    g, _ = _gen(tmp_path)
    r = asyncio.run(g.generate(DCMotionSpec(text="x", kind="rise")))
    assert not r.ok and "no ground_reach clip" in r.checks.messages[0]


def test_plan_refuses_a_clip_whose_planted_feet_move():
    m = demo_dc_clip()
    g = load_motion_config().ground_reach
    p0, R0 = planted_pose(m, "right")
    plan = plan_ground_clip(m, p0, "right", R0, g.model_copy(update={"max_foot_error_m": 1e-9}))  # nothing is that exact
    assert not plan.ok and any(r.startswith("planting: the feet move") for r in plan.reasons)


_TOY = """<mujoco><worldbody><geom name="floor" type="plane" size="2 2 .1"/>
  <body name="pelvis" pos="0 0 0.6"><freejoint name="floating_base_joint"/><geom type="box" size=".1 .1 .05"/>
    <body name="left_knee_link" pos="0 0 -.2"><joint name="left_knee_joint" axis="0 1 0"/>
      <geom type="capsule" size=".03" fromto="0 0 0 0 0 -.2"/></body></body>
  <body name="box" pos="0 0 0.6"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
</worldbody></mujoco>"""


def test_kincheck_reports_floor_and_object_contacts_and_parks_objects_by_joint_id():
    mujoco = pytest.importorskip("mujoco")
    from agentic_humanoids.taskloop.motion.kincheck import kinematic_contacts

    rp = np.array([[0.0, 0.0, 0.6], [0.0, 0.0, 0.3]])       # frame 1: the knee capsule goes 0.13 m into the floor
    rq = np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))
    q = np.zeros((2, 1))
    model = mujoco.MjModel.from_xml_string(_TOY)
    r = kinematic_contacts(model, q, rp, rq, joint_names=["left_knee_joint"])
    assert r["floor"]["frames"] == 1 and r["floor"]["bodies"] == ["left_knee_link"] and r["floor"]["max_penetration_m"] > 0.1
    assert r["objects"]["frames"] >= 1                         # the unnamed box sits inside the pelvis
    box_joint = next(i for i in range(model.njnt) if model.joint(i).name == "")
    r = kinematic_contacts(mujoco.MjModel.from_xml_string(_TOY), q, rp, rq, joint_names=["left_knee_joint"],
                           park={box_joint: [5.0, 5.0, 0.5, 1.0, 0.0, 0.0, 0.0]})  # fmt: skip
    assert r["objects"]["frames"] == 0 and r["floor"]["frames"] == 1


class _FakeCollision:
    """Stands in for kincheck.ArmCollision: ``rule(q (N, 29), hand) -> depth (N,)``."""

    def __init__(self, rule):
        self.rule, self.calls = rule, 0

    def depth(self, q, root_pos, root_quat, hand):
        self.calls += 1
        d = np.asarray(self.rule(np.atleast_2d(np.asarray(q, float)), hand), float)
        k = int(d.argmax())
        return d, (("thigh", f"{hand}_arm", round(float(d[k]), 4), k) if d[k] > 0 else None)


def test_plan_with_a_clear_collision_model_keeps_dreamcontrols_arm_paths():
    m = demo_dc_clip()
    g = load_motion_config().ground_reach
    p0, R0 = planted_pose(m, "right")
    col = _FakeCollision(lambda q, hand: np.zeros(len(q)))
    plan = plan_ground_clip(m, p0 + [0.02, 0.0, -0.03], "right", R0, g, collision=col)
    ac = plan.report["arm_collision"]
    assert plan.ok and col.calls > 0
    assert (ac["way_in"], ac["way_out"], ac["at_grasp_m"], plan.report["off_arm_collision"]["path"]) == ("offset", "offset", 0.0, "dreamcontrol")
    unchecked = plan_ground_clip(m, p0 + [0.02, 0.0, -0.03], "right", R0, g)
    assert unchecked.ok and unchecked.report["arm_collision"].startswith("not checked")
    assert np.allclose(unchecked.motion.q, plan.motion.q)      # a clear model changes nothing


def test_plan_refuses_an_arm_inside_the_body_and_names_where():
    m = demo_dc_clip()
    g = load_motion_config().ground_reach
    p0, R0 = planted_pose(m, "right")
    plan = plan_ground_clip(m, p0 + [0.02, 0.0, -0.03], "right", R0, g, collision=_FakeCollision(lambda q, hand: np.full(len(q), 0.03)))
    why = [r for r in plan.reasons if r.startswith("self-collision")]
    assert not plan.ok and len(why) == 4                         # at the grasp, way in, way out, the other arm
    assert "30 mm inside the body at the grasp" in why[0] and "limit 5 mm" in why[0] and "the left arm" in why[3]


def test_plan_takes_another_way_in_and_a_rest_shape_for_the_other_arm_when_the_first_ones_collide():
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    m = demo_dc_clip()
    g = load_motion_config().ground_reach
    p0, R0 = planted_pose(m, "right")
    free = plan_ground_clip(m, p0 + [0.02, 0.0, -0.03], "right", R0, g)
    ri, li = ArmChain("right", np.zeros(3)).arm_idx, ArmChain("left", np.zeros(3)).arm_idx
    c = free.report["pregrasp_frame"]
    offset_in = np.asarray(free.motion.q, float)[c // 2, ri]     # the plain way in, half way down
    roll0 = float(np.asarray(free.motion.q, float)[:, li[1]].max())

    def rule(q, hand):
        if hand == "right":                                      # 'collides' exactly on the plain way in
            return 0.02 * (np.abs(q[:, ri] - offset_in).max(axis=1) < 1e-6)
        return 0.02 * (q[:, li[1]].max() < roll0 + 0.2) * np.ones(len(q))   # the left elbow must move out 0.2 rad

    plan = plan_ground_clip(m, p0 + [0.02, 0.0, -0.03], "right", R0, g, collision=_FakeCollision(rule))
    ac, oc = plan.report["arm_collision"], plan.report["off_arm_collision"]
    assert plan.ok, plan.reasons
    assert ac["way_in"] == "blend@1" and ac["way_in_m"] == 0.0 and ac["way_out"] == "offset"
    assert oc["dreamcontrol_m"] == 0.02 and oc["path"] == "rest(roll 0.3, pitch 0)" and oc["rest_m"] == 0.0
    assert plan.report["ik_residual_m"] <= g.ik_tol_m            # the grasp itself is untouched


def test_arm_collision_measures_only_the_arm_against_the_rest_of_the_robot():
    mujoco = pytest.importorskip("mujoco")
    from agentic_humanoids.taskloop.motion.kincheck import ArmCollision

    xml = """<mujoco><worldbody><body name="pelvis" pos="0 0 1"><freejoint name="floating_base_joint"/>
      <geom type="box" size=".1 .1 .2"/>
      <body name="left_knee_link" pos=".3 0 -.1"><joint name="left_knee_joint" axis="0 1 0"/>
        <geom type="capsule" size=".04" fromto="0 -.3 0 0 .3 0"/></body>
      <body name="right_shoulder_pitch_link" pos="0 -.2 .15"><joint name="right_shoulder_pitch_joint" axis="0 1 0"/>
        <geom type="capsule" size=".03" fromto="0 0 0 0 0 -.4"/>
        <body name="right_elbow_link" pos="0 0 -.2"><geom type="sphere" size=".05"/></body></body></body>
      <body name="box" pos=".3 -.2 .9"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
    </worldbody></mujoco>"""
    col = ArmCollision(mujoco.MjModel.from_xml_string(xml), ["right_shoulder_pitch_joint"])
    rp, rq = np.tile([0.0, 0.0, 1.0], (3, 1)), np.tile([1.0, 0.0, 0.0, 0.0], (3, 1))
    d, worst = col.depth(np.array([[0.0], [-0.9], [0.9]]), rp, rq, "right")
    assert d[0] == 0.0 and d[2] == 0.0 and 0.03 < d[1] < 0.07    # only the forward swing reaches the 'knee'; the box
    assert worst[:2] == ("left_knee_link", "right_shoulder_pitch_link") and worst[3] == 1   # (a world object) is parked
