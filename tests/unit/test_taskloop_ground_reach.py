"""Task-loop ground reach / rise (src/agentic_humanoids/taskloop/motion/ground.py and the generator's ground_reach /
rise kinds) with a synthetic crouch clip standing in for DreamControl's pick_ground (no GPU, no network).

    PYTHONPATH=src .envs/sonic/bin/python -m pytest -q tests/unit/test_taskloop_ground_reach.py
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np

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


def test_plan_refuses_a_grasp_beyond_the_ik_correction_limit():
    m = demo_dc_clip()
    g = load_motion_config().ground_reach
    p0, R0 = planted_pose(m, "right")
    plan = plan_ground_clip(m, p0 + [0.0, 0.0, -0.4], "right", R0, g)
    assert not plan.ok and any("max_ik_correction_m" in r for r in plan.reasons)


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
    assert ground_reach_limits(ok, mc) == []
    floor = ok.model_copy(update={"target_rb": (0.35, -0.15, 0.05)})
    assert "needs a table" in ground_reach_limits(floor, mc)[0]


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
