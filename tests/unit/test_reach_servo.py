"""Reach servo: the robot tool's FK agrees with the package's, and a correction cancels a known tool error."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def _rs():
    spec = importlib.util.spec_from_file_location("rs_test", REPO / "scripts/real/robot/reach_servo.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_robot_fk_matches_package_fk_up_to_a_constant_frame():
    from agentic_humanoids.real.capture import dc_stance_q29, pelvis_pose_from_state
    from agentic_humanoids.real.touch_eval import arm_points

    rs = _rs()
    tw = np.array([0.1315, -0.003, 0.0])
    rng = np.random.default_rng(1)
    q0 = dc_stance_q29()
    base = None
    for _ in range(5):  # same legs and pelvis attitude, different arms: differences must agree exactly
        q = q0.copy()
        q[22:29] += rng.normal(0, 0.2, 7)
        p_robot = rs.tool_in_feet(q, [0.999, 0.0, 0.04, 0.0], "right", tw)[0]
        pose, _ = pelvis_pose_from_state(q, [0.999, 0.0, 0.04, 0.0])
        p_pkg = arm_points(q[None], np.asarray(pose.pos)[None], np.asarray(pose.quat)[None], "right", tw[None],
                           np.zeros((1, 3)))["tool"][0, 0]
        d = p_robot - p_pkg
        base = d if base is None else base
        assert np.allclose(d, base, atol=1e-6)


def test_correction_cancels_a_tool_error():
    rs = _rs()
    from agentic_humanoids.real.capture import dc_stance_q29
    from agentic_humanoids.schemas.g1 import IL_FROM_MJ, MJ_FROM_IL

    n = 60
    q = np.tile(dc_stance_q29(), (n, 1))
    q[:, 22], q[:, 25] = -0.6, 0.6  # right arm forward
    jp = q[:, IL_FROM_MJ].astype(np.float32)
    bq = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1, 1))
    spec = {"side": "right", "tool_wrist": [0.1315, -0.003, 0.0], "arm_mj": list(range(22, 29)),
            "mj_from_il": [int(i) for i in MJ_FROM_IL], "checkpoints": [{"measure": [10, 20], "apply_from": 20}],
            "latency_s": 0.0,
            "dls_lambda": 0.01, "rot_weight_m": 0.1, "gain": 1.0, "max_correction_m": 0.08, "max_plausible_m": 0.15,
            "min_correction_m": 0.003, "min_samples": 3, "lead_frames": 0, "ramp_frames": 5, "fade_out": [55, 60]}
    ctx = rs.prepare({"joint_pos": jp, "joint_vel": np.zeros_like(jp), "body_quat": bq}, spec, stride=5)
    # the "robot" is 3 cm short and 1 cm low: its shoulder is a bit off; measure that through the same FK
    q_meas = q[0].copy()
    q_meas[22] += 0.05
    err = rs.tool_in_feet(q_meas, [1.0, 0, 0, 0], "right", spec["tool_wrist"])[0] - ctx["ref_tool"][15]
    sent = {}

    class Sock:
        def send(self, m):
            sent["m"] = m

    class Low:
        def since(self, t0):
            return [(t0 + 0.1 + 0.02 * i, list(q_meas), [1.0, 0, 0, 0]) for i in range(10)]

    import time

    t_send = time.time() - 10 / 50.0  # measurement window [10, 20) is now
    log = rs.run(Sock(), lambda f, topic: f, ctx, t_send, Low(), None)
    assert log["sent"], log
    assert np.allclose(log["checkpoints"][0]["error_m"], err, atol=2e-3)
    f = sent["m"]
    k = 40 - f["frame_index"][0]  # a frame after the ramp, before the fade: the commanded tool moved by -err
    q_new = f["joint_pos"][k][MJ_FROM_IL].astype(float)
    moved = rs.tool_in_feet(q_new, [1.0, 0, 0, 0], "right", spec["tool_wrist"])[0] - rs.tool_in_feet(q[40], [1.0, 0, 0, 0], "right", spec["tool_wrist"])[0]
    assert np.allclose(moved, log["correction_m"], atol=2e-3)
    assert np.allclose(log["correction_m"], -err, atol=2e-3)
    assert f["frame_index"][-1] == n  # one extra hold frame: the merger keeps the playback position
    assert f["joint_pos"].shape[0] == len(f["frame_index"])


def test_servo_spec_finds_the_hold(tmp_path):
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.reach_servo import servo_spec
    from agentic_humanoids.real.capture import dc_stance_q29
    from agentic_humanoids.schemas.g1 import IL_FROM_MJ

    cfg = load_real_config(overrides={"executor": {"servo": {"enabled": True}}})
    n = 300
    q = np.tile(dc_stance_q29(), (n, 1))
    q[:100, 22] = np.linspace(0, -0.6, 100)   # reach out
    q[100:180, 22] = -0.6                     # hold 1.6 s at the standoff point
    q[180:230, 22] = np.linspace(-0.6, -0.8, 50)  # straight approach
    q[230:, 22] = -0.8
    arr = {"joint_pos": q[:, IL_FROM_MJ], "body_quat_w": np.tile([1.0, 0, 0, 0], (n, 14, 1))}
    s = servo_spec(arr, 230, cfg, "right")
    assert s["enabled"], s["reason"]
    (cp,) = s["checkpoints"]
    assert cp["hold"][0] <= 100 and 178 <= cp["hold"][1] <= 181
    assert cp["measure"][0] == cp["hold"][0] + 20 and cp["apply_from"] == cp["measure"][1]
    two = servo_spec(arr, 230, cfg, "right", holds=[(100, 180, 1), (185, 330, 2)])
    assert len(two["checkpoints"]) == 3 and two["checkpoints"][2]["measure"][0] == 185 + 20 + 55
    json.dumps(two)


def test_second_checkpoint_adds_to_the_first():
    """The arm followed only part of the first correction: the second measures the rest and the total grows."""
    rs = _rs()
    from agentic_humanoids.real.capture import dc_stance_q29
    from agentic_humanoids.schemas.g1 import IL_FROM_MJ, MJ_FROM_IL
    import time

    n = 120
    q = np.tile(dc_stance_q29(), (n, 1))
    q[:, 22], q[:, 25] = -0.6, 0.6
    jp = q[:, IL_FROM_MJ].astype(np.float32)
    bq = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1, 1))
    spec = {"side": "right", "tool_wrist": [0.1315, -0.003, 0.0], "arm_mj": list(range(22, 29)),
            "mj_from_il": [int(i) for i in MJ_FROM_IL], "latency_s": 0.0,
            "checkpoints": [{"measure": [5, 10], "apply_from": 10}, {"measure": [20, 25], "apply_from": 25}],
            "dls_lambda": 0.01, "rot_weight_m": 0.1, "gain": 1.0, "max_correction_m": 0.08, "max_plausible_m": 0.15,
            "min_correction_m": 0.003, "min_samples": 2, "lead_frames": 0, "ramp_frames": 2, "fade_out": [115, 120]}
    ctx = rs.prepare({"joint_pos": jp, "joint_vel": np.zeros_like(jp), "body_quat": bq}, spec, stride=5)
    tw = spec["tool_wrist"]
    q1 = q[0].copy(); q1[22] += 0.08          # first window: 0.08 rad off
    q2 = q[0].copy(); q2[22] += 0.03          # second window: the arm went only part of the way back
    e1 = rs.tool_in_feet(q1, [1.0, 0, 0, 0], "right", tw)[0] - ctx["ref_tool"][7]
    e2 = rs.tool_in_feet(q2, [1.0, 0, 0, 0], "right", tw)[0] - ctx["ref_tool"][22]
    t_send = time.time()

    class Low:
        def since(self, t0):
            return [(t_send + f / 50.0, list(q1 if f < 15 else q2), [1.0, 0, 0, 0]) for f in range(0, 26)]

    sent = []

    class Sock:
        def send(self, m):
            sent.append(m)

    log = rs.run(Sock(), lambda f, topic: f, ctx, t_send, Low(), None)
    c1, c2 = (np.asarray(c["total_correction_m"]) for c in log["checkpoints"])
    dry = rs.run(Sock(), lambda f, topic: f, {**ctx, "spec": {**spec, "measure_only": True}}, t_send, Low(), None)
    assert not dry["sent"] and len(sent) == 2 and all(c["reason"] == "measure only" and "error_m" in c for c in dry["checkpoints"])
    assert np.allclose(c1, -e1, atol=2e-3) and np.allclose(c2, -e1 - e2, atol=2e-3)
    assert len(sent) == 2 and sent[1]["frame_index"][-1] == n + 1
