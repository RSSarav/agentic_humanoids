"""Unit test (CPU): the tracking readout records the cap contact sensor (sim.cap_contact) as telemetry keys.

Fake Isaac objects (CPU tensors) stand in for SONIC's motion command / robot / button handle.
Run: .envs/sonic/bin/python -m pytest tests/unit/test_tracking_cap_contact.py -q
"""

from types import SimpleNamespace

import numpy as np
import pytest

from agentic_humanoids.sim.cap_contact import CapContact, contact_arrays
from agentic_humanoids.sim.dex3_hulls import HAND_LINKS
from agentic_humanoids.tracking import telemetry as T

BODIES = ["pelvis"] + [f"b{i}" for i in range(11)] + ["left_wrist_yaw_link", "right_wrist_yaw_link"]


def _fake(torch, with_sensor):
    nb = 14
    mc = SimpleNamespace(
        robot_joint_pos=torch.zeros(1, 29), joint_pos=torch.zeros(1, 29), robot_joint_vel=torch.zeros(1, 29),
        body_pos_w=torch.ones(1, nb, 3), robot_body_pos_w=torch.ones(1, nb, 3),
        body_quat_w=torch.tensor([1.0, 0, 0, 0]).repeat(1, nb, 1), robot_body_quat_w=torch.tensor([1.0, 0, 0, 0]).repeat(1, nb, 1),
        motion_start_time_steps=torch.tensor([0]), time_steps=torch.tensor([3]))
    robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[0.0, 0.0, 0.76]]), root_quat_w=torch.tensor([[1.0, 0, 0, 0]]),
                                                 root_lin_vel_w=torch.zeros(1, 3), root_ang_vel_w=torch.zeros(1, 3)))
    art = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[0.007]]), joint_vel=torch.tensor([[0.0]]),
                                               root_pos_w=torch.tensor([[0.6, -0.2, 1.0]]), root_quat_w=torch.tensor([[1.0, 0, 0, 0]])))
    c = CapContact(hand_push_n=2.1, total_push_n=2.1, total_force_n=2.2, hand_body_push_n={"right_wrist_yaw_link": 2.1},
                   link_force_n={"right_hand_index_1_link": 2.2}, source="sensor")
    button = SimpleNamespace(art=art, joint_idx=0, has_contact_sensor=with_sensor,
                             cap_contact_arrays=lambda ids: contact_arrays([c for _ in ids]))
    return mc, robot, button


def test_snapshot_and_telemetry_carry_cap_contact_keys(tmp_path):
    torch = pytest.importorskip("torch")
    from agentic_humanoids.tracking.readout import StateReader

    mc, robot, button = _fake(torch, True)
    s = StateReader(mc, robot, None, np.zeros(3), np.arange(29), BODIES, button=button).snapshot()
    assert s["cap_hand_force_n"].tolist() == [0.0, 2.1] and s["cap_total_force_n"] == pytest.approx(2.2)
    assert s["cap_link_force_n"].shape == (18,) and s["cap_link_force_n"][HAND_LINKS.index("right_hand_index_1_link")] == 2.2
    tel = T.Telemetry(body_names=BODIES, segments=[])
    for i in range(3):
        tel.append(T.empty_row(14, time_s=0.02 * (i + 1), button_travel=s["button_travel"],
                               **{k: s[k] for k in s if k.startswith("cap_")}))
    a = tel.arrays()
    assert a["cap_link_force_n"].shape == (3, 18) and a["cap_hand_force_n"].shape == (3, 2)
    mc, robot, button = _fake(torch, False)
    s0 = StateReader(mc, robot, None, np.zeros(3), np.arange(29), BODIES, button=button).snapshot()
    assert "cap_hand_force_n" not in s0 and "button_travel" in s0  # no sensor: keys absent (backward compatible)
