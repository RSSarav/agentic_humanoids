"""Inspire hand in the sim (pure parts): register mapping, mimic targets, URDF graft, simulated hand API."""

import numpy as np

from agentic_humanoids.sim.inspire_hand import (
    InspireHandConfig,
    all_joint_names,
    closure_registers,
    full_targets,
    graft_inspire,
    inspire_frames,
    radians_to_registers,
    registers_to_radians,
)
from agentic_humanoids.sim.inspire_sim_hand import KinematicInspirePlant, SimInspireHand

C = InspireHandConfig.from_yaml()


def test_register_mapping_round_trips_and_has_the_real_hand_conventions():
    q_open = registers_to_radians([1000] * 6, C)
    assert np.allclose(q_open, 0.0)  # 1000 = open = lower limit
    assert registers_to_radians([0] * 6, C)[5] == C.actuated["thumb_rot"].upper  # thumb_rot 0 = opposed
    for r in ([0] * 6, [1000] * 6, [123, 456, 789, 10, 999, 500]):
        assert radians_to_registers(registers_to_radians(r, C), C) == r


def test_mimic_targets_follow_their_parents():
    t = dict(zip(all_joint_names("right", C), full_targets(registers_to_radians([0, 0, 0, 0, 0, 0], C), C)))
    assert np.isclose(t["right_index_2_joint"], 1.0843 * t["right_index_1_joint"])
    assert np.isclose(t["right_thumb_4_joint"], 0.9487 * 0.8024 * t["right_thumb_2_joint"])


def test_closure_spans_the_real_open_and_closed_presets():
    assert closure_registers(0.0, C).tolist() == C.open_registers
    assert closure_registers(1.0, C).tolist() == C.close_registers


def test_graft_replaces_the_hand_and_keeps_the_body():
    sonic = ('<robot name="g1"><link name="right_elbow_link"/><link name="right_wrist_yaw_link"><inertial><mass value="0.0846"/>'
             '</inertial></link><link name="right_hand_palm_link"/><link name="right_hand_thumb_0_link"/>'
             '<joint name="right_wrist_yaw_joint" type="revolute"><parent link="right_elbow_link"/><child link="right_wrist_yaw_link"/></joint>'
             '<joint name="right_hand_palm_joint" type="fixed"><parent link="right_wrist_yaw_link"/><child link="right_hand_palm_link"/></joint>'
             '<joint name="right_hand_thumb_0_joint" type="fixed"><parent link="right_hand_palm_link"/><child link="right_hand_thumb_0_link"/></joint>'
             '</robot>')
    ins = ('<robot><link name="right_wrist_yaw_link"/><link name="right_base_link"><visual><geometry><mesh filename="meshes/right_base_link.STL"/>'
           '</geometry></visual></link><link name="right_index_1"/><link name="right_index_2"/>'
           '<joint name="right_base_joint" type="fixed"><parent link="right_wrist_yaw_link"/><child link="right_base_link"/></joint>'
           '<joint name="right_index_1_joint" type="revolute"><parent link="right_base_link"/><child link="right_index_1"/></joint>'
           '<joint name="right_index_2_joint" type="revolute"><parent link="right_index_1"/><child link="right_index_2"/>'
           '<mimic joint="right_index_1_joint" multiplier="1.0843" offset="0"/></joint></robot>')
    text, rep = graft_inspire(sonic, ins, C, inspire_mesh_dir="/m")
    assert rep["removed_links"] == 2 and rep["added_links"] == 3 and rep["added_revolute"] == 2
    assert "right_hand_palm_link" not in text and "<mimic" not in text and "right_wrist_yaw_joint" in text
    assert "/m/right_base_link.STL" in text and rep["wrist_mass_kg"]["right"] == 0.0846


def test_sim_hand_runs_the_real_contact_stop_unchanged():
    from agentic_humanoids.real.gripper import DEFAULTS, InspireHand

    plant = KinematicInspirePlant(C, block={"right": {2: 300, 3: 300, 4: 440}})
    sim = SimInspireHand(plant, "right", C)

    class Stepping:  # the real driver's sleeps become sim steps
        def read(self, addr, n):
            sim.step(0.02)
            return sim.read(addr, n)

        def write(self, addr, values):
            sim.write(addr, values)

    hand = InspireHand(Stepping(), dict(DEFAULTS, timeout_s=1.0, contact_poll_s=0.001))
    hand.set_width(0.0)
    hand.wait(0.0, timeout_s=1.0)
    assert set(hand.contact) <= {2, 3, 4} and len(hand.contact) >= 1
    assert sim.read("angle_act")[3] == 300  # the index stopped on the object


def test_frames_put_the_pocket_at_the_inspire_palm():
    f = inspire_frames(C)
    assert 0.11 < f["pocket_x_m"] < 0.13 and f["reach_open_m"] > f["reach_closed_m"] > f["pocket_x_m"]
