"""CPU tests of the physics finger grasp (wave 6): Dex3 URDF variant, finger poses, SONIC cfg restriction, the
FingerGrasp state machine, grasp-mode selection / disclosure and the penetration measures."""

from __future__ import annotations

from types import SimpleNamespace as N

import numpy as np
import pytest

from agentic_humanoids.frames import Pose
from agentic_humanoids.orchestrator.pick.execute import GRASP_MODE, GRASP_MODE_PHYSICS, grasp_mode_text
from agentic_humanoids.orchestrator.pick.runtime import resolve_grasp_mode
from agentic_humanoids.sim.dex3_hand import (
    BODY_JOINTS_IL,
    SONIC_HAND_ORDER,
    Dex3HandConfig,
    finger_joint_names,
    hand_pose,
    restrict_joint_terms,
    unfix_finger_joints,
)
from agentic_humanoids.sim.finger_grasp import FingerGrasp
from agentic_humanoids.sim.grasp import GraspConfig
from agentic_humanoids.sim.paths import sonic_dir
from agentic_humanoids.sim.penetration import box_corners, hand_penetration, slab_depth, table_slab

CUBE = {"cube": ("box", (0.06, 0.06, 0.06))}


def test_hand_pose_mirrors_left_and_respects_urdf_limits():
    c = Dex3HandConfig.from_yaml()
    r, l = hand_pose(c, "right", 1.0), hand_pose(c, "left", 1.0)
    for n in c.finger_joints:
        rv, lv = r[f"right_hand_{n}_joint"], l[f"left_hand_{n}_joint"]
        assert lv == (rv if n == "thumb_0" else -rv)
    assert all(v == 0.0 for v in hand_pose(c, "right", 0.0).values())
    # right-hand URDF limits (SONIC main.urdf): index/middle [0, 1.571 | 1.745], thumb_1 [-1.047, 0.724], thumb_2 [-1.745, 0]
    lim = {"index_0": (0, 1.5708), "index_1": (0, 1.7453), "middle_0": (0, 1.5708), "middle_1": (0, 1.7453),
           "thumb_0": (-1.0472, 1.0472), "thumb_1": (-1.0472, 0.7243), "thumb_2": (-1.7453, 0)}
    for n, (lo, hi) in lim.items():
        assert lo <= r[f"right_hand_{n}_joint"] <= hi


def test_unfix_finger_joints_on_sonic_urdf():
    src = sonic_dir() / Dex3HandConfig().source_urdf
    if not src.exists():
        pytest.skip("SONIC checkout not present")
    new, names = unfix_finger_joints(src.read_text(), "/meshes")
    assert len(names) == 14 and set(names) == set(SONIC_HAND_ORDER)
    assert "package://" not in new and new.count('type="revolute"') == 29 + 14
    assert 'name="right_hand_palm_joint" type="fixed"' in new


def test_restrict_joint_terms_only_joint_observations():
    obs = N(policy=N(joint_pos=N(func="isaaclab.envs.mdp:joint_pos_rel", params=None), actions=N(func="m:last_action", params={})),
            critic=N(joint_vel=N(func=lambda: 0, params={})), _private=None)
    obs.critic.joint_vel.func.__name__ = "joint_vel_rel"
    done = restrict_joint_terms(obs, BODY_JOINTS_IL, lambda **k: k)
    assert done == ["policy.joint_pos", "critic.joint_vel"]
    assert obs.policy.joint_pos.params["asset_cfg"]["joint_names"] == BODY_JOINTS_IL and obs.policy.actions.params == {}
    assert len(BODY_JOINTS_IL) == 29 and finger_joint_names("right")[0] == "right_hand_thumb_0_joint"


def test_finger_grasp_close_held_lost_open():
    g = FingerGrasp(GraspConfig(grasp_mode="physics"), CUBE, side="right")
    palm = Pose([0.5, 0.0, 0.95])
    cube = {"cube": Pose([0.585, 0.06, 0.95])}
    ev, cmd = g.update(0, True, palm, cube, 0.0)
    assert cmd == "close" and [e.kind for e in ev] == ["close"] and ev[0].grasp_mode == "physics"
    assert g.update(1, True, palm, cube, 0.2)[0] == [] and g.held is None  # below contact_min_n
    assert [e.kind for e in g.update(2, True, palm, cube, 2.0)[0]] == ["held"]
    far = {"cube": Pose([0.585, 0.06, 0.70])}  # dropped out of the hand box
    assert [e.kind for e in g.update(3, True, palm, far, 2.0)[0]] == ["lost"] and g.held is None
    ev, cmd = g.update(4, False, palm, far, 0.0)
    assert cmd == "open" and [e.kind for e in ev] == ["open"]


def test_finger_grasp_left_hand_region_is_mirrored():
    g = FingerGrasp(GraspConfig(grasp_mode="physics"), CUBE, side="left")
    palm = Pose([0.5, 0.0, 0.95])
    g.update(0, True, palm, {"cube": Pose([0.585, -0.06, 0.95])}, 0.0)
    g.update(1, True, palm, {"cube": Pose([0.585, -0.06, 0.95])}, 3.0)
    assert g.held == "cube"
    g2 = FingerGrasp(GraspConfig(grasp_mode="physics"), CUBE, side="left")
    g2.update(0, True, palm, {"cube": Pose([0.585, 0.06, 0.95])}, 3.0)  # back of the left hand
    assert g2.held is None


def test_grasp_mode_selection_and_disclosure():
    assert resolve_grasp_mode(None, N(grasp=N(mode=None)), N(grasp_mode="attach")) == "attach"
    assert resolve_grasp_mode(None, N(grasp=N(mode="physics")), N(grasp_mode="attach")) == "physics"
    assert resolve_grasp_mode("attach", N(grasp=N(mode="physics")), None) == "attach"
    with pytest.raises(ValueError):
        resolve_grasp_mode("weld", None, None)
    assert grasp_mode_text(N(grasp_mode="physics")) == GRASP_MODE_PHYSICS and grasp_mode_text(N()) == GRASP_MODE
    assert "no attachment" in GRASP_MODE_PHYSICS and GraspConfig.from_yaml().grasp_mode in ("attach", "physics")


def test_penetration_measures():
    lo, hi = table_slab([0.85, 0.0], [0.6, 1.0], 0.86, 0.04)
    resting = box_corners([0.7, 0.0, 0.89], [1, 0, 0, 0], [0.06, 0.06, 0.06])
    sunk = box_corners([0.7, 0.0, 0.885], [1, 0, 0, 0], [0.06, 0.06, 0.06])
    assert slab_depth(resting, lo, hi).max() == 0.0
    assert abs(slab_depth(sunk, lo, hi).max() - 0.005) < 1e-9
    below = slab_depth([[0.7, 0.0, 0.70]], lo, hi)  # under the slab: free space, not a penetration
    assert below.tolist() == [0.0]
    d, who = hand_penetration({"w": np.array([[0.0, 0.0, -0.003]])}, ["w"], np.array([[0.7, 0.0, 0.86]]), np.array([[1.0, 0, 0, 0]]), lo, hi)
    assert who == "w" and abs(d - 0.003) < 1e-9
