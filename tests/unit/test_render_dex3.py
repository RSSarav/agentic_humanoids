"""Dex3 hand in the MuJoCo replay model (``configs/render.yaml`` key ``hand``). CPU: compile + FK only, no EGL.

The GPU test at the bottom renders (needs EGL; run it through scripts/remote/clifford/run_job.sh on an idle GPU).
"""
import os

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from agentic_humanoids.render.config import load_config, mjcf_path  # noqa: E402
from agentic_humanoids.render.joints import MJ_JOINT_ORDER  # noqa: E402
from agentic_humanoids.render.scene import (DEX3_LINKS, build_robot_spec, dex3_hand_geoms,  # noqa: E402
                                            fk_body_positions, hand_mode, hand_points)

if not os.path.exists(mjcf_path(load_config())):
    pytest.skip("submodules/ not checked out", allow_module_level=True)


def _model(hand):
    return build_robot_spec(load_config({"hand": hand})).compile()


def test_default_hand_is_dex3_and_rubber_selectable():
    assert hand_mode(load_config()) == "dex3"
    assert hand_mode(load_config({"hand": "rubber"})) == "rubber"
    with pytest.raises(ValueError):
        hand_mode({"hand": "claw"})


@pytest.mark.parametrize("hand", ["dex3", "rubber"])
def test_nq_and_joint_order_unchanged(hand):
    m = _model(hand)
    assert m.nq == 36 and m.nbody == _model("rubber").nbody
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    assert [n for n in names if "floating_base" not in n] == MJ_JOINT_ORDER


def test_dex3_geoms_replace_rubber_hand():
    m = _model("dex3")
    geoms = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom)}
    meshes = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, i) for i in range(m.nmesh)}
    for side in ("left", "right"):
        wrist = m.body(f"{side}_wrist_yaw_link").id
        for short in DEX3_LINKS:
            g = m.geom(f"{side}_hand_{short}_link")
            assert g.bodyid[0] == wrist and g.contype[0] == 0 and g.conaffinity[0] == 0
        assert f"{side}_rubber_hand" not in meshes
    assert m.ngeom == _model("rubber").ngeom - 2 + 16 and len(geoms) >= 16


def test_urdf_offsets_compose_fixed_chain():
    g = {d["link"]: d for d in dex3_hand_geoms("right")}
    assert np.allclose(g["right_hand_palm_link"]["pos"], [0.0415, -0.003, 0.0])
    assert np.allclose(g["right_hand_index_1_link"]["pos"], [0.0415 + 0.0777 + 0.0458, -0.003 - 0.0016, 0.0285])
    assert np.allclose(g["right_hand_middle_1_link"]["pos"][2], -0.0285)
    assert all(np.allclose(d["quat"], [1, 0, 0, 0]) for d in g.values())


@pytest.mark.parametrize("side", ["left", "right"])
def test_fingertip_extreme_matches_isaac_asset(side):
    """Dex3 reaches 0.217 m ahead of the wrist (Isaac collision = visual STLs); the rubber hand 0.1733 m."""
    assert float(hand_points(_model("dex3"), side)[:, 0].max()) == pytest.approx(0.217, abs=5e-4)
    assert float(hand_points(_model("rubber"), side)[:, 0].max()) == pytest.approx(0.1733, abs=5e-4)


def test_fk_bodies_identical_for_both_hands():
    rng = np.random.default_rng(0)
    T = 5
    q = rng.normal(size=(T, 29)) * 0.3
    pos, quat = np.tile([0.1, -0.2, 0.79], (T, 1)), np.tile([1.0, 0, 0, 0], (T, 1))
    names = ["pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link"]
    a = fk_body_positions(q, pos, quat, names, load_config({"hand": "dex3"}))
    b = fk_body_positions(q, pos, quat, names, load_config({"hand": "rubber"}))
    assert np.abs(a - b).max() == 0.0


@pytest.mark.gpu
def test_dex3_render_differs_from_rubber_near_hand():
    from agentic_humanoids.render.scene import Scene
    q = np.zeros(29)
    q[MJ_JOINT_ORDER.index("right_shoulder_pitch_joint")] = -1.4  # arm forward, hand in view
    imgs = {}
    for hand in ("dex3", "rubber"):
        cfg = load_config({"size": [96, 72], "hand": hand,
                           "camera": {"track": False, "distance": 1.2, "azimuth": 90.0, "elevation": -10.0}})
        sc = Scene(cfg, None, ghost=True)
        try:
            assert sc.model.nq == 72 and sc.check_joint_order(0)
            sc.set_robot(0, np.array([0, 0, 0.793]), np.array([1.0, 0, 0, 0]), q)
            sc.set_robot(1, np.array([0, 3.0, 0.793]), np.array([1.0, 0, 0, 0]), q)
            imgs[hand] = sc.render([0.3, -0.2, 1.0]).astype(int)
        finally:
            sc.close()
    assert np.abs(imgs["dex3"] - imgs["rubber"]).sum() > 1000
