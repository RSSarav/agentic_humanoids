"""CPU unit tests for the SMPL converter (issue 148, E6): analytic skeleton fit, SONIC conventions (y-up root in pose_aa,
z-up FK with the pelvis at J0, rest-rotation removal), mirroring, the npz round trip, and (when the GR00T submodule and
joblib are present) the check against SONIC's own paired SMPL sample."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from agentic_humanoids.adapter import smpl_converter as S

REPO = Path(__file__).resolve().parents[2]
SONIC_SAMPLE = REPO / "submodules/GR00T-WholeBodyControl/sample_data/smpl_filtered/walk_forward_amateur_001__A001.pkl"


def _random_pose(T=6, seed=0):
    rng = np.random.default_rng(seed)
    G = np.zeros((T, 22, 3, 3))
    loc = Rotation.from_rotvec(rng.normal(0, 0.3, size=(T * 22, 3))).as_matrix().reshape(T, 22, 3, 3)
    for i in range(22):
        p = S.SMPL_PARENTS_22[i]
        G[:, i] = loc[:, i] if p < 0 else G[:, p] @ loc[:, i]
    return G


def test_fit_recovers_bone_directions_and_root():
    sk = S.demo_skeleton()
    G = _random_pose()
    p = S.fk_global(G, sk)[:, :22] + np.array([0.3, -0.2, 0.9])   # translation must not matter
    Gf = S.fit_global_rotations(p, sk)
    assert np.allclose(Gf[:, 0], G[:, 0], atol=1e-9)              # pelvis: Kabsch over 3 children, exact
    assert np.allclose(Gf[:, 9], G[:, 9], atol=1e-9)              # spine3: neck + both collars
    out = S.fk_global(Gf, sk)
    assert np.allclose(out[:, :22], p - p[:, :1] + sk.J[0], atol=1e-9)   # every body joint position reproduced


def test_sonic_conventions_pose_aa_root_is_y_up_and_fk_matches():
    sk = S.demo_skeleton()
    G = _random_pose(T=4, seed=1)
    tr = S.human_to_sonic_smpl(S.fk_global(G, sk)[:, :22], 30.0, skeleton=sk)
    # SONIC's loader: root_z = Rx(90) * root_y; FK with root_z and the local body rotations == stored smpl_joints
    root_z = Rotation.from_rotvec([np.pi / 2, 0, 0]) * Rotation.from_rotvec(tr["pose_aa"][:, :3].astype(np.float64))
    loc = Rotation.from_rotvec(tr["pose_aa"][:, 3:66].astype(np.float64).reshape(-1, 3)).as_matrix().reshape(4, 21, 3, 3)
    Gr = np.zeros((4, 22, 3, 3))
    Gr[:, 0] = root_z.as_matrix()
    for i in range(1, 22):
        Gr[:, i] = Gr[:, S.SMPL_PARENTS_22[i]] @ loc[:, i - 1]
    assert np.allclose(S.fk_global(Gr, sk), tr["smpl_joints"], atol=1e-4)
    assert np.allclose(tr["smpl_joints"][:, 0], sk.J[0], atol=1e-6)               # pelvis fixed at J0
    assert tr["pose_aa"].shape == (4, 72) and np.all(tr["pose_aa"][:, 66:] == 0)
    assert tr["fit"]["bone_dir_err_deg"]["max"] < 1e-3


def test_root_nobase_is_robot_convention():
    sk = S.demo_skeleton()
    G = np.tile(np.eye(3), (2, 22, 1, 1))
    G[:, 0] = S.rot_z(0.7) @ S._R_BASE           # SMPL body facing yaw 0.7 rad in the z-up world
    tr = S.human_to_sonic_smpl(S.fk_global(G, sk)[:, :22], 20.0, skeleton=sk)
    q = tr["root_quat_z_wxyz"][0].astype(np.float64)
    yaw = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_euler("ZYX")[0]
    assert abs(yaw - 0.7) < 1e-5


def test_hml_to_world_and_mirror():
    p = np.zeros((1, 22, 3))
    p[0, 20] = [0.1, 1.2, 0.4]                    # left wrist: hml x (left) 0.1, up 1.2, forward 0.4
    w = S.hml_to_world(p)
    assert w[0, 20].tolist() == [0.4, 0.1, 1.2]
    m = S.mirror_human_y(w)
    assert m[0, 21].tolist() == [0.4, -0.1, 1.2] and np.all(m[0, 20] == 0)
    assert np.allclose(S.mirror_human_y(m), w)    # involution


def test_track_npz_roundtrip(tmp_path):
    sk = S.demo_skeleton()
    tr = S.human_to_sonic_smpl(S.fk_global(_random_pose(3), sk)[:, :22], 20.0, skeleton=sk)
    back = S.load_smpl_track(S.save_smpl_track(tmp_path / "t.npz", tr, {"sample": "s000"}))
    for k in ("pose_aa", "smpl_joints", "transl", "root_quat_z_wxyz"):
        assert np.array_equal(back[k], tr[k])
    assert back["fps"] == 20.0 and back["meta"]["sample"] == "s000" and "bone_dir_err_deg" in back["meta"]["fit"]


def test_bad_shape_rejected():
    with pytest.raises(ValueError):
        S.human_to_sonic_smpl(np.zeros((3, 21, 3)), 20.0, skeleton=S.demo_skeleton())


@pytest.mark.skipif(not SONIC_SAMPLE.exists() or importlib.util.find_spec("joblib") is None
                    or importlib.util.find_spec("torch") is None, reason="needs the GR00T submodule sample, joblib, torch")
def test_against_sonic_own_sample():
    r = S.validate_on_sonic_sample()
    assert r["body_err_mm"]["max"] < 0.01            # SONIC's FK convention reproduced
    assert r["root_err_deg"]["max"] < 0.5            # encoder root orientation recovered from joint positions
    assert abs(r["robot_vs_smpl_heading_deg_frame0"]) < 5.0   # SONIC's SMPL z-up world == robot world
    assert 20.0 < r["thumb_err_mm"]["median"] < 80.0  # documented limitation: wrist/forearm twist is not observable
