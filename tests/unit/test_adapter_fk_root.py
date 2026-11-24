import numpy as np
import pytest
from _adapter_helpers import dc_file, have_dc_stack

from agentic_humanoids.adapter import g1_kinematics as K
from agentic_humanoids.adapter.fk import fk_positions, foot_sole_height
from agentic_humanoids.adapter.root import GroundingError, convert_root, min_sole_z, reground
from agentic_humanoids.schemas import CanonicalMotion
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES, JOINT_LOWER, JOINT_UPPER


def test_generated_constants_match_foundation_tables():
    assert tuple(K.JOINT_NAMES) == G1_JOINT_NAMES
    assert np.abs(np.array(K.MJCF_LOWER) - JOINT_LOWER).max() < 1e-6
    assert np.abs(np.array(K.MJCF_UPPER) - JOINT_UPPER).max() < 1e-6
    # URDF (DC) and MJCF (SONIC) limit tables agree to rounding
    assert np.abs(np.array(K.URDF_LOWER) - np.array(K.MJCF_LOWER)).max() < 1e-3
    assert np.abs(np.array(K.URDF_UPPER) - np.array(K.MJCF_UPPER)).max() < 1e-3


def test_rubber_hand_offset_is_41p6_mm():
    off = np.array(K.RUBBER_HAND_OFFSET["right"])
    assert abs(np.linalg.norm(off) - 0.0416) < 1e-4


def test_default_pose_standing_height():
    # at q=0 and pelvis z=0.793 the sole is ~1 mm above the floor (spheres r=0.005 at -0.03)
    h = foot_sole_height(np.zeros((1, 29)), [[0, 0, 0.793]], [[1, 0, 0, 0]])
    assert abs(h["left"][0] - 0.0011) < 1e-4


def test_fk_translation_and_yaw_equivariance():
    rng = np.random.default_rng(0)
    q = rng.uniform(-0.3, 0.3, size=(4, 29))
    ident = np.tile([1.0, 0, 0, 0], (4, 1))
    p0 = fk_positions(q, np.zeros((4, 3)), ident)
    shift = np.array([1.0, -2.0, 0.5])
    p1 = fk_positions(q, np.tile(shift, (4, 1)), ident)
    assert np.allclose(p1 - p0, shift)
    yaw = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])  # +90 deg about z
    p2 = fk_positions(q, np.zeros((4, 3)), np.tile(yaw, (4, 1)))
    assert np.allclose(p2[..., 0], -p0[..., 1], atol=1e-9) and np.allclose(
        p2[..., 1], p0[..., 0], atol=1e-9
    )


@pytest.mark.skipif(not have_dc_stack(), reason="needs jax+torch (trajgen env)")
@pytest.mark.parametrize("folder", ["Button_Press_sim2", "Pick_sim2", "Kick_sim2"])
def test_fk_equivalence_vs_dc_urdf(folder):
    yourdfpy = pytest.importorskip("yourdfpy")
    import sys

    sys.path.insert(
        0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "scripts/adapter")
    )
    import fk_equivalence as fe

    from agentic_humanoids.adapter.import_dc import load_dc_pkl
    from agentic_humanoids.adapter.joint_map import map_27_to_29

    f = dc_file(folder, "10_n.pkl") or dc_file(folder)
    if f is None:
        pytest.skip("no DC data")
    urdf = yourdfpy.URDF.load(str(fe.URDF))
    d = load_dc_pkl(f)
    gp = d["global_pose"].astype(float)
    ref = fe.dc_fk(urdf, d["joints"].astype(np.float32), gp)
    ours = fk_positions(
        map_27_to_29(d["joints"].astype(np.float32)).astype(float), gp[:, 4:7], gp[:, :4], fe.LINKS
    )
    err = np.linalg.norm(ours - ref, axis=-1).max(axis=0)
    for name, e in zip(fe.LINKS, err, strict=True):
        if name == "torso_link":
            assert abs(e - 0.010) < 1e-6, e  # documented constant 10 mm relabel
        else:
            assert e < 1e-6, (name, e)


# ----------------------------------------------------------------------------- 042
def test_convert_root_quaternion_and_position():
    gp = np.array([[2.0, 0, 0, 0, 1.0, 2.0, 0.75], [0.5, 0.5, 0.5, 0.5, 0, 0, 0.7]])
    pos, quat = convert_root(gp)
    assert np.allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-9)
    assert pos[0].tolist() == [1.0, 2.0, 0.75] and quat[0].tolist() == [1.0, 0.0, 0.0, 0.0]
    with pytest.raises(GroundingError):
        convert_root(np.zeros((3, 6)))


def test_constant_reground_exact_and_idempotent():
    m = CanonicalMotion.standing(5, pelvis_height_m=0.7569)
    g = reground(m, "constant")
    assert np.allclose(g.root_pos[:, 2] - m.root_pos[:, 2], 0.035, atol=1e-6)
    assert reground(g, "constant") is g
    with pytest.raises(GroundingError):
        reground(g, "sole")
    h = reground(g, "sole", force=True)
    assert h.provenance["grounded"]["method"] == "sole"


def test_sole_method_flat_foot_offset_and_zero_min():
    m = CanonicalMotion.standing(5, pelvis_height_m=0.793 - 0.035)
    s = reground(m, "sole")
    # flat foot: sole is 1.1 mm above the ankle-origin-on-floor level -> offset 0.035 + 0.0011 - ... recorded
    assert abs(s.provenance["grounded"]["offset_m"] - (0.035 - 0.0011 + 0.0011)) < 2e-3
    assert abs(min_sole_z(s)) < 1e-5


@pytest.mark.skipif(not have_dc_stack(), reason="needs jax+torch (trajgen env)")
@pytest.mark.parametrize("folder", ["Button_Press_sim2", "Pick_sim2", "Kick_sim2"])
def test_shipped_offsets_in_band_and_grounded(folder):
    from agentic_humanoids.adapter.import_dc import import_dc_pkl

    f = dc_file(folder)
    if f is None:
        pytest.skip("no DC data")
    m = import_dc_pkl(f, run_validation=False)
    assert m.provenance["grounded"]["offset_m"] == 0.035
    # frame 0 sole within 5 mm of the floor after the constant method
    h = foot_sole_height(m.q[:1], m.root_pos[:1], m.root_quat[:1])
    assert abs(min(h["left"][0], h["right"][0])) < 0.005
    un = m.copy(
        root_pos=m.root_pos - np.array([0, 0, 0.035], np.float32), provenance={}
    )  # DC convention
    hold = reground(un, "sole", frames=slice(0, 10)).provenance["grounded"]["offset_m"]
    allf = reground(un, "sole").provenance["grounded"]["offset_m"]
    assert 0.030 <= hold <= 0.040, hold  # flat-foot hold frames: the 0.035 m sole offset
    assert allf >= hold  # whole-clip minimum includes foot roll / penetration during the motion
