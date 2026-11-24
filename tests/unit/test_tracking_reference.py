"""CPU unit tests for tracking.reference / telemetry / config (no GPU, no Isaac)."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from agentic_humanoids.tracking import reference as R
from agentic_humanoids.tracking import telemetry as T
from agentic_humanoids.tracking.config import TrackerConfig


def _motion(n=21, fps=20.0, z=0.76):
    t = np.arange(n) / fps
    q = np.tile(R.DEFAULT_STAND_Q, (n, 1))
    q[:, 3] += 0.3 * np.sin(2 * np.pi * 0.5 * t)  # knee
    pos = np.zeros((n, 3)); pos[:, 0] = 0.5 * t; pos[:, 2] = z
    yaw = 0.3 * t
    quat = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], 1)
    return q, pos, quat, fps


def test_resample_rate_length_and_interpolation():
    q, pos, quat, fps = _motion()
    r = R.resample_reference(q, pos, quat, fps)
    assert r.fps == 50 and r.q.shape == (51, 29)
    # spline passes through knots (20 Hz knots are every 2.5 frames -> compare at t=0.5 s = frame 25)
    np.testing.assert_allclose(r.q[25], q[10], atol=1e-9)
    np.testing.assert_allclose(r.root_pos[25], pos[10], atol=1e-9)


def test_analytic_velocity_matches_finite_difference():
    q, pos, quat, fps = _motion(n=41)
    r = R.resample_reference(q, pos, quat, fps)
    fd = np.gradient(r.q, 1 / 50, axis=0)
    assert np.abs(fd[5:-5] - r.qd[5:-5]).max() < 0.02
    fdp = np.gradient(r.root_pos, 1 / 50, axis=0)
    assert np.abs(fdp[15:-15, 0] - 0.5).max() < 0.01 and np.abs(r.root_vel[15:-15, 0] - 0.5).max() < 0.01
    assert abs(r.root_angvel[50, 2] - 0.3) < 0.01  # yaw rate (mid-clip, away from the clamped ends)


def test_clamped_ends_have_zero_velocity():
    q, pos, quat, fps = _motion()
    q[:] = q[0]  # stationary
    r = R.resample_reference(q, pos * 0 + [0, 0, 0.76], np.tile([1., 0, 0, 0], (len(q), 1)), fps)
    assert np.abs(r.qd).max() < 1e-9


def test_quaternion_sign_flip_is_handled():
    q, pos, quat, fps = _motion()
    quat2 = quat.copy(); quat2[5:] *= -1  # same rotations, flipped signs
    a = R.resample_reference(q, pos, quat, fps); b = R.resample_reference(q, pos, quat2, fps)
    d = np.abs(np.sum(a.root_quat * b.root_quat, axis=1))
    assert d.min() > 1 - 1e-9


@pytest.mark.parametrize("bad", ["shape", "nan", "fps", "short"])
def test_invalid_inputs_raise(bad):
    q, pos, quat, fps = _motion()
    if bad == "shape":
        q = q[:, :28]
    elif bad == "nan":
        q[3, 3] = np.nan
    elif bad == "fps":
        fps = 0
    else:
        q, pos, quat = q[:1], pos[:1], quat[:1]
    with pytest.raises(ValueError):
        R.resample_reference(q, pos, quat, fps)


def test_ground_fix_and_hold_pad():
    r = R.standing_reference(1.0)
    f = R.apply_ground_fix(r, 0.035)
    assert abs(f.root_pos[0, 2] - 0.795) < 1e-12 and r.root_pos[0, 2] == 0.76  # original untouched
    p = R.hold_pad(f, 2.0)
    assert p.num_frames == 150 and p.n_motion == 50
    assert np.all(p.qd[50:] == 0) and np.all(p.root_pos[50:] == p.root_pos[49])


def test_align_to_pose_moves_xy_yaw_keeps_z_and_shape():
    q, pos, quat, fps = _motion()
    r = R.resample_reference(q, pos, quat, fps)
    a = R.align_to_pose(r, np.array([3.0, -2.0]), 1.0)
    np.testing.assert_allclose(a.root_pos[0, :2], [3.0, -2.0], atol=1e-9)
    assert abs(R.yaw_of(a.root_quat[0]) - 1.0) < 1e-9
    np.testing.assert_allclose(a.root_pos[:, 2], r.root_pos[:, 2])
    np.testing.assert_allclose(a.q, r.q)
    # path length preserved (rigid motion)
    d0 = np.linalg.norm(np.diff(r.root_pos[:, :2], axis=0), axis=1).sum()
    d1 = np.linalg.norm(np.diff(a.root_pos[:, :2], axis=0), axis=1).sum()
    assert abs(d0 - d1) < 1e-9
    # relative yaw change over the clip preserved
    dy0 = R.yaw_of(r.root_quat[-1]) - R.yaw_of(r.root_quat[0])
    dy1 = R.yaw_of(a.root_quat[-1]) - R.yaw_of(a.root_quat[0])
    assert abs(dy0 - dy1) < 1e-9


def test_blend_in_is_continuous_and_bounded():
    r = R.resample_reference(*_motion())
    q0 = r.q[0] + 0.2
    b = R.blend_in(r, q0, r.root_pos[0] + [0.05, 0, 0], r.root_quat[0], 0.5)
    assert b.n_lead_in == 25 and b.num_frames == r.num_frames + 25
    # first blend frame close to the start state, last close to the ref start
    assert np.abs(b.q[0] - q0).max() < 0.02
    assert np.abs(b.q[24] - r.q[0]).max() < 0.02
    assert np.abs(np.diff(b.q, axis=0)).max() < 0.03  # no step jump at the boundary (peak ~0.014 blend + ~0.019 motion)
    assert R.blend_in(r, q0, r.root_pos[0], r.root_quat[0], 0.0).num_frames == r.num_frames


def test_motionlib_entry_roundtrip_fk_conventions():
    r = R.standing_reference(0.5)
    e = R.to_motionlib_entry(r)
    assert e["pose_aa"].shape == (25, 30, 3) and e["fps"] == 50
    # dof is recoverable as the per-joint sum of axis-angle (what SONIC's loader does)
    np.testing.assert_allclose(e["pose_aa"][:, 1:, :].sum(-1), e["dof"], atol=1e-6)
    # xyzw boundary
    assert e["root_rot"][0].tolist() == [0.0, 0.0, 0.0, 1.0]
    # arbitrary rotation survives wxyz -> xyzw -> rotvec
    quat = Rotation.from_euler("zyx", [0.3, 0.1, -0.2]).as_quat()[[3, 0, 1, 2]]
    r.root_quat[:] = quat
    e = R.to_motionlib_entry(r)
    back = Rotation.from_rotvec(e["pose_aa"][0, 0]).as_quat()
    assert abs(abs(np.dot(back, quat[[1, 2, 3, 0]])) - 1) < 1e-6


def test_prepare_reference_defaults():
    q, pos, quat, fps = _motion()
    r = R.prepare_reference(q, pos, quat, fps, end_hold_s=1.0)
    assert r.n_motion == 51 and r.num_frames == 101
    assert abs(r.root_pos[0, 2] - 0.795) < 1e-9


def test_joint_name_table_is_consistent_with_foundation_if_present():
    try:
        from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES as F
    except Exception:
        pytest.skip("foundation schemas not importable")
    assert list(F) == R.G1_JOINT_NAMES


def test_telemetry_roundtrip_and_metrics(tmp_path):
    n, nb = 30, 4
    tel = T.Telemetry(body_names=[f"b{i}" for i in range(nb)], segments=[{"name": "s", "n_lead_in": 5, "n_motion": 25}])
    for i in range(n):
        ref = np.zeros((nb, 3)); rob = ref.copy(); rob[2, 0] = 0.01  # 1 cm error on body 2
        tel.append(T.empty_row(nb, time_s=0.02 * (i + 1), segment_id=0, ref_idx=i, ref_body_pos=ref,
                               robot_body_pos=rob, terminated=(i == n - 1), ref_done=i >= 25))
    p = tel.save(str(tmp_path / "t.npz"))
    d = T.load_telemetry(p)
    assert d["robot_q"].shape == (n, 29) and d["terminated"][-1] and d["segments"][0]["name"] == "s"
    # frames 5..24 count (lead-in and end-hold excluded, terminated excluded): 2.5 mm mean over 4 bodies = 10/4
    assert abs(T.mpjpe_l(d) - 2.5) < 1e-6
    assert abs(T.mpjpe_g(d) - 2.5) < 1e-6
    assert np.isnan(T.mpjpe_l(d, seg=3))


def test_config_load_and_validation():
    c = TrackerConfig.load()
    # CanonicalMotion is sole-at-0 (adapter already applied +0.035 m), so no extra ground fix by default
    assert c.use_encoder == "g1" and c.domain_randomization is False and c.ground_fix_m == 0.0
    assert TrackerConfig.load(overrides={"gpu": 3}).gpu == 3
    with pytest.raises(ValueError):
        TrackerConfig.load(overrides={"nonsense": 1})
    with pytest.raises(ValueError):
        TrackerConfig(velocity_source="bad")


def test_time_scale_stretches_duration():
    q, pos, quat, fps = _motion()
    a = R.resample_reference(q, pos, quat, fps)
    b = R.resample_reference(q, pos, quat, fps * 0.5)  # what set_reference(time_scale=0.5) does
    assert b.num_frames == 2 * (a.num_frames - 1) + 1
    assert np.abs(b.qd).max() < 0.6 * np.abs(a.qd).max()  # half speed -> about half the velocity
