"""CPU unit tests for the tracker's SMPL track handling (issue 148, E6): timeline mapping (lead-in, resample, time scale,
hold), the re-grounding yaw, validation errors, and SonicTracker's refusal of the SMPL encoder without a track (Isaac
stubbed out)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.tracking import smpl as M
from agentic_humanoids.tracking.reference import hold_pad, resample_reference, standing_reference


def test_counts_match_resampled_reference():
    T, fps = 21, 20.0
    q = np.zeros((T, 29)); pos = np.zeros((T, 3)); pos[:, 2] = 0.79
    quat = np.tile([1.0, 0, 0, 0], (T, 1))
    ref = hold_pad(resample_reference(q, pos, quat, fps), 2.0)
    out = M.smpl_track_for_reference(M.demo_track(T, fps), src_fps=fps, n_lead_in=ref.n_lead_in, n_motion=ref.n_motion,
                                     n_total=ref.num_frames)
    assert out["smpl_joints"].shape[0] == ref.num_frames and out["fps"] == 50.0


def test_timeline_lead_in_motion_hold():
    tr = M.demo_track(5, 20.0)
    out = M.smpl_track_for_reference(tr, src_fps=20.0, n_lead_in=3, n_motion=11, n_total=20)
    sj = tr["smpl_joints"]
    assert np.allclose(out["smpl_joints"][:4], sj[0])                     # lead-in holds frame 0 (and motion frame 0)
    assert np.allclose(out["smpl_joints"][3 + 5], sj[2])                  # 50 Hz frame 5 = 0.1 s = source frame 2
    assert np.allclose(out["smpl_joints"][3 + 6], 0.6 * sj[2] + 0.4 * sj[3], atol=1e-6)
    assert np.allclose(out["smpl_joints"][14:], sj[-1])                   # hold


def test_time_scale_stretches():
    tr = M.demo_track(5, 20.0)
    out = M.smpl_track_for_reference(tr, src_fps=20.0, n_lead_in=0, n_motion=21, n_total=21, time_scale=0.5)
    assert np.allclose(out["smpl_joints"][10], tr["smpl_joints"][2])       # half speed: 0.2 s -> source frame 2


def test_yaw_shift_rotates_root_and_joints_about_pelvis():
    tr = M.demo_track(2, 20.0)
    out = M.smpl_track_for_reference(tr, src_fps=20.0, n_lead_in=0, n_motion=3, n_total=3, yaw_shift=0.5)
    pel = out["smpl_joints"][:, :1]
    assert np.allclose(pel[0, 0], tr["smpl_joints"][0, 0], atol=1e-6)      # pelvis stays at J0 (SONIC FK convention)
    rel_in = tr["smpl_joints"][0, 20] - tr["smpl_joints"][0, 0]
    rel_out = out["smpl_joints"][0, 20] - out["smpl_joints"][0, 0]
    assert np.allclose(rel_out, Rotation.from_euler("z", 0.5).apply(rel_in), atol=1e-5)
    rx = Rotation.from_rotvec([np.pi / 2, 0, 0])
    z_in = rx * Rotation.from_rotvec(tr["pose_aa"][0, :3])
    z_out = rx * Rotation.from_rotvec(out["pose_aa"][0, :3].astype(np.float64))
    d = (z_out * z_in.inv()).as_rotvec()
    assert np.allclose(d, [0, 0, 0.5], atol=1e-5)                          # root heading +0.5 rad in the z-up world
    assert np.allclose(out["pose_aa"][0, 3:], tr["pose_aa"][0, 3:], atol=1e-6)


def test_check_track_errors():
    bad = M.demo_track(3)
    bad["smpl_joints"] = bad["smpl_joints"][:, :22]
    with pytest.raises(ValueError, match="shapes"):
        M.check_track(bad)
    with pytest.raises(ValueError, match="fps"):
        M.smpl_track_for_reference(M.demo_track(3, 30.0), src_fps=20.0, n_lead_in=0, n_motion=3, n_total=3)
    nan = M.demo_track(3)
    nan["pose_aa"][1, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        M.check_track(nan)


def test_hold_track():
    h = M.hold_track(M.smpl_track_for_reference(M.demo_track(3), src_fps=20.0, n_lead_in=0, n_motion=4, n_total=4), 7)
    assert h["pose_aa"].shape == (7, 72) and np.all(h["smpl_joints"] == h["smpl_joints"][0])


def _bare_tracker(encoder):
    from agentic_humanoids.tracking.config import TrackerConfig
    from agentic_humanoids.tracking.sonic_tracker import SonicTracker

    tr = object.__new__(SonicTracker)
    tr.cfg = TrackerConfig(use_encoder=encoder)
    tr._smpl_cur = None
    return tr


def test_tracker_refuses_smpl_encoder_without_track():
    ref = hold_pad(standing_reference(0.5), 2.0)
    with pytest.raises(AHError) as e:
        _bare_tracker("smpl")._smpl_for(ref, None, None, False)
    assert e.value.code.value == "INVALID_REQUEST" and "SMPL track" in e.value.info.message
    assert _bare_tracker("g1")._smpl_for(ref, None, None, False) is None        # g1: SONIC's zero SMPL data, as before


def test_tracker_maps_track_and_holds():
    ref = hold_pad(resample_reference(np.zeros((5, 29)), np.tile([0, 0, 0.79], (5, 1)), np.tile([1.0, 0, 0, 0], (5, 1)), 20.0), 2.0)
    tr = _bare_tracker("smpl")
    out = tr._smpl_for(ref, M.demo_track(5), {"n_src": 5, "fps": 20.0, "yaw0": 0.0, "time_scale": 1.0}, False)
    assert out["smpl_joints"].shape[0] == ref.num_frames
    tr._smpl_cur = out
    held = tr._smpl_for(standing_reference(1.0), None, None, True)               # auto hold of the current track
    assert held["smpl_joints"].shape[0] == 50 and np.allclose(held["smpl_joints"], out["smpl_joints"][-1])
    with pytest.raises(AHError):                                                  # frame count must match the source
        tr._smpl_for(ref, M.demo_track(4), {"n_src": 5, "fps": 20.0, "yaw0": 0.0}, False)
