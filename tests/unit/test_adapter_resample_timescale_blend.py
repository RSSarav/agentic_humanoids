import numpy as np
import pytest
from _adapter_helpers import dc_file, have_dc_stack

from agentic_humanoids.adapter.blend import blend_from_state, quintic_hermite
from agentic_humanoids.adapter.resample import output_length, resample
from agentic_humanoids.adapter.timescale import SlowDownError, time_scale
from agentic_humanoids.adapter.validate import limits_table
from agentic_humanoids.frames import quat_from_yaw, quat_yaw
from agentic_humanoids.schemas import CanonicalMotion, Phase


def _motion_with_signal(t=215, fps=20.0, amp=0.5, freq=1.0, phases=True):
    m = CanonicalMotion.standing(t, fps=fps, pelvis_height_m=0.7919)
    tt = np.arange(t) / fps
    q = np.zeros((t, 29))
    q[:, 25] = (
        amp * np.sin(2 * np.pi * freq * tt)
        if not phases
        else 0.4 * (1 - np.cos(2 * np.pi * (tt - 1.0))) * (tt > 1.0)
    )  # right elbow (still at frame 20)
    q[:, 15] = 0.2 * np.cos(2 * np.pi * 0.3 * tt)
    ph = [Phase("hold", 0, 10), Phase("blend", 10, 20), Phase("approach", 20, 80), Phase("reach", 80, 100),
          Phase("contact", 100, 101), Phase("retract", 101, t)] if phases else []  # fmt: skip
    return m.copy(q=q, phases=ph, contact_frame=100 if phases else None)


# ------------------------------------------------------------------ 045
def test_constant_motion_stays_constant_both_methods():
    m = CanonicalMotion.standing(40, fps=20.0)
    for meth in ("linear", "cubic"):
        r = resample(m, 50.0, meth)
        assert np.allclose(r.q, m.q[0], atol=1e-7) and np.allclose(
            r.root_pos, m.root_pos[0], atol=1e-6
        )


def test_linear_frame_count_535_and_matches_torch_arange():
    assert resample(CanonicalMotion.standing(215, fps=20.0), 50.0).num_frames == 535
    torch = pytest.importorskip("torch")
    for t in (2, 3, 10, 57, 100, 215, 300):
        dur = np.float32((t - 1) * 1 / 20)
        ref = len(
            torch.arange(0, float(dur), 1 / 50, dtype=torch.float32)
        )  # what SONIC's loader does
        assert output_length(t, 20.0, 50.0) == ref, t


def test_cubic_sinusoid_recovered():
    m = _motion_with_signal(215, amp=1.0, freq=1.0, phases=False)
    r, qd = resample(m, 50.0, "cubic", return_qd=True)
    tt = np.arange(r.num_frames) / 50.0
    assert np.abs(r.q[:, 25] - np.sin(2 * np.pi * tt)).max() < 1e-3
    assert np.abs(qd[:, 25] - 2 * np.pi * np.cos(2 * np.pi * tt)).max() < 0.05  # analytic velocity


def test_cubic_velocity_smoother_than_linear():
    m = _motion_with_signal(215, phases=False)
    _, qd_c = resample(m, 50.0, "cubic", return_qd=True)
    _, qd_l = resample(m, 50.0, "linear", return_qd=True)
    assert np.abs(np.diff(qd_c, axis=0)).max() < np.abs(np.diff(qd_l, axis=0)).max()
    assert np.abs(qd_c).max() < 37.0


def test_phases_scaled_monotone_in_range():
    r = resample(_motion_with_signal(), 50.0)
    prev = 0
    for p in r.phases:
        assert prev <= p.start < p.end <= r.num_frames
        prev = p.end
    assert r.contact_frame == 250 and r.phases[0].end == 25


def test_resample_clamps_to_limits():
    lo, hi = limits_table()
    m = CanonicalMotion.standing(30, fps=20.0)
    q = m.q.copy()
    q[::2, 3] = hi[3]
    q[1::2, 3] = hi[3] - 0.3
    r = resample(m.copy(q=q), 50.0, "cubic")
    assert (r.q[:, 3] <= hi[3] + 1e-6).all()


# ------------------------------------------------------------------ 046
def test_factor_one_identity_and_range_checks():
    m = _motion_with_signal()
    s = time_scale(m, 1.0)
    assert s.num_frames == m.num_frames and np.abs(s.q - m.q).max() < 1e-5
    for bad in (0.5, 3.5, float("nan")):
        with pytest.raises(SlowDownError):
            time_scale(m, bad)
    with pytest.raises(SlowDownError):
        time_scale(m, {"reach": 5.0})


def test_factor_two_doubles_duration_halves_velocity():
    m = _motion_with_signal()
    s, qd = time_scale(m, 2.0, return_qd=True)
    assert abs(s.duration_s / m.duration_s - 2.0) < 0.01
    v0 = np.abs(np.diff(m.q.astype(float), axis=0)).max() * m.fps
    v1 = np.abs(np.diff(s.q.astype(float), axis=0)).max() * s.fps
    assert abs(v1 / v0 - 0.5) < 0.05
    # contact frame lands on exactly the same physical pose (integer factor)
    assert np.abs(s.q[s.contact_frame] - m.q[m.contact_frame]).max() < 1e-5
    assert s.provenance["slow_down"]["factor"] == 2.0


def test_phase_only_scaling_keeps_other_phase_durations():
    m = _motion_with_signal()
    s = time_scale(m, {"reach": 2.0})
    d0 = {p.name: p.end - p.start for p in m.phases}
    d1 = {p.name: p.end - p.start for p in s.phases}
    for n in ("hold", "blend", "approach", "retract"):
        assert abs(d1[n] - d0[n]) <= 1, (n, d0[n], d1[n])
    assert d1["reach"] > d0["reach"] * 1.5
    # no velocity jump at boundaries beyond the 37 rad/s level
    assert np.abs(np.diff(s.q.astype(float), axis=0)).max() * s.fps < 37.0


# ------------------------------------------------------------------ 133
def test_quintic_hermite_end_conditions():
    p, v = quintic_hermite(
        np.array([0.3]),
        np.array([0.1]),
        np.array([1.0]),
        np.array([-0.2]),
        2.0,
        np.array([0.0, 2.0]),
    )
    assert np.allclose(p[:, 0], [0.3, 1.0]) and np.allclose(v[:, 0], [0.1, -0.2])


def test_blend_frame0_equals_state_and_junction_continuity():
    ref = _motion_with_signal()
    rng = np.random.default_rng(0)
    q_now = rng.uniform(-0.2, 0.2, 29)
    q_now[3] = 0.4
    pos_now = np.array([1.5, -0.7, 0.8])
    quat_now = quat_from_yaw(0.8)
    out, qd = blend_from_state(ref, q_now, (pos_now, quat_now), return_qd=True)
    assert np.abs(out.q[0] - q_now).max() <= 1e-6
    assert (
        np.abs(out.root_pos[0] - pos_now).max() <= 1e-6
        and np.abs(out.root_quat[0] - quat_now).max() <= 1e-6
    )
    n = out.provenance["blend"]["n_blend"]
    k = out.provenance["blend"]["k"]
    assert k == 20
    assert np.abs(out.q[n] - ref.q[k]).max() <= 1e-6  # junction lands exactly on reference frame k
    # analytic velocity: quintic end velocity equals the reference central difference at k
    v_ref = (ref.q[k + 1].astype(float) - ref.q[k - 1].astype(float)) * ref.fps / 2
    assert np.abs(qd[n] - v_ref).max() <= 1e-3
    d = out.provenance["blend"]
    assert d["peak_blend_speed_rad_s"] <= 2.0 + 1e-6
    # phases shifted by the same integer, new blend phase first
    shift = n - k
    assert out.phases[0].name == "blend" and out.phases[0].end == n
    ref_ph = {p.name: p for p in ref.phases if p.start >= k}
    for p in out.phases[1:]:
        assert (p.start - shift, p.end - shift) == (ref_ph[p.name].start, ref_ph[p.name].end)
    assert out.contact_frame == ref.contact_frame + shift


def test_blend_reanchor_preserves_relative_motion():
    ref = _motion_with_signal()
    p = ref.root_pos.copy()
    p[:, 0] = np.linspace(0, 1.0, ref.num_frames)  # walk 1 m along x
    p[:, 1] = 0.2 * np.sin(np.linspace(0, 3, ref.num_frames))
    ref = ref.copy(root_pos=p)
    out = blend_from_state(ref, np.zeros(29), (np.array([-2.0, 3.0, 0.7919]), quat_from_yaw(1.2)))
    n = out.provenance["blend"]["n_blend"]
    k = 20
    a, b = ref.root_pos[k:, :2].astype(float), out.root_pos[n:, :2].astype(float)
    da = np.linalg.norm(a[:, None] - a[None, ::20], axis=-1)
    db = np.linalg.norm(b[:, None] - b[None, ::20], axis=-1)
    assert np.abs(da - db).max() < 1e-5
    dyaw = quat_yaw(out.root_quat[n:]) - quat_yaw(ref.root_quat[k:])
    assert np.ptp(np.unwrap(dyaw)) < 1e-5  # yaw differences preserved (constant offset)


def test_blend_lengthens_for_big_start_error():
    ref = _motion_with_signal()
    q_now = np.zeros(29)
    q_now[25] = 2.5
    out = blend_from_state(ref, q_now, (np.zeros(3) + [0, 0, 0.79], np.array([1.0, 0, 0, 0])))
    b = out.provenance["blend"]
    assert (
        b["duration_s"] > 1.0 and b["peak_blend_speed_rad_s"] <= 2.0 + 1e-6 and b["speed_cap_met"]
    )


@pytest.mark.skipif(not have_dc_stack(), reason="needs jax+torch (trajgen env)")
def test_shipped_button_timescale_doubling_and_resample_counts():
    from agentic_humanoids.adapter.import_dc import import_dc_pkl

    f = dc_file("Button_Press_sim2")
    if f is None:
        pytest.skip("no DC data")
    m = import_dc_pkl(f, run_validation=False)
    assert resample(m, 50.0).num_frames == 535
    s = time_scale(m, 2.0)
    assert abs(s.duration_s / m.duration_s - 2.0) < 0.01
    v0 = np.abs(np.diff(m.q.astype(float), axis=0)).max()
    v1 = np.abs(np.diff(s.q.astype(float), axis=0)).max()
    assert abs(v1 / v0 - 0.5) < 0.05
