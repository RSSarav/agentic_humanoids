"""CPU unit tests for the tracking runtime pieces that need no Isaac: guards (058), clock (053), telemetry schema
(056), segment queue (137), launch helpers / config (054), height convention (051)."""
import json

import numpy as np
import pytest

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.tracking import reference as R
from agentic_humanoids.tracking import telemetry as T
from agentic_humanoids.tracking.clock import PlaybackClock
from agentic_humanoids.tracking.config import TrackerConfig
from agentic_humanoids.tracking.guards import GUARD_CODES, GuardConfig, GuardSet, tilt_deg
from agentic_humanoids.tracking.launch import gpu_env, hydra_overrides
from agentic_humanoids.tracking.segments import SegmentQueue


def _state(z=0.76, q=None, quat=(1.0, 0, 0, 0), **kw):
    d = dict(q=np.zeros(29) if q is None else q, qd=np.zeros(29), root_pos=np.array([0, 0, z]),
             root_quat=np.array(quat), action=np.zeros(29))
    d.update(kw)
    return d


# ---------------------------------------------------------------- guards (058)
def test_fall_guard_needs_hold_time_and_maps_to_robot_fell():
    g = GuardSet(GuardConfig(fall_hold_s=0.2))
    evs = [g.check(_state(z=0.3), step=k) for k in range(1, 12)]
    first = next(i for i, e in enumerate(evs) if e is not None)
    assert first == 10  # 11 steps x 20 ms = 0.22 s > 0.2 s
    assert evs[first].code == "ROBOT_FELL" and evs[first].to_error()["stage"] == "tracking"


def test_fall_guard_recovers_counter_and_tilt():
    g = GuardSet(GuardConfig(fall_hold_s=0.04))
    assert g.check(_state(z=0.3), 1) is None
    assert g.check(_state(z=0.76), 2) is None  # counter reset
    assert g.check(_state(z=0.3), 3) is None
    tilt = (np.cos(np.radians(60) / 2), np.sin(np.radians(60) / 2), 0, 0)
    assert round(tilt_deg(np.array(tilt)), 3) == 60.0
    g.reset()
    ev = [g.check(_state(quat=tilt), k) for k in range(4)]
    assert ev[2] is not None and ev[2].guard == "fall"


def test_fall_guard_ignores_commanded_low_pose():
    g = GuardSet(GuardConfig(fall_hold_s=0.0))
    st = _state(z=0.40, ref_root_pos=np.array([0, 0, 0.42]), ref_root_quat=np.array([1.0, 0, 0, 0]))
    assert all(g.check(st, k) is None for k in range(20))
    st["ref_root_pos"] = np.array([0, 0, 0.76])
    assert g.check(st, 21).code == "ROBOT_FELL"


def test_nan_and_limit_guards():
    g = GuardSet(GuardConfig(limit_hold_s=0.1))
    assert g.check(_state(qd=np.full(29, np.inf)), 1).guard == "nan"
    g.reset()
    q = np.zeros(29); q[18] = 2.0944 + 0.06  # left elbow upper limit + 0.06 rad
    evs = [g.check(_state(q=q), k) for k in range(1, 8)]
    assert evs[4] is None and evs[5] is not None and evs[5].code == "TRACKING_FAULT"  # > 0.1 s = 6 steps
    q[18] = 2.0944 + 0.04  # within the 0.05 rad margin: never trips
    g.reset()
    assert all(g.check(_state(q=q), k) is None for k in range(20))


def test_timeout_and_sonic_termination_events():
    g = GuardSet()
    assert g.timeout(10, "x").code == "TIMEOUT" and g.tripped.guard == "timeout"
    assert g.sonic_termination(5).code == "ROBOT_FELL"
    assert set(GUARD_CODES) == {"fall", "nan", "limit", "timeout", "sonic_termination"}
    with pytest.raises(ValueError):
        GuardConfig(on_trip="explode")


# ---------------------------------------------------------------- clock (053)
def test_clock_monotonic_clamp_and_slowdown():
    c = PlaybackClock()
    t = [c.t_ref(k) for k in range(100)]
    assert all(b > a for a, b in zip(t, t[1:]))
    assert c.frame_index(10_000, fps=20, n_frames=215) == 214
    lo, hi, w = c.future_indices(2000, fps=50, n_frames=30)
    assert lo.max() == 29 and hi.max() == 29
    assert PlaybackClock(slow_down=2.0).steps_for(215, 20) == 2 * PlaybackClock().steps_for(215, 20)
    # issue 053 acceptance: 215-frame 20 Hz clip at slow_down 1.5 lasts 16.1 s +- 1 step
    assert abs(PlaybackClock(slow_down=1.5).steps_for(215, 20) * 0.02 - 16.05) <= 0.02 + 1e-9


def test_clock_agrees_with_resampling_and_qd_scaling():
    n, fps, slow = 21, 20.0, 1.5
    t = np.arange(n) / fps
    q = np.tile(R.DEFAULT_STAND_Q, (n, 1)); q[:, 3] += 0.3 * np.sin(np.pi * t)
    pos = np.zeros((n, 3)); pos[:, 2] = 0.76
    quat = np.tile([1.0, 0, 0, 0], (n, 1))
    base = R.resample_reference(q, pos, quat, fps)
    r = R.resample_reference(q, pos, quat, fps / slow)  # what set_reference(time_scale=1/slow) does
    c = PlaybackClock(slow_down=slow)
    assert r.num_frames - 1 == c.steps_for(n, fps)
    k = 30  # 50 Hz step -> source time t_ref
    src_t = c.t_ref(k)
    np.testing.assert_allclose(r.q[k, 3], np.interp(src_t, np.arange(base.num_frames) / 50.0, base.q[:, 3]), atol=2e-3)
    np.testing.assert_allclose(r.qd[k, 3] * slow, np.interp(src_t, np.arange(base.num_frames) / 50.0, base.qd[:, 3]),
                               atol=2e-3)


# ---------------------------------------------------------------- telemetry (056)
def test_telemetry_matches_foundation_schema_and_eval_loader(tmp_path):
    from agentic_humanoids.schemas.telemetry import validate_telemetry

    tel = T.Telemetry(body_names=[f"b{i}" for i in range(14)], segments=[{"name": "stand", "segment_id": 0}])
    for i in range(250):
        tel.append(T.empty_row(14, time_s=0.02 * (i + 1), ref_time_s=0.02 * i, button_travel=0.0))
    arr = tel.arrays()
    assert validate_telemetry(arr) == 250
    assert np.all(np.diff(arr["time_s"]) > 0) and not any(np.isnan(v).any() for v in arr.values() if v.dtype.kind == "f")
    p = tel.save(str(tmp_path / "telemetry.npz"), meta={"seed": 3})
    meta = json.load(open(tmp_path / "telemetry.meta.json"))
    assert meta["seed"] == 3 and meta["num_steps"] == 250 and meta["schema_version"] == "telemetry/1"
    try:
        from agentic_humanoids.eval.telemetry import load_telemetry as eval_load
    except ImportError:
        pytest.skip("eval not importable")
    e = eval_load(p)
    assert e.num_frames == 250 and e.layout == "foundation"


def test_load_telemetry_maps_legacy_keys(tmp_path):
    p = tmp_path / "old.npz"
    np.savez(p, t=np.arange(3.0), seg=np.zeros(3, np.int32), action=np.zeros((3, 29)), segments_json=np.asarray("[]"))
    d = T.load_telemetry(str(p))
    assert {"time_s", "segment_id", "actions"} <= set(d)


def test_compare_runs_bitwise():
    a = {"robot_q": np.ones((4, 29)), "actions": np.zeros((4, 29))}
    r = T.compare_runs(a, {k: v.copy() for k, v in a.items()})
    assert r["bitwise_equal"] and r["robot_q"] == 0.0


# ---------------------------------------------------------------- segment queue (137)
class _FakeTracker:
    def __init__(self, fail_at=None):
        self.calls, self.fail_at = [], fail_at

    def execute(self, m, **kw):
        self.calls.append((m, kw))
        st = "fell" if m == self.fail_at else "ok"
        return {"status": st, "error": None, "segment": {"name": kw.get("name")}}

    def step(self, n):
        return {"status": "running", "steps": n}


def test_segment_queue_order_blend_and_callbacks():
    tr = _FakeTracker()
    q = SegmentQueue(tr)
    seen = []
    q.on_segment_end(lambda t, s: seen.append(s["segment"]["name"]))
    q.on_segment_end(lambda t, s: q.push("c", name="c") if s["segment"]["name"] == "a" else None)
    q.push("a", blend_s=0.3, name="a", hold_s=2.0, time_scale=0.5)
    q.push("b", name="b")
    out = q.run()
    assert [s["segment"]["name"] for s in out] == ["a", "b", "c"] == seen
    m, kw = tr.calls[0]
    assert kw["lead_in_s"] == 0.3 and kw["extra_hold_s"] == 2.0 and kw["time_scale"] == 0.5
    assert "lead_in_s" not in tr.calls[1][1]


def test_segment_queue_stops_on_error():
    q = SegmentQueue(_FakeTracker(fail_at="b"))
    for n in "abc":
        q.push(n, name=n)
    assert [s["status"] for s in q.run()] == ["ok", "fell"] and len(q) == 1
    assert q.hold(0.5)["steps"] == 25


# ---------------------------------------------------------------- launch / config / height (054, 051)
def test_hydra_overrides_switches():
    off = hydra_overrides(TrackerConfig(), "p.pkl", "w")
    assert any("train_only_events=[compliance_force_push,push_robot,physics_material" in o for o in off)
    assert "++manager_env.observations.policy.enable_corruption=False" in off
    on = hydra_overrides(TrackerConfig(domain_randomization=True, push_events=True, observation_corruption=True), "p", "w")
    assert "++manager_env.config.train_only_events=[compliance_force_push]" in on
    assert "++manager_env.observations.tokenizer.enable_corruption=True" in on
    with pytest.raises(ValueError):
        hydra_overrides(TrackerConfig(domain_randomization=True, dr={"gravity": [0, 1]}), "p", "w")


def test_gpu_env_rules():
    assert gpu_env(None, {"CUDA_VISIBLE_DEVICES": "4"}) is None
    assert gpu_env(5, {"AH_ISOLATE": "bwrap"}) is None
    assert gpu_env(None, {"AH_GPU": "1"}) == "1" and gpu_env(7, {"AH_GPU": "1"}) == "7"
    with pytest.raises(ValueError):
        gpu_env(None, {})


def test_config_guards_merge_and_paths():
    c = TrackerConfig.load(overrides={"guards": {"on_trip": "hold"}, "scene": "configs/scenes/button.yaml"})
    assert c.guards["on_trip"] == "hold" and c.guards["fall_z_m"] == 0.45 and c.guard_config().on_trip == "hold"
    assert c.path(c.scene).endswith("configs/scenes/button.yaml")
    with pytest.raises(TypeError):
        TrackerConfig.load(overrides={"guards": {"bogus": 1}})


def test_height_convention_rejects_raw_dreamcontrol_height():
    from agentic_humanoids.schemas import CanonicalMotion

    m = CanonicalMotion.standing(num_frames=8, pelvis_height_m=0.793)
    assert abs(R.check_height_convention(m)) < 0.005
    with pytest.raises(AHError) as e:
        R.check_height_convention(m.copy(root_pos=m.root_pos - np.array([0, 0, 0.036], np.float32)))
    assert e.value.code.value == "INVALID_REQUEST" and "sole-at-0" in str(e.value)


def test_constant_reference_and_hold_pad_keep_motion_length():
    r = R.constant_reference(R.DEFAULT_STAND_Q, np.array([1.0, 2.0, 0.76]), np.array([0.0, 0, 0, 2.0]), 2.0)
    assert r.num_frames == 100 and r.n_motion == 1 and np.allclose(r.root_quat[0], [0, 0, 0, 1])
    assert np.abs(r.qd).max() == 0
    p = R.hold_pad(r, 1.0)
    assert p.num_frames == 150 and p.n_motion == 1


def test_enable_cameras_override():
    assert not any("enable_cameras" in o for o in hydra_overrides(TrackerConfig(), "p", "w"))
    assert "++manager_env.config.enable_cameras=True" in hydra_overrides(TrackerConfig(enable_cameras=True), "p", "w")
