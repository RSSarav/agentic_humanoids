"""M1 parity: the generic constraint builder equals every hint template function bit for bit.

For all 11 templates (``hints.TEMPLATES``: 8 button/kick/squat/punch/reach + 3 pick) and their presets in
``configs/motiongen/constraint_presets.yaml``: ``np.array_equal`` of the control array, identical joint ids and contact
frame over the upstream sampling grids (the same draws as ``test_motiongen_hints.py``; dense grids for the two new pick
templates, which have no upstream function), plus identical errors outside the schedules. CPU, numpy only.
"""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.motiongen import hints
from agentic_humanoids.motiongen.constraints import build_control, load_presets, preset_impl
from agentic_humanoids.motiongen.pick.config import load_pick_config

SEEDS = range(4)


def _uniform(seed: int, n: int, draw) -> list[tuple[float, float, float]]:
    np.random.seed(seed)
    return [draw() for _ in range(n)]


def _press():   # wrist_press_button: x, y, z uniform in the box
    return (np.random.uniform(-0.4, 0.4), np.random.uniform(1.1, 1.2), np.random.uniform(1.4, 1.8))


def _hold():    # wrist_text_hold: x, z uniform, y = 1.1
    x = np.random.uniform(-0.4, 0.4); z = np.random.uniform(1., 1.2)
    return (x, 1.1, z)


def _kick():    # foot_kick: y, z uniform, x = 0
    y = np.random.uniform(0.5, 1.0); z = np.random.uniform(1.0, 1.2)
    return (0.0, y, z)


def _punch():   # wrist_boxing draws x, then z, then y
    x, z, y = np.random.uniform(-0.2, 0.0), np.random.uniform(1.2, 1.5), np.random.uniform(1.0, 1.5)
    return (x, y, z)


def _stand_grid():   # wrist_press_button_real: 5 x 10 x 10 meshgrid, target (Y - 0.1, 1.15 + Z, 0.35 + X)
    x = np.linspace(0., 0.1, 5); y = np.linspace(-0.1, 0.1, 10); z = np.linspace(-0.1, 0.05, 10)
    sx, sy, sz = (a.flatten() for a in np.meshgrid(x, y, z))
    return [(sy[i] - 0.1, 1.15 + sz[i], 0.35 + sx[i]) for i in range(len(sx))]


def _lift_grid():    # wrist_text_lift_real: 10 x 30 meshgrid, target (Y, 1.25, 0.25 + X)
    sx, sy = (a.flatten() for a in np.meshgrid(np.linspace(0., 0.1, 10), np.linspace(-0.2, 0.1, 30)))
    return [(sy[i], 1.25, 0.25 + sx[i]) for i in range(len(sx))]


def _grid(lo, hi, n):
    axes = [np.linspace(a, b, n) for a, b in zip(lo, hi)]
    return [tuple(float(v) for v in p) for p in np.array(np.meshgrid(*axes)).reshape(3, -1).T]


SQUAT = [(0.0, 0.4, z) for z in (-0.2, -0.15, -0.1, -0.05, 0.0)]
GRIDS = {
    "wrist_press": [t for s in SEEDS for t in _uniform(s, 100, _press)],
    "wrist_reach_hold": [t for s in SEEDS for t in _uniform(s, 100, _press)],
    "wrist_hold_lift": [t for s in SEEDS for t in _uniform(s, 100, _hold)],
    "foot_kick": [t for s in SEEDS for t in _uniform(s, 100, _kick)],
    "wrist_punch": [t for s in SEEDS for t in _uniform(s, 100, _punch)],
    "wrist_press_stand": _stand_grid(),
    "pelvis_squat": SQUAT,
    "pelvis_squat_short": SQUAT,
    "wrist_lift_stand": _lift_grid(),
    # no upstream function: dense grids over the stand-pick workspace / the walk-up ground range (clip at both ends)
    "wrist_top_lift_stand": _grid((-0.3, 0.8, 0.2), (0.1, 1.3, 0.5), 7),
    "wrist_ground_pick": _grid((-0.3, 0.1, 0.2), (0.1, 0.6, 3.0), 9)
    + [(-0.15, 0.3, 0.6 + (k + 0.5) / 40.0) for k in range(-6, 40)],   # half-frame cases (banker's rounding)
}


def test_eleven_templates_eleven_presets_and_constraints_impl_is_default():
    # every legacy template has its preset (bit-exact below); M14 adds presets with no legacy template to compare against
    assert len(hints.TEMPLATES) == 11 and set(hints.TEMPLATES) == set(GRIDS) and set(hints.TEMPLATES) <= set(load_presets())
    assert set(load_presets()) - set(hints.TEMPLATES) == {"pelvis_squat_fixed", "wrist_press_down", "wrist_place_stand"}
    assert preset_impl() == "constraints"


@pytest.mark.parametrize("name", sorted(GRIDS))
def test_control_joint_ids_and_t_contact_bit_exact(name):
    preset, tmpl = load_presets()[name], hints.TEMPLATES[name]
    n = 0
    for target in GRIDS[name]:
        tgt = np.asarray(target, dtype=float)
        c_old, j_old, t_old = tmpl(tgt, 196)
        c_new, j_new, t_new = build_control(preset, tgt, name=name)
        assert np.array_equal(c_new, c_old) and c_new.dtype == c_old.dtype, (name, target)
        assert j_new.tolist() == np.asarray(j_old).tolist() and t_new == int(t_old), (name, target)
        n += 1
    assert n >= 5


@pytest.mark.parametrize("name,target", [
    ("wrist_press", (0.0, 1.15, -0.1)), ("wrist_press", (0.0, 1.15, 4.0)), ("wrist_reach_hold", (0.0, 1.15, 4.0)),
    ("wrist_hold_lift", (0.1, 1.1, -0.2)), ("wrist_hold_lift", (0.1, 1.1, 4.0))])
def test_out_of_schedule_targets_fail_the_same_way(name, target):
    with pytest.raises(AHError) as old:
        hints.TEMPLATES[name](np.asarray(target), 196)
    with pytest.raises(AHError) as new:
        build_control(load_presets()[name], target, name=name)
    assert new.value.code is old.value.code and new.value.info.message == old.value.info.message


@pytest.mark.parametrize("name", ["wrist_lift_stand", "wrist_top_lift_stand", "wrist_ground_pick", "wrist_press"])
def test_short_clips_fail_the_same_way(name):
    for n_frames in (20, 60, 90):
        tgt = np.asarray(GRIDS[name][0])
        try:
            want = hints.TEMPLATES[name](tgt, n_frames)
        except AHError as e:
            with pytest.raises(AHError) as new:
                build_control(load_presets()[name], tgt, n_frames=n_frames, name=name)
            assert new.value.info.message == e.info.message
            continue
        got = build_control(load_presets()[name], tgt, n_frames=n_frames, name=name)
        assert np.array_equal(got[0], want[0]) and got[2] == want[2]


def test_pick_preset_numbers_equal_pick_yaml():
    """The pick numbers live in two files until M2 moves the pick pipeline onto presets: they must agree."""
    tp = load_pick_config()["hint_templates"]
    p = load_presets()
    ls = tp["wrist_lift_stand"]
    w = p["wrist_lift_stand"]
    assert w.t_contact.const == ls["t_contact"]
    assert w.constraints[1].ramp["up"] == (0.0, ls["lift_m"], ls["lift_ramp_frames"])
    assert w.constraints[2].offset["up"] == ls["lift_m"] and w.constraints[2].window[0] == ls["hold_frames"]
    assert w.constraints[3].offset_polar[:2] == (-ls["elbow_offset_m"], ls["elbow_angle_deg"])
    assert w.constraints[3].window == (0, ls["elbow_frames"]) and w.constraints[4].pos == {"up": ls["pelvis_height_m"]}
    gp = tp["wrist_ground_pick"]
    g = p["wrist_ground_pick"]
    assert g.t_contact.affine[1:4] == (gp["t_base"], gp["t_per_m"], gp["fwd_ref_m"])
    assert g.t_contact.clip == (gp["t_min"], gp["t_max"])
    assert g.constraints[1].offset["up"] == gp["lift_m"] and g.constraints[1].window[0] == gp["lift_after_frames"]
    assert g.constraints[2].pos["up"] == gp["pelvis_height_m"] and g.constraints[2].window == (0, gp["hold_frames"])
    assert g.constraints[2].offset == {"left": gp["pelvis_lateral_m"], "fwd": -gp["pelvis_back_m"]}
    tt = tp["wrist_top_lift_stand"]
    t = p["wrist_top_lift_stand"]
    assert t.constraints[0].offset["up"] == tt["hover_m"] and t.constraints[1].ramp["up"][0] == tt["hover_m"]
    assert t.constraints[5].window == (tt["elbow_from"], tt["elbow_to"])
    assert t.constraints[5].offset == {"left": tt["elbow_lateral_m"], "up": tt["elbow_up_m"], "fwd": tt["elbow_forward_m"]}


def test_build_hint_uses_presets_and_legacy_switch_gives_the_same_hint(tmp_path, monkeypatch):
    from agentic_humanoids.motiongen.registry import load_registry

    try:
        hints.spatial_norm()
    except (FileNotFoundError, OSError):
        pytest.skip("HumanML3D spatial norm files (DreamControl submodule) absent")
    spec = load_registry().get("pick_side_table")
    new = hints.build_hint(spec, [0.1, 1.1, 1.1])
    src = (tmp_path / "p.yaml")
    from agentic_humanoids.motiongen import constraints as cmod

    src.write_text(cmod.default_presets_path().read_text().replace("preset_impl: constraints", "preset_impl: legacy"))
    monkeypatch.setattr(cmod, "default_presets_path", lambda: src)
    assert cmod.preset_impl() == "legacy"
    old = hints.build_hint(spec, [0.1, 1.1, 1.1])
    assert np.array_equal(new.hint, old.hint) and new.meta == old.meta and new.text == old.text


def test_ramp_on_an_end_window_is_rejected_by_the_schema():
    from agentic_humanoids.schemas.skill import Constraint

    with pytest.raises(ValueError, match="fixed-length window"):
        Constraint(joint="right_wrist", window=(20, "end"), ramp={"up": (0.0, 0.1, 10)})
    with pytest.raises(ValueError, match="before frame 0"):
        Constraint(joint="right_wrist", window=(-5, 10))                       # absolute windows start at >= 0
    with pytest.raises(ValueError, match="end before start"):
        Constraint(joint="right_wrist", window=(10, 5))


def test_negative_contact_window_needs_a_covering_check():
    from agentic_humanoids.schemas.skill import ConstraintPreset

    c = {"joint": "right_wrist", "window": (-15, -5), "rel": "contact"}
    with pytest.raises(ValueError, match="t_contact.check"):
        ConstraintPreset(t_contact={"const": 5}, constraints=[c])                       # no check at all
    with pytest.raises(ValueError, match="t_contact.check"):
        ConstraintPreset(t_contact={"const": 20, "check": (-10, 0)}, constraints=[c])   # check does not cover -15
    p = ConstraintPreset(t_contact={"const": 5, "check": (-15, 0)}, constraints=[c])
    with pytest.raises(AHError) as ei:                                                  # t + lo < 0: refused
        build_control(p, [0.0, 1.0, 0.5])
    assert ei.value.code.value == "INVALID_REQUEST"


def test_builder_guard_refuses_windows_the_schema_cannot_see():
    """Defensive: a preset built without validation still never slices silently or crashes with a numpy error."""
    from agentic_humanoids.schemas.skill import Constraint, ConstraintPreset, TContact

    neg = ConstraintPreset.model_construct(t_contact=TContact(const=5), constraints=[
        Constraint(joint="right_wrist", window=(-15, -5), rel="contact")])
    with pytest.raises(AHError, match="outside"):
        build_control(neg, [0.0, 1.0, 0.5])
    ramp = ConstraintPreset(t_contact={"const": 180}, constraints=[
        {"joint": "right_wrist", "window": (0, 20), "rel": "contact", "ramp": {"up": (0.0, 0.1, 20)}}])
    with pytest.raises(AHError, match="outside"):                                       # 180 + 20 > 196
        build_control(ramp, [0.0, 1.0, 0.5])
