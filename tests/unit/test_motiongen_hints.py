"""Bit-exact regression of hints.build_hint vs the upstream hint functions (032.1) + frame transform (031.1)."""
import inspect
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.common.errors import AHError, ErrorCode
from agentic_humanoids.motiongen.config import trajgen_root
from agentic_humanoids.motiongen.hint_frame import (FrameContext, ROT_MAT, from_hint_frame, hint_box,
                                                    hint_box_corners, to_hint_frame)
from agentic_humanoids.motiongen.hints import build_hint, spatial_norm
from agentic_humanoids.motiongen.registry import load_registry

REPO = Path(__file__).resolve().parents[2]
SEEDS = [0, 1, 2, 3]
IDX = [0, 7, 23, 41, 58]          # 4 seeds x 5 indices = 20 cases per template


@pytest.fixture(scope="module")
def up():
    pytest.importorskip("torch")
    from agentic_humanoids.motiongen.trajgen_env import ensure_trajgen_on_path
    ensure_trajgen_on_path()
    import utils.text_control_example as tce
    return tce


def _draws(seed, kind):
    np.random.seed(seed)
    out = []
    for _ in range(100):
        if kind == "press":
            out.append((np.random.uniform(-0.4, 0.4), np.random.uniform(1.1, 1.2), np.random.uniform(1.4, 1.8)))
        elif kind == "hold":
            x = np.random.uniform(-0.4, 0.4); z = np.random.uniform(1., 1.2)
            out.append((x, 1.1, z))
        elif kind == "kick":
            y = np.random.uniform(0.5, 1.0); z = np.random.uniform(1.0, 1.2)
            out.append((0.0, y, z))
    return out


CASES = {"wrist_press": ("press", "press_button", "wrist_press_button"),
         "wrist_hold_lift": ("hold", "pick_side_table", "wrist_text_hold"),
         "foot_kick": ("kick", "kick_ball", "foot_kick")}


@pytest.mark.parametrize("tmpl", list(CASES))
def test_bit_exact_vs_upstream(up, tmpl):
    kind, skill, fn_name = CASES[tmpl]
    spec = load_registry().get(skill)
    rm, rs = spatial_norm()
    n = 0
    for seed in SEEDS:
        targets = _draws(seed, kind)
        for i in IDX:
            np.random.seed(seed)
            text, hint, jid = getattr(up, fn_name)(196, rm, rs, index=i)
            ours = build_hint(spec, targets[i])
            assert np.array_equal(ours.hint, hint[0]), (tmpl, seed, i)
            assert ours.text == text[0] and ours.hint.dtype == hint.dtype
            assert ours.meta["joint_ids"] == [int(j) for j in np.atleast_1d(jid[0])]
            assert int(ours.mask.sum()) == int((hint[0].reshape(196, 22, 3).sum(-1) != 0).sum())
            n += 1
    assert n == 20


def test_stand_bit_exact_grid_below_and_above_10(up):
    spec = load_registry().get("press_button_stand")
    rm, rs = spatial_norm()
    x = np.linspace(0., 0.1, 5); y = np.linspace(-0.1, 0.1, 10); z = np.linspace(-0.1, 0.05, 10)
    SX, SY, SZ = (a.flatten() for a in np.meshgrid(x, y, z))
    # the upstream function keeps joint_id = [[21,0]]*10, so index >= 10 yields an empty joint list (upstream bug);
    # the oracle for index >= 10 is the same source with the count fixed.
    ns = dict(vars(up))
    src = inspect.getsource(up.wrist_press_button_real).replace("]*10)", "]*300)")
    exec(src, ns)
    fixed = ns["wrist_press_button_real"]
    n = 0
    import contextlib, io
    for i in list(range(10)) + [10, 11, 57, 133, 256, 299]:
        with contextlib.redirect_stdout(io.StringIO()):
            text, hint, jid = (up.wrist_press_button_real if i < 10 else fixed)(196, rm, rs, index=i)
        target = (SY[i] - 0.1, 1.15 + SZ[i], 0.35 + SX[i])
        ours = build_hint(spec, target)
        assert np.array_equal(ours.hint, hint[0]), i
        assert ours.text == text[0] and ours.meta["joint_ids"] == [21, 0]
        n += 1
    assert n == 16
    with pytest.raises(Exception):                       # documents the upstream limitation
        with contextlib.redirect_stdout(io.StringIO()):
            up.wrist_press_button_real(196, rm, rs, index=10)


def test_extrapolation_flag():
    spec = load_registry().get("press_button")
    assert not build_hint(spec, [0.0, 1.15, 1.6]).meta["extrapolation"]
    assert not build_hint(spec, [0.4, 1.2, 1.8]).meta["extrapolation"]
    for t in ([0.45, 1.15, 1.6], [0.0, 1.25, 1.6], [0.0, 1.15, 1.35], [0.0, 1.05, 1.6], [0.0, 1.15, 1.85]):
        assert build_hint(spec, t).meta["extrapolation"], t


def test_zero_sum_target_rejected():
    with pytest.raises(AHError) as e:
        build_hint(load_registry().get("press_button"), [0.1, -0.1, 0.0])
    assert e.value.code is ErrorCode.INVALID_REQUEST


def test_template_without_hint_rejected():
    with pytest.raises(AHError):
        build_hint(load_registry().get("sit"), [0.1, 1.1, 1.0])   # template pelvis_sit is not implemented (pick_ground has one now)


def test_no_torch_import():
    code = ("import sys, agentic_humanoids.motiongen.hints as h, agentic_humanoids.motiongen.hint_frame, "
            "agentic_humanoids.motiongen.registry, agentic_humanoids.motiongen.sampling; "
            "assert 'torch' not in sys.modules and 'jax' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------------------------------------------------------------- frame transform
def test_rot_mat_matches_upstream_source():
    src = (trajgen_root() / "sample/Pick_sim/retarget.py").read_text()
    m = re.search(r"rot_mat = onp\.array\(\[\[(.*?)\],\s*\[(.*?)\],\s*\[(.*?)\]\]\)", src)
    mat = np.array([[float(v) for v in g.split(",")] for g in m.groups()])
    assert np.array_equal(mat, ROT_MAT)


def test_round_trip_1000():
    rng = np.random.default_rng(0)
    for t in rng.uniform(-3, 3, (1000, 3)):
        h = to_hint_frame(t, "robot_base").hint
        assert np.abs(from_hint_frame(h) - t).max() < 1e-9


def test_golden_axis_permutation():
    # robot (x fwd, y left, z up) -> hml (x lateral=y, y up=z, z fwd=x); ROT_MAT @ hml == robot
    t = np.array([1.6, 0.1, 1.15])
    h = to_hint_frame(t).hint
    assert np.allclose(ROT_MAT @ h, t) and np.allclose(h, [0.1, 1.15, 1.6])


def test_world_and_robot_base_agree_100_poses():
    rng = np.random.default_rng(1)
    for _ in range(100):
        base = np.array([*rng.uniform(-5, 5, 2), rng.uniform(-3, 3)])
        ctx = FrameContext.from_base_pose(base)
        t_rb = rng.uniform(-1, 2, 3)
        c, s = np.cos(base[2]), np.sin(base[2])
        t_w = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ t_rb + np.array([base[0], base[1], 0])
        assert np.abs(to_hint_frame(t_w, "world", ctx).hint - to_hint_frame(t_rb).hint).max() < 1e-9


def test_pelvis_frame():
    ctx = FrameContext.from_pelvis_pose([2.0, 1.0, 0.75], [np.cos(0.3), 0, 0, np.sin(0.3)])   # yaw 0.6
    t_rb = np.array([1.2, -0.15, 0.4])
    c, s = np.cos(0.6), np.sin(0.6)
    t_w = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ t_rb + np.array([2.0, 1.0, 0.0])
    # a pelvis-frame point equal to the same physical point
    from agentic_humanoids.motiongen.hint_frame import _quat_to_rot
    t_p = _quat_to_rot(ctx.pelvis_quat_wxyz).T @ (t_w - ctx.pelvis_pos)
    assert np.abs(to_hint_frame(t_p, "pelvis", ctx).robot_base - t_rb).max() < 1e-9
    assert np.abs(from_hint_frame(to_hint_frame(t_p, "pelvis", ctx).hint, "pelvis", ctx) - t_p).max() < 1e-9


def test_missing_context_errors():
    with pytest.raises(AHError):
        to_hint_frame([1, 0, 1], "world")
    with pytest.raises(AHError):
        to_hint_frame([1, 0, 1], "mars")


@pytest.mark.parametrize("skill,src_fn,bounds", [
    ("press_button", "wrist_press_button", [(-0.4, 0.4), (1.1, 1.2), (1.4, 1.8)]),
    ("press_button_stand", "wrist_press_button_real", None),
    ("pick_side_table", "wrist_text_hold", [(-0.4, 0.4), (1.1, 1.1), (1.0, 1.2)])])
def test_box_corners_inside_and_match_upstream(up, skill, src_fn, bounds):
    reg = load_registry()
    box = reg.get(skill).hint_box_hml
    lo, hi = np.array(box.lo), np.array(box.hi)
    src = inspect.getsource(getattr(up, src_fn))
    if bounds is not None:
        un = [tuple(float(v) for v in m.split(",")) for m in re.findall(r"np\.random\.uniform\(([^)]*)\)", src)]
        fixed_y = re.findall(r"sample_y = (\d\.\d)", src)
        if fixed_y:
            un.insert(1, (float(fixed_y[0]),) * 2)
        assert [tuple(b) for b in bounds] == un
        assert np.allclose(lo, [b[0] for b in bounds]) and np.allclose(hi, [b[1] for b in bounds])
    else:   # stand grid: x = Y-0.1, y = 1.15+Z, z = 0.35+X
        assert "Y_MIN = -0.1" in src and "Y_MAX = 0.1" in src and "Z_MIN = -0.1" in src and "Z_MAX = 0.05" in src
        assert np.allclose(lo, [-0.2, 1.05, 0.35]) and np.allclose(hi, [0.0, 1.2, 0.45])
    rlo, rhi = hint_box(skill)
    for c in hint_box_corners(skill):
        assert (c >= rlo - 1e-9).all() and (c <= rhi + 1e-9).all()
        assert to_hint_frame(c, skill=skill).in_box
    from agentic_humanoids.motiongen.hint_frame import skill_map_config
    mc = skill_map_config(skill=skill)
    if mc.get("profile", "identity") == "identity":
        off = np.asarray(mc["offset_xyz"])                           # hint = target + offset (robot axes)
        assert np.allclose(rlo, np.array([lo[2], lo[0], lo[1]]) - off)
        assert np.allclose(rhi, np.array([hi[2], hi[0], hi[1]]) - off)
    else:   # calibrated file: corners map back onto the box (clipped to the set's measured hint range, if it has one)
        from agentic_humanoids.motiongen.hint_frame import ROT_MAT, _map_full
        clip = _map_full(skill=skill)[3]
        for c, hc in zip(hint_box_corners(skill), [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                                                    for z in (lo[2], hi[2])]):
            want = np.asarray(hc, float) if clip is None else ROT_MAT.T @ np.clip(ROT_MAT @ np.asarray(hc, float), *clip)
            assert np.allclose(to_hint_frame(c, skill=skill).hint, want)
    assert not to_hint_frame(rhi + 0.05, skill=skill).in_box


def test_affine_profile_round_trip_and_inverse_semantics():
    from agentic_humanoids.motiongen.config import load_config
    cfg = load_config({"hint_frame": {"profile": "shipped_affine_v0"}})
    A = np.array(cfg["hint_frame"]["shipped_affine_v0"]["A"]); b = np.array(cfg["hint_frame"]["shipped_affine_v0"]["b"])
    rng = np.random.default_rng(3)
    for t in rng.uniform(0.2, 1.8, (200, 3)):
        h = to_hint_frame(t, cfg=cfg).hint
        assert np.abs(from_hint_frame(h, cfg=cfg) - t).max() < 1e-9
        assert np.abs(A @ (ROT_MAT @ h) + b - t).max() < 1e-9      # hand = A hint_world + b  =>  hint inverts it


def test_scale_offset_profile():
    from agentic_humanoids.motiongen.config import load_config
    cfg = load_config({"hint_frame": {"scale_xy": 1.2, "scale_z": 1.1, "offset_xyz": [0.0, 0.0, 0.05]}})
    h = to_hint_frame([1.0, 0.5, 1.0], cfg=cfg).hint
    assert np.allclose(h, [0.6, 1.15, 1.2]) and np.allclose(from_hint_frame(h, cfg=cfg), [1.0, 0.5, 1.0])
