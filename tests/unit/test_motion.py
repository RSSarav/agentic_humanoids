"""Tests for CanonicalMotion, g1 constants and .npz I/O (issue 008)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.schemas import g1
from agentic_humanoids.schemas.motion import (
    CanonicalMotion,
    MotionValidationError,
    Phase,
    load_npz,
    save_npz,
)


def _motion(t=30):
    rng = np.random.default_rng(0)
    m = CanonicalMotion.standing(t, 20.0)
    q = rng.uniform(-0.3, 0.3, (t, 29)).astype(np.float32)
    quat = rng.normal(size=(t, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    return m.copy(
        q=q,
        root_quat=quat,
        phases=[Phase("hold", 0, 5), Phase("reach", 10, 20), Phase("contact", 20, 25)],
        contact_frame=22,
        end_effector="right_rubber_hand",
        ee_tip_offset_m=(0.0, 0.0, 0.05),
        target={
            "world": [1.0, 0.2, 1.0],
            "pelvis": [0.5, 0.2, 0.2],
            "frame_pose_world": {"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]},
        },
        provenance={"skill_id": "press_button", "seed": 3},
        validation={"ok": True},
    )


def test_roundtrip(tmp_path):
    m = _motion()
    p = save_npz(m, tmp_path / "a" / "m.npz")
    m2 = load_npz(p)
    assert m2.allclose(m)
    assert m2.q.dtype == np.float32 and m2.phases == m.phases and m2.contact_frame == 22


def test_joint_constants():
    assert len(g1.G1_JOINT_NAMES) == 29 == len(set(g1.G1_JOINT_NAMES))
    assert (
        g1.G1_JOINT_NAMES[12] == "waist_yaw_joint"
        and g1.G1_JOINT_NAMES[22] == "right_shoulder_pitch_joint"
    )
    # maps are inverse permutations
    assert sorted(g1.IL_FROM_MJ) == list(range(29)) == sorted(g1.MJ_FROM_IL)
    assert (g1.IL_FROM_MJ[g1.MJ_FROM_IL] == np.arange(29)).all()
    assert (g1.MJ_FROM_IL[g1.IL_FROM_MJ] == np.arange(29)).all()
    # names consistent with the maps
    assert tuple(np.array(g1.G1_JOINT_NAMES)[g1.IL_FROM_MJ]) == g1.G1_JOINT_NAMES_IL
    q = np.random.rand(7, 29)
    assert np.array_equal(g1.il_to_mj(g1.mj_to_il(q)), q)


def test_limits_match_mjcf_generator():
    root = Path(__file__).resolve().parents[2]
    if not (root / "submodules/GR00T-WholeBodyControl").exists():
        pytest.skip("submodule missing")
    r = subprocess.run(
        [sys.executable, str(root / "scripts/tools/gen_g1_constants.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout
    assert (g1.JOINT_LOWER < g1.JOINT_UPPER).all()
    assert g1.joint_limit_violation(np.zeros(29)).max() == 0
    assert g1.joint_limit_violation(np.full(29, 5.0)).min() > 0


@pytest.mark.parametrize(
    "bad", ["shape", "nan", "quat", "phase_label", "phase_order", "contact", "fps", "names"]
)
def test_invariants(bad):
    m = _motion()
    kw = dict(q=m.q, root_pos=m.root_pos, root_quat=m.root_quat, fps=20.0)
    if bad == "shape":
        kw["q"] = m.q[:, :28]
    elif bad == "nan":
        q = m.q.copy()
        q[2, 3] = np.nan
        kw["q"] = q
    elif bad == "quat":
        kw["root_quat"] = m.root_quat * 1.1
    elif bad == "phase_label":
        kw["phases"] = [Phase("dance", 0, 3)]
    elif bad == "phase_order":
        kw["phases"] = [Phase("hold", 5, 10), Phase("reach", 8, 12)]
    elif bad == "contact":
        kw["contact_frame"] = 99
    elif bad == "fps":
        kw["fps"] = 0.0
    elif bad == "names":
        kw["joint_names"] = tuple(reversed(g1.G1_JOINT_NAMES))
    with pytest.raises(MotionValidationError) as ei:
        CanonicalMotion(**kw)
    assert ei.value.code.value == "INVALID_REQUEST"


def test_quat_renormalised_within_tol():
    m = CanonicalMotion.standing(3)
    q = m.root_quat * 1.0005
    m2 = m.copy(root_quat=q)
    assert abs(np.linalg.norm(m2.root_quat[0]) - 1.0) < 1e-6


def test_load_rejects_bad_version_and_missing(tmp_path):
    p = save_npz(_motion(), tmp_path / "m.npz")
    z = dict(np.load(p))
    import json

    meta = json.loads(str(z["meta_json"]))
    meta["schema_version"] = "cm/9"
    z["meta_json"] = np.array(json.dumps(meta))
    np.savez(tmp_path / "bad.npz", **z)
    with pytest.raises(MotionValidationError):
        load_npz(tmp_path / "bad.npz")
    del z["q"]
    np.savez(tmp_path / "bad2.npz", **z)
    with pytest.raises(MotionValidationError):
        load_npz(tmp_path / "bad2.npz")
    (tmp_path / "junk.npz").write_bytes(b"nope")
    with pytest.raises(MotionValidationError):
        load_npz(tmp_path / "junk.npz")
