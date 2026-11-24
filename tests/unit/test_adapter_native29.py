"""CPU unit tests for the native free-waist 29-DOF retarget helpers (issue 153): frame layout of the pipeline references,
layout choice by residual, the difference transfer (joints, root position and rotation, blend weights), the joint-name
mapping to the MuJoCo order, and the 29-DOF URDF's joint set."""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from agentic_humanoids.adapter import native29 as N
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

REPO = Path(__file__).resolve().parents[2]


def test_frame_map_dc_layout():
    s, w = N.solver_frame_map(215, pause=10, interp=10, start_from=0, bt=83, freeze=10, n_solver=195)
    assert s[0] == 0 and s[20] == 0 and s[20 + 82] == 82
    assert np.all(s[20 + 83: 20 + 93] == 83)          # grab frame held for 10 frames
    assert s[20 + 93] == 83 and s[-1] == 184          # then the solve continues (shifted; last F solver frames dropped)
    assert w[9] == 0 and w[10] == 0 and w[19] == 1 and np.all(w[20:] == 1)


def test_frame_map_stand_layout():
    s, w = N.solver_frame_map(205, pause=10, interp=10, start_from=10, bt=30, freeze=20, n_solver=195)
    assert s[20] == 10 and s[39] == 29 and np.all(s[40:60] == 30) and s[60] == 30 and s[61] == 31
    assert s[-1] == 174                                # 204 - 20 + 10 - 20 (upstream drops the last F solver frames)


def test_choose_layout_finds_freeze():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(195, 29))
    s, _ = N.solver_frame_map(215, pause=10, interp=10, start_from=0, bt=60, freeze=10, n_solver=195)
    ref = a[s]
    lay = N.choose_layout(ref, a, contact_frame=80, kind="approach")
    assert lay["freeze"] == 10 and lay["bt"] == 60 and lay["residual_rad"] == 0.0 and not lay["warn"]
    s0, _ = N.solver_frame_map(215, pause=10, interp=10, start_from=0, bt=60, freeze=0, n_solver=195)
    assert N.choose_layout(a[s0], a, contact_frame=80, kind="approach")["freeze"] == 0


def test_transfer_delta_exact_where_copied():
    rng = np.random.default_rng(1)
    T, n = 30, 12
    a27 = {"q": rng.normal(size=(n, 29)), "root_pos": rng.normal(size=(n, 3)),
           "root_quat": Rotation.random(n, random_state=2).as_quat()[:, [3, 0, 1, 2]]}
    a29 = {"q": a27["q"] + rng.normal(0, 0.1, size=(n, 29)), "root_pos": a27["root_pos"] + 0.01,
           "root_quat": (Rotation.from_rotvec([0, 0.05, 0.02]) * Rotation.from_quat(a27["root_quat"][:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]}
    s, w = N.solver_frame_map(T, pause=4, interp=4, start_from=0, bt=5, freeze=3, n_solver=n)
    ref = {k: v[s] for k, v in a27.items()}                     # pipeline reference that copies A27
    out = N.transfer_delta(ref, a27, a29, s, w, "all", True)
    full = w == 1
    assert np.allclose(out["q"][full], a29["q"][s][full])        # R29 == native solve where the refine copied
    assert np.allclose(out["root_pos"][full], a29["root_pos"][s][full])
    d = np.abs((out["root_quat"][full] * a29["root_quat"][s][full]).sum(1))
    assert np.allclose(d, 1.0, atol=1e-9)
    assert np.allclose(out["q"][:4], ref["q"][:4])               # hold frames untouched (w = 0)


def test_transfer_waist_only():
    z = np.zeros((5, 29))
    q27 = {"q": z.copy(), "root_pos": np.zeros((5, 3)), "root_quat": np.tile([1.0, 0, 0, 0], (5, 1))}
    q29 = {k: v.copy() for k, v in q27.items()}
    q29["q"][:, [12, 13, 14, 20]] = 0.2
    q29["root_pos"][:, 2] = 0.1
    out = N.transfer_delta(q27, q27, q29, np.arange(5), np.ones(5), [12, 13, 14], False)
    assert np.allclose(out["q"][:, [12, 13, 14]], 0.2) and np.all(out["q"][:, 20] == 0) and np.all(out["root_pos"] == 0)


def test_to_mj29_and_urdf_joint_set():
    names29 = list(G1_JOINT_NAMES)
    q = np.arange(29.0)[None]
    assert np.array_equal(N.to_mj29(q, names29), q)              # 29-DOF pyroki order == MuJoCo order -> identity
    cfg = N.load_native29_config()
    for key, n in (("urdf_29", 29), ("urdf_27", 27)):
        p = REPO / cfg[key]
        if not p.exists():
            continue
        rev = [j.get("name") for j in ET.parse(p).getroot().iter("joint") if j.get("type") == "revolute"]
        assert len(rev) == n and set(rev) <= set(G1_JOINT_NAMES)
