"""Adapter <-> SONIC round trip (sonic env, CPU only, no Isaac): run with
``CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest tests/sim/test_adapter_sonic_roundtrip.py``.

Covers: DOF_AXIS equality with SONIC's converter, numpy FK vs ``mujoco.mj_kinematics`` on 1000 random in-limit
configs, and the exported PKL read by SONIC's own ``MotionLibRobot`` loader (file mode, ``no_fix``) with body
positions equal to the adapter FK of the same motion at 50 Hz.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.sim
REPO = Path(__file__).resolve().parents[2]
SONIC = REPO / "submodules/GR00T-WholeBodyControl"
MJCF = SONIC / "gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml"
sys.path.insert(0, str(SONIC))

from agentic_humanoids.adapter.export_sonic import DOF_AXIS, export_motionlib  # noqa: E402
from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies  # noqa: E402
from agentic_humanoids.adapter.resample import resample  # noqa: E402
from agentic_humanoids.adapter.validate import limits_table  # noqa: E402
from agentic_humanoids.schemas import load_npz  # noqa: E402

CLIPS = {
    "Button_Press_0_n": "runs/import_dc/Button_Press/0_n.npz",
    "Pick_0_n": "runs/import_dc/Pick/0_n.npz",
    "Kick_11_n": "runs/import_dc/Kick/11_n.npz",
    "Sit_0_n": "runs/import_dc/Sit/0_n.npz",
}


def test_dof_axis_equals_sonic_converter():
    c = pytest.importorskip("gear_sonic.data_process.convert_soma_csv_to_motion_lib")
    assert np.array_equal(np.asarray(c.DOF_AXIS, dtype=np.float32), DOF_AXIS)


def test_numpy_fk_equals_mujoco_on_1000_random_configs():
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_path(str(MJCF))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    lo, hi = limits_table()
    n = 1000
    q = rng.uniform(lo, hi, size=(n, 29))
    pos = rng.uniform(-1, 1, size=(n, 3))
    quat = rng.normal(size=(n, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    ours, _ = fk_bodies(q, pos, quat)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in BODY_NAMES]
    worst = 0.0
    for i in range(n):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = pos[i], quat[i], q[i]
        mujoco.mj_kinematics(m, d)
        worst = max(worst, np.abs(d.xpos[ids] - ours[i]).max())
    assert worst <= 1e-6, worst


def _lib(path):
    omegaconf = pytest.importorskip("omegaconf")
    pytest.importorskip("torch")
    from gear_sonic.utils.motion_lib.motion_lib_robot import MotionLibRobot

    cfg = omegaconf.OmegaConf.create({
        "asset": {"assetRoot": str(MJCF.parent) + "/", "assetFileName": MJCF.name, "urdfFileName": ""},
        "extend_config": [], "motion_file": str(path), "step_dt": 0.02, "target_fps": 50,
        "adaptive_sampling": {"enable": False}, "multi_thread": False,
    })  # fix_height left at SONIC's default (FixHeightMode.no_fix)  # fmt: skip
    lib = MotionLibRobot(cfg, num_envs=len(CLIPS), device="cpu")
    lib.load_motions_for_evaluation()
    return lib


needs_clips = pytest.mark.skipif(
    not all((REPO / p).exists() for p in CLIPS.values()),
    reason="run the importer first (runs/import_dc)",
)


def _export(tmp_path):
    motions = {n: load_npz(REPO / p) for n, p in CLIPS.items()}
    return motions, export_motionlib(motions, tmp_path / "clips.pkl")


@needs_clips
def test_roundtrip_native_20hz_fk_equals_adapter_fk(tmp_path):
    """Exporter -> joblib -> SONIC ``Humanoid_Batch.fk_batch`` at the native fps (no interpolation): <= 1e-4 m."""
    import joblib
    import torch

    omegaconf = pytest.importorskip("omegaconf")
    from gear_sonic.utils.motion_lib import torch_humanoid_batch

    cfg = omegaconf.OmegaConf.create({
        "asset": {"assetRoot": str(MJCF.parent) + "/", "assetFileName": MJCF.name, "urdfFileName": ""},
        "extend_config": [],
    })  # fmt: skip
    hb = torch_humanoid_batch.Humanoid_Batch(cfg)
    assert list(BODY_NAMES) == list(hb.body_names)
    motions, pkl = _export(tmp_path)
    for name, e in joblib.load(pkl).items():
        m = motions[name]
        pa, tr = (
            torch.from_numpy(e["pose_aa"])[None],
            torch.from_numpy(e["root_trans_offset"])[None],
        )
        with torch.no_grad():
            r = hb.fk_batch(pa, tr, return_full=True, fps=20, target_fps=20, interpolate_data=False)
        ours, _ = fk_bodies(m.q, m.root_pos, m.root_quat)
        assert np.abs(r.global_translation[0].numpy() - ours).max() <= 1e-4, name
        assert np.abs(r.dof_pos[0].numpy() - m.q).max() <= 1e-6, (
            name
        )  # dof_pos = pose_aa.sum(-1) round trip


@needs_clips
def test_exported_pkl_read_by_sonic_motionlib_loader(tmp_path):
    """SONIC's own ``MotionLibRobot`` loads the file (``no_fix``), resamples 215 -> 535 frames, FK within 2 mm.

    The 2 mm bound documents a SONIC loader quirk: ``slerp`` falls back to ``0.5*q0 + 0.5*q1`` when the
    half-angle between neighbouring frames is < 0.001 (slow joints), so its 50 Hz joints differ from true linear
    interpolation by up to ~1 mrad (~0.7 mm at the hand). The adapter's ``linear`` resample is the exact lerp.
    """
    from gear_sonic.utils.motion_lib.motion_lib_base import FixHeightMode

    motions, pkl = _export(tmp_path)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    lib = _lib(pkl)
    assert lib.fix_height == FixHeightMode.no_fix
    starts = lib.length_starts.cpu().numpy().astype(int)
    bp = lib.body_pos_w.cpu().numpy()
    lens = np.diff(np.append(starts, bp.shape[0]))  # frames per motion in the loaded library
    for i, (name, m) in enumerate(motions.items()):
        r = resample(m, 50.0, "linear")
        assert r.num_frames == 535 == int(lens[i]), (name, r.num_frames, lens[i])
        ours, _ = fk_bodies(r.q, r.root_pos, r.root_quat)
        err = np.abs(ours - bp[starts[i] : starts[i] + r.num_frames]).max()
        assert err <= 2e-3, (name, err)
        # feet: the loader's frame-0 body origins sit above the floor (grounded at export time, no_fix)
        assert bp[starts[i], :, 2].min() > 0.0
