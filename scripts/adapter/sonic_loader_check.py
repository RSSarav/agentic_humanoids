#!/usr/bin/env python3
"""SONIC-side checks of the adapter (sonic env, CPU only, headless): exports 4 imported clips and reads them with
SONIC's own ``MotionLibRobot`` loader; compares FK; checks DOF_AXIS equality and numpy-FK vs MuJoCo.

    CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python scripts/adapter/sonic_loader_check.py
Writes ``runs/adapter/report/sonic_loader.json``. Requires ``run_adapter_report.py`` (imports to ``runs/import_dc``).
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests/sim"))
sys.path.insert(0, str(REPO / "submodules/GR00T-WholeBodyControl"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import test_adapter_sonic_roundtrip as T  # noqa: E402

from agentic_humanoids.adapter.export_sonic import export_motionlib  # noqa: E402
from agentic_humanoids.adapter.fk import foot_sole_height  # noqa: E402


def main() -> int:
    out = {}
    motions = {n: T.load_npz(REPO / p) for n, p in T.CLIPS.items()}
    pkl = export_motionlib(motions, REPO / "runs/adapter/demo/clips.pkl")
    out["exported"] = {n: m.num_frames for n, m in motions.items()}
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(T.MJCF))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    lo, hi = T.limits_table()
    q = rng.uniform(lo, hi, size=(1000, 29))
    pos = rng.uniform(-1, 1, (1000, 3))
    quat = rng.normal(size=(1000, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    ours, _ = T.fk_bodies(q, pos, quat)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in T.BODY_NAMES]
    w = 0.0
    for i in range(1000):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = pos[i], quat[i], q[i]
        mujoco.mj_kinematics(m, d)
        w = max(w, float(np.abs(d.xpos[ids] - ours[i]).max()))
    out["numpy_fk_vs_mujoco_1000_random_configs_max_m"] = w
    from gear_sonic.data_process import convert_soma_csv_to_motion_lib as c

    out["dof_axis_equal_to_sonic_converter"] = bool(
        np.array_equal(np.asarray(c.DOF_AXIS, np.float32), T.DOF_AXIS)
    )
    lib = T._lib(pkl)
    from gear_sonic.utils.motion_lib.motion_lib_base import FixHeightMode

    out["loader_fix_height_is_no_fix"] = bool(lib.fix_height == FixHeightMode.no_fix)
    starts = lib.length_starts.cpu().numpy().astype(int)
    bp = lib.body_pos_w.cpu().numpy()
    lens = np.diff(np.append(starts, bp.shape[0]))
    per = {}
    for i, (name, mo) in enumerate(motions.items()):
        r = T.resample(mo, 50.0, "linear")
        o, _ = T.fk_bodies(r.q, r.root_pos, r.root_quat)
        err = np.abs(o - bp[starts[i] : starts[i] + r.num_frames])
        h = foot_sole_height(mo.q[:1], mo.root_pos[:1], mo.root_quat[:1])
        per[name] = {"frames_in": mo.num_frames, "loader_frames_50hz": int(lens[i]), "adapter_linear_frames": r.num_frames,
                     "loader_vs_adapter_fk_max_mm": float(1000 * err.max()), "loader_vs_adapter_fk_mean_mm": float(1000 * err.mean()),
                     "frame0_min_sole_z_mm": float(1000 * min(h["left"][0], h["right"][0])),
                     "loader_frame0_min_body_z_m": float(bp[starts[i], :, 2].min())}  # fmt: skip
    out["loader"] = per
    # native 20 Hz FK through SONIC's Humanoid_Batch
    import joblib
    import omegaconf
    import torch
    from gear_sonic.utils.motion_lib import torch_humanoid_batch

    cfg = omegaconf.OmegaConf.create(
        {
            "asset": {
                "assetRoot": str(T.MJCF.parent) + "/",
                "assetFileName": T.MJCF.name,
                "urdfFileName": "",
            },
            "extend_config": [],
        }
    )
    hb = torch_humanoid_batch.Humanoid_Batch(cfg)
    nat = {}
    for name, e in joblib.load(pkl).items():
        mo = motions[name]
        with torch.no_grad():
            r = hb.fk_batch(
                torch.from_numpy(e["pose_aa"])[None],
                torch.from_numpy(e["root_trans_offset"])[None],
                return_full=True,
                fps=20,
                target_fps=20,
                interpolate_data=False,
            )
        o, _ = T.fk_bodies(mo.q, mo.root_pos, mo.root_quat)
        nat[name] = {"fk_max_mm": float(1000 * np.abs(r.global_translation[0].numpy() - o).max()),
                     "dof_roundtrip_max_rad": float(np.abs(r.dof_pos[0].numpy() - mo.q).max())}  # fmt: skip
    out["native_20hz_roundtrip"] = nat
    (REPO / "runs/adapter/report/sonic_loader.json").write_text(json.dumps(out, indent=1))
    print(
        json.dumps({k: v for k, v in out.items() if k not in ("loader", "native_20hz_roundtrip")})
    )
    print(
        "loader:",
        {
            k: (v["loader_frames_50hz"], round(v["loader_vs_adapter_fk_max_mm"], 3))
            for k, v in per.items()
        },
    )
    print("native:", {k: round(v["fk_max_mm"], 5) for k, v in nat.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
