#!/usr/bin/env python3
"""Demo clip for the target-correcting arm IK (phase1 M2A): one stand-in-place Button_Press reach, 4 different targets.

Two stages (different envs; data crosses as CanonicalMotion .npz + JSON):
  make   (trajgen env): import the clip, correct the arm for 4 targets, save runs/motiongen_ik/demo/{orig,t0..t3}.npz + demo.json
  render (sonic env, MuJoCo EGL, headless; one GPU): MuJoCo FK check of the contact-frame tip + 2x2 mp4 with the original as green ghost.

    OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/motiongen_ik/render_ik_demo.py make
    CUDA_VISIBLE_DEVICES=9 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 .envs/sonic/bin/python scripts/motiongen_ik/render_ik_demo.py render \
        --out internal/results/phase1_M2A_ik_completed.mp4

  grid   (sonic env, MuJoCo EGL, one GPU via run_job): 2x2 clip of four reachable benchmark cells from the G2A run
         (``eval_reachable_grid.py`` output: corrected motion + the reference it came from as the green ghost; left-hand
         cells are mirrored references), with a MuJoCo FK check of the contact-frame tip error:
    scripts/remote/clifford/run_job.sh <gpu> logs/ik_render_grid.log env MUJOCO_GL=egl .envs/sonic/bin/python \
        scripts/motiongen_ik/render_ik_demo.py grid --g2a runs/ik/g2a_generated --radius 35 \
        --out internal/results/phase1_M2A_ik_completed.mp4
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "runs/motiongen_ik/demo"
CLIP = "submodules/DreamControl/TrajGen/sample/Button_Press_real2/2_0_0_0.pkl"
# pelvis-frame shifts of the generated contact point (m) and their on-screen names
SHIFTS = [("up +10 cm", [0.0, 0.0, 0.10]), ("outward -10 cm (y)", [0.0, -0.10, 0.0]),
          ("forward +8 cm", [0.08, 0.0, 0.0]), ("across +10 cm (y), down 5", [0.0, 0.10, -0.05])]  # fmt: skip


def make() -> None:
    from agentic_humanoids.adapter.import_dc import import_dc_dict, load_dc_pkl
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.motiongen.ik.correct import correct_motion
    from agentic_humanoids.motiongen.ik.workspace import is_reachable
    from agentic_humanoids.schemas import save_npz

    DEMO.mkdir(parents=True, exist_ok=True)
    d = load_dc_pkl(str(REPO / CLIP))
    d["hit_pos"] = d["hit_pos_real"]
    m = import_dc_dict(d, "Button_Press", "real", CLIP, run_validation=False)
    save_npz(m, str(DEMO / "orig.npz"))
    p0 = ArmChain("right").tip_pos(m.q)[m.contact_frame]
    info = {"clip": CLIP, "contact_frame": m.contact_frame, "p0_pelvis": p0.tolist(), "targets": []}
    for i, (name, sh) in enumerate(SHIFTS):
        tgt = p0 + np.array(sh)
        arm = "right" if tgt[1] <= 0 else "right"  # the demo clip is a right-arm clip; reach is checked for the right arm
        reach = is_reachable(tgt, "pelvis", arm, pelvis_height_m=float(m.root_pos[0, 2]))
        r = correct_motion(m, tgt)
        print(i, name, "reachable", tuple(reach), "ok", r.ok, {k: r.report.get(k) for k in ("delta_m", "residual_m", "iters")})
        save_npz(r.motion, str(DEMO / f"t{i}.npz"))
        info["targets"].append(dict(name=name, shift=sh, target_pelvis=tgt.tolist(), report=r.report, ok=r.ok, reachable=list(reach)))
    (DEMO / "demo.json").write_text(json.dumps(info, indent=1, default=float))


def render(out: str) -> None:
    import mujoco

    from agentic_humanoids.frames import quat_to_mat
    from agentic_humanoids.render.config import load_config
    from agentic_humanoids.render.core import MotionArrays, preview_frames as render_frames
    from agentic_humanoids.render.scene import mjcf_path
    from agentic_humanoids.render.video import write_video
    from agentic_humanoids.schemas import load_npz

    info = json.loads((DEMO / "demo.json").read_text())
    orig = load_npz(str(DEMO / "orig.npz"))
    cf = info["contact_frame"]
    model = mujoco.MjModel.from_xml_path(mjcf_path(load_config()))
    data = mujoco.MjData(model)
    wid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    off = np.array([0.0415, -0.003, 0.0])  # rubber_hand origin in the wrist_yaw frame (URDF fixed joint)
    f0, f1 = 28, 130  # frames shown (start of approach -> shortly after contact + retract start)
    frames_list, titles, checks = [], [], []
    for i, t in enumerate(info["targets"]):
        m = load_npz(str(DEMO / f"t{i}.npz"))
        data.qpos[:3] = m.root_pos[cf]
        data.qpos[3:7] = m.root_quat[cf]
        data.qpos[7:36] = m.q[cf]
        mujoco.mj_forward(model, data)
        tip = data.xpos[wid] + data.xmat[wid].reshape(3, 3) @ off
        tw = quat_to_mat(m.root_quat[cf].astype(float)) @ np.array(t["target_pelvis"]) + m.root_pos[cf]
        err = float(np.linalg.norm(tip - tw))
        checks.append(err)
        print(f"target {i} {t['name']}: MuJoCo FK tip error at contact = {1000 * err:.3f} mm")
        sl = slice(f0, f1)
        prim = MotionArrays(m.q[sl], m.root_pos[sl], m.root_quat[sl], float(m.fps))
        ghost = MotionArrays(orig.q[sl], orig.root_pos[sl], orig.root_quat[sl], float(orig.fps))
        objs = [{"name": "target", "type": "sphere", "pos": tw.tolist(), "size": [0.02], "rgba": [0.95, 0.1, 0.1, 1.0]}]
        fr, fps = render_frames(prim, ghost, scene_objects=objs, title=t["name"], size=(400, 300), lookat=[0.15, -0.1, 1.0],
                                camera={"track": False, "distance": 1.3, "azimuth": 125.0, "elevation": -8.0, "lookat_z": 1.0},
                                label=f"IK err {1000 * err:.2f} mm")  # fmt: skip
        frames_list.append(fr)
        titles.append(t["name"])
    n = min(len(f) for f in frames_list)
    top = np.concatenate([frames_list[0][:n], frames_list[1][:n]], axis=2)
    bot = np.concatenate([frames_list[2][:n], frames_list[3][:n]], axis=2)
    path = write_video(np.concatenate([top, bot], axis=1), out, fps, crf=28)
    (DEMO / "mujoco_check.json").write_text(json.dumps({"tip_error_mm": [1000 * e for e in checks], "video": path}))
    print("wrote", path)


GRID_CELLS = ["x0.30_y-0.20_z1.30", "x0.30_y0.20_z1.20", "x0.30_y-0.40_z1.00", "x0.30_y0.00_z0.90"]


def render_grid(g2a: str, radius: int, cells: list[str], out: str) -> None:
    """2x2 clip of reachable cells: IK-corrected motion (robot) vs its uncorrected reference (green ghost) + target sphere."""
    import mujoco

    from agentic_humanoids.render.config import load_config
    from agentic_humanoids.render.core import MotionArrays, preview_frames as render_frames
    from agentic_humanoids.render.scene import mjcf_path
    from agentic_humanoids.render.video import write_video
    from agentic_humanoids.schemas import load_npz

    d = REPO / g2a / "motions" / f"r{radius:02d}"
    model = mujoco.MjModel.from_xml_path(mjcf_path(load_config()))
    data = mujoco.MjData(model)
    frames_list, checks = [], {}
    for cid in cells:
        m, ref = load_npz(str(d / f"{cid}.npz")), load_npz(str(d / "refs" / f"{cid}.npz"))
        cf = int(m.contact_frame)
        side = "left" if (m.end_effector or "").startswith("left") else "right"
        data.qpos[:3], data.qpos[3:7], data.qpos[7:36] = m.root_pos[cf], m.root_quat[cf], m.q[cf]
        mujoco.mj_forward(model, data)
        wid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_yaw_link")
        off = np.array([0.0415, 0.003 if side == "left" else -0.003, 0.0])  # rubber_hand origin in the wrist_yaw frame
        tip = data.xpos[wid] + data.xmat[wid].reshape(3, 3) @ off
        tw = np.asarray(m.target["world"], dtype=float)
        err = float(np.linalg.norm(tip - tw))
        ik = m.provenance.get("ik_correction", {})
        checks[cid] = {"mujoco_tip_err_mm": 1000 * err, "correction_cm": 100 * float(ik.get("delta_m", 0.0)), "arm": side}
        print(f"{cid}: arm {side}, correction {100 * float(ik.get('delta_m', 0.0)):.1f} cm, MuJoCo FK tip error {1000 * err:.3f} mm")
        sl = slice(max(cf - 40, 0), min(cf + 50, m.num_frames))
        prim = MotionArrays(m.q[sl], m.root_pos[sl], m.root_quat[sl], float(m.fps))
        ghost = MotionArrays(ref.q[sl], ref.root_pos[sl], ref.root_quat[sl], float(ref.fps))
        objs = [{"name": "target", "type": "sphere", "pos": tw.tolist(), "size": [0.02], "rgba": [0.95, 0.1, 0.1, 1.0]}]
        y, z = (float(v) for v in cid.split("_y")[1].split("_z"))
        fr, fps = render_frames(prim, ghost, scene_objects=objs, title=f"{side} hand, y {y:+.1f} z {z:.1f} m", size=(400, 300),
                                lookat=[0.15, 0.0, 1.0],
                                camera={"track": False, "distance": 1.7, "azimuth": 120.0 if side == "right" else 240.0,
                                        "elevation": -8.0, "lookat_z": 1.0},
                                label=f"IK {100 * float(ik.get('delta_m', 0.0)):.0f} cm, err {1000 * err:.1f} mm")  # fmt: skip
        frames_list.append(fr)
    n = min(len(f) for f in frames_list)
    top = np.concatenate([frames_list[0][:n], frames_list[1][:n]], axis=2)
    bot = np.concatenate([frames_list[2][:n], frames_list[3][:n]], axis=2)
    path = write_video(np.concatenate([top, bot], axis=1), out, fps, crf=28)
    (REPO / g2a / "render_check.json").write_text(json.dumps({"cells": checks, "video": str(Path(path).relative_to(REPO))}, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["make", "render", "grid"])
    ap.add_argument("--out", default="internal/results/phase1_M2A_ik_completed.mp4")
    ap.add_argument("--g2a", default="runs/ik/g2a_generated")
    ap.add_argument("--radius", type=int, default=35)
    ap.add_argument("--cells", nargs=4, default=GRID_CELLS)
    a = ap.parse_args()
    if a.stage == "make":
        make()
    elif a.stage == "render":
        render(str(REPO / a.out))
    else:
        render_grid(a.g2a, a.radius, a.cells, str(REPO / a.out))
