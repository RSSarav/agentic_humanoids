"""CanonicalMotion -> gear_sonic_deploy reference folder (50 Hz CSVs), with the checks a real gantry run needs.

Steps (all existing adapter helpers except the padding): ``adapter.timescale.time_scale`` (slow down) ->
``adapter.resample.resample`` (50 Hz) -> minimum-jerk return of the arm to the clip's first frame -> lead-in and
lead-out at the controller's own default pose (``export.start_pose: controller_default``): hold it, blend to the clip's
stance with the feet planted, and back at the end. The deploy holds that pose until "]" (so "]" asks for no jump) and
wraps to frame 0 when a motion ends (so the last frame must equal the first) -> ``adapter.fk.fk_bodies`` for the
14 SONIC bodies -> IsaacLab joint order (``schemas.g1.IL_FROM_MJ``). The folder itself is written by the deploy repo's
own ``reference/convert_motions.py`` (``convert_single_motion``), loaded from the deploy checkout.

Example:
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> from agentic_humanoids.real.config import load_real_config
    >>> cfg = load_real_config()
    >>> arrays, info = sonic_arrays(CanonicalMotion.standing(40, fps=20.0), cfg.export)
    >>> arrays["joint_pos"].shape, arrays["body_pos_w"].shape, info["fps"]
    ((596, 29), (596, 14, 3), 50.0)
    >>> safety_check(arrays, info, cfg.safety)["passed"]
    True
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies
from agentic_humanoids.frames import mat_to_quat
from agentic_humanoids.real.config import ExportCfg, SafetyCfg
from agentic_humanoids.schemas import CanonicalMotion
from agentic_humanoids.schemas.g1 import IL_FROM_MJ

__all__ = ["SONIC_BODIES", "SONIC_BODY_INDEXES", "FPS", "sonic_arrays", "safety_check", "load_writer",
           "write_reference_folder"]

FPS = 50.0
#: the 14 bodies of a SONIC reference (gear_sonic_deploy reference/*/metadata.txt "Body part indexes")
SONIC_BODIES = ("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
                "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
                "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link")  # fmt: skip
#: their indexes in IsaacLab body order (as the deploy's metadata.txt lists them)
SONIC_BODY_INDEXES = np.array([0, 4, 10, 18, 5, 11, 19, 9, 16, 22, 28, 17, 23, 29], dtype=np.int64)
_MJ_IDX = [BODY_NAMES.index(n) for n in SONIC_BODIES]
_LEGS = slice(0, 12)  # MuJoCo order: 12 leg joints first


def _min_jerk(n: int) -> np.ndarray:
    s = np.linspace(0.0, 1.0, max(n, 2))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)  # fmt: skip


def sonic_arrays(motion: CanonicalMotion, cfg: ExportCfg) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Arrays for ``convert_single_motion`` plus an info dict (``fps``, ``press_frame``, ``duration_s``, ...).

    ``motion`` should be in the robot_base frame (pelvis at xy 0, yaw 0): SONIC tracks joint angles and the body poses
    of this frame; it does not track the root position.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> a, i = sonic_arrays(CanonicalMotion.standing(40, fps=20.0), load_real_config().export)
        >>> float(np.abs(a["joint_pos"][0] - a["joint_pos"][-1]).max()), i["press_frame"] is None
        (0.0, True)
    """
    from agentic_humanoids.adapter.resample import resample
    from agentic_humanoids.adapter.timescale import time_scale

    m = time_scale(motion, float(cfg.slow_down_factor), method="cubic") if cfg.slow_down_factor > 1.0 else motion
    m50 = resample(m, FPS, method="cubic", clamp=True)
    q, rp, rq = (np.asarray(x, np.float64) for x in (m50.q, m50.root_pos, m50.root_quat))
    n0, nb, ne = int(round(cfg.start_hold_s * FPS)), int(round(cfg.end_blend_s * FPS)), int(round(cfg.end_hold_s * FPS))
    s = _min_jerk(nb)[:, None]
    # task segment: the clip, then its end blended back to its first frame (arm down, legs never move here)
    q = np.concatenate([q, q[-1] + s * (q[0] - q[-1])])
    rp = np.concatenate([rp, rp[-1] + s * (rp[0] - rp[-1])])
    rq = np.concatenate([rq, np.repeat(rq[:1], nb, 0)])  # root yaw is constant here
    q[-1], rp[-1] = q[0], rp[0]
    if cfg.start_pose == "controller_default":
        # The deploy holds default_angles until "]" and wraps to frame 0 when the motion ends: start and end there, and
        # blend to/from the clip's stance with the feet planted (pelvis placed from the feet, as in real.capture).
        from agentic_humanoids.real.capture import pelvis_pose_from_state

        qd = np.asarray(cfg.controller_default_q_mj, float)
        npb = int(round(cfg.pose_blend_s * FPS))
        b = _min_jerk(npb)[:, None]
        qb = qd + b * (q[0] - qd)
        off = rp[0] - pelvis_pose_from_state(q[0], [1.0, 0.0, 0.0, 0.0])[0].pos
        rb = np.array([pelvis_pose_from_state(x, [1.0, 0.0, 0.0, 0.0])[0].pos for x in qb]) + off
        lead_q, lead_r = np.concatenate([np.repeat(qd[None], n0, 0), qb]), np.concatenate([np.repeat(rb[:1], n0, 0), rb])
        tail_q, tail_r = np.concatenate([qb[::-1], np.repeat(qd[None], ne, 0)]), np.concatenate([rb[::-1], np.repeat(rb[:1], ne, 0)])
    else:
        lead_q, lead_r = np.repeat(q[:1], n0, 0), np.repeat(rp[:1], n0, 0)
        tail_q, tail_r = np.repeat(q[:1], ne, 0), np.repeat(rp[:1], ne, 0)
    task = (len(lead_q), len(lead_q) + len(q))
    q = np.concatenate([lead_q, q, tail_q])
    rp = np.concatenate([lead_r, rp, tail_r])
    rq = np.concatenate([np.repeat(rq[:1], len(lead_q), 0), rq, np.repeat(rq[:1], len(tail_q), 0)])
    dt = 1.0 / FPS
    pos, rot = fk_bodies(q, rp, rq)
    bp = pos[:, _MJ_IDX]
    bq = np.array([[mat_to_quat(rot[t, j]) for j in _MJ_IDX] for t in range(len(q))])
    for t in range(1, len(bq)):  # continuous quaternion sign
        bq[t, (bq[t] * bq[t - 1]).sum(-1) < 0] *= -1
    bv = np.gradient(bp, dt, axis=0)
    bw = 2.0 * _quat_mul(np.gradient(bq, dt, axis=0), bq * np.array([1.0, -1.0, -1.0, -1.0]))[..., 1:]
    q_il = q[:, IL_FROM_MJ]
    arrays = {"joint_pos": q_il.astype(np.float32), "joint_vel": np.gradient(q_il, dt, axis=0).astype(np.float32),
              "body_pos_w": bp.astype(np.float32), "body_quat_w": bq.astype(np.float32),
              "body_lin_vel_w": bv.astype(np.float32), "body_ang_vel_w": bw.astype(np.float32),
              "_body_indexes": SONIC_BODY_INDEXES.copy(), "time_step_total": np.int64(len(q))}  # fmt: skip
    press = None
    if m.contact_frame is not None:
        press = task[0] + int(round(m.contact_frame / float(m.fps) * FPS))
    info = {"fps": FPS, "num_frames": int(len(q)), "duration_s": round(len(q) / FPS, 3), "press_frame": press,
            "press_time_s": None if press is None else round(press / FPS, 3), "slow_down_factor": cfg.slow_down_factor,
            "start_pose": cfg.start_pose, "task_frames": [int(task[0]), int(task[1])],
            "q_mj": q, "root_pos": rp, "root_quat": rq}  # fmt: skip
    return arrays, info


def safety_check(arrays: dict[str, np.ndarray], info: dict[str, Any], cfg: SafetyCfg) -> dict[str, Any]:
    """Gantry checks on an exported motion: joint speed, legs and pelvis still during the arm motion (they move only in
    the start/end blends to the controller's default pose), last frame == first, joint limits.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> c = load_real_config()
        >>> a, i = sonic_arrays(CanonicalMotion.standing(40, fps=20.0), c.export)
        >>> sorted(safety_check(a, i, c.safety)["metrics"])[:3]
        ['joint_limit_violations', 'leg_motion_rad', 'max_joint_speed_rad_s']
    """
    from agentic_humanoids.adapter.validate import validate_arrays

    q = info["q_mj"]
    a, b = info.get("task_frames", [0, len(q)])  # legs/pelvis may move only in the start/end pose blends
    met = {
        "max_joint_speed_rad_s": float(np.abs(arrays["joint_vel"]).max()),
        "leg_motion_rad": float(np.ptp(q[a:b, _LEGS], axis=0).max()),
        "root_motion_m": float(np.ptp(info["root_pos"][a:b], axis=0).max()),
        "start_end_diff_rad": float(np.abs(q[-1] - q[0]).max()),
        "pose_blend_max_leg_speed_rad_s": float(np.abs(np.gradient(q[:, _LEGS], 1.0 / FPS, axis=0)).max()),
    }
    rep = validate_arrays(q, info["root_pos"], info["root_quat"], FPS)
    met["joint_limit_violations"] = len([e for e in rep.errors if e.code in ("JOINT_LIMIT", "JOINT_LIMITS")])
    fails = []
    if met["max_joint_speed_rad_s"] > cfg.max_joint_speed_rad_s:
        fails.append(f"joint speed {met['max_joint_speed_rad_s']:.2f} > {cfg.max_joint_speed_rad_s} rad/s")
    if met["leg_motion_rad"] > cfg.max_leg_motion_rad:
        fails.append(f"legs move {met['leg_motion_rad']:.4f} > {cfg.max_leg_motion_rad} rad")
    if met["root_motion_m"] > cfg.max_root_motion_m:
        fails.append(f"pelvis moves {met['root_motion_m']:.4f} > {cfg.max_root_motion_m} m")
    if met["start_end_diff_rad"] > cfg.start_end_match_rad:
        fails.append(f"last frame differs from the first by {met['start_end_diff_rad']:.4f} rad")
    fails += [f"validation {e.code}: {e.message}" for e in rep.errors]
    return {"passed": not fails, "failures": fails, "metrics": met}


def load_writer(sonic_deploy_dir: str | Path) -> Any:
    """``convert_single_motion`` from ``<deploy>/reference/convert_motions.py`` (the deploy's own writer).

    Example (needs the deploy checkout)::

        load_writer(hosts["AH_SONIC_DEPLOY_DIR"]).__name__      # 'convert_single_motion'
    """
    p = Path(sonic_deploy_dir) / "reference" / "convert_motions.py"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found (set AH_SONIC_DEPLOY_DIR in configs/real/hosts.env)")
    spec = importlib.util.spec_from_file_location("sonic_convert_motions", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.convert_single_motion


def write_reference_folder(arrays: dict[str, np.ndarray], out_dir: str | Path, motion_name: str, writer: Any) -> Path:
    """Write ``<out_dir>/<motion_name>/`` (joint/body CSVs, metadata.txt, info.txt) with the deploy's writer.

    ``out_dir`` is what ``MOTION_DIR`` / the deploy's motion argument points to.

    Example (needs the deploy checkout)::

        write_reference_folder(arrays, "runs/real/x/reference", "press_stand", load_writer(deploy_dir))
    """
    d = Path(out_dir) / motion_name
    d.mkdir(parents=True, exist_ok=True)
    if not writer(motion_name, arrays, str(d)):
        raise RuntimeError(f"convert_single_motion failed for {d}")
    return d
