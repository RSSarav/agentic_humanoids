"""Evaluate a MuJoCo sim2sim run of an exported reference (``scripts/real/sim_gate.sh``) against the plan.

Reads the deploy's CSV logs (``q.csv``, ``motion_playing.csv``, ``base_quat.csv``; motor order = MuJoCo order, one row
per 20 ms control tick) and the sim's status lines (``pelvis_z=``), and checks around the planned press (forward
kinematics of the measured joints in the gravity-levelled pelvis frame, from the IMU quaternion):

* reach: the fist's furthest point along x gets within ``max_reach_shortfall_m`` of the planned hand x,
* aim: y/z error when the fist first reaches the box face, and overshoot past the plan,
* pressing-arm tracking, leg drift (SONIC balances a reach with knees/waist; a loose bound), and no fall.

Example:
    >>> parse_pelvis_z("[sim] t=1.0s rtf=1.00 pelvis_z=0.784 band=on\\n[sim] t=2.0s pelvis_z=0.779 band=on\\n")
    [0.784, 0.779]
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.real.config import SimGateCfg
from agentic_humanoids.schemas.g1 import MJ_FROM_IL

__all__ = ["parse_pelvis_z", "parse_pose_xy_yaw", "load_deploy_csv", "start_transition", "evaluate_gate", "evaluate_walk"]

_ARM = {"right": slice(22, 29), "left": slice(15, 22)}
_LEGS = slice(0, 12)


def _levelled(quat_wxyz: np.ndarray) -> np.ndarray:
    from agentic_humanoids.frames import mat_to_quat, quat_to_mat

    R = quat_to_mat(np.asarray(quat_wxyz, float) / np.linalg.norm(quat_wxyz))
    y = np.arctan2(R[1, 0], R[0, 0])
    c, s_ = np.cos(-y), np.sin(-y)
    return mat_to_quat(np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]) @ R)


def parse_pelvis_z(text: str) -> list[float]:
    """Pelvis heights from ``headless_sim.py`` status lines.

    Example:
        >>> parse_pelvis_z("no numbers here")
        []
    """
    return [float(v) for v in re.findall(r"pelvis_z=([-0-9.]+)", text)]


def parse_pose_xy_yaw(text: str) -> list[tuple[float, float, float]]:
    """Pelvis ``(x, y, yaw_deg)`` from ``headless_sim.py`` status lines (lines without ``yaw=`` are skipped).

    Example:
        >>> parse_pose_xy_yaw("[sim] t=1.0s xy=(+0.010,-0.002) yaw=+0.5 pelvis_z=0.78\\n[sim] t=2.0s xy=(+0.40,+0.01) pelvis_z=0.78")
        [(0.01, -0.002, 0.5)]
    """
    pat = r"xy=\(([-+0-9.]+),([-+0-9.]+)\) yaw=([-+0-9.]+)"
    return [(float(a), float(b), float(c)) for a, b, c in re.findall(pat, text)]


def evaluate_walk(sim_log_text: str, plans: list[dict[str, Any]], cfg: SimGateCfg) -> dict[str, Any]:
    """How far the robot walked in the sim vs the walk plans (``orchestrator.walk.plan_walk``), in the start frame.

    ``sim_log_text``: the status lines printed while the walks ran (``walk_window``). Reports ``commanded_m``,
    ``measured_m``, ``error_m`` (|measured - commanded|), ``heading_change_deg``; ``failures`` only for a fall or a
    heading change above ``max_walk_heading_deg``. The position error is reported, not gated: on the robot
    ``g1_task.sh run`` re-perceives after the walk and plans the press from where the robot really stands.

    Example:
        >>> from agentic_humanoids.real.config import SimGateCfg
        >>> log = "[sim] t=1s xy=(+0.000,+0.000) yaw=+0.0 pelvis_z=0.78\\n[sim] t=5s xy=(+0.450,-0.020) yaw=+2.0 pelvis_z=0.77"
        >>> w = evaluate_walk(log, [{"needed": True, "displacement_m": [0.5, 0.0]}], SimGateCfg())
        >>> w["measured_m"], w["error_m"], w["failures"]
        ([0.45, -0.02], 0.0539, [])
    """
    cmd = np.zeros(2)
    for p in plans:
        if p.get("needed") and not p.get("error"):
            cmd += np.asarray(p["displacement_m"], float)
    poses = parse_pose_xy_yaw(sim_log_text)
    out: dict[str, Any] = {"commanded_m": np.round(cmd, 4).tolist(), "measured_m": None, "error_m": None,
                           "heading_change_deg": None, "failures": []}  # fmt: skip
    if len(poses) < 2:
        out["failures"].append("no sim pose lines while walking (headless_sim.py without yaw=?)")
        return out
    (x0, y0, a0), (x1, y1, a1) = poses[0], poses[-1]
    meas = np.array([x1 - x0, y1 - y0])
    dyaw = (a1 - a0 + 180.0) % 360.0 - 180.0
    out.update(measured_m=np.round(meas, 4).tolist(), error_m=round(float(np.linalg.norm(meas - cmd)), 4),
               heading_change_deg=round(dyaw, 1))
    zs = parse_pelvis_z(sim_log_text)
    if zs and min(zs) < cfg.min_pelvis_height_m:
        out["failures"].append(f"pelvis dropped to {min(zs):.3f} m while walking (< {cfg.min_pelvis_height_m}): fall")
    if abs(dyaw) > cfg.max_walk_heading_deg:
        out["failures"].append(f"heading changed {dyaw:+.1f} deg while walking (> {cfg.max_walk_heading_deg})")
    return out


def load_deploy_csv(path: str | Path) -> np.ndarray:
    """Data columns (after ``index,time_ms,time_realtime_ms,time_monotonic_ms,ros_timestamp``) of one deploy CSV log.

    Example (a deploy log folder is needed)::

        load_deploy_csv("logs/.../deploy/q.csv").shape      # (rows, 29)
    """
    a = np.genfromtxt(path, delimiter=",", skip_header=1)
    return np.atleast_2d(a)[:, 5:]


def start_transition(deploy_dir: str | Path, seconds: float = 1.0) -> dict[str, Any]:
    """Peak joint speed / torque in the first ``seconds`` after "]" (first non-zero policy action) and in the 0.5 s before.

    "]" moves the robot from the controller's start pose to frame 0 of the reference; this measures how hard.

    Example (a deploy log folder is needed)::

        start_transition("logs/gate/deploy")["after_max_dq_rad_s"]      # e.g. 4.2
    """
    d = Path(deploy_dir)
    act = load_deploy_csv(d / "action.csv")
    dq = load_deploy_csv(d / "dq.csv")
    tau = load_deploy_csv(d / "motor_torque.csv")
    n = min(len(act), len(dq), len(tau))
    on = np.flatnonzero(np.abs(act[:n]).max(1) > 1e-6)
    if len(on) == 0:
        return {}
    k, w = int(on[0]), int(round(seconds * 50))
    a, b = slice(k, min(k + w, n)), slice(max(k - 25, 0), k)
    out = {"after_max_dq_rad_s": float(np.abs(dq[a]).max()), "after_max_tau_nm": float(np.abs(tau[a]).max()),
           "after_max_dq_joint": int(np.abs(dq[a]).max(0).argmax())}  # fmt: skip
    if k > 0:
        out.update(before_max_dq_rad_s=float(np.abs(dq[b]).max()), before_max_tau_nm=float(np.abs(tau[b]).max()))
    return out


def evaluate_gate(deploy_dir: str | Path, joint_pos_il: np.ndarray, press_frame: int | None, sim_log_text: str,
                  cfg: SimGateCfg, arm: str = "right", press_depth_m: float = 0.0,
                  task_frames: list[int] | None = None, start_edge: str = "first") -> dict[str, Any]:  # fmt: skip
    """Gate verdict ``{"passed", "failures", "metrics"}`` for one played reference.

    ``joint_pos_il``: the exported ``joint_pos`` (T, 29, IsaacLab order). The first rising edge of ``motion_playing``
    is the start of the play; reference frame ``i`` is compared with log row ``start + i``. ``arm``: the pressing arm
    (API-1 mirrors to the left arm for targets left of the pelvis). ``press_depth_m``: how far past the box face the plan
    aims; the fist "reaches the face" when its x gets within that of the planned hand x, and the aim error is measured
    at that first moment. ``task_frames``: ``[start, end)`` of the arm motion in the reference (legs are planned still
    there; outside it they blend to/from the controller's default pose); leg drift is measured inside it.
    ``start_edge``: ``"last"`` aligns on the last rising edge instead (after a walk the planner motion plays first).

    Example (a deploy log folder is needed)::

        evaluate_gate("logs/gate/deploy", arrays["joint_pos"], 245, open("logs/gate/sim.log").read(), cfg.sim_gate)
    """
    from agentic_humanoids.adapter.fk import effector_pos

    d = Path(deploy_dir)
    q = load_deploy_csv(d / "q.csv")
    playing = load_deploy_csv(d / "motion_playing.csv")[:, 0]
    n = min(len(q), len(playing))
    q, playing = q[:n], playing[:n]
    ref = np.asarray(joint_pos_il, float)[:, MJ_FROM_IL]
    starts = np.flatnonzero(np.diff((playing > 0.5).astype(int)) == 1) + 1
    fails: list[str] = []
    met: dict[str, Any] = {"log_rows": int(n), "ref_frames": int(len(ref))}
    if len(starts) == 0:
        return {"passed": False, "failures": ["the motion never started playing (motion_playing stayed 0)"], "metrics": met}
    s = int(starts[-1] if start_edge == "last" else starts[0])
    e = min(s + len(ref), n)
    seg, r = q[s:e], ref[: e - s]
    met["played_frames"] = int(e - s)
    if e - s < len(ref):
        fails.append(f"log ends {len(ref) - (e - s)} frames before the reference does")
    arm_err = np.abs(seg[:, _ARM[arm]] - r[:, _ARM[arm]])
    met["arm"] = arm
    met["arm_err_mean_rad"] = float(arm_err.mean())
    met["arm_err_max_rad"] = float(arm_err.max())
    ta, tb = task_frames if task_frames else (0, e - s)
    ta, tb = min(ta, e - s - 1), min(tb, e - s)
    met["leg_drift_rad"] = float(np.abs(seg[ta:tb, _LEGS] - seg[ta, _LEGS]).max())
    eff = f"{arm}_rubber_hand"
    ident = (np.zeros((1, 3)), np.array([[1.0, 0.0, 0.0, 0.0]]))
    bq_path = d / "base_quat.csv"
    bq = load_deploy_csv(bq_path)[:n] if bq_path.exists() else np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    if press_frame is not None and press_frame < e - s:
        hp = effector_pos(r[press_frame][None], *ident, eff)[0]
        w = int(round(cfg.window_s * 50))
        ks = range(max(0, press_frame - w), min(e - s, press_frame + w + 1))
        hl = np.array([effector_pos(seg[k][None], np.zeros((1, 3)), _levelled(bq[s + k])[None], eff)[0] for k in ks])
        j = int(hl[:, 0].argmax())
        short = float(hp[0] - hl[j, 0])
        touch = np.flatnonzero(hl[:, 0] >= hp[0] - press_depth_m)
        jc = int(touch[0]) if len(touch) else j  # first moment at the box face (else the furthest point)
        aim = float(np.linalg.norm(hl[jc, 1:] - hp[1:]))
        met["face_reached_at_s"] = round((list(ks)[jc] - press_frame) / 50.0, 2) if len(touch) else None
        met["aim_err_yz_m"] = np.round(hl[jc, 1:] - hp[1:], 4).tolist()  # + = left / up of the plan
        hm = effector_pos(seg[press_frame][None], *ident, eff)[0]
        met.update(hand_planned_pelvis=np.round(hp, 4).tolist(), hand_furthest_levelled=np.round(hl[j], 4).tolist(),
                   furthest_at_s=round((list(ks)[j] - press_frame) / 50.0, 2), reach_shortfall_m=round(short, 4),
                   aim_err_m=round(aim, 4), hand_err_at_press_frame_pelvis_m=round(float(np.linalg.norm(hm - hp)), 4))  # fmt: skip
        if short > cfg.max_reach_shortfall_m:
            fails.append(f"fist stops {short:.3f} m short of the planned reach (> {cfg.max_reach_shortfall_m})")
        if -short > cfg.max_overshoot_m:
            fails.append(f"fist goes {-short:.3f} m past the plan (> {cfg.max_overshoot_m})")
        if aim > cfg.max_aim_err_m:
            fails.append(f"fist {aim:.3f} m off target sideways/vertically when it reaches the face (> {cfg.max_aim_err_m})")
    else:
        fails.append("press frame not reached in the log")
    if (d / "action.csv").exists() and (d / "dq.csv").exists() and (d / "motor_torque.csv").exists():
        met["start_transition"] = start_transition(d)
    zs = parse_pelvis_z(sim_log_text)
    met["min_pelvis_z_m"] = float(min(zs)) if zs else None
    if met["arm_err_mean_rad"] > cfg.max_arm_tracking_err_rad:
        fails.append(f"{arm}-arm tracking {met['arm_err_mean_rad']:.3f} rad mean (> {cfg.max_arm_tracking_err_rad})")
    if met["leg_drift_rad"] > cfg.max_leg_drift_rad:
        fails.append(f"legs drift {met['leg_drift_rad']:.3f} rad (> {cfg.max_leg_drift_rad})")
    if zs and min(zs) < cfg.min_pelvis_height_m:
        fails.append(f"pelvis dropped to {min(zs):.3f} m (< {cfg.min_pelvis_height_m}): fall")
    return {"passed": not fails, "failures": fails, "metrics": met}
