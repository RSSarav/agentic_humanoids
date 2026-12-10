#!/usr/bin/env python3
"""Reach servo: one proprioceptive correction of a streamed press, made while the hand holds at the standoff point.

SONIC tracks joints, not the hand, so the fist lands where the joints, the pelvis lean and the arm's sag put it, which
is not where the plan put it (sim: ~2.7 cm too far; the real G1: ~6 cm short). This tool measures that error on the
robot itself and cancels it before the straight approach starts:

1. While the reference holds the hand still (at the standoff point, then ``near_m`` in front of the face: the
   ``checkpoints`` of servo.json), average the tool centre computed from ``rt/lowstate`` (29 joint angles + pelvis
   IMU) by forward kinematics, in the frame of the feet (they do not move), and subtract the same point of the
   reference frames (their joints + root orientation).
2. Shift the rest of the reference so the hand goes ``-error`` from where it was going: per frame, a damped
   least-squares step of the arm's 7 joints (tool position moves by the correction, hand orientation kept), ramped
   in during the hold and faded out over the end of the motion. Corrections add up over the checkpoints (each one
   measures what is still wrong against the plan), bounded by ``max_correction_m``.
3. Re-send those frames to the running controller with continuing ``frame_index`` (gear_sonic_deploy's
   ``StreamedMotionMerger`` overwrites the frames not yet played and keeps the playback position; one extra hold
   frame makes the chunk end past the old one, so the merger does not reset the playback).

No correction is sent (the original plays on) when lowstate is missing, too few samples arrive, or the error is
implausible (> ``max_plausible_m``); a large error is clipped to ``max_correction_m``. Everything it did goes to the
log JSON. numpy only (+ unitree_sdk2py for lowstate); ``g1_kinematics.py`` (the generated G1 kinematics table) must
sit next to this file on the robot (``g1_task.sh setup`` copies both).

Spec: ``servo.json`` in the reference folder, written at plan time by ``agentic_humanoids.real.reach_servo``.

Example (all joints at zero, pelvis level: the fist's front centre in the feet frame):
    >>> import numpy as np
    >>> np.round(tool_in_feet(np.zeros(29), [1.0, 0, 0, 0], "right", [0.1315, -0.003, 0.0])[0], 3).tolist()
    [0.296, -0.152, 0.887]
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time

import numpy as np

try:
    import g1_kinematics as K  # robot: copied next to this file
except ImportError:  # repo checkout
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
    from agentic_humanoids.adapter import g1_kinematics as K

__all__ = ["quat_to_rot", "fk", "tool_in_feet", "plan_correction", "measure_error", "LowState", "prepare", "run"]

FPS = 50.0


def quat_to_rot(q) -> np.ndarray:
    """Rotation matrix of a wxyz quaternion (normalised first).

    >>> quat_to_rot([1.0, 0, 0, 0]).tolist()
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    """
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])  # fmt: skip


_POS = np.asarray(K.BODY_POS, float)
_ROT = np.stack([quat_to_rot(q) for q in K.BODY_QUAT_WXYZ])
_AX = np.asarray(K.JOINT_AXIS, float)
_JOINT_OF_BODY = {b: j for j, b in enumerate(K.JOINT_BODY)}
_IDX = {n: i for i, n in enumerate(K.BODY_NAMES)}


def _axis_rot(a: np.ndarray, t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    x, y, z = a
    C = 1.0 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])  # fmt: skip


def fk(q29, R0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Body positions (30, 3) and rotations (30, 3, 3) with the pelvis at the origin, oriented ``R0``; ``q29`` in
    MuJoCo / SDK order (as ``rt/lowstate``).

    >>> p, r = fk(np.zeros(29), np.eye(3))
    >>> p[_IDX["left_ankle_roll_link"]].round(4).tolist()
    [-0.0, 0.1185, -0.7569]
    """
    q = np.asarray(q29, float)
    n = len(K.BODY_NAMES)
    P, R = np.zeros((n, 3)), np.zeros((n, 3, 3))
    R[0] = R0
    for b in range(1, n):
        pa = K.BODY_PARENT[b]
        Rb = _ROT[b]
        j = _JOINT_OF_BODY.get(b)
        if j is not None:
            Rb = Rb @ _axis_rot(_AX[j], q[j])
        P[b] = P[pa] + R[pa] @ _POS[b]
        R[b] = R[pa] @ Rb
    return P, R


def _level(quat) -> np.ndarray:
    R = quat_to_rot(quat)
    y = math.atan2(R[1, 0], R[0, 0])
    c, s = math.cos(-y), math.sin(-y)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R


def tool_in_feet(q29, quat_wxyz, side: str, tool_wrist) -> tuple[np.ndarray, np.ndarray]:
    """Tool point (3,) and wrist-yaw-link rotation (3, 3) in the frame of the feet: origin at the soles' centre (z at
    the soles), x along the feet's mean heading. The pelvis orientation is the IMU's, levelled (yaw dropped), so only
    joints and pitch / roll matter; two states of a robot whose feet did not move are compared point for point."""
    P, R = fk(q29, _level(quat_wxyz))
    pts, yaws = [], []
    for foot in ("left_ankle_roll_link", "right_ankle_roll_link"):
        b = _IDX[foot]
        cs, rad = K.FOOT_SPHERES[foot]
        pts += [P[b] + R[b] @ np.asarray(c, float) for c in cs]
        yaws.append(R[b][:, 0])
    pts = np.asarray(pts)
    o = np.array([pts[:, 0].mean(), pts[:, 1].mean(), pts[:, 2].min() - rad])
    hx = yaws[0] + yaws[1]
    y = math.atan2(hx[1], hx[0])
    c, s = math.cos(-y), math.sin(-y)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    w = _IDX[f"{side}_wrist_yaw_link"]
    return Rz @ (P[w] + R[w] @ np.asarray(tool_wrist, float) - o), Rz @ R[w]


def _rotvec(R: np.ndarray) -> np.ndarray:
    a = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v * (0.5 if a < 1e-6 else a / (2.0 * math.sin(a)))


def plan_correction(q_mj: np.ndarray, quat: np.ndarray, spec: dict, frames) -> np.ndarray:
    """Per frame ``k`` of ``frames``, the 7x3 map ``M_k`` (arm joint change per unit tool shift) of a damped
    least-squares step that moves the tool and keeps the hand's orientation (rows weighted ``rot_weight_m``).
    ``q_mj`` (N, 29) MuJoCo order, ``quat`` (N, 4) root wxyz of the reference."""
    side, tw = spec["side"], np.asarray(spec["tool_wrist"], float)
    arm = np.asarray(spec["arm_mj"], int)
    lam, wr, h = float(spec["dls_lambda"]), float(spec["rot_weight_m"]), 1e-4
    out = np.zeros((len(frames), 7, 3))
    for i, k in enumerate(frames):
        p0, R0 = tool_in_feet(q_mj[k], quat[k], side, tw)
        J = np.zeros((6, 7))
        for c, j in enumerate(arm):
            qq = q_mj[k].copy()
            qq[j] += h
            p1, R1 = tool_in_feet(qq, quat[k], side, tw)
            J[:3, c] = (p1 - p0) / h
            J[3:, c] = wr * _rotvec(R1 @ R0.T) / h
        A = J @ J.T + lam * lam * np.eye(6)
        out[i] = (J.T @ np.linalg.solve(A, np.eye(6)))[:, :3]
    return out


def measure_error(samples, t_play0: float, ref_tool: np.ndarray, window) -> tuple[np.ndarray | None, int]:
    """Mean of (measured - reference) tool position over the lowstate samples whose playback frame
    ``(t - t_play0) * 50`` falls in ``window`` = [a, b); ``samples``: (t_wall, tool (3,)); ``ref_tool`` (N, 3)."""
    a, b = window
    d = []
    for t, p in samples:
        f = int(round((t - t_play0) * FPS))
        if a <= f < b and f < len(ref_tool):
            d.append(np.asarray(p) - ref_tool[f])
    return (np.mean(d, 0) if d else None), len(d)


class LowState:
    """``rt/lowstate`` subscriber (unitree_sdk2py): keeps (wall time, q29, imu quat) samples of the last 10 s."""

    def __init__(self, iface: str, domain: int = 0):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

        self.lock, self.buf = threading.Lock(), []
        ChannelFactoryInitialize(domain, iface)
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._on, 10)

    def _on(self, msg):
        s = (time.time(), [msg.motor_state[i].q for i in range(29)], list(msg.imu_state.quaternion))
        with self.lock:
            self.buf.append(s)
            if len(self.buf) > 6000:
                del self.buf[:1000]

    def since(self, t0: float):
        with self.lock:
            return [s for s in self.buf if s[0] >= t0]


def prepare(ref: dict, spec: dict, stride: int = 5) -> dict:
    """Everything the servo needs before the motion is sent: the reference tool path up to the last measurement
    window and the correction maps of every frame from the first checkpoint on (computed every ``stride`` frames,
    linear in between: the arm's Jacobian changes slowly)."""
    t0 = time.time()
    jp, bq = ref["joint_pos"], ref["body_quat"]
    mj = np.asarray(spec["mj_from_il"], int)
    q_mj, quat = jp[:, mj].astype(float), bq[:, 0].astype(float)
    cps = spec["checkpoints"]
    n, k0, last = len(jp), int(cps[0]["apply_from"]), int(cps[-1]["measure"][1])
    tw = np.asarray(spec["tool_wrist"], float)
    ref_tool = np.array([tool_in_feet(q_mj[k], quat[k], spec["side"], tw)[0] for k in range(min(n, last + 1))])
    knots = sorted(set(list(range(k0, n, stride)) + [n - 1]))
    Mk = plan_correction(q_mj, quat, spec, knots)
    fr = np.arange(k0, n)
    M = np.stack([np.stack([np.interp(fr, knots, Mk[:, i, j]) for j in range(3)], -1) for i in range(7)], 1)
    return {"ref": ref, "spec": spec, "ref_tool": ref_tool, "M": M, "k0": k0, "precompute_s": round(time.time() - t0, 3)}


def run(sock, pack, ctx: dict, t_send: float, low: LowState | None, log_path: str | None) -> dict:
    """The servo for one streamed reference (``ctx`` from :func:`prepare`), from its send time: at each checkpoint
    wait for its measurement window, measure the tool against the plan, and re-send the frames not yet played with
    the accumulated correction (``total -= gain * error``, ramped from the previous total) on ``sock`` (``pack``:
    stream_motion's packer). Returns (and writes) the log; a checkpoint that cannot measure changes nothing."""
    ref, spec, ref_tool, M, k0 = ctx["ref"], ctx["spec"], ctx["ref_tool"], ctx["M"], ctx["k0"]
    jp, jv, bq = ref["joint_pos"], ref["joint_vel"], ref["body_quat"]
    mj_from_il = np.asarray(spec["mj_from_il"], int)  # q_mj = q_il[mj_from_il]: MuJoCo joint m is IsaacLab column mj_from_il[m]
    arm_il = mj_from_il[np.asarray(spec["arm_mj"], int)]
    lo, hi = np.asarray(K.MJCF_LOWER)[spec["arm_mj"]], np.asarray(K.MJCF_UPPER)[spec["arm_mj"]]
    n = len(jp)
    side, tw = spec["side"], np.asarray(spec["tool_wrist"], float)
    t_play0 = t_send + float(spec["latency_s"])
    log = {"spec": {k: spec.get(k) for k in ("checkpoints", "max_correction_m", "gain", "latency_s")},
           "precompute_s": ctx["precompute_s"], "t_send": round(t_send, 3), "checkpoints": [], "sent": False}
    total = np.zeros(3)
    jp_cur = jp.astype(float).copy()
    fo_a, fo_b = spec["fade_out"]
    ramp = max(1, int(spec["ramp_frames"]))
    for ci, cp in enumerate(spec["checkpoints"]):
        a, b = cp["measure"]
        rec: dict = {"measure": [a, b], "sent": False}
        log["checkpoints"].append(rec)
        while time.time() < t_play0 + b / FPS + 0.05:
            time.sleep(0.005)
        if low is None:
            rec["reason"] = "no lowstate subscriber"
            continue
        raw = [r for r in low.since(t_play0 + a / FPS - 0.02) if r[0] <= t_play0 + b / FPS + 0.02]
        raw = raw[:: max(1, len(raw) // 60)]  # the robot's 500 Hz: FK on <= ~60 samples keeps this well under the lead
        t_fk = time.time()
        off = np.asarray(spec.get("joint_offsets_rad") or np.zeros(29), float)  # raw encoder reading - true angle
        e, ns = measure_error([(t, tool_in_feet(np.asarray(q) - off, qu, side, tw)[0]) for t, q, qu in raw], t_play0,
                              ref_tool, (a, b))
        rec["samples"], rec["fk_s"] = ns, round(time.time() - t_fk, 3)
        if e is None or ns < int(spec["min_samples"]):
            rec["reason"] = f"too few lowstate samples in the window ({ns})"
            continue
        rec["error_m"] = np.round(e, 4).tolist()
        if spec.get("lateral_only"):
            nrm = np.asarray(spec["normal"], float)
            e = e - nrm * float(e @ nrm)
        mag = float(np.linalg.norm(e))
        if mag > float(spec["max_plausible_m"]):
            rec["reason"] = f"implausible error {mag:.3f} m (> {spec['max_plausible_m']}): not corrected"
            continue
        if mag < float(spec["min_correction_m"]):
            rec["reason"] = f"error {mag:.4f} m below {spec['min_correction_m']}: nothing to correct"
            continue
        if spec.get("measure_only"):  # first runs on a robot: log what it would correct, change nothing
            rec["reason"] = "measure only"
            continue
        new = total - float(spec["gain"]) * e
        cap = float(spec["max_correction_m"])
        if np.linalg.norm(new) > cap:  # the accumulated correction is bounded too
            new = new * cap / np.linalg.norm(new)
        now_f = int(math.floor((time.time() - t_play0) * FPS))
        s0 = max(k0, now_f + int(spec["lead_frames"]))
        if s0 >= n - 2:
            rec["reason"] = f"too late: playback at frame {now_f} of {n}"
            continue
        jp2 = jp_cur.copy()
        for k in range(s0, n):
            w = min(1.0, (k - s0 + 1) / ramp)
            c = total + (new - total) * w
            if k >= fo_a:
                c = c * max(0.0, 1.0 - (k - fo_a + 1) / max(1, fo_b - fo_a))
            jp2[k, arm_il] = np.clip(jp[k, arm_il] + M[k - k0] @ c, lo + 0.01, hi - 0.01)
        d = np.gradient(jp2 - jp.astype(float), 1.0 / FPS, axis=0)
        jv2 = jv.astype(float) + d
        extra = ci + 1  # hold frames: each chunk ends past the last one, so the merger never resets the playback
        sel = list(range(s0, n)) + [n - 1] * extra
        vel = np.vstack([jv2[s0:], np.zeros((extra, jv2.shape[1]))])
        sock.send(pack({"joint_pos": jp2[sel].astype(np.float32), "joint_vel": vel.astype(np.float32),
                        "body_quat": bq[sel], "frame_index": np.arange(s0, n + extra, dtype=np.int64),
                        "catch_up": np.array([False])}, spec.get("topic", "pose")))  # fmt: skip
        total, jp_cur = new, jp2
        rec.update(sent=True, total_correction_m=np.round(total, 4).tolist(), from_frame=int(s0), playback_frame=now_f,
                   max_dq_rad=round(float(np.abs(jp2[:, arm_il] - jp[:, arm_il]).max()), 4))
        log.update(sent=True, correction_m=rec["total_correction_m"])
        print(f"reach_servo: checkpoint {ci}: error {rec['error_m']} m -> total correction {rec['total_correction_m']} m "
              f"from frame {s0}", flush=True)
    return _write(log, log_path)


def _write(log: dict, path: str | None) -> dict:
    done = [c for c in log["checkpoints"] if c.get("sent")]
    print(f"reach_servo: {len(done)} of {len(log['checkpoints'])} corrections sent; total {log.get('correction_m')} m; "
          + "; ".join(c["reason"] for c in log["checkpoints"] if c.get("reason")), flush=True)
    if path:
        with open(path, "w") as f:
            json.dump(log, f, indent=1)
    return log
