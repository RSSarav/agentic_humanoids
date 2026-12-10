"""Plan side of the reach servo (``scripts/real/robot/reach_servo.py``): ``servo.json`` for one exported press.

The servo measures the hand on the robot (forward kinematics of ``rt/lowstate``) while the reference holds it still
at the standoff point, and re-sends the rest of the motion shifted by the measured error. This module finds that
hold in the exported arrays and writes the spec the robot tool runs from: the measurement window, the frame the
correction starts at, its ramp-in and fade-out, the arm's joints, the tool point and the limits
(``executor.servo``, :class:`~agentic_humanoids.real.config.ServoCfg`).

Example (a reference with no hold before the press: the servo is off, with the reason):
    >>> import numpy as np
    >>> from agentic_humanoids.real.config import load_real_config
    >>> arr = {"joint_pos": np.zeros((100, 29)), "body_quat_w": np.tile([1.0, 0, 0, 0], (100, 14, 1))}
    >>> arr["joint_pos"][:, 18] = np.linspace(0, 1, 100)   # right shoulder pitch (IsaacLab order) moves throughout
    >>> s = servo_spec(arr, 80, load_real_config(), "right")
    >>> s["enabled"], s["reason"][:24]
    (False, 'no hold of the hand befo')
"""
from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["hold_seconds", "servo_spec", "tool_path"]

FPS = 50.0


def _robot_module():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[3] / "scripts" / "real" / "robot" / "reach_servo.py"
    spec = importlib.util.spec_from_file_location("ah_reach_servo_robot", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def tool_path(arrays: dict[str, np.ndarray], side: str, tool_wrist) -> np.ndarray:
    """Tool point of every exported frame in the feet frame, computed exactly as the robot tool does (its own FK).

    Example:
        >>> arr = {"joint_pos": np.zeros((2, 29)), "body_quat_w": np.tile([1.0, 0, 0, 0], (2, 14, 1))}
        >>> tool_path(arr, "right", [0.1315, -0.003, 0.0]).round(3).tolist()[0]
        [0.296, -0.152, 0.887]
    """
    from agentic_humanoids.schemas.g1 import MJ_FROM_IL

    rs = _robot_module()
    q = np.asarray(arrays["joint_pos"], float)[:, MJ_FROM_IL]
    bq = np.asarray(arrays["body_quat_w"], float)[:, 0]
    return np.array([rs.tool_in_feet(q[k], bq[k], side, tool_wrist)[0] for k in range(len(q))])


def hold_seconds(sc: Any, iterations: int) -> float:
    """Length of a hold that fits ``iterations`` correction cycles (``ServoCfg``): settle, then per cycle measure,
    lead, ramp and settle again.

    Example:
        >>> from agentic_humanoids.real.config import ServoCfg
        >>> round(hold_seconds(ServoCfg(), 2), 2)
        2.6
    """
    return sc.lag_settle_s + iterations * (sc.measure_s + sc.lead_s + sc.ramp_s + sc.lag_settle_s)


def servo_spec(arrays: dict[str, np.ndarray], press_frame: int | None, cfg: Any, side: str = "right",
               normal=(1.0, 0.0, 0.0), holds: list[tuple[int, int, int]] | None = None) -> dict[str, Any]:  # fmt: skip
    """``servo.json`` contents for exported ``arrays`` (``real.export.sonic_arrays``; 50 Hz) whose tool touches at
    ``press_frame``. ``holds``: (start, end, iterations) in export frames, e.g. the approach's standoff and near-face
    holds as the caller maps them; None = the run of frames before the approach in which the reference tool moves
    slower than ``servo.hold_speed_m_s``, with ``iterations_standoff``. Each hold gets ``iterations`` checkpoints:
    after ``lag_settle_s`` a ``measure_s`` window, the correction from its end (ramped over ``ramp_s``), then the same
    again; a hold too short for a cycle gets fewer. No checkpoint at all: ``enabled`` False with the ``reason``.
    """
    from agentic_humanoids.adapter.g1_kinematics import JOINT_NAMES
    from agentic_humanoids.real.encoder_offsets import offsets_rad
    from agentic_humanoids.real.touch_eval import tool_geometry
    from agentic_humanoids.schemas.g1 import MJ_FROM_IL

    sc = cfg.executor.servo
    tool, _ = tool_geometry(cfg, side)
    tw = np.asarray(tool[0], float)
    n = len(arrays["joint_pos"])
    fr = lambda sec: int(round(sec * FPS))
    out: dict[str, Any] = {"version": 2, "enabled": False, "reason": "", "side": side, "fps": FPS, "n_frames": int(n),
                           "tool_wrist": np.round(tw, 5).tolist(), "mj_from_il": [int(i) for i in MJ_FROM_IL],
                           "arm_mj": [JOINT_NAMES.index(f"{side}_{j}_joint") for j in
                                      ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll",
                                       "wrist_pitch", "wrist_yaw")],
                           "normal": np.round(np.asarray(normal, float), 4).tolist(), "press_frame": press_frame,
                           "gain": sc.gain, "max_correction_m": sc.max_correction_m, "max_plausible_m": sc.max_plausible_m,
                           "min_correction_m": sc.min_correction_m, "latency_s": sc.latency_s, "dls_lambda": sc.dls_lambda,
                           "rot_weight_m": sc.rot_weight_m, "lateral_only": sc.lateral_only,
                           "min_samples": int(round(sc.measure_s * 50 * 0.5)), "lead_frames": fr(sc.lead_s),
                           "ramp_frames": fr(sc.ramp_s),
                           "joint_offsets_rad": np.round(offsets_rad(cfg), 6).tolist()}  # fmt: skip
    if press_frame is None:
        out["reason"] = "no press frame in the export"
        return out
    h = tool_path(arrays, side, tw)
    if holds is None:
        v = np.r_[np.linalg.norm(np.diff(h, axis=0), axis=1) * FPS, np.inf]
        k = min(int(press_frame), n - 1)
        while k > 0 and v[k - 1] < sc.hold_speed_m_s:  # back from the press: the approach's slow end, if any
            k -= 1
        while k > 0 and v[k - 1] >= sc.hold_speed_m_s:  # the straight approach
            k -= 1
        end = k
        while k > 0 and v[k - 1] < sc.hold_speed_m_s:  # the hold before it
            k -= 1
        holds = [(k, end, sc.iterations_standoff)]
    cps, cycle = [], fr(sc.measure_s) + fr(sc.lead_s) + fr(sc.ramp_s) + fr(sc.lag_settle_s)
    for start, end, it in holds:
        start, end = max(0, int(start)), min(n - 1, int(end))
        for i in range(int(it)):
            a = start + fr(sc.lag_settle_s) + i * cycle
            b = a + fr(sc.measure_s)
            if b + fr(sc.lead_s) + fr(sc.ramp_s) > end:
                break
            cps.append({"measure": [int(a), int(b)], "apply_from": int(b), "hold": [start, end]})
    out["holds"] = [[int(a), int(b), int(i)] for a, b, i in holds]
    if not cps:
        need = sc.lag_settle_s + sc.measure_s + sc.lead_s + sc.ramp_s
        out["reason"] = (f"no hold of the hand before the touch long enough for the servo (holds {out['holds']} frames; "
                         f"one cycle needs {need:.2f} s: executor.approach.settle_s / near_hold_s)")  # fmt: skip
        return out
    fade = fr(sc.fade_out_s)
    out.update(enabled=bool(sc.enabled), reason="" if sc.enabled else "executor.servo.enabled is false", checkpoints=cps,
               fade_out=[int(max(cps[-1]["apply_from"] + 1, n - fade)), int(n)],
               tool_at_hold=[np.round(h[c["measure"][0]], 4).tolist() for c in cps],
               tool_at_press=np.round(h[min(int(press_frame), n - 1)], 4).tolist())
    return out
