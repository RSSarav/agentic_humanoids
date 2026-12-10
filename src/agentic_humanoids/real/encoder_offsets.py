"""Joint encoder zero corrections of the real G1 (``encoders`` in ``configs/real/g1_real.yaml``).

What the robot reads = true angle + offset. Measured 2026-12-06..10 on 15 standing captures: with both soles on a
flat floor the leg encoders and the IMU put the left foot about -3 deg and the right about -1.3 deg in pitch, the left
-0.9 deg in roll (a flat foot reads 0; the MuJoCo sim reads 0.0 +- 0.1). The IMU is not the cause: the ankle torque
the robot measures standing still matches the torque its centre of mass needs (the sim's model, the robot's own
joint angles and IMU) to 1 Nm, i.e. 0.3-0.5 deg of IMU pitch; hip / knee offsets would show there too, the ankle angle
does not (it is the pivot). So the offsets are in the ankle encoders (or, equivalently for the policy, the floor under the feet is sloped: the
correction makes a flat-footed stance on it read flat either way). The reading also moves with ankle torque, about
0.06 (left) / 0.18 (right) deg per Nm (12-10 log, r 0.94 / 0.95), and its common part changed by ~2.6 deg between
sessions, so the offsets are re-measured per session and checked before a run (:func:`check_standing`). SONIC
balances on those readings: replayed in the
MuJoCo sim2sim (``touch_sim.py --sensor-offsets``) they move the standing pelvis about 5 cm back and the touch 4-5 cm
short, the robot's own symptom.

The correction is applied in two places, from the same numbers:

* the controller (``scripts/real/deploy_patches/apply_joint_offset_patch.py``, ``AH_JOINT_OFFSETS`` =
  :func:`deploy_env_value`): the policy and the motors' PD see the corrected angle;
* our own readers of ``rt/lowstate`` (capture / perception geometry, the reach servo, leg odometry): :func:`corrected`.

:func:`estimate_from_standing` measures the offsets from standing captures (``scripts/real/calibrate_encoders.py``).
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

__all__ = ["offsets_rad", "corrected", "deploy_env_value", "foot_tilt_deg", "flat_foot_reading_deg", "estimate_from_standing",
           "check_standing"]


def offsets_rad(cfg: Any) -> np.ndarray:
    """The 29 offsets (rad, MuJoCo / SDK motor order) of ``cfg.encoders.offsets_deg`` (zeros when unset).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config(overrides={"encoders": {"offsets_deg": {"left_ankle_pitch_joint": -3.0}}})
        >>> o = offsets_rad(cfg); round(float(np.degrees(o[4])), 2), int(np.count_nonzero(o))
        (-3.0, 1)
    """
    o = np.zeros(29)
    for name, deg in (cfg.encoders.offsets_deg or {}).items():
        o[G1_JOINT_NAMES.index(name)] = np.radians(float(deg))
    return o


def corrected(q29: Any, cfg: Any) -> np.ndarray:
    """Raw ``rt/lowstate`` joint angles (29 or (T, 29), rad) minus the configured offsets = the true angles.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config(overrides={"encoders": {"offsets_deg": {"left_ankle_pitch_joint": -3.0}}})
        >>> round(float(np.degrees(corrected(np.zeros(29), cfg)[4])), 2)
        3.0
    """
    return np.asarray(q29, float) - offsets_rad(cfg)


def deploy_env_value(cfg: Any) -> str:
    """``AH_JOINT_OFFSETS`` for the patched controller: 29 comma-separated radians, or "" when there are none.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config(overrides={"encoders": {"offsets_deg": {"right_ankle_pitch_joint": 1.0}}})
        >>> v = deploy_env_value(cfg); len(v.split(",")), v.split(",")[10]
        (29, '0.017453')
        >>> deploy_env_value(load_real_config(overrides={"encoders": {"offsets_deg": {}}}))
        ''
    """
    o = offsets_rad(cfg)
    return ",".join(f"{v:.6f}" for v in o) if np.any(o) else ""


def foot_tilt_deg(q29: Any, imu_quat_wxyz: Any) -> np.ndarray:
    """Pitch and roll (deg) of each foot (ankle-roll link) that the joint angles + IMU imply, ``[[pitch_l, roll_l],
    [pitch_r, roll_r]]``: 0 for a foot flat on level ground and right readings.

    Example (the DC stance's own feet are pitched 0.57 deg when its pelvis is level; one ankle reading 1 deg more):
        >>> from agentic_humanoids.real.capture import dc_stance_q29
        >>> q = dc_stance_q29(); q[4] += np.radians(1.0)
        >>> foot_tilt_deg(q, [1.0, 0, 0, 0]).round(2).tolist()
        [[0.43, 0.0], [-0.57, 0.0]]
    """
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies
    from agentic_humanoids.frames import mat_to_quat, quat_to_mat

    R = quat_to_mat(np.asarray(imu_quat_wxyz, float) / np.linalg.norm(imu_quat_wxyz))
    y = np.arctan2(R[1, 0], R[0, 0])
    c, s = np.cos(-y), np.sin(-y)
    Rl = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R
    _, rots = fk_bodies(np.asarray(q29, float)[None], [[0.0, 0.0, 0.8]], [mat_to_quat(Rl)])
    out = []
    for name in ("left_ankle_roll_link", "right_ankle_roll_link"):
        Rf = np.asarray(rots)[0, BODY_NAMES.index(name)]
        out.append([np.degrees(np.arcsin(-Rf[2, 0])), np.degrees(np.arctan2(Rf[2, 1], Rf[2, 2]))])
    return np.asarray(out)


_FEET = [["left_ankle_pitch_joint", "left_ankle_roll_joint"], ["right_ankle_pitch_joint", "right_ankle_roll_joint"]]


def flat_foot_reading_deg(q29: Any, imu_quat_wxyz: Any, tau29: Any = None, compliance: dict | None = None) -> np.ndarray:
    """:func:`foot_tilt_deg` minus the torque-induced part (``compliance`` deg/Nm by ankle joint name times that
    joint's ``tau29``; nothing removed without ``tau29``): what a flat foot reads at zero ankle torque, i.e. the
    ankle encoder offsets ``[[pitch_l, roll_l], [pitch_r, roll_r]]`` (deg) when the soles are flat.

    Example (left ankle pitch reads 1 deg too much, under 10 Nm with 0.1 deg/Nm compliance on top):
        >>> from agentic_humanoids.real.capture import dc_stance_q29
        >>> q = dc_stance_q29(); q[[4, 10]] += np.radians(0.57); q[4] += np.radians(1.0 + 1.0)
        >>> tau = np.zeros(29); tau[4] = 10.0
        >>> (flat_foot_reading_deg(q, [1.0, 0, 0, 0], tau, {"left_ankle_pitch_joint": 0.1}).round(2) + 0.0).tolist()
        [[1.0, 0.0], [0.0, 0.0]]
    """
    t = foot_tilt_deg(q29, imu_quat_wxyz)
    if tau29 is not None:
        for f in range(2):
            for k in range(2):
                n = _FEET[f][k]
                t[f, k] -= float((compliance or {}).get(n, 0.0)) * float(np.asarray(tau29, float)[G1_JOINT_NAMES.index(n)])
    return t + 0.0


def estimate_from_standing(states: Iterable[tuple], compliance: dict | None = None, min_n: int = 3,
                           max_spread_deg: float = 1.0) -> dict:
    """Ankle encoder offsets (deg) from standing states ``(q29, imu_quat_wxyz[, tau29])`` (raw readings) with both
    soles flat on level ground: the median :func:`flat_foot_reading_deg` per foot (ankle pitch / roll offsets move the
    foot reading one-for-one; the IMU and the hips / knees are checked separately, see the module doc). Returns
    ``offsets_deg`` (for ``encoders.offsets_deg``), the per-state readings, their spread (max - min per value; the
5th-95th percentile range from 20 states on),
    ``torque_removed`` and ``ok`` (>= ``min_n`` states, every spread <= ``max_spread_deg``).

    Example (three readings of a robot whose left ankle pitch reads 2 deg too much):
        >>> from agentic_humanoids.real.capture import dc_stance_q29
        >>> flat = dc_stance_q29(); flat[[4, 10]] += np.radians(0.57)   # the stance with flat feet
        >>> bad = flat.copy(); bad[4] += np.radians(2.0)
        >>> r = estimate_from_standing([(bad, [1.0, 0, 0, 0])] * 3)
        >>> r["ok"], r["offsets_deg"]["left_ankle_pitch_joint"], r["offsets_deg"]["right_ankle_pitch_joint"]
        (True, 2.0, 0.0)
    """
    states = list(states)
    if not states:
        return {"ok": False, "n": 0, "offsets_deg": {}, "error": "no states"}
    t = np.array([flat_foot_reading_deg(s[0], s[1], s[2] if len(s) > 2 else None, compliance) for s in states])
    med = np.median(t, axis=0)
    # few samples (g1_task.sh calibrate: 5): max - min; many (a controller log): 5th-95th percentile, so the moments
    # the feet were not flat (stepping, crouch transitions; 1 % of the 12-10 log) do not fail it
    spread = t.max(0) - t.min(0) if len(t) < 20 else np.percentile(t, 95, axis=0) - np.percentile(t, 5, axis=0)
    off = {_FEET[f][k]: round(float(med[f, k]), 2) + 0.0 for f in range(2) for k in range(2)}
    return {"ok": bool(len(t) >= min_n and spread.max() <= max_spread_deg), "n": int(len(t)), "offsets_deg": off,
            "spread_deg": {_FEET[f][k]: round(float(spread[f, k]), 2) for f in range(2) for k in range(2)},
            "torque_removed": all(len(s) > 2 and s[2] is not None for s in states),
            "readings_deg": np.round(t, 2).tolist()}


def check_standing(q29: Any, imu_quat_wxyz: Any, tau29: Any, cfg: Any) -> dict:
    """Does one raw standing state agree with the configured offsets? ``residual_deg`` = flat-foot reading minus
    ``encoders.offsets_deg`` per ankle value (0 = the correction makes the feet read flat); ``ok`` when every
    |residual| <= ``encoders.gate_deg``.

    Example:
        >>> from agentic_humanoids.real.capture import dc_stance_q29
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config(overrides={"encoders": {"offsets_deg": {"left_ankle_pitch_joint": 2.0}}})
        >>> q = dc_stance_q29(); q[[4, 10]] += np.radians(0.57); q[4] += np.radians(2.3)
        >>> r = check_standing(q, [1.0, 0, 0, 0], None, cfg); r["ok"], r["residual_deg"]["left_ankle_pitch_joint"]
        (True, 0.3)
    """
    t = flat_foot_reading_deg(q29, imu_quat_wxyz, tau29, cfg.encoders.compliance_deg_per_nm)
    conf = cfg.encoders.offsets_deg or {}
    res = {_FEET[f][k]: round(float(t[f, k]) - float(conf.get(_FEET[f][k], 0.0)), 2) + 0.0 for f in range(2) for k in range(2)}
    return {"ok": bool(max(abs(v) for v in res.values()) <= cfg.encoders.gate_deg), "residual_deg": res,
            "reading_deg": {_FEET[f][k]: round(float(t[f, k]), 2) + 0.0 for f in range(2) for k in range(2)},
            "torque_removed": tau29 is not None, "gate_deg": cfg.encoders.gate_deg}
