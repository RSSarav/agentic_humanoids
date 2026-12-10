"""Weight of the Inspire hands on the real G1: the load the model's rubber hands do not have, and optional compensation.

SONIC's MuJoCo G1 (``real.g1_mass``, what ``real.balance`` sums) carries a 0.17 kg rubber hand at each wrist. The
Inspire RH56DFTP is 0.878 kg (``configs/real/inspire_hand_model.yaml``, Unitree's URDF, not weighed): 0.708 kg more
per wrist, its centre about 0.145 m along the hand from the wrist yaw joint (:func:`added_load`). The balance check
puts that load at ``safety.whole_body.wrist_extra_mass_kg`` / ``wrist_extra_offset_m``.

Two compensations, both OFF by default (``export.hand_weight`` in ``configs/real/g1_real.yaml``; turn on only after a
run shows wrist sag):

* ``gravity_bias``: the arm joints' reference is raised by ``gain * tau / kp``, ``tau`` = the torque that holds the
  extra mass at that pose (``m g dz/dq`` by finite differences of the FK), ``kp`` the deploy's arm stiffness. A PD
  joint with stiffness ``kp`` then supplies ``tau`` at the planned pose. SONIC is a policy, not a PD on the reference,
  so the effective gain is unknown (that is what ``gain`` is for). Applied in ``export.sonic_arrays``.
* ``reach_offset_m``: added to every hand aim point (``executor.aim_point``) when ``reach_offset`` is on.

Example:
    >>> m, c = added_load("right"); round(m, 3), [round(v, 3) for v in c]
    (0.708, [0.14, 0.007, 0.003])
    >>> import numpy as np
    >>> from agentic_humanoids.real.config import load_real_config
    >>> q = np.asarray(load_real_config().export.controller_default_q_mj)
    >>> dq = gravity_bias(q[None], [[0, 0, 0.757]], [[1, 0, 0, 0]], HandWeightCfg(gravity_bias=True))
    >>> dq.shape, bool(np.abs(dq[0, :15]).max() == 0.0), bool(np.abs(dq).max() < 0.2)
    ((1, 29), True, True)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

__all__ = ["HandWeightCfg", "added_load", "gravity_bias", "ARM_JOINTS"]

#: MuJoCo indices of the 7 arm joints (shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw) per side
ARM_JOINTS = {"left": list(range(15, 22)), "right": list(range(22, 29))}
G = 9.81


class HandWeightCfg(BaseModel):
    """``export.hand_weight``: compensation for the Inspire hands' extra weight (all off by default).

    Example:
        >>> HandWeightCfg().gravity_bias, HandWeightCfg().arm_kp[:2]
        (False, [14.25, 14.25])
    """

    model_config = ConfigDict(extra="forbid")

    gravity_bias: bool = False
    gain: float = Field(default=1.0, ge=0.0, le=2.0)
    reach_offset: bool = False
    reach_offset_m: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)
    extra_mass_kg: float = Field(default=0.708, ge=0.0)
    extra_com_m: list[float] = Field(default=[0.145, 0.0, 0.003], min_length=3, max_length=3)  # wrist yaw frame, right
    # stiffness (N m / rad) of shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw: SONIC's G1 actuator model
    # (gear_sonic robots/g1.py: armature x (2 pi 10 Hz)^2; 5020 motors 14.25, 4010 motors 16.78)
    arm_kp: list[float] = Field(default=[14.25, 14.25, 14.25, 14.25, 14.25, 16.78, 16.78], min_length=7, max_length=7)
    max_bias_rad: float = Field(default=0.15, gt=0.0)
    fd_step_rad: float = Field(default=1e-4, gt=0.0)


def added_load(side: str, pose: str = "closed", model: Any = None) -> tuple[float, list[float]]:
    """Mass (kg) and centre of mass (``<side>_wrist_yaw_link`` frame) of the Inspire hand MINUS the rubber hand.

    Example:
        >>> m, c = added_load("left", "open"); round(m, 3), round(c[0], 3)
        (0.708, 0.157)
    """
    from agentic_humanoids.real.hand_model import load_hand_model

    hs = (model or load_hand_model()).hands[side]
    rub = hs.rubber_hand
    m_i, c_i = hs.mass_kg, np.asarray(hs.poses[pose].com_m, float)
    m_r, c_r = rub.mass_kg, np.asarray(rub.com_m, float)
    m = m_i - m_r
    return float(m), ((m_i * c_i - m_r * c_r) / m).tolist()


def gravity_bias(q: Any, root_pos: Any, root_quat: Any, cfg: HandWeightCfg) -> np.ndarray:
    """Arm-joint reference offsets ``(T, 29)`` (MuJoCo order; zero outside the arms) that hold the extra hand mass.

    Example (arm hanging: the elbow/shoulder pitch get a small bias, legs and waist none):
        >>> d = gravity_bias(np.zeros((1, 29)), [[0, 0, 0.79]], [[1, 0, 0, 0]], HandWeightCfg(gravity_bias=True))
        >>> bool(np.abs(d[0, :15]).max() == 0.0), bool(np.abs(d[0, 15:]).max() > 0.0)
        (True, True)
    """
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies

    q = np.atleast_2d(np.asarray(q, float))
    rp, rq = np.atleast_2d(np.asarray(root_pos, float)), np.atleast_2d(np.asarray(root_quat, float))
    t = q.shape[0]
    out = np.zeros_like(q)
    if not cfg.gravity_bias or cfg.extra_mass_kg <= 0:
        return out
    h = cfg.fd_step_rad
    kp = np.asarray(cfg.arm_kp, float)
    for side, idx in ARM_JOINTS.items():
        b = BODY_NAMES.index(f"{side}_wrist_yaw_link")
        com = np.asarray(cfg.extra_com_m, float) * (np.array([1.0, -1.0, 1.0]) if side == "left" else 1.0)
        qq = np.repeat(q[:, None], len(idx) + 1, 1)  # (T, 8, 29): nominal + one perturbed joint each
        for k, j in enumerate(idx):
            qq[:, k + 1, j] += h
        pos, rot = fk_bodies(qq.reshape(-1, 29), np.repeat(rp, len(idx) + 1, 0), np.repeat(rq, len(idx) + 1, 0))
        z = (pos[:, b] + np.einsum("tij,j->ti", rot[:, b], com))[:, 2].reshape(t, len(idx) + 1)
        tau = cfg.extra_mass_kg * G * (z[:, 1:] - z[:, :1]) / h  # holding torque per arm joint
        out[:, idx] = np.clip(cfg.gain * tau / kp, -cfg.max_bias_rad, cfg.max_bias_rad)
    return out
