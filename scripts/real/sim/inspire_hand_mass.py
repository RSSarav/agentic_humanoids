"""Put a different hand's mass on the wrists of an already loaded MuJoCo G1 (numpy + mujoco only, no asset is edited).

Used by headless_sim.py (``--hand-mass <json>``) when the Inspire hands are mounted on the real robot. The JSON comes from
``python -m agentic_humanoids.real.hand_model --sim-payload <json>`` and gives, per wrist body, the inertial the wrist
link AND the hand on it must have together (mass, centre of mass, inertia about it; body frame = ``*_wrist_yaw_link``).

The model's hand is whatever is at and below the wrist body: lumped into it (the rubber-hand G1), or finger bodies
below it (the G1 with Dex3 hands that gear_sonic's sim loop loads). Only the wrist body's own mass, centre of mass and
inertia are changed; then mj_setConst refreshes the constants derived from the masses. Afterwards the wrist subtree
(at qpos0) has exactly the target's mass and centre of mass. The wrist body's inertia about its own centre of mass is
the target's, scaled by the share of the target's mass the body carries: exactly the target when the hand is lumped
into the wrist body; with finger bodies below it, target minus fingers is not a physical inertia (the Dex3 fingers are
spread wider than the closed Inspire hand), so the subtree's inertia is then only close to the target's.
Refuses (ValueError) a target that is not heavier than the bodies already below the wrist.

Example (payload format):
    {"pose": "closed", "bodies": {"right_wrist_yaw_link": {"mass_kg": 0.96, "com_m": [0.12, 0.005, 0.003],
                                                           "inertia_kgm2": [6e-4, 2e-3, 2e-3, -3e-4, -4e-5, -8e-5]}}}
"""
from __future__ import annotations

import json

import numpy as np


def _rot(quat) -> np.ndarray:
    """Rotation matrix of a wxyz quaternion, e.g. ``_rot([1, 0, 0, 0])`` -> identity."""
    w, x, y, z = np.asarray(quat, float) / np.linalg.norm(quat)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _quat(r: np.ndarray) -> np.ndarray:
    """wxyz quaternion of a rotation matrix, e.g. ``_quat(np.eye(3))`` -> [1, 0, 0, 0]."""
    k = np.array([[r[0, 0] - r[1, 1] - r[2, 2], 0, 0, 0],
                  [r[0, 1] + r[1, 0], r[1, 1] - r[0, 0] - r[2, 2], 0, 0],
                  [r[0, 2] + r[2, 0], r[1, 2] + r[2, 1], r[2, 2] - r[0, 0] - r[1, 1], 0],
                  [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], r[0, 0] + r[1, 1] + r[2, 2]]]) / 3.0
    vals, vecs = np.linalg.eigh(k, UPLO="L")
    x, y, z, w = vecs[:, int(np.argmax(vals))]
    q = np.array([w, x, y, z])
    return q if w >= 0 else -q


def _about_origin(mass: float, com: np.ndarray, inertia: np.ndarray) -> np.ndarray:
    """Inertia about the frame origin from the inertia about the centre of mass (parallel axes)."""
    return inertia + mass * (com @ com * np.eye(3) - np.outer(com, com))


def _sym(v) -> np.ndarray:
    """[ixx, iyy, izz, ixy, ixz, iyz] -> 3x3."""
    xx, yy, zz, xy, xz, yz = (float(x) for x in v)
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def subtree_inertial(model, body_id: int, include_root: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass, centre of mass and inertia about it of body ``body_id`` and every body below it, at qpos0, in that body's
    frame (``include_root=False``: only the bodies below it).

    Example:
        >>> m, com, inertia = subtree_inertial(model, model.body("right_wrist_yaw_link").id)   # doctest: +SKIP
        >>> round(m, 4), np.round(com, 4).tolist()                                             # doctest: +SKIP
        (0.2546, [0.0708, -0.0002, 0.0016])
    """
    pose = {body_id: (np.eye(3), np.zeros(3))}
    mass, first, second = 0.0, np.zeros(3), np.zeros((3, 3))
    for b in range(body_id, model.nbody):  # MuJoCo numbers parents before children
        if b != body_id:
            if int(model.body_parentid[b]) not in pose:
                continue
            rp, pp = pose[int(model.body_parentid[b])]
            pose[b] = (rp @ _rot(model.body_quat[b]), pp + rp @ model.body_pos[b])
        elif not include_root:
            continue
        r, p = pose[b]
        m, ri = float(model.body_mass[b]), r @ _rot(model.body_iquat[b])
        c = p + r @ model.body_ipos[b]
        mass, first = mass + m, first + m * c
        second += _about_origin(m, c, ri @ np.diag(model.body_inertia[b]) @ ri.T)
    if mass <= 0.0:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    com = first / mass
    return mass, com, second - mass * (com @ com * np.eye(3) - np.outer(com, com))


def apply_hand_mass(model, data, payload: dict) -> str:
    """Change each wrist body in ``payload["bodies"]`` so its subtree has the payload's inertial; returns a log line.

    Example:
        >>> print(apply_hand_mass(model, data, payload))                                       # doctest: +SKIP
        [sim] hand mass (closed): left_wrist_yaw_link subtree 0.781 -> 0.963 kg, com x 0.108 -> 0.124 m; right_...
    """
    import mujoco

    notes = []
    for name, tgt in payload["bodies"].items():
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if b < 0:
            raise ValueError(f"hand mass: the model has no body {name}")
        m_t, c_t = float(tgt["mass_kg"]), np.asarray(tgt["com_m"], float)
        m_0, c_0, _ = subtree_inertial(model, b)
        m_k, c_k, _ = subtree_inertial(model, b, include_root=False)
        mass = m_t - m_k
        if mass <= 0.0:
            raise ValueError(f"hand mass: {name} target {m_t:.3f} kg is not above the {m_k:.3f} kg already below it")
        com = (m_t * c_t - m_k * c_k) / mass
        vals, vecs = np.linalg.eigh(_sym(tgt["inertia_kgm2"]) * (mass / m_t))
        if vals[0] <= 0.0 or vals[0] + vals[1] < vals[2]:
            raise ValueError(f"hand mass: {name} target inertia is not physical (principal moments {vals})")
        if np.linalg.det(vecs) < 0:
            vecs[:, 2] = -vecs[:, 2]
        model.body_mass[b], model.body_ipos[b] = mass, com
        model.body_inertia[b], model.body_iquat[b] = vals, _quat(vecs)
        if hasattr(model, "body_sameframe"):
            model.body_sameframe[b] = 0  # the inertial frame is no longer the body frame (MuJoCo's shortcut flag)
        notes.append(f"{name} subtree {m_0:.3f} -> {m_t:.3f} kg, com x {c_0[0]:.3f} -> {c_t[0]:.3f} m")
    state = {k: np.array(getattr(data, k)) for k in ("qpos", "qvel", "act")}
    mujoco.mj_setConst(model, data)  # body_subtreemass, invweights, ... follow the new masses
    for k, v in state.items():
        getattr(data, k)[:] = v
    mujoco.mj_forward(model, data)
    return f"[sim] hand mass ({payload.get('pose', '?')}): " + "; ".join(notes)


def apply_file(model, data, path: str) -> str:
    """:func:`apply_hand_mass` with the payload read from a JSON file.

    Example:
        >>> print(apply_file(env.mj_model, env.mj_data, "sim_gate/hand_mass.json"))            # doctest: +SKIP
        [sim] hand mass (closed): left_wrist_yaw_link subtree 0.781 -> 0.963 kg, ...
    """
    with open(path) as f:
        return apply_hand_mass(model, data, json.load(f))
