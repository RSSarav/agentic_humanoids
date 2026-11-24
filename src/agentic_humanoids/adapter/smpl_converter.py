"""SMPL converter (issue 148, E6): human joint positions -> the SMPL inputs of SONIC's SMPL encoder (``use_encoder=smpl``).

SONIC's SMPL encoder reads, per future frame (``gear_sonic/envs/manager_env/mdp/observations.py``):
``smpl_joints_multi_future_local`` (24 joints, root-relative, in the SMPL root frame), ``smpl_root_ori_b_multi_future``
(SMPL root orientation relative to the robot pelvis) and 6 wrist joints of the robot reference. The motion library
stores them as ``{pose_aa (T,72), smpl_joints (T,24,3), transl (T,3), fps}`` (``motion_lib_base.py``), with
``smpl_y_up: true``: ``pose_aa[:, :3]`` is the root rotation in SMPL's y-up world; ``smpl_joints`` is SONIC's own SMPL-X
forward kinematics (``compute_human_joints``, rest joints from ``human_joints_info.pkl``) with the root rotated to the
z-up world (pelvis fixed at the rest pelvis ``J[0]``, no translation), body joints 0-21 + the two thumb tips (SMPL-X 39, 54).
Checked on SONIC's own sample (``sample_data/smpl_filtered``): that FK reproduces the stored ``smpl_joints`` to 0.003 mm,
and SONIC's z-up SMPL world equals the robot world (root heading within 0.3 deg of the paired robot clip).

DreamControl produces 22 HumanML3D joint POSITIONS (OmniControl output, ``results.npy``), not SMPL parameters. This module
fits SONIC's skeleton to them **analytically** (no optimisation, no SMPL body model, no 32 GB archive): every joint's
global rotation is the minimal rotation (swing) that points its bone at the observed child (Kabsch over all children
for the pelvis and spine3), leaf rotations (feet, head, wrists) stay at the parent's. Bone directions are matched; bone
lengths are SONIC's (the encoder was trained on that fixed skeleton). Twist about single-child bones is not observable
from positions and is set to zero; the thumb tips therefore follow the forearm (see :func:`validate_on_sonic_sample`).

Any env with numpy + scipy; :func:`load_skeleton` needs torch (both trajgen and sonic have it).

Example (synthetic skeleton; the real one is :func:`load_skeleton`):
    >>> import numpy as np
    >>> sk = demo_skeleton()
    >>> G = np.tile(np.eye(3), (2, 22, 1, 1)); G[1, 0] = rot_z(0.3)          # frame 1: whole body yawed 0.3 rad
    >>> p = fk_global(G, sk)[:, :22]                                        # (2, 22, 3) "observed" joints, z-up
    >>> tr = human_to_sonic_smpl(p, 20.0, skeleton=sk)
    >>> tr["smpl_joints"].shape, tr["pose_aa"].shape, round(float(tr["fit"]["bone_dir_err_deg"]["max"]), 3)
    ((2, 24, 3), (2, 72), 0.0)
    >>> np.allclose(tr["smpl_joints"], fk_global(G, sk), atol=1e-6)
    True
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "SMPL_22_NAMES", "SMPL_PARENTS_22", "ENCODER_JOINT_NAMES", "LR_PAIRS_22", "Skeleton", "load_converter_config",
    "load_skeleton", "demo_skeleton", "hml_to_world", "mirror_human_y", "fit_global_rotations", "fk_global",
    "human_to_sonic_smpl", "root_quat_nobase", "save_smpl_track", "load_smpl_track", "validate_on_sonic_sample", "rot_z",
]  # fmt: skip

#: HumanML3D / SMPL body joint order (first 22 SMPL joints)
SMPL_22_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle", "spine3",
    "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]  # fmt: skip
SMPL_PARENTS_22 = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
#: the 24 joints SONIC's encoder sees (compute_human_joints with use_thumb_joints=True)
ENCODER_JOINT_NAMES = SMPL_22_NAMES + ["left_thumb_tip", "right_thumb_tip"]
#: left/right joint pairs (for mirroring)
LR_PAIRS_22 = ((1, 2), (4, 5), (7, 8), (10, 11), (13, 14), (16, 17), (18, 19), (20, 21))
_CHILDREN_22 = {i: [c for c in range(22) if SMPL_PARENTS_22[c] == i] for i in range(22)}
_RX90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # +90 deg about x: SMPL y-up -> z-up (SONIC smpl_root_ytoz_up)
# SMPL rest orientation removed by SONIC (remove_smpl_base_rot): quaternion (0.5, 0.5, 0.5, 0.5) = 120 deg about (1,1,1)
_R_BASE = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


@dataclass(frozen=True)
class Skeleton:
    """SONIC's SMPL-X rest skeleton: ``J`` (55,3) rest joint positions (model frame, y-up), ``parents`` (55,), thumb indices.

    Example:
        >>> demo_skeleton().J.shape, demo_skeleton().thumbs
        ((55, 3), (39, 54))
    """

    J: np.ndarray
    parents: tuple[int, ...]
    thumbs: tuple[int, int] = (39, 54)


def load_converter_config(overrides: list[str] | None = None) -> dict[str, Any]:
    """``configs/adapter/smpl_converter.yaml`` as a dict.

    Example:
        >>> c = load_converter_config(); c["thumb_joint_indices"], c["target_fps"]
        ([39, 54], 50.0)
    """
    from agentic_humanoids.common.config import load_config_dict

    return load_config_dict("adapter/smpl_converter", overrides)


def load_skeleton(path: str | None = None) -> Skeleton:
    """Load SONIC's rest skeleton (``human_joints_info.pkl``, a small torch pickle in the pinned submodule; needs torch).

    Example (needs the GR00T-WholeBodyControl submodule)::

        sk = load_skeleton(); sk.J.shape, sk.parents[20], sk.parents[39]      # ((55, 3), 18, 38)
    """
    import torch

    from agentic_humanoids.common.runs import repo_root

    cfg = load_converter_config()
    p = Path(path or cfg["skeleton_file"])
    p = p if p.is_absolute() else repo_root() / p
    d = torch.load(str(p), weights_only=False, map_location="cpu")  # upstream NVIDIA file, pinned submodule commit
    J = np.asarray(d["J"].double().numpy() if hasattr(d["J"], "numpy") else d["J"], dtype=np.float64)
    parents = tuple(int(x) for x in d["parents_list"])
    th = tuple(int(x) for x in cfg["thumb_joint_indices"])
    return Skeleton(J=J, parents=parents, thumbs=(th[0], th[1]))


def demo_skeleton() -> Skeleton:
    """A deterministic synthetic 55-joint skeleton with SMPL's topology (for tests and docs; not SONIC's numbers).

    Example:
        >>> sk = demo_skeleton(); sk.parents[:4], round(float(sk.J[15, 1] - sk.J[0, 1]), 2)
        ((-1, 0, 0, 0), 0.55)
    """
    J = np.zeros((55, 3))
    pos = {0: (0, 0, 0), 1: (0.06, -0.09, 0), 2: (-0.06, -0.09, 0), 3: (0, 0.1, 0), 4: (0.1, -0.47, 0),
           5: (-0.1, -0.47, 0), 6: (0, 0.24, 0), 7: (0.09, -0.87, -0.04), 8: (-0.09, -0.87, -0.04), 9: (0, 0.3, 0.02),
           10: (0.11, -0.93, 0.08), 11: (-0.11, -0.93, 0.08), 12: (0, 0.44, -0.02), 13: (0.08, 0.38, -0.01),
           14: (-0.08, 0.38, -0.01), 15: (0, 0.55, 0.03), 16: (0.18, 0.4, -0.02), 17: (-0.18, 0.4, -0.02),
           18: (0.43, 0.39, -0.04), 19: (-0.43, 0.39, -0.04), 20: (0.68, 0.39, -0.04), 21: (-0.68, 0.39, -0.04)}  # fmt: skip
    for i, v in pos.items():
        J[i] = v
    parents = list(SMPL_PARENTS_22) + [15, 15, 15] + [20] * 15 + [21] * 15   # 22 jaw, 23/24 eyes, 25-39 left, 40-54 right hand
    for side, w in ((25, 20), (40, 21)):
        for f in range(5):                    # 5 fingers x 3 phalanges, chained
            for k in range(3):
                i = side + 3 * f + k
                parents[i] = w if k == 0 else i - 1
                J[i] = J[w] + np.array([0.08 + 0.025 * k if w == 20 else -(0.08 + 0.025 * k), 0.0, 0.02 * (f - 2)])
    return Skeleton(J=J, parents=tuple(parents))


def hml_to_world(p_hml: np.ndarray, matrix: Any = None) -> np.ndarray:
    """HumanML3D joints (y-up, z-forward) -> robot world (z-up, x-forward): ``p_world = M @ p_hml`` (DreamControl's rot_mat).

    Example:
        >>> hml_to_world(np.array([[1.0, 2.0, 3.0]])).tolist()
        [[3.0, 1.0, 2.0]]
    """
    M = np.asarray(matrix if matrix is not None else load_converter_config()["hml_to_world"], dtype=np.float64)
    return np.einsum("ij,...j->...i", M, np.asarray(p_hml, dtype=np.float64))


def mirror_human_y(p_world: np.ndarray) -> np.ndarray:
    """Mirror human joints across the robot's sagittal plane (y -> -y) and swap left/right joints (left-hand cells).

    Example:
        >>> p = np.zeros((1, 22, 3)); p[0, 20] = [0.3, 0.2, 1.0]; p[0, 21] = [0.3, -0.25, 1.1]
        >>> m = mirror_human_y(p); m[0, 20].tolist(), m[0, 21].tolist()
        ([0.3, 0.25, 1.1], [0.3, -0.2, 1.0])
    """
    q = np.array(p_world, dtype=np.float64, copy=True)
    q[..., 1] *= -1.0
    for a, b in LR_PAIRS_22:
        q[..., [a, b], :] = q[..., [b, a], :]
    return q


def rot_z(a: float) -> np.ndarray:
    """3x3 rotation about z by ``a`` rad.

    Example:
        >>> rot_z(np.pi / 2).round(6).tolist()[0]
        [0.0, -1.0, 0.0]
    """
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def _skew(k: np.ndarray) -> np.ndarray:
    z = np.zeros(k.shape[:-1])
    return np.stack([np.stack([z, -k[..., 2], k[..., 1]], -1), np.stack([k[..., 2], z, -k[..., 0]], -1),
                     np.stack([-k[..., 1], k[..., 0], z], -1)], -2)  # fmt: skip


def _swing(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Minimal rotations (T,3,3) taking unit vectors ``u`` to ``v`` (antiparallel: 180 deg about an orthogonal axis)."""
    k = np.cross(u, v)
    s2 = (k * k).sum(-1)
    c = (u * v).sum(-1)
    K = _skew(k)
    eye = np.broadcast_to(np.eye(3), K.shape).copy()
    f = np.where(s2 > 1e-16, (1.0 - c) / np.maximum(s2, 1e-16), 0.5)
    R = eye + K + (K @ K) * f[..., None, None]
    bad = (s2 <= 1e-16) & (c < 0)
    if np.any(bad):
        ub = u[bad]
        a = np.cross(ub, np.array([1.0, 0.0, 0.0]))
        a = np.where((np.linalg.norm(a, axis=-1) < 1e-6)[:, None], np.cross(ub, np.array([0.0, 1.0, 0.0])), a)
        a = _unit(a)
        R[bad] = 2.0 * a[:, :, None] * a[:, None, :] - np.eye(3)
    return R


def _kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotations R (T,3,3) minimising sum_c |R a_c - b_c|^2 for rest vectors ``a`` (C,3) and targets ``b`` (T,C,3)."""
    H = np.einsum("ci,tcj->tij", a, b)
    U, _, Vt = np.linalg.svd(H)
    V = np.swapaxes(Vt, -1, -2)
    d = np.sign(np.linalg.det(V @ np.swapaxes(U, -1, -2)))
    D = np.broadcast_to(np.eye(3), H.shape).copy()
    D[:, 2, 2] = d
    return V @ D @ np.swapaxes(U, -1, -2)


def fit_global_rotations(p_world: np.ndarray, skeleton: Skeleton, unit_vectors: bool = True) -> np.ndarray:
    """Analytic per-frame fit of the 22 SMPL global joint rotations to observed joint positions (z-up world).

    Args:
        p_world: (T, 22, 3) joint positions in the robot world (z-up), SMPL/HumanML3D joint order.
        skeleton: rest skeleton (model frame).
        unit_vectors: Kabsch on unit bone directions (True) or on raw vectors.

    Returns:
        (T, 22, 3, 3) global rotations G with ``world bone = G[parent] @ (J[child] - J[parent])``.

    Example:
        >>> sk = demo_skeleton(); G = np.tile(np.eye(3), (1, 22, 1, 1)); G[0, 0] = rot_z(1.0)
        >>> np.allclose(fit_global_rotations(fk_global(G, sk)[:, :22], sk)[0, 0], rot_z(1.0))
        True
    """
    p = np.asarray(p_world, dtype=np.float64)
    T = p.shape[0]
    J = skeleton.J
    G = np.zeros((T, 22, 3, 3))
    for i in range(22):
        ch = _CHILDREN_22[i]
        par = SMPL_PARENTS_22[i]
        Gp = np.broadcast_to(np.eye(3), (T, 3, 3)) if par < 0 else G[:, par]
        if not ch:
            G[:, i] = Gp
        elif len(ch) == 1:
            c = ch[0]
            u = _unit(np.einsum("tij,j->ti", Gp, J[c] - J[i]))
            v = _unit(p[:, c] - p[:, i])
            G[:, i] = _swing(u, v) @ Gp
        else:
            a = np.stack([J[c] - J[i] for c in ch])
            b = np.stack([p[:, c] - p[:, i] for c in ch], axis=1)
            if unit_vectors:
                a, b = _unit(a), _unit(b)
            G[:, i] = _kabsch(a, b)
    return G


def fk_global(G22: np.ndarray, skeleton: Skeleton) -> np.ndarray:
    """SONIC's SMPL-X FK (``compute_human_joints``) from 22 global rotations; joints 22-54 keep their parent's rotation.

    Returns (T, 24, 3): body joints 0-21 + the two thumb tips, pelvis at ``J[0]`` (no translation), z-up when ``G[:,0]``
    is the z-up root.

    Example:
        >>> sk = demo_skeleton(); out = fk_global(np.tile(np.eye(3), (1, 22, 1, 1)), sk)
        >>> out.shape, np.allclose(out[0, :22], sk.J[:22])
        ((1, 24, 3), True)
    """
    G22 = np.asarray(G22, dtype=np.float64)
    T = G22.shape[0]
    J, par = skeleton.J, skeleton.parents
    n = len(par)
    Gall = np.zeros((T, n, 3, 3))
    P = np.zeros((T, n, 3))
    Gall[:, :22] = G22
    P[:, 0] = J[0]
    for i in range(1, n):
        pi = par[i]
        if i >= 22:
            Gall[:, i] = Gall[:, pi]
        P[:, i] = P[:, pi] + np.einsum("tij,j->ti", Gall[:, pi], J[i] - J[pi])
    return np.concatenate([P[:, :22], P[:, list(skeleton.thumbs)]], axis=1)


def _rotvec(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    sh = R.shape[:-2]
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(*sh, 3)


def _quat_wxyz(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    sh = R.shape[:-2]
    q = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat()  # xyzw
    return np.concatenate([q[:, 3:], q[:, :3]], axis=1).reshape(*sh, 4)


def root_quat_nobase(G_root_z: np.ndarray) -> np.ndarray:
    """SONIC's encoder root orientation (``smpl_root_quat_w``: z-up, SMPL rest rotation removed), wxyz. It is in the robot
    convention (x forward, z up), so it is directly comparable to the robot pelvis quaternion.

    Example:
        >>> # a standing SMPL body facing robot +x has global rotation R_base in the z-up world -> identity quaternion
        >>> root_quat_nobase(_R_BASE[None]).round(6).tolist()
        [[1.0, 0.0, 0.0, 0.0]]
    """
    return _quat_wxyz(np.asarray(G_root_z) @ _R_BASE.T)


def human_to_sonic_smpl(p_world: np.ndarray, fps: float, skeleton: Skeleton | None = None,
                        cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Human joints (robot world, z-up) -> SONIC SMPL track ``{pose_aa, smpl_joints, transl, fps, root_quat_z_wxyz, fit}``.

    ``pose_aa`` (T,72): root rotation in SMPL's y-up world (``smpl_y_up: true``), 21 body joints (axis-angle, local), hand
    joints 0 (SONIC zeroes the last 6 anyway); ``smpl_joints`` (T,24,3) = SONIC FK of that pose (z-up, pelvis at J0);
    ``transl`` (T,3) y-up SMPL translation (pelvis - J0; the encoder does not read it); ``root_quat_z_wxyz`` = the encoder's
    root orientation (:func:`root_quat_nobase`); ``fit`` = bone-direction residuals (deg) of the analytic fit.

    Example:
        >>> sk = demo_skeleton(); G = np.tile(np.eye(3), (3, 22, 1, 1)); G[:, 0] = _R_BASE        # rest pose facing +x
        >>> tr = human_to_sonic_smpl(fk_global(G, sk)[:, :22] + [0.0, 0.0, 0.9], 20.0, skeleton=sk)
        >>> tr["root_quat_z_wxyz"][0].round(6).tolist(), tr["fps"], tr["pose_aa"].dtype.name
        ([1.0, 0.0, 0.0, 0.0], 20.0, 'float32')
    """
    cfg = cfg or load_converter_config()
    sk = skeleton or load_skeleton()
    p = np.asarray(p_world, dtype=np.float64)
    if p.ndim != 3 or p.shape[1:] != (22, 3):
        raise ValueError(f"p_world must be (T, 22, 3), got {p.shape}")
    G = fit_global_rotations(p, sk, unit_vectors=bool(cfg.get("kabsch_unit_vectors", True)))
    T = p.shape[0]
    local = np.zeros((T, 21, 3, 3))
    for i in range(1, 22):
        local[:, i - 1] = np.swapaxes(G[:, SMPL_PARENTS_22[i]], -1, -2) @ G[:, i]
    joints = fk_global(G, sk)
    # fit quality: angle between observed and fitted bone directions (every parent->child bone of the 22-joint tree)
    errs = []
    for c in range(1, 22):
        pa = SMPL_PARENTS_22[c]
        v_obs, v_fit = _unit(p[:, c] - p[:, pa]), _unit(joints[:, c] - joints[:, pa])
        errs.append(np.degrees(np.arccos(np.clip((v_obs * v_fit).sum(-1), -1.0, 1.0))))
    e = np.stack(errs, 1)
    pose = np.zeros((T, 72))
    pose[:, :3] = _rotvec(_RX90.T @ G[:, 0])            # y-up root (SONIC applies smpl_root_ytoz_up when loading)
    pose[:, 3:66] = _rotvec(local).reshape(T, 63)
    transl = np.einsum("ij,tj->ti", _RX90.T, p[:, 0]) - sk.J[0]
    warn = float(cfg.get("warn_bone_dir_deg", 10.0))
    return {
        "pose_aa": pose.astype(np.float32), "smpl_joints": joints.astype(np.float32), "transl": transl.astype(np.float32),
        "fps": float(fps), "root_quat_z_wxyz": root_quat_nobase(G[:, 0]).astype(np.float32),
        "fit": {"method": "analytic_swing_kabsch", "n_frames": int(T),
                "bone_dir_err_deg": {"median": float(np.median(e)), "p95": float(np.percentile(e, 95)), "max": float(e.max())},
                "frames_above_warn": int((e.max(1) > warn).sum()), "warn_deg": warn},
    }  # fmt: skip


def save_smpl_track(path: str | Path, track: dict[str, Any], meta: dict[str, Any] | None = None) -> Path:
    """Write a SMPL track as ``.npz`` (no pickles): the arrays + ``meta_json`` (fit report + caller meta).

    Example:
        >>> import tempfile, os
        >>> sk = demo_skeleton(); tr = human_to_sonic_smpl(fk_global(np.tile(np.eye(3), (2, 22, 1, 1)), sk)[:, :22], 20.0, skeleton=sk)
        >>> f = save_smpl_track(os.path.join(tempfile.mkdtemp(), "t.npz"), tr, {"sample": "x"})
        >>> back = load_smpl_track(f); back["smpl_joints"].shape, back["meta"]["sample"], back["fps"]
        ((2, 24, 3), 'x', 20.0)
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    m = {"fit": track.get("fit"), **(meta or {})}
    np.savez_compressed(p, pose_aa=track["pose_aa"], smpl_joints=track["smpl_joints"], transl=track["transl"],
                        fps=np.float64(track["fps"]), root_quat_z_wxyz=track["root_quat_z_wxyz"],
                        meta_json=np.array(json.dumps(m)))  # fmt: skip
    return p


def load_smpl_track(path: str | Path) -> dict[str, Any]:
    """Read :func:`save_smpl_track` output (``allow_pickle=False``).

    Example:
        >>> load_smpl_track.__name__
        'load_smpl_track'
    """
    with np.load(str(path), allow_pickle=False) as z:
        out = {k: z[k] for k in ("pose_aa", "smpl_joints", "transl", "root_quat_z_wxyz")}
        out["fps"] = float(z["fps"])
        out["meta"] = json.loads(str(z["meta_json"]))
    return out


def validate_on_sonic_sample(smpl_pkl: str | None = None, robot_pkl: str | None = None,
                             skeleton: Skeleton | None = None) -> dict[str, Any]:
    """Converter check on SONIC's own paired sample: positions of the stored ``smpl_joints`` -> analytic fit -> SONIC FK.

    Reports the joint error of the re-fitted ``smpl_joints`` (body 0-21 and thumb tips, mm), the encoder root
    orientation error vs SONIC's (deg), and SONIC's root heading vs the paired robot clip. Needs the submodule + torch +
    joblib (sonic env).

    Example (sonic env)::

        r = validate_on_sonic_sample(); r["body_err_mm"]["max"] < 1e-3, r["root_err_deg"]["median"] < 5    # (True, True)
    """
    import joblib
    from scipy.spatial.transform import Rotation

    from agentic_humanoids.common.runs import repo_root

    base = repo_root() / "submodules/GR00T-WholeBodyControl/sample_data"
    sp = smpl_pkl or str(base / "smpl_filtered/walk_forward_amateur_001__A001.pkl")
    d = joblib.load(sp)
    sk = skeleton or load_skeleton()
    sj = np.asarray(d["smpl_joints"], dtype=np.float64)
    pose = np.asarray(d["pose_aa"], dtype=np.float64)
    tr = human_to_sonic_smpl(sj[:, :22], float(d["fps"]), skeleton=sk)
    err = np.linalg.norm(tr["smpl_joints"].astype(np.float64) - sj, axis=-1) * 1000.0
    g0_true = _RX90 @ Rotation.from_rotvec(pose[:, :3]).as_matrix()
    q_true = root_quat_nobase(g0_true)
    q_fit = tr["root_quat_z_wxyz"].astype(np.float64)
    ang = np.degrees(2 * np.arccos(np.clip(np.abs((q_true * q_fit).sum(-1)), 0, 1)))
    out = {"sample": Path(sp).name, "frames": int(sj.shape[0]),
           "body_err_mm": {"median": float(np.median(err[:, :22])), "max": float(err[:, :22].max())},
           "thumb_err_mm": {"median": float(np.median(err[:, 22:])), "p95": float(np.percentile(err[:, 22:], 95)),
                            "max": float(err[:, 22:].max())},
           "root_err_deg": {"median": float(np.median(ang)), "p95": float(np.percentile(ang, 95)), "max": float(ang.max())},
           "fit": tr["fit"]}  # fmt: skip
    rp = robot_pkl or str(base / "robot_filtered/210531/walk_forward_amateur_001__A001.pkl")
    if Path(rp).exists():
        rb = list(joblib.load(rp).values())[0]
        rq = Rotation.from_quat(np.asarray(rb["root_rot"], dtype=np.float64))  # xyzw
        n = min(len(rq), 50)
        y_r = rq[:n].as_euler("ZYX")[:, 0]
        qn = q_true[0]
        y_s = Rotation.from_quat([qn[1], qn[2], qn[3], qn[0]]).as_euler("ZYX")[0]
        out["robot_vs_smpl_heading_deg_frame0"] = float(np.degrees(np.angle(np.exp(1j * (y_s - y_r[0])))))
    return out
