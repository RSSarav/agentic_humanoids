"""Strict 27+zeros contract: waist roll/pitch must be zero (binding user decision "adapter strict").

DreamControl drives the G1 with ``waist_roll_joint`` / ``waist_pitch_joint`` (MuJoCo idx 13, 14) fixed at 0, so every
CanonicalMotion the adapter emits is "27 + zeros". R1 (``internal/Docs/research/R1_retarget_27_29_robustness.md``)
measured that dropping a non-zero waist while keeping the arm joints moves a hand by 83-322 mm in the pelvis frame,
so the adapter refuses such inputs instead of silently projecting them:

* :func:`check_waist` gives ``WAIST_NONZERO`` issues to :func:`~agentic_humanoids.adapter.validate.validate`: an error,
  or a warning on the measured-state blend frames written by :func:`~agentic_humanoids.adapter.blend.blend_from_state`
  (they start at the robot's *measured* waist and end on the zero-waist reference).
* :func:`apply_waist_policy` (arrays; used by :func:`~agentic_humanoids.adapter.joint_map.map_29_to_27`) and
  :func:`enforce_strict` (a CanonicalMotion; used by the SONIC exporter) apply ``strict.waist_policy``:
  ``reject`` (default) raises :class:`WaistNonZeroError` (``INVALID_REQUEST``, ``detail.reason="waist_nonzero"``);
  ``arm_reik`` zeroes the waist and re-solves both 7-DoF arms (:func:`reik_arms`) so each hand keeps its pelvis-frame
  pose, failing with ``reason="waist_reik_failed"`` when the residual exceeds ``strict.reik.max_residual_m/_rad``.
* :func:`mapping_report` is the compact dict stored in ``CanonicalMotion.validation["mapping"]``.

Thresholds live in ``configs/adapter/adapter.yaml`` (``strict:``). Pure numpy; runs in every env.
Evidence CLI: ``python -m agentic_humanoids.adapter.strict runs/import_dc runs/adapter/strict/reik.json --limit 30``.

Example:
    >>> import numpy as np
    >>> q = np.zeros((40, 29)); q[:, 13], q[:, 14] = 0.3, -0.2       # the approval_adapter.md reproduction
    >>> try:
    ...     apply_waist_policy(q)
    ... except WaistNonZeroError as e:
    ...     e.code.value, e.info.detail["reason"], e.info.detail["waist_max_abs_rad"]
    ('INVALID_REQUEST', 'waist_nonzero', {'waist_roll_joint': 0.3, 'waist_pitch_joint': 0.2})
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.adapter import g1_kinematics as K
from agentic_humanoids.adapter.config import AdapterConfig, load_adapter_config
from agentic_humanoids.adapter.fk import BODY_NAMES, RUBBER_HAND_OFFSET, fk_bodies
from agentic_humanoids.adapter.joint_map import WAIST_FIXED_JOINTS, JointMapError
from agentic_humanoids.adapter.report import Issue
from agentic_humanoids.common.errors import AHError, ErrorCode, make_error
from agentic_humanoids.schemas import CanonicalMotion, load_npz
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES, JOINT_LOWER, JOINT_UPPER

__all__ = [
    "WAIST_IDX",
    "ARM_JOINTS",
    "POLICIES",
    "WaistNonZeroError",
    "waist_nonzero_mask",
    "measured_blend_frames",
    "check_waist",
    "mapping_report",
    "reik_arms",
    "apply_waist_policy",
    "enforce_strict",
    "measure_reik",
]

#: MuJoCo indices of waist roll / pitch, derived by name (== (13, 14); asserted in the tests).
WAIST_IDX: tuple[int, ...] = tuple(G1_JOINT_NAMES.index(n) for n in WAIST_FIXED_JOINTS)
#: The 7 arm joints per side (shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw), MuJoCo order.
ARM_JOINTS: dict[str, tuple[str, ...]] = {
    s: tuple(n for n in G1_JOINT_NAMES if n.startswith(f"{s}_") and n.split("_")[1] in ("shoulder", "elbow", "wrist"))
    for s in ("left", "right")
}  # fmt: skip
#: Allowed ``strict.waist_policy`` values.
POLICIES = ("reject", "arm_reik")

_ARM_IDX = {s: np.array([G1_JOINT_NAMES.index(n) for n in ARM_JOINTS[s]]) for s in ARM_JOINTS}
_WRIST = {s: BODY_NAMES.index(f"{s}_wrist_yaw_link") for s in ARM_JOINTS}
_AXIS = np.asarray(K.JOINT_AXIS, dtype=np.float64)
_LO, _HI = np.asarray(JOINT_LOWER, float), np.asarray(JOINT_UPPER, float)


class WaistNonZeroError(JointMapError):
    """A 29-DoF input uses waist roll/pitch (``INVALID_REQUEST``, stage ``adapter.strict``).

    ``detail``: ``reason`` (``waist_nonzero`` | ``waist_reik_failed``), ``policy``, ``waist_tol_rad``,
    ``waist_max_abs_rad`` ({joint: rad}), ``frames`` (count), ``first_frames``, ``hint``; re-IK failures add ``reik``.

    Example:
        >>> e = WaistNonZeroError("waist_nonzero", "waist used", frames=3)
        >>> e.code.value, e.info.stage, e.info.detail["reason"], e.info.retryable
        ('INVALID_REQUEST', 'adapter.strict', 'waist_nonzero', False)
    """

    def __init__(self, reason: str, message: str, **detail: Any):
        AHError.__init__(
            self,
            make_error(
                ErrorCode.INVALID_REQUEST, message, stage="adapter.strict", detail={"reason": reason, **detail}
            ),
        )


def _first(mask: np.ndarray, n: int = 5) -> list[int]:
    return [int(i) for i in np.where(mask)[0][:n]]


def waist_nonzero_mask(q: np.ndarray, tol: float) -> np.ndarray:
    """Per-frame bool: ``|waist_roll| > tol`` or ``|waist_pitch| > tol`` (``q`` is ``(..., 29)``, MuJoCo order).

    Example:
        >>> q = np.zeros((3, 29)); q[1, 14] = 0.01
        >>> waist_nonzero_mask(q, 1e-4).tolist()
        [False, True, False]
    """
    q = np.asarray(q, dtype=np.float64)
    return (np.abs(q[..., list(WAIST_IDX)]) > tol).any(axis=-1)


def measured_blend_frames(motion: CanonicalMotion) -> np.ndarray:
    """Bool ``(T,)``: frames of the ``blend`` phase that :func:`~.blend.blend_from_state` prepends.

    Only motions whose ``provenance`` carries ``"blend"`` (written by ``blend_from_state``) and whose ``blend`` phase starts
    at frame 0 qualify; the DreamControl ``blend`` phase of an imported clip (frames 10-19) never does.

    Example:
        >>> from agentic_humanoids.schemas import Phase
        >>> m = CanonicalMotion.standing(6, phases=[Phase("blend", 0, 3)], provenance={"blend": {"n_blend": 3}})
        >>> measured_blend_frames(m).tolist(), measured_blend_frames(CanonicalMotion.standing(2)).tolist()
        ([True, True, True, False, False, False], [False, False])
    """
    mask = np.zeros(motion.num_frames, dtype=bool)
    if "blend" in motion.provenance:
        for p in motion.phases:
            if p.name == "blend" and p.start == 0:
                mask[p.start : p.end] = True
                break
    return mask


def check_waist(q: np.ndarray, tol: float, exempt: np.ndarray | None = None) -> list[Issue]:
    """``WAIST_NONZERO`` issues: error on non-exempt frames, warning on ``exempt`` (measured-blend) frames.

    ``max_value`` is the largest ``|waist roll/pitch|`` (rad), ``limit`` the tolerance.

    Example:
        >>> q = np.zeros((40, 29)); q[:, 13], q[:, 14] = 0.3, -0.2
        >>> i = check_waist(q, 1e-4)[0]
        >>> i.code, i.severity, i.joints, i.count, i.max_value
        ('WAIST_NONZERO', 'error', ['waist_roll_joint', 'waist_pitch_joint'], 40, 0.3)
        >>> check_waist(q, 1e-4, exempt=np.ones(40, bool))[0].severity
        'warning'
    """
    q = np.asarray(q, dtype=np.float64).reshape(-1, 29)
    nz = waist_nonzero_mask(q, tol)
    ex = np.zeros_like(nz) if exempt is None else np.asarray(exempt, dtype=bool).reshape(-1)
    out = []
    for sev, m, what in (
        ("error", nz & ~ex, "non-zero waist roll/pitch (strict 27+zeros contract)"),
        ("warning", nz & ex, "measured-state blend starts at the robot's waist roll/pitch"),
    ):
        if m.any():
            w = np.abs(q[m][:, list(WAIST_IDX)])
            joints = [WAIST_FIXED_JOINTS[k] for k in range(len(WAIST_IDX)) if (w[:, k] > tol).any()]
            out.append(
                Issue("WAIST_NONZERO", sev, f"{what}: max |roll| {w[:, 0].max():.4f}, |pitch| {w[:, 1].max():.4f} rad "
                      f"> tol {tol:g}", joints=joints, frames=_first(m), count=int(m.sum()),
                      max_value=float(w.max()), limit=float(tol))
            )  # fmt: skip
    return out


def _waist_detail(q: np.ndarray, mask: np.ndarray, tol: float) -> dict[str, Any]:
    w = np.abs(np.asarray(q, dtype=np.float64)[mask][:, list(WAIST_IDX)])
    return {
        "waist_max_abs_rad": {n: round(float(w[:, k].max(initial=0.0)), 6) for k, n in enumerate(WAIST_FIXED_JOINTS)},
        "waist_tol_rad": float(tol),
        "frames": int(mask.sum()),
        "first_frames": _first(mask),
    }  # fmt: skip


def mapping_report(
    q: np.ndarray | None,
    names: Sequence[str] = G1_JOINT_NAMES,
    cfg: AdapterConfig | None = None,
    exempt: np.ndarray | None = None,
    projection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compact strict-mapping report (stored in ``CanonicalMotion.validation["mapping"]``; JSON-safe).

    Args:
        q: ``(..., 29)`` joint angles **in MuJoCo order** (``None`` or a wrong shape: waist fields are ``None``).
        names: the joint names the input arrived with (checked as a set and as an order against ``G1_JOINT_NAMES``).
        exempt: per-frame bool, frames allowed a non-zero waist (measured-state blend).
        projection: the :func:`reik_arms` summary when ``arm_reik`` was applied.

    ``waist_policy`` is the per-motion outcome: ``zero`` | ``zero+measured_blend`` | ``arm_reik`` | ``violated`` | ``unknown``.

    Example:
        >>> r = mapping_report(np.zeros((5, 29)))
        >>> r["contract"], r["joint_names_match"], r["waist_idx"], r["waist_zero"], r["waist_policy"]
        ('27+zeros', True, [13, 14], True, 'zero')
        >>> q = np.zeros((5, 29)); q[2:, 14] = 0.05
        >>> r = mapping_report(q); r["waist_policy"], r["waist_nonzero_frames"], r["waist_max_abs_rad"]["waist_pitch_joint"]
        ('violated', 3, 0.05)
    """
    cfg = cfg or load_adapter_config()
    s = cfg.strict
    names = [str(n) for n in names]
    expected = list(G1_JOINT_NAMES)
    rep: dict[str, Any] = {
        "contract": "27+zeros",
        "configured_policy": s.waist_policy,
        "waist_idx": list(WAIST_IDX),
        "waist_tol_rad": float(s.waist_tol_rad),
        "joint_names_match": len(names) == len(set(names)) and set(names) == set(expected),
        "joint_order_matches": names == expected,
        "names_missing": [n for n in expected if n not in names],
        "names_unexpected": [n for n in names if n not in expected],
        "frames": None,
        "waist_max_abs_rad": None,
        "waist_nonzero_frames": None,
        "waist_exempt_frames": None,
        "first_nonzero_frames": None,
        "waist_zero": None,
        "waist_policy": "unknown",
    }
    qa = None if q is None else np.asarray(q, dtype=np.float64)
    if qa is not None and qa.ndim >= 1 and qa.shape[-1] == 29:
        q2 = qa.reshape(-1, 29)
        nz = waist_nonzero_mask(q2, s.waist_tol_rad)
        ex = np.zeros_like(nz) if exempt is None else np.asarray(exempt, dtype=bool).reshape(-1)
        bad, warn = nz & ~ex, nz & ex
        rep.update(
            frames=int(len(q2)),
            waist_max_abs_rad=_waist_detail(q2, np.ones(len(q2), bool), s.waist_tol_rad)["waist_max_abs_rad"],
            waist_nonzero_frames=int(bad.sum()),
            waist_exempt_frames=int(warn.sum()),
            first_nonzero_frames=_first(bad),
            waist_zero=not bool(bad.any()),
            waist_policy="violated" if bad.any() else ("zero+measured_blend" if warn.any() else "zero"),
        )  # fmt: skip
    if projection is not None:
        rep["projection"] = projection
        if rep["waist_zero"]:
            rep["waist_policy"] = "arm_reik"
    return rep


def _tip(pos: np.ndarray, rot: np.ndarray, side: str) -> np.ndarray:
    w = _WRIST[side]
    return pos[:, w] + np.einsum("tij,j->ti", rot[:, w], RUBBER_HAND_OFFSET[side])


def _rotvec(r: np.ndarray) -> np.ndarray:
    """Rotation vectors ``(..., 3)`` of rotation matrices ``(..., 3, 3)`` (log map; accurate below ~3 rad)."""
    ang = np.arccos(np.clip((np.trace(r, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0))
    v = np.stack([r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]], axis=-1)
    s = np.sin(ang)
    scale = np.where(s > 1e-9, ang / (2.0 * np.maximum(s, 1e-9)), 0.5)
    return v * scale[..., None]


def _pelvis_fk(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(q)
    return fk_bodies(q, np.zeros((n, 3)), np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)))


def reik_arms(
    q29: np.ndarray, frames: np.ndarray | None = None, cfg: AdapterConfig | None = None
) -> tuple[np.ndarray, dict[str, Any]]:
    """Zero waist roll/pitch on ``frames`` and re-solve both 7-DoF arms so each hand keeps its pelvis-frame pose.

    Hand pose = rubber-hand point (position) + ``wrist_yaw_link`` orientation, both in the pelvis frame (root-independent).
    Levenberg-Marquardt (per-frame accept/reject, adaptive damping; ``strict.reik``) on the analytic revolute Jacobian of
    the numpy FK, warm-started from the input arm angles, vectorised over frames. The cost adds a small pull towards the
    input arm angles (``joint_reg_m_per_rad``) so a frame whose hand pose is out of reach with the waist at zero (e.g. an
    arm hanging almost straight) ends at the nearest compromise instead of wandering; such frames stop when no step lowers
    the cost. Arm joints stay inside the MJCF limits (or inside the input's own value if that is already outside). Legs,
    waist yaw and the root are never changed; frames outside ``frames`` are returned unchanged.

    Returns:
        ``(q_out (T, 29) float64, info)``; ``info`` per side: ``naive_drop_max_mm`` (hand shift if the waist were just
        zeroed), ``residual_max_mm``, ``residual_rot_max_deg``, ``max_joint_change_rad``; plus ``max_residual_m``,
        ``max_residual_rad``, ``iterations``, ``converged`` (every hand within ``tol_pos_m``), ``frames``,
        ``frames_above_1mm`` (hand-frames left more than 1 mm from their input position).

    Example:
        >>> q = np.zeros((4, 29)); q[:, 22], q[:, 25] = -0.6, 0.0         # right arm forward, elbow bent
        >>> q[:, 13], q[:, 14] = 0.05, 0.08
        >>> q2, info = reik_arms(q)
        >>> float(np.abs(q2[:, [13, 14]]).max()), info["right"]["naive_drop_max_mm"] > 30, info["max_residual_m"] < 1e-4
        (0.0, True, True)
    """
    cfg = cfg or load_adapter_config()
    rc = cfg.strict.reik
    q = np.array(q29, dtype=np.float64).reshape(-1, 29)
    sel = np.ones(len(q), dtype=bool) if frames is None else np.asarray(frames, dtype=bool).reshape(-1)
    idx = np.where(sel)[0]
    info: dict[str, Any] = {"frames": int(len(idx)), "iterations": 0, "converged": True,
                            "max_residual_m": 0.0, "max_residual_rad": 0.0}  # fmt: skip
    if not len(idx):
        return q, info
    q0 = q[idx]
    n = len(q0)
    pos0, rot0 = _pelvis_fk(q0)
    tgt = {s: (_tip(pos0, rot0, s), rot0[:, _WRIST[s]]) for s in ARM_JOINTS}
    qn = q0.copy()
    qn[:, list(WAIST_IDX)] = 0.0
    pos, rot = _pelvis_fk(qn)
    naive = {s: float(np.linalg.norm(_tip(pos, rot, s) - tgt[s][0], axis=1).max()) for s in ARM_JOINTS}
    lo = np.minimum(_LO[None], q0)  # never tighten below an input that is already outside a limit
    hi = np.maximum(_HI[None], q0)
    w = rc.rot_weight_m

    def err(pos_, rot_, s):  # weighted 6-D error (n, 6): [position m, w * rotation vector]
        ep = tgt[s][0] - _tip(pos_, rot_, s)
        er = _rotvec(tgt[s][1] @ np.transpose(rot_[:, _WRIST[s]], (0, 2, 1)))
        return ep, er, np.concatenate([ep, w * er], axis=1)

    mu = rc.joint_reg_m_per_rad**2  # cost = |e|^2 + mu |q_arm - q_arm_input|^2 (keeps unreachable frames near the input)

    def cost(e, qq, ji):
        return (e * e).sum(axis=1) + mu * ((qq[:, ji] - q0[:, ji]) ** 2).sum(axis=1)

    lam = {s: np.full(n, rc.damping) for s in ARM_JOINTS}
    active = {s: np.ones(n, dtype=bool) for s in ARM_JOINTS}
    it = 0
    for it in range(1, rc.max_iters + 1):
        qc = qn.copy()
        cur = {}
        for s, ji in _ARM_IDX.items():
            ep, er, e = err(pos, rot, s)
            cur[s] = cost(e, qn, ji)
            within = (np.linalg.norm(ep, axis=1) <= rc.tol_pos_m) & (np.linalg.norm(er, axis=1) <= rc.tol_rot_rad)
            active[s] &= ~within
            if not active[s].any():
                continue
            p = _tip(pos, rot, s)
            jac = np.empty((n, 6, len(ji)))
            for c, j in enumerate(ji):
                b = K.JOINT_BODY[j]
                a = np.einsum("tij,j->ti", rot[:, b], _AXIS[j])  # joint axis in the pelvis frame
                jac[:, :3, c] = np.cross(a, p - pos[:, b])
                jac[:, 3:, c] = w * a
            jt = np.transpose(jac, (0, 2, 1))
            reg = (mu + lam[s] ** 2)[:, None, None] * np.eye(len(ji))
            rhs = np.einsum("tij,tj->ti", jt, e) - mu * (qn[:, ji] - q0[:, ji])
            dq = np.linalg.solve(jt @ jac + reg, rhs[..., None])[..., 0]
            big = np.abs(dq).max(axis=1, keepdims=True)
            dq *= np.minimum(1.0, rc.max_step_rad / np.maximum(big, 1e-12))
            dq[~active[s]] = 0.0
            qc[:, ji] = np.clip(qn[:, ji] + dq, lo[:, ji], hi[:, ji])
        if not any(a.any() for a in active.values()):
            break
        pos_c, rot_c = _pelvis_fk(qc)
        for s, ji in _ARM_IDX.items():  # accept per frame and arm only if the cost went down
            _, _, e_c = err(pos_c, rot_c, s)
            ok = active[s] & (cost(e_c, qc, ji) < cur[s])
            qn[np.ix_(ok, ji)] = qc[np.ix_(ok, ji)]
            lam[s] = np.clip(np.where(ok, lam[s] * rc.damping_down, lam[s] * rc.damping_up), rc.damping_min, rc.damping_max)
            active[s] &= lam[s] < rc.damping_max  # stalled: no step lowers the cost any more (best compromise found)
        pos, rot = _pelvis_fk(qn)
    for s, ji in _ARM_IDX.items():  # pos, rot == FK(qn) here
        rp = np.linalg.norm(_tip(pos, rot, s) - tgt[s][0], axis=1)
        rr = np.linalg.norm(_rotvec(tgt[s][1] @ np.transpose(rot[:, _WRIST[s]], (0, 2, 1))), axis=1)
        info[s] = {
            "naive_drop_max_mm": round(1000.0 * naive[s], 3),
            "residual_max_mm": round(1000.0 * float(rp.max()), 4),
            "residual_rot_max_deg": round(float(np.degrees(rr.max())), 4),
            "max_joint_change_rad": round(float(np.abs(qn[:, ji] - q0[:, ji]).max()), 5),
        }
        info["max_residual_m"] = max(info["max_residual_m"], float(rp.max()))
        info["max_residual_rad"] = max(info["max_residual_rad"], float(rr.max()))
    pos_t = {s: np.linalg.norm(_tip(pos, rot, s) - tgt[s][0], axis=1) for s in ARM_JOINTS}
    info.update(iterations=int(it), converged=bool(all((pos_t[s] <= rc.tol_pos_m).all() for s in ARM_JOINTS)),
                frames_above_1mm=int(sum((pos_t[s] > 1e-3).sum() for s in ARM_JOINTS)))  # fmt: skip
    q[idx] = qn
    return q, info


def apply_waist_policy(
    q_mj: np.ndarray,
    cfg: AdapterConfig | None = None,
    policy: str | None = None,
    exempt: np.ndarray | None = None,
    context: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Enforce the strict contract on ``(T, 29)`` MuJoCo-order angles; returns ``(q, projection_info | None)``.

    No non-exempt frame above ``strict.waist_tol_rad``: ``q`` is returned unchanged (same object) with ``None``.
    Otherwise ``policy`` (default ``strict.waist_policy``) decides: ``reject`` raises :class:`WaistNonZeroError`
    (``reason="waist_nonzero"``); ``arm_reik`` returns :func:`reik_arms` on the offending frames, or raises
    ``reason="waist_reik_failed"`` when the residual is above ``strict.reik.max_residual_m`` / ``max_residual_rad``.

    Example:
        >>> q = np.zeros((10, 29)); q[:, 22], q[:, 25] = -0.6, 0.0; q[:, 13] = 0.04
        >>> q2, info = apply_waist_policy(q, policy="arm_reik")
        >>> float(abs(q2[:, 13]).max()), info["policy"], info["right"]["residual_max_mm"] < 0.1
        (0.0, 'arm_reik', True)
        >>> apply_waist_policy(np.zeros((3, 29)))[1] is None
        True
    """
    cfg = cfg or load_adapter_config()
    s = cfg.strict
    policy = policy or s.waist_policy
    if policy not in POLICIES:
        raise JointMapError(f"unknown waist policy {policy!r}", allowed=list(POLICIES))
    q2 = np.asarray(q_mj).reshape(-1, 29)
    nz = waist_nonzero_mask(q2, s.waist_tol_rad)
    if exempt is not None:
        nz &= ~np.asarray(exempt, dtype=bool).reshape(-1)
    if not nz.any():
        return q_mj, None
    det = {**_waist_detail(q2, nz, s.waist_tol_rad), "policy": policy, **(context or {})}
    if policy == "reject":
        raise WaistNonZeroError(
            "waist_nonzero",
            f"input uses waist roll/pitch on {det['frames']} frame(s) (max |roll| "
            f"{det['waist_max_abs_rad']['waist_roll_joint']:.4f}, |pitch| {det['waist_max_abs_rad']['waist_pitch_joint']:.4f}"
            f" rad > {s.waist_tol_rad:g}); the adapter is strict (27 + zeros)",
            hint="zero the waist upstream, or set strict.waist_policy=arm_reik (configs/adapter/adapter.yaml) "
            "to project with arm re-IK",
            **{k: v for k, v in det.items() if k != "policy"}, policy=policy,
        )  # fmt: skip
    q_out, info = reik_arms(q2, frames=nz, cfg=cfg)
    info = {"policy": "arm_reik", **info, "waist_before": det["waist_max_abs_rad"]}
    if info["max_residual_m"] > s.reik.max_residual_m or info["max_residual_rad"] > s.reik.max_residual_rad:
        raise WaistNonZeroError(
            "waist_reik_failed",
            f"arm re-IK could not keep the hands: residual {1000 * info['max_residual_m']:.1f} mm / "
            f"{np.degrees(info['max_residual_rad']):.1f} deg > {1000 * s.reik.max_residual_m:.0f} mm / "
            f"{np.degrees(s.reik.max_residual_rad):.1f} deg",
            hint="the hand pose is not reachable with the waist at zero; reject this reference",
            reik=info, **{k: v for k, v in det.items() if k != "policy"}, policy=policy,
        )  # fmt: skip
    return q_out.reshape(np.shape(q_mj)), info


def enforce_strict(
    motion: CanonicalMotion, cfg: AdapterConfig | None = None, policy: str | None = None
) -> tuple[CanonicalMotion, dict[str, Any]]:
    """Strict gate for a 29-DoF CanonicalMotion entering the adapter (the SONIC exporter calls it for every motion).

    Joint names are guaranteed by ``CanonicalMotion`` (exact ``G1_JOINT_NAMES``). Waist frames are checked with the
    measured-blend exemption (``strict.allow_measured_blend``) and handled by :func:`apply_waist_policy`. Returns the
    motion (the same object when nothing changed; with ``arm_reik`` a copy with ``provenance["waist_projection"]``, and
    a re-run validation if the input carried one) and its :func:`mapping_report`.

    Raises:
        WaistNonZeroError: ``waist_nonzero`` (policy ``reject``) or ``waist_reik_failed``.

    Example:
        >>> m = CanonicalMotion.standing(40)
        >>> out, rep = enforce_strict(m); out is m, rep["waist_policy"]
        (True, 'zero')
        >>> q = m.q.copy(); q[:, 13], q[:, 14] = 0.3, -0.2
        >>> try: enforce_strict(m.copy(q=q))
        ... except WaistNonZeroError as e: e.info.detail["reason"], e.info.detail["frames"]
        ('waist_nonzero', 40)
        >>> out, rep = enforce_strict(m.copy(q=q), policy="arm_reik"); rep["waist_policy"], float(abs(out.q[:, 13:15]).max())
        ('arm_reik', 0.0)
    """
    cfg = cfg or load_adapter_config()
    exempt = measured_blend_frames(motion) if cfg.strict.allow_measured_blend else None
    q2, proj = apply_waist_policy(motion.q, cfg, policy, exempt)
    out = motion
    if proj is not None:
        out = motion.copy(q=np.asarray(q2, dtype=np.float32))
        out.provenance["waist_projection"] = proj
        if motion.validation:
            from agentic_humanoids.adapter.validate import validate

            stats = motion.validation.get("stats", {})
            out.validation = validate(out, cfg, contact="contact" in stats).to_dict()
    return out, mapping_report(out.q, out.joint_names, cfg, exempt, projection=proj)


def measure_reik(
    npz_dir: str | Path, waists: Sequence[tuple[float, float]] = ((0.045, 0.037), (0.3, -0.2)),
    limit_per_task: int | None = None, cfg: AdapterConfig | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Evidence for the ``arm_reik`` policy: inject constant waist roll/pitch into imported clips and re-solve the arms.

    Reads ``<npz_dir>/<task>/*.npz`` (CanonicalMotion files of ``import_dc``). Per waist pair: clips, pass count (residual within
    ``strict.reik``), naive-drop and residual statistics of the task hand (all frames and at ``contact_frame``), solve time.

    Example (CPU, ~2 s per clip; needs ``runs/import_dc``)::

        measure_reik("runs/import_dc", limit_per_task=5)["0.045,0.037"]["pass_n"]
    """
    cfg = cfg or load_adapter_config()
    rc = cfg.strict.reik
    files = []
    for d in sorted(p for p in Path(npz_dir).iterdir() if p.is_dir()):
        files += sorted(d.glob("*.npz"), key=lambda f: (len(f.name), f.name))[:limit_per_task]
    out: dict[str, Any] = {}
    for r, p in waists:
        rows = []
        for f in files:
            m = load_npz(f)
            q = m.q.astype(np.float64).copy()
            q[:, 13], q[:, 14] = r, p
            t0 = time.time()
            q2, info = reik_arms(q, cfg=cfg)
            side = "left" if (m.end_effector or "").startswith("left") else "right"
            c = int(m.contact_frame or 0)
            fa, fb = _pelvis_fk(q[c : c + 1]), _pelvis_fk(q2[c : c + 1])
            rows.append({
                "task": f.parent.name, "naive_max_mm": info[side]["naive_drop_max_mm"],
                "residual_max_mm": info[side]["residual_max_mm"],
                "residual_contact_mm": 1000.0 * float(np.linalg.norm(_tip(*fa, side) - _tip(*fb, side))),
                "ok": info["max_residual_m"] <= rc.max_residual_m and info["max_residual_rad"] <= rc.max_residual_rad,
                "s": time.time() - t0,
            })  # fmt: skip
        col = lambda k: np.array([x[k] for x in rows], dtype=float)  # noqa: E731
        out[f"{r},{p}"] = {
            "clips": len(rows), "pass_n": int(col("ok").sum()),
            "per_task": {t: [sum(x["ok"] for x in rows if x["task"] == t), sum(x["task"] == t for x in rows)]
                         for t in sorted({x["task"] for x in rows})},
            **{f"{k}_{s}": round(float(fn(col(k))), 3) for k in ("naive_max_mm", "residual_max_mm", "residual_contact_mm")
               for s, fn in (("median", np.median), ("p95", lambda a: np.percentile(a, 95)), ("max", np.max))},
            "s_median": round(float(np.median(col("s"))), 2),
        }  # fmt: skip
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: ``python -m agentic_humanoids.adapter.strict <npz_dir> <out.json> [--limit N]`` (writes :func:`measure_reik`).

    Example::

        .envs/sonic/bin/python -m agentic_humanoids.adapter.strict runs/import_dc runs/adapter/strict/reik.json --limit 30
    """
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("npz_dir")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=None, help="clips per task folder")
    a = ap.parse_args(argv)
    res = measure_reik(a.npz_dir, limit_per_task=a.limit)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
