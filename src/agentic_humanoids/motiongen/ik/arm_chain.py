"""Numpy forward kinematics + analytic position Jacobian of one G1-29 arm chain (pelvis -> wrist_yaw -> tip).

The chain is ``pelvis -> waist_yaw -> waist_roll -> waist_pitch -> torso -> shoulder pitch/roll/yaw -> elbow ->
wrist roll/pitch/yaw`` (10 joints) built from the constants generated out of the SONIC MJCF
``g1_29dof_rev_1_0.xml`` (:mod:`agentic_humanoids.adapter.g1_kinematics`). Everything is expressed in the **pelvis
frame** (pelvis origin, x forward, y left, z up, pelvis upright), so the legs and the root play no role.

Free variables: the 7 arm joints (``shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch,
wrist_yaw``) and optionally ``waist_yaw``; the other chain joints (waist roll/pitch, and waist yaw if not free) are
taken from the input ``q`` (normally 0).

Tip definition (documented, configurable): the point rigidly attached to ``<side>_wrist_yaw_link`` at
``tip_offset`` (metres, wrist_yaw frame). Presets in :data:`TIP_PRESETS`:

* ``rubber_hand`` -- origin of the DC/URDF ``*_rubber_hand`` frame (``(0.0415, -/+0.003, 0)``): this is where DreamControl
  defines ``hit_pos`` and what ``adapter.import_dc`` uses for ``CanonicalMotion.target``. **Default everywhere.**
* ``palm`` -- ``rubber_hand`` + 0.08 m along the hand x axis (the palm point used by the INV prototype
  ``dreamcontrol_23dof_arm_reik.py``); the rubber-hand frame has identity rotation w.r.t. ``wrist_yaw_link``.

Example:
    >>> import numpy as np
    >>> ch = ArmChain("right")
    >>> p = ch.tip_pos(np.zeros((1, 29)))[0]            # pelvis-frame rubber-hand origin at the zero pose
    >>> p.round(3).tolist()
    [0.241, -0.152, 0.095]
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.adapter import g1_kinematics as K
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES, JOINT_LOWER, JOINT_UPPER

__all__ = ["ArmChain", "TIP_PRESETS", "tip_offset_for", "ARM_JOINT_SUFFIXES", "joint_limits"]

ARM_JOINT_SUFFIXES = (
    "shoulder_pitch_joint", "shoulder_roll_joint", "shoulder_yaw_joint", "elbow_joint",
    "wrist_roll_joint", "wrist_pitch_joint", "wrist_yaw_joint",
)  # fmt: skip
_BODY_IDX = {n: i for i, n in enumerate(K.BODY_NAMES)}
_JOINT_OF_BODY = {b: j for j, b in enumerate(K.JOINT_BODY)}  # body index -> joint index (0..28)

#: Tip offsets in the ``wrist_yaw_link`` frame (m) per side, by preset name.
TIP_PRESETS: dict[str, dict[str, tuple[float, float, float]]] = {
    "rubber_hand": {s: tuple(v) for s, v in K.RUBBER_HAND_OFFSET.items()},
    "palm": {s: (v[0] + 0.08, v[1], v[2]) for s, v in K.RUBBER_HAND_OFFSET.items()},
}


def tip_offset_for(side: str, tip: str | tuple[float, float, float] | np.ndarray = "rubber_hand") -> np.ndarray:
    """Tip offset (3,) in the wrist_yaw frame for a preset name or an explicit xyz.

    Example:
        >>> tip_offset_for("right", "palm").round(4).tolist()
        [0.1215, -0.003, 0.0]
        >>> tip_offset_for("left", (0.1, 0.0, 0.0)).tolist()
        [0.1, 0.0, 0.0]
    """
    if isinstance(tip, str):
        return np.asarray(TIP_PRESETS[tip][side], dtype=np.float64)
    return np.asarray(tip, dtype=np.float64).reshape(3)


def joint_limits() -> tuple[np.ndarray, np.ndarray]:
    """Hard joint limits (29,) ``(lower, upper)`` from the SONIC MJCF (== DC URDF, == SONIC main.urdf).

    Example:
        >>> lo, hi = joint_limits(); lo.shape, round(float(hi[25]), 4)   # right_elbow upper
        ((29,), 2.0944)
    """
    return np.asarray(JOINT_LOWER, dtype=np.float64), np.asarray(JOINT_UPPER, dtype=np.float64)


def _rodrigues(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return c[:, None, None] * np.eye(3) + s[:, None, None] * k + (1 - c)[:, None, None] * np.outer(axis, axis)


class ArmChain:
    """FK and position Jacobian of one arm (pelvis frame), vectorised over frames.

    Args:
        side: ``"right"`` or ``"left"``.
        tip: tip preset name (``"rubber_hand"`` | ``"palm"``) or explicit xyz in the ``wrist_yaw_link`` frame (m).
        free_waist_yaw: include ``waist_yaw_joint`` among the free variables (default: arm only, 7 DOF).

    Attributes:
        free_idx: indices into the 29-vector of the free variables (arm 7, then waist yaw if free).
        lower / upper: hard limits of the free variables.

    Example:
        >>> ch = ArmChain("right"); ch.free_idx.tolist(), ch.nv
        ([22, 23, 24, 25, 26, 27, 28], 7)
        >>> q = np.zeros((2, 29)); q[:, 25] = 1.0               # right elbow bent 1 rad
        >>> ch.tip_pos(q).shape, ch.tip_pos_jac(q)[1].shape
        ((2, 3), (2, 3, 7))
    """

    def __init__(
        self, side: str, tip: str | tuple[float, float, float] | np.ndarray = "rubber_hand",
        free_waist_yaw: bool = False,
    ) -> None:  # fmt: skip
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        self.side = side
        self.tip_offset = tip_offset_for(side, tip)
        end = _BODY_IDX[f"{side}_wrist_yaw_link"]
        path = []
        b = end
        while b > 0:
            path.append(b)
            b = K.BODY_PARENT[b]
        self._bodies = path[::-1]  # body indices root-side first, excluding the pelvis
        self._chain_joints = np.array([_JOINT_OF_BODY[b] for b in self._bodies])
        self._pos = np.asarray(K.BODY_POS, dtype=np.float64)[self._bodies]
        from agentic_humanoids.frames import quat_to_mat

        self._rot = quat_to_mat(np.asarray(K.BODY_QUAT_WXYZ, dtype=np.float64)[self._bodies])
        self._axis = np.asarray(K.JOINT_AXIS, dtype=np.float64)[self._chain_joints]
        pre = [f"{side}_{s}" for s in ARM_JOINT_SUFFIXES]
        arm_idx = [G1_JOINT_NAMES.index(n) for n in pre]
        waist_idx = G1_JOINT_NAMES.index("waist_yaw_joint")
        self.free_idx = np.array(arm_idx + ([waist_idx] if free_waist_yaw else []))
        self.arm_idx = np.array(arm_idx)
        self.nv = len(self.free_idx)
        lo, hi = joint_limits()
        self.lower, self.upper = lo[self.free_idx], hi[self.free_idx]
        self._free_in_chain = np.array([int(np.where(self._chain_joints == j)[0][0]) for j in self.free_idx])

    # ------------------------------------------------------------------
    def _chain(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-chain-link joint-origin positions (N,L,3), joint axes in pelvis frame (N,L,3), tip position (N,3), R_wrist."""
        q = np.atleast_2d(np.asarray(q, dtype=np.float64))
        n = q.shape[0]
        qc = q[:, self._chain_joints]  # (N, L)
        p = np.zeros((n, 3))
        r = np.broadcast_to(np.eye(3), (n, 3, 3))
        origins = np.zeros((n, len(self._bodies), 3))
        axes = np.zeros((n, len(self._bodies), 3))
        for i in range(len(self._bodies)):
            p = p + np.einsum("nij,j->ni", r, self._pos[i])
            r_pre = r @ self._rot[i]
            origins[:, i] = p
            axes[:, i] = r_pre @ self._axis[i]
            r = r_pre @ _rodrigues(self._axis[i], qc[:, i])
        tip = p + np.einsum("nij,j->ni", r, self.tip_offset)
        return origins, axes, tip, r

    def tip_pos(self, q: np.ndarray) -> np.ndarray:
        """Pelvis-frame tip position ``(N,3)`` for ``q`` ``(N,29)`` (or ``(29,)``).

        Example:
            >>> ArmChain("left").tip_pos(np.zeros(29)).round(3).tolist()
            [[0.241, 0.152, 0.095]]
        """
        return self._chain(q)[2]

    def tip_pos_rot(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Tip position ``(N,3)`` and wrist/hand rotation ``(N,3,3)`` (pelvis frame; hand x axis = ``R[:, :, 0]``).

        Example:
            >>> p, R = ArmChain("right").tip_pos_rot(np.zeros((1, 29))); p.shape, R.shape
            ((1, 3), (1, 3, 3))
        """
        _, _, tip, r = self._chain(q)
        return tip, r

    def tip_pos_jac(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Tip position ``(N,3)`` and position Jacobian ``(N,3,nv)`` w.r.t. the free variables (analytic).

        Example:
            >>> ch = ArmChain("right"); q = np.zeros((1, 29)); q[0, 25] = 0.5
            >>> p, J = ch.tip_pos_jac(q); eps = 1e-6; q2 = q.copy(); q2[0, 25] += eps
            >>> bool(np.allclose((ch.tip_pos(q2) - p)[0] / eps, J[0, :, 3], atol=1e-5))
            True
        """
        origins, axes, tip, _ = self._chain(q)
        sel = self._free_in_chain
        jac = np.cross(axes[:, sel], tip[:, None, :] - origins[:, sel])  # (N, nv, 3)
        return tip, np.transpose(jac, (0, 2, 1))

    def tip_pose_jac(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Tip position ``(N,3)``, hand rotation ``(N,3,3)``, position Jacobian ``(N,3,nv)`` and rotation-matrix Jacobian ``(N,9,nv)``.

        The rotation Jacobian is ``d vec(R) / d q_j = vec([a_j]_x R)`` with ``a_j`` the world-frame joint axis (analytic).

        Example:
            >>> ch = ArmChain("right"); q = np.zeros((1, 29)); q[0, 25] = 0.4
            >>> p, R, jp, jr = ch.tip_pose_jac(q); q2 = q.copy(); q2[0, 25] += 1e-6
            >>> R2 = ch.tip_pos_rot(q2)[1]
            >>> bool(np.allclose(((R2 - R) / 1e-6).reshape(1, 9), jr[:, :, 3], atol=1e-5))
            True
        """
        origins, axes, tip, rot = self._chain(q)
        sel = self._free_in_chain
        a = axes[:, sel]  # (N, nv, 3)
        jp = np.transpose(np.cross(a, tip[:, None, :] - origins[:, sel]), (0, 2, 1))
        skew = np.zeros(a.shape[:2] + (3, 3))
        skew[..., 0, 1], skew[..., 0, 2] = -a[..., 2], a[..., 1]
        skew[..., 1, 0], skew[..., 1, 2] = a[..., 2], -a[..., 0]
        skew[..., 2, 0], skew[..., 2, 1] = -a[..., 1], a[..., 0]
        dr = skew @ rot[:, None]  # (N, nv, 3, 3)
        return tip, rot, jp, np.transpose(dr.reshape(len(rot), len(sel), 9), (0, 2, 1))

    def ik_position(
        self, q_init: np.ndarray, target: np.ndarray, lower: np.ndarray | None = None,
        upper: np.ndarray | None = None, iters: int = 40, lam0: float = 0.05,
    ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """Batched damped-least-squares position IK of the tip (pelvis frame), box-clipped; vectorised over N targets.

        Per-sample Levenberg-Marquardt (damping halves on success, x4 on failure); only the free variables move.

        Args:
            q_init: ``(N, 29)`` warm start (non-free joints are kept). target: ``(N, 3)`` pelvis-frame tip targets.
            lower/upper: bounds of the free variables ``(nv,)``; default the hard limits.

        Returns:
            ``(q (N,29), err (N,))`` final joint vector and tip distance to the target (m).

        Example:
            >>> ch = ArmChain("right"); q0 = np.zeros((1, 29)); tgt = ch.tip_pos(q0) + [[0.05, 0.0, 0.1]]
            >>> q, err = ch.ik_position(q0, tgt); bool(err[0] < 1e-4)
            True
        """
        q = np.array(np.atleast_2d(q_init), dtype=np.float64)
        tgt = np.atleast_2d(np.asarray(target, dtype=np.float64))
        lo = self.lower if lower is None else lower
        hi = self.upper if upper is None else upper
        x = np.clip(q[:, self.free_idx], lo, hi)
        q[:, self.free_idx] = x
        lam = np.full(len(q), lam0)
        tip, jac = self.tip_pos_jac(q)
        err = tgt - tip
        cost = np.sum(err**2, axis=1)
        for _ in range(iters):
            jjt = jac @ np.transpose(jac, (0, 2, 1)) + (lam**2)[:, None, None] * np.eye(3)
            dx = np.einsum("nji,nj->ni", jac, np.linalg.solve(jjt, err[..., None])[..., 0])
            xn = np.clip(x + dx, lo, hi)
            qn = q.copy()
            qn[:, self.free_idx] = xn
            tip_n, jac_n = self.tip_pos_jac(qn)
            err_n = tgt - tip_n
            cost_n = np.sum(err_n**2, axis=1)
            ok = cost_n < cost
            x = np.where(ok[:, None], xn, x)
            q[:, self.free_idx] = x
            tip = np.where(ok[:, None], tip_n, tip)
            jac = np.where(ok[:, None, None], jac_n, jac)
            err = np.where(ok[:, None], err_n, err)
            cost = np.where(ok, cost_n, cost)
            lam = np.where(ok, np.maximum(lam * 0.5, 1e-4), np.minimum(lam * 4.0, 10.0))
            if cost.max() < 1e-12:
                break
        return q, np.sqrt(cost)
