"""IK-only reach reference (issue 147, condition C5): the E3 baseline that replaces DreamControl with plain arm IK.

Reference = the standing pose -> min-jerk joint-space interpolation of the 7 arm joints to a static IK solution that
puts the hand's front contact patch on the target (pelvis frame) -> hold -> min-jerk retract -> hold. Legs, waist and
the other arm stay at the standing pose; the root stays at the standing height. The clip then goes through exactly the
same planning as arm B (press frame, target-correcting IK to the pre-press point, straight press stroke, 30 mm gate),
so C5 differs from C3 only in where the reach comes from.

The static IK is the WS-ik arm chain's damped-least-squares solver (``motiongen.ik.arm_chain.ArmChain.ik_position``),
multi-started from the standing pose with the elbow bent plus ``ik_reach.restarts`` uniform seeds (rng 0: the
generator is deterministic, so ``num_candidates`` / selectors do not apply). The solve asks for the tip on the target
AND the fingers along the press direction (weight ``w_orient``; the press posture of the DreamControl clips), then
re-solves the position with the hand's actual front contact patch. Among solutions within ``max_err_m`` it picks the
one with the best finger alignment, then the one closest to the first seed.

Example (pure numpy):
    >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
    >>> cfg = load_orchestrator_config()
    >>> m, info = ik_reach_motion([0.40, -0.18, 0.20], "right", np.zeros(29), 0.778, cfg.ik_reach)
    >>> info["ok"], info["err_mm"] < 2.0, m.contact_frame, m.provenance["source"]
    (True, True, 59, 'ik_reach')
    >>> [p.name for p in m.phases]
    ['hold', 'reach', 'contact', 'retract', 'idle']
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from agentic_humanoids.common.errors import ErrorInfo, target_unreachable
from agentic_humanoids.schemas import CanonicalMotion, Phase

__all__ = ["ik_reach_motion", "IkReachSource", "min_jerk", "PATCH_TIP_LOCAL"]

#: hand contact-patch point in the wrist_yaw frame (median of the stand bank's press-frame patches, press along +x)
PATCH_TIP_LOCAL = (0.2132, -0.005, -0.0029)


def min_jerk(n: int) -> np.ndarray:
    """``n`` samples of the min-jerk profile ``10u^3 - 15u^4 + 6u^5`` on ``u in [0, 1]`` (first 0, last 1).

    Example:
        >>> min_jerk(5).round(3).tolist()
        [0.0, 0.104, 0.5, 0.896, 1.0]
    """
    u = np.linspace(0.0, 1.0, max(int(n), 2))
    return 10 * u**3 - 15 * u**4 + 6 * u**5


def _patch_tip(q: np.ndarray, side: str, d: np.ndarray) -> np.ndarray:
    """Contact-patch point (wrist frame) of the hand at ``q`` for press direction ``d`` (front-most collision vertices)."""
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.orchestrator.geometry import contact_patch, load_hand_vertices_cached

    wp, wr = ArmChain(side, (0.0, 0.0, 0.0)).tip_pos_rot(np.asarray(q, dtype=np.float64).reshape(1, 29))
    return np.asarray(contact_patch(wp[0], wr[0], d, load_hand_vertices_cached(side)).tip_local, dtype=np.float64)


def _ik_pos_dir(ch: Any, q_init: np.ndarray, tgt: np.ndarray, d: np.ndarray, th: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                w_dir: float, iters: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Batched Levenberg-Marquardt IK: tip on ``tgt`` AND fingers (wrist-frame direction ``th``) along ``d``.

    Residual ``[tgt - p; w_dir (d - R th)]`` with the arm chain's analytic position / rotation Jacobians; box-clipped.
    Returns ``(q (N,29), pos_err (N,), cos (N,))``.
    """
    q = np.array(q_init, dtype=np.float64)
    x = np.clip(q[:, ch.free_idx], lo, hi)
    q[:, ch.free_idx] = x
    n = len(q)

    def resid(qq):
        p, rot, jp, jr = ch.tip_pose_jac(qq)
        f = rot @ th
        jf = np.einsum("nijv,j->niv", jr.reshape(len(qq), 3, 3, -1), th)
        r = np.concatenate([tgt - p, w_dir * (d - f)], axis=1)
        jac = np.concatenate([jp, w_dir * jf], axis=1)
        return r, jac

    r, jac = resid(q)
    cost = np.sum(r**2, axis=1)
    lam = np.full(n, 0.05)
    for _ in range(iters):
        jjt = jac @ np.transpose(jac, (0, 2, 1)) + (lam**2)[:, None, None] * np.eye(6)
        dx = np.einsum("nji,nj->ni", jac, np.linalg.solve(jjt, r[..., None])[..., 0])
        xn = np.clip(x + dx, lo, hi)
        qn = q.copy()
        qn[:, ch.free_idx] = xn
        rn, jn = resid(qn)
        cn = np.sum(rn**2, axis=1)
        ok = cn < cost
        x = np.where(ok[:, None], xn, x)
        q[:, ch.free_idx] = x
        r = np.where(ok[:, None], rn, r)
        jac = np.where(ok[:, None, None], jn, jac)
        cost = np.where(ok, cn, cost)
        lam = np.where(ok, np.maximum(lam * 0.5, 1e-4), np.minimum(lam * 4.0, 10.0))
    p, rot = ch.tip_pos_rot(q)
    return q, np.linalg.norm(tgt - p, axis=1), (rot @ th) @ d


def _solve(target_pelvis, side: str, stand_q: np.ndarray, rc: Any, press_dir, tip_local) -> tuple[np.ndarray | None, dict[str, Any]]:
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.motiongen.ik.config import load_ik_config

    d = np.asarray(press_dir, dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    tgt1 = np.asarray(target_pelvis, dtype=np.float64).reshape(1, 3)
    ch = ArmChain(side, tuple(float(x) for x in tip_local))
    margin = float(load_ik_config().ik.joint_margin_rad)
    lo, hi = ch.lower + margin, ch.upper - margin
    q0 = np.asarray(stand_q, dtype=np.float64).reshape(29).copy()
    seed0 = np.clip(q0[ch.free_idx], lo, hi)
    seed0[3] = np.clip(float(rc.seed_elbow_rad), lo[3], hi[3])  # elbow (4th arm joint) bent: hand in front of the body
    rng = np.random.default_rng(0)
    seeds = np.vstack([seed0, rng.uniform(lo, hi, (int(rc.restarts), ch.nv))])
    Q = np.repeat(q0[None], len(seeds), 0)
    Q[:, ch.free_idx] = seeds
    th = np.asarray(tip_local, dtype=np.float64)
    th = th / max(float(np.linalg.norm(th)), 1e-12)
    qs, err, cos = _ik_pos_dir(ch, Q, np.repeat(tgt1, len(seeds), 0), d, th, lo, hi, w_dir=float(rc.w_orient))
    reg = np.sum((qs[:, ch.free_idx] - seed0) ** 2, axis=1)
    cost = err + float(rc.w_orient) * (1.0 - cos) + float(rc.w_reg) * reg
    ok = err <= float(rc.max_err_m)
    info: dict[str, Any] = {"ok": bool(ok.any()), "n_seeds": int(len(seeds)), "n_solutions": int(ok.sum()),
                            "min_err_mm": round(1000.0 * float(err.min()), 3)}  # fmt: skip
    if not ok.any():
        return None, info | {"reason": "ik_failed"}
    i = int(np.argmin(np.where(ok, cost, np.inf)))
    q = qs[i : i + 1].copy()
    # the press contacts with the hand's front-most vertices along d: re-solve with that patch point (2 passes)
    for _ in range(2):
        tip = _patch_tip(q[0], side, d)
        q, e = ArmChain(side, tuple(tip.tolist())).ik_position(q, tgt1, lower=lo, upper=hi, iters=200)
    err_i = float(e[0])
    if err_i > float(rc.max_err_m):
        return None, info | {"reason": "ik_failed_patch", "min_err_mm": round(1000.0 * err_i, 3)}
    return q[0], info | {"seed_index": i, "err_mm": round(1000.0 * err_i, 3), "finger_cos": round(float(cos[i]), 4),
                         "patch_tip_local": np.round(tip, 4).tolist(), "arm_q": np.round(q[0, ch.free_idx], 4).tolist()}  # fmt: skip


def ik_reach_motion(target_pelvis, side: str, stand_q, root_z: float, rc: Any, *, press_dir: Sequence[float] = (1.0, 0.0, 0.0),
                    tip_local: Sequence[float] = PATCH_TIP_LOCAL) -> tuple[CanonicalMotion | None, dict[str, Any]]:  # fmt: skip
    """IK-only press reference toward a pelvis-frame contact-patch target (see module docstring).

    Args:
        target_pelvis: (3,) where the hand's front contact patch should be at the contact frame (pelvis frame).
        side: ``right`` | ``left``. stand_q: (29,) standing pose. root_z: standing pelvis height (m).
        rc: :class:`~.config.IkReachCfg`. press_dir: press direction (pelvis frame). tip_local: patch point (wrist frame).

    Returns:
        ``(motion, info)``; ``motion`` is None when no IK solution is within ``rc.max_err_m`` (``info["reason"]``).

    Example:
        >>> from agentic_humanoids.orchestrator.config import IkReachCfg
        >>> ik_reach_motion([2.0, 0.0, 0.0], "right", np.zeros(29), 0.778, IkReachCfg())[1]["reason"]
        'ik_failed'
    """
    q_ik, info = _solve(target_pelvis, side, stand_q, rc, press_dir, tip_local)
    if q_ik is None:
        return None, info
    fps = float(rc.fps)
    n = [max(1, int(round(s * fps))) for s in (rc.hold_s, rc.reach_s, rc.contact_hold_s, rc.retract_s, rc.end_hold_s)]
    q0 = np.asarray(stand_q, dtype=np.float64).reshape(29)
    up, down = min_jerk(n[1]), min_jerk(n[3])
    rows = [np.repeat(q0[None], n[0], 0), q0 + up[:, None] * (q_ik - q0), np.repeat(q_ik[None], n[2], 0),
            q_ik + down[:, None] * (q0 - q_ik), np.repeat(q0[None], n[4], 0)]  # fmt: skip
    q = np.vstack(rows)
    T = len(q)
    c = n[0] + n[1] - 1  # last reach frame: the hand is on the target
    root = np.tile([0.0, 0.0, float(root_z)], (T, 1))
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (T, 1))
    e_ret = c + 1 + n[2] + n[3] - 1
    phases = [Phase("hold", 0, n[0]), Phase("reach", n[0], c), Phase("contact", c, c + n[2] + 1), Phase("retract", c + n[2] + 1, e_ret),
              Phase("idle", e_ret, T)]  # fmt: skip
    prov = {"source": "ik_reach", "issue": "147", "generator": "static arm IK + min-jerk (no diffusion)",
            "timing_s": {"hold": rc.hold_s, "reach": rc.reach_s, "contact_hold": rc.contact_hold_s, "retract": rc.retract_s},
            "ik": info}  # fmt: skip
    m = CanonicalMotion(q=q, root_pos=root, root_quat=quat, fps=fps, contact_frame=c, end_effector=f"{side}_rubber_hand",
                        phases=phases, provenance=prov)  # fmt: skip
    return m, info


class IkReachSource:
    """:class:`~.regrounding.MotionSource` for condition C5: one deterministic IK-only clip toward the pre-press point.

    The source receives the commanded contact point (pelvis frame) and, from the planner, the press direction; the clip's
    hand goes to the pre-press point ``press.standoff_m`` before it (where the DreamControl reach is corrected to in C3),
    so the planner's IK correction is ~0 and its straight stroke does the press.

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> src = IkReachSource(load_orchestrator_config(), np.zeros(29), 0.778)
        >>> [lab for _, lab in src.candidates(np.array([0.46, -0.18, 0.20]), "right", 3, press_dir=[1, 0, 0])], src.last_error
        (['ik:min_jerk'], None)
        >>> src.candidates(np.array([2.0, 0.0, 0.0]), "right", 1), src.last_error.code.value
        ([], 'TARGET_UNREACHABLE')
    """

    name = "ik"

    def __init__(self, cfg: Any, stand_q=None, root_z: float = 0.778, tip_local: Sequence[float] = PATCH_TIP_LOCAL) -> None:
        self.cfg = cfg
        self.stand_q = np.zeros(29) if stand_q is None else np.asarray(stand_q, dtype=np.float64).reshape(29)
        self.root_z, self.tip_local = float(root_z), tuple(float(x) for x in tip_local)
        self.last_error: ErrorInfo | None = None
        self.last_info: dict[str, Any] = {}

    def candidates(self, target_pelvis, side, k, *, seed=None, press_dir=None, **kw) -> list[tuple[CanonicalMotion, str]]:
        """``[(clip, "ik:min_jerk")]`` or ``[]`` with ``last_error`` = TARGET_UNREACHABLE (no IK solution); k/seed ignored.

        Example:
            >>> callable(IkReachSource.candidates)
            True
        """
        d = np.asarray(press_dir if press_dir is not None else (1.0, 0.0, 0.0), dtype=np.float64)
        d = d / max(float(np.linalg.norm(d)), 1e-12)
        t_pre = np.asarray(target_pelvis, dtype=np.float64).reshape(3) - float(self.cfg.press.standoff_m) * d
        m, info = ik_reach_motion(t_pre, side, self.stand_q, self.root_z, self.cfg.ik_reach, press_dir=d, tip_local=self.tip_local)
        self.last_info = info
        if m is None:
            self.last_error = target_unreachable(f"IK-only reach: no arm IK solution within {1000 * self.cfg.ik_reach.max_err_m:.0f} mm "
                                                 f"(best {info.get('min_err_mm')} mm)", stage="orchestrator",
                                                 detail={**info, "reason": "ik_reach_failed", "ik_reason": info.get("reason")})  # fmt: skip
            return []
        self.last_error = None
        return [(m, "ik:min_jerk")]
