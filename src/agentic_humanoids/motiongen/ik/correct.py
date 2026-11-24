"""Target-correcting arm IK post-pass (issue 130): re-solve one arm so the hand tip hits the *exact* requested target.

Given a generated reach clip (:class:`~agentic_humanoids.schemas.CanonicalMotion`; stand-in-place clips have a constant
pelvis, walking clips are handled pelvis-relatively) and a corrected target in the **pelvis frame**, only the 7 arm joints
(optionally + waist yaw) change, over the interaction window; legs, root, the other arm, waist roll/pitch and every frame
outside the window stay **bit-identical**.

Method (trajectory level, one solve per clip, no per-frame independent IK -> no branch flips):

1. ``delta = target - tip(q0[contact_frame])``; the desired tip trajectory is the original tip trajectory shifted by
   ``w(t) * delta`` where ``w`` is an envelope: 0 at the start of the ``reach`` phase, quintic ramp to 1 at the contact frame, held
   for ``hold_before/after`` frames, quintic ramp back to 0 over ``ramp_out_frames`` (the DreamControl ``real1`` refine idea,
   but a position target at the contact frame and no 10 000-step Adam).
2. Unknowns are the corrections ``d(t)`` of the joints in the window, **warm-started at 0** (the original joints). Residuals
   (all in one damped Gauss-Newton / Levenberg-Marquardt loop with box projection): tip position vs the desired trajectory
   (heavy weight inside the hold window), ``d`` ridge (keeps the original style), first/second difference of ``d`` (smoothness
   of the *correction*, so the original dynamics are not penalised), velocity-bound hinge.
3. Joint limits: box ``[lo + margin, hi - margin]`` (0.05 rad), never tighter than the original value of that frame.

Errors are returned, never raised (``IKResult.error``): ``GENERATION_FAILED`` with ``detail.reason="TARGET_CORRECTION_TOO_LARGE"``
(correction radius guard, motion returned uncorrected), ``TARGET_UNREACHABLE`` (``out_of_workspace`` by the 037 map, or
``ik_residual_above_tol``), ``INVALID_REQUEST``. The workspace check runs before the radius guard, so a target that no
correction can reach is reported as ``out_of_workspace`` (do not regenerate), not as a too-large correction.

Tip: ``rubber_hand`` origin by default (== ``motion.ee_tip_offset_m`` set by the importer == where DC defines ``hit_pos``);
``tip="palm"`` adds 8 cm along the hand x axis. See :mod:`.arm_chain`.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> from agentic_humanoids.schemas import Phase
    >>> m = CanonicalMotion.standing(60)
    >>> m.q[:, 22] = -0.5 * np.sin(np.linspace(0, np.pi, 60))         # right shoulder pitch sweeps (a "reach")
    >>> m = m.copy(contact_frame=30, end_effector="right_rubber_hand",
    ...            phases=[Phase("reach", 10, 30), Phase("contact", 30, 31), Phase("retract", 31, 60)])
    >>> p0 = ArmChain("right").tip_pos(m.q[30:31])[0]
    >>> res = correct_motion(m, p0 + [0.0, -0.05, 0.03])
    >>> res.ok, round(res.report["residual_m"] * 1000, 1)              # contact-frame tip error in mm
    (True, 0.0)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agentic_humanoids.adapter import g1_kinematics as K
from agentic_humanoids.common.errors import ErrorInfo, generation_failed, invalid_request, target_unreachable
from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
from agentic_humanoids.motiongen.ik.blas_threads import limit_blas_threads
from agentic_humanoids.motiongen.ik.config import IKConfig, default_config, load_ik_config
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["IKResult", "correct_motion", "envelope", "waist_equivalent_target", "world_to_pelvis"]


@dataclass
class IKResult:
    """Outcome of :func:`correct_motion`.

    Attributes:
        motion: corrected motion (or the unchanged input when the correction was rejected / invalid).
        report: ``{delta_m, iters, residual_m, max_joint_speed, limits_ok, ...}`` (JSON-serialisable).
        error: ``None`` on success, else an :class:`ErrorInfo` (the motion is still the best effort / unchanged one).
    """

    motion: CanonicalMotion
    report: dict[str, Any] = field(default_factory=dict)
    error: ErrorInfo | None = None

    @property
    def ok(self) -> bool:
        """True when no error was raised and the contact error is within tolerance.

        Example:
            >>> IKResult(CanonicalMotion.standing(5)).ok
            True
        """
        return self.error is None


def _quintic(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10 + u * (-15 + 6 * u))


def envelope(num_frames: int, contact: int, start: int, hold_before: int, hold_after: int, ramp_out: int) -> np.ndarray:
    """Blend weight ``w(t)`` in [0, 1]: 0 up to ``start``, quintic rise to 1 at ``contact - hold_before``, 1 through
    ``contact + hold_after``, quintic fall to 0 after ``ramp_out`` more frames.

    Example:
        >>> w = envelope(40, contact=20, start=10, hold_before=0, hold_after=2, ramp_out=10)
        >>> w[[10, 15, 20, 22, 27, 32]].round(3).tolist(), int(w.argmax())
        ([0.0, 0.5, 1.0, 1.0, 0.5, 0.0], 20)
    """
    t = np.arange(num_frames, dtype=float)
    rise_end = max(contact - hold_before, start + 1)
    w = _quintic((t - start) / (rise_end - start))
    fall = _quintic((t - (contact + hold_after)) / max(ramp_out, 1))
    return np.where(t > contact + hold_after, 1.0 - fall, w)


def world_to_pelvis(motion: CanonicalMotion, p_world: np.ndarray) -> np.ndarray:
    """Express a world-frame point (clip's world) in the pelvis frame at the contact frame.

    Example:
        >>> m = CanonicalMotion.standing(10).copy(contact_frame=5)
        >>> world_to_pelvis(m, [0.4, 0.0, 1.0]).round(3).tolist()   # standing pelvis is at z = 0.793
        [0.4, 0.0, 0.207]
    """
    from agentic_humanoids.frames import quat_to_mat

    c = int(motion.contact_frame or 0)
    r = quat_to_mat(np.asarray(motion.root_quat[c], dtype=np.float64))
    return r.T @ (np.asarray(p_world, dtype=np.float64) - motion.root_pos[c].astype(np.float64))


_WAIST = (12, 13, 14)  # waist yaw, roll, pitch (MuJoCo order)


def waist_equivalent_target(target_pelvis, q_frame, free_waist_yaw: bool = False) -> np.ndarray:
    """Map a pelvis-frame target to the equivalent target for waist joints at 0 (the frame the 037 maps are built in).

    The arm is attached to the torso, so a clip whose waist yaw is -0.2 rad has its reachable set rotated by -0.2 rad; the
    target is expressed in the torso frame and re-expressed as if the waist were at 0 (waist yaw kept when it is a free IK
    variable). Exact for any waist pose.

    Example:
        >>> q = np.zeros(29); q[12] = np.pi / 2                         # waist yawed 90 deg to the left
        >>> waist_equivalent_target([0.0, 0.4, 0.2], q).round(3).tolist()   # straight ahead of the turned torso
        [0.4, 0.0, 0.2]
        >>> waist_equivalent_target([0.4, 0.0, 0.2], np.zeros(29)).tolist()
        [0.4, 0.0, 0.2]
    """
    from agentic_humanoids.adapter.fk import fk_bodies

    q = np.asarray(q_frame, dtype=np.float64).reshape(1, 29)
    q0 = q.copy()
    q0[0, [13, 14] if free_waist_yaw else list(_WAIST)] = 0.0
    p = np.asarray(target_pelvis, dtype=np.float64).reshape(3)
    if np.array_equal(q0, q):
        return p
    rp, rq = np.zeros((1, 3)), np.array([[1.0, 0.0, 0.0, 0.0]])
    ti = list(K.BODY_NAMES).index("torso_link")
    pos, rot = fk_bodies(q, rp, rq)
    pos0, rot0 = fk_bodies(q0, rp, rq)
    local = rot[0, ti].T @ (p - pos[0, ti])
    return rot0[0, ti] @ local + pos0[0, ti]


def _arm_of(motion: CanonicalMotion, arm: str | None) -> str | None:
    if arm:
        return arm
    ee = motion.end_effector or ""
    for s in ("right", "left"):
        if ee.startswith(s):
            return s
    return None


def _count_violations(q: np.ndarray, margin: float = 0.0) -> int:
    lo, hi = np.asarray(K.MJCF_LOWER), np.asarray(K.MJCF_UPPER)
    return int(np.sum((q < lo + margin - 1e-9) | (q > hi - margin + 1e-9)))


def correct_motion(
    motion: CanonicalMotion, target_pelvis, *, cfg: IKConfig | None = None, arm: str | None = None,
    tip: str | tuple[float, float, float] | None = None, use_waist_yaw: bool | None = None,
    check_workspace: bool = True, workspace=None, rot_target=None, w_rot_target: float | None = None,
) -> IKResult:  # fmt: skip
    """Re-solve the interacting arm so the tip reaches ``target_pelvis`` at ``motion.contact_frame`` (see module docs).

    Args:
        motion: CanonicalMotion with ``contact_frame`` (``phases`` optional; a ``reach`` phase sets where the blend starts).
        target_pelvis: ``(3,)`` desired tip position in the pelvis frame (m).
        cfg: :class:`IKConfig` (default ``configs/motiongen/ik.yaml``). arm: ``left``/``right`` (default from ``end_effector``).
        tip: ``"rubber_hand"`` | ``"palm"`` | xyz in the wrist_yaw frame (default: ``motion.ee_tip_offset_m`` else rubber_hand).
        use_waist_yaw: also free ``waist_yaw`` (default ``cfg.ik.use_waist_yaw`` = False).
        check_workspace: first consult the 037 reachability map; ``False`` skips it (also skipped if no map is built).
        rot_target: optional ``(3,3)`` desired hand (``*_wrist_yaw_link``) rotation in the pelvis frame at the contact
            frame (pick fallback, issue 039: palm-down top grasp). The held orientation is blended from the original
            to this one with the same envelope as the position shift, and its weight rises from ``ik.w_rot`` to
            ``w_rot_target`` (default ``10 * ik.w_rot``) inside the window. ``None`` (default) = unchanged behaviour.

    Returns:
        :class:`IKResult`; ``report`` keys: ``delta_m, iters, residual_m, residual_window_max_m, max_joint_speed_rad_s,
        max_joint_speed_orig_rad_s, max_joint_speed_window_rad_s, limits_ok, limit_violations, margin_violations, max_abs_correction_rad, window,
        hand_x_axis_change_deg, hand_rot_change_deg, solve_s, status``.

    Example:
        >>> m = CanonicalMotion.standing(60); m.q[:, 22] = -0.5 * np.sin(np.linspace(0, np.pi, 60))
        >>> m = m.copy(contact_frame=30, end_effector="right_rubber_hand")
        >>> p0 = ArmChain("right").tip_pos(m.q[30:31])[0]
        >>> res = correct_motion(m, p0 + [0.0, 0.0, 0.2], cfg=load_ik_config(["ik.max_correction_m=0.15"]))  # 20 cm > 15 cm
        >>> res.error.code.value, res.error.detail["reason"], res.report["status"]
        ('GENERATION_FAILED', 'TARGET_CORRECTION_TOO_LARGE', 'correction_rejected')
        >>> res.motion.q.tobytes() == m.q.tobytes()
        True
    """
    ic = cfg or default_config()
    with limit_blas_threads(ic.ik.blas_threads):
        return _solve(motion, target_pelvis, ic, arm, tip, use_waist_yaw, check_workspace, workspace, rot_target,
                      w_rot_target)  # fmt: skip


def _solve(motion, target_pelvis, ic, arm, tip, use_waist_yaw, check_workspace, workspace, rot_target=None,
           w_rot_target=None) -> IKResult:  # noqa: C901
    c = ic.ik
    t_start = time.time()
    side = _arm_of(motion, arm)
    target = np.asarray(target_pelvis, dtype=np.float64).reshape(-1)
    cf = motion.contact_frame
    if side is None or cf is None or target.shape != (3,) or not np.all(np.isfinite(target)):
        why = "arm" if side is None else "contact_frame" if cf is None else "target"
        return IKResult(motion, {"status": "invalid_request"},
                        invalid_request(f"cannot correct: bad/missing {why}", stage="ik_correct",
                                        detail={"reason": f"bad_{why}"}))  # fmt: skip
    tip_spec = tip if tip is not None else (tuple(motion.ee_tip_offset_m) if motion.ee_tip_offset_m else "rubber_hand")
    ch = ArmChain(side, tip_spec, free_waist_yaw=bool(c.use_waist_yaw if use_waist_yaw is None else use_waist_yaw))
    q0 = np.asarray(motion.q, dtype=np.float64)
    nfr, nv, fps = q0.shape[0], ch.nv, float(motion.fps)
    p_orig = ch.tip_pos(q0)  # (T,3) pelvis-frame tip trajectory
    delta_vec = target - p_orig[cf]
    delta = float(np.linalg.norm(delta_vec))
    rep: dict[str, Any] = dict(delta_m=delta, arm=side, tip=str(tip_spec), contact_frame=int(cf),
                               target_pelvis=target.tolist(), orig_tip_pelvis=p_orig[cf].tolist(), status="pending")  # fmt: skip

    def finish(m: CanonicalMotion, status: str, err: ErrorInfo | None) -> IKResult:
        rep["status"] = status
        rep["solve_s"] = round(time.time() - t_start, 4)
        prov = dict(m.provenance)
        prov["ik_correction"] = {k: rep[k] for k in rep if k not in ("target_pelvis", "orig_tip_pelvis")} | {
            "target_pelvis": rep["target_pelvis"]
        }
        return IKResult(m.copy(provenance=prov), rep, err)

    if check_workspace:
        try:
            from agentic_humanoids.motiongen.ik.workspace import get_workspace, is_reachable

            ws = workspace or get_workspace(side, "fixed" if not ch.nv > 7 else "free", cfg=ic, build_if_missing=False)
            h = float(motion.root_pos[cf, 2])
            t_eq = waist_equivalent_target(target, motion.q[cf], free_waist_yaw=ch.nv > 7)
            r = is_reachable(t_eq, "pelvis", side, 0.0, pelvis_height_m=h, joint_margin_rad=c.joint_margin_rad,
                             workspace=ws, cfg=ic)  # fmt: skip
            rep["workspace"] = {"reachable": r.reachable, "margin_m": r.margin_m, "reason": r.reason,
                                "target_waist_zero": t_eq.tolist()}  # fmt: skip
            if not r.reachable and r.reason in ("out_of_reach", "near_limit"):
                return finish(motion, "out_of_workspace", target_unreachable(
                    f"target outside the {side}-arm workspace ({r.reason})", stage="ik_correct",
                    detail={"reason": "out_of_workspace", "workspace_reason": r.reason, "margin_m": r.margin_m}))  # fmt: skip
        except FileNotFoundError:
            rep["workspace"] = "map not built; check skipped"
    # radius guard AFTER the workspace check: an unreachable target is TARGET_UNREACHABLE (regenerating cannot help)
    if delta > c.max_correction_m:
        return finish(motion, "correction_rejected", generation_failed(
            f"target is {100 * delta:.1f} cm from the generated contact point (> {100 * c.max_correction_m:.0f} cm radius)",
            stage="ik_correct", detail={"reason": "TARGET_CORRECTION_TOO_LARGE", "delta_m": delta,
                                        "max_correction_m": c.max_correction_m}))  # fmt: skip
    # ---- window + envelope -------------------------------------------------------------
    reach = [p for p in motion.phases if p.name == "reach"]
    start = int(reach[0].start) if reach else max(0, cf - c.ramp_in_frames)
    start = int(np.clip(start, 0, cf))
    w = envelope(nfr, cf, start, c.hold_before_frames, c.hold_after_frames, c.ramp_out_frames)
    frames = np.flatnonzero(w > 1e-12)
    rep["window"] = [int(frames[0]), int(frames[-1])]
    if delta < 1e-9 or len(frames) == 0:
        rep.update(iters=0, residual_m=delta, residual_window_max_m=delta, max_joint_speed_rad_s=None, limits_ok=True)
        return finish(motion, "unchanged", None)
    f0, f1 = int(frames[0]), int(frames[-1])
    nf = f1 - f0 + 1
    p_des = p_orig[f0 : f1 + 1] + w[f0 : f1 + 1, None] * delta_vec
    hold = (np.arange(f0, f1 + 1) >= cf - c.hold_before_frames) & (np.arange(f0, f1 + 1) <= cf + c.hold_after_frames)
    wpos = np.where(hold, c.w_contact, c.w_track)
    free = ch.free_idx
    base = q0[f0 : f1 + 1][:, free]  # (nf, nv)
    before = q0[max(f0 - 1, 0)][free]  # original free joints one frame before / after the window
    after = q0[min(f1 + 1, nfr - 1)][free]
    lo_eff = np.minimum(ch.lower + c.joint_margin_rad, base) - base
    hi_eff = np.maximum(ch.upper - c.joint_margin_rad, base) - base
    dq0 = np.diff(q0[:, free], axis=0) * fps
    peak = np.abs(dq0).max(axis=0)
    vlim = np.asarray(K.URDF_VELOCITY_LIMIT)[free]
    vmax = np.minimum(c.vel_gain * peak + c.vel_add_rad_s, c.vel_cap_frac * vlim)
    # frame pairs (k-1,k) for k = f0..f1+1 (window edges pair with the unchanged neighbours)
    qext = np.vstack([before[None], base, after[None]])  # (nf+2, nv) original values incl. neighbours

    eye = np.eye(nv)
    r_des = ch.tip_pos_rot(q0[f0 : f1 + 1])[1].reshape(nf, 9)  # original hand orientation (pelvis frame), held softly
    wrot = np.full(nf, c.w_rot)
    if rot_target is not None:  # 039 fallback: blend the held orientation toward a target with the envelope
        from scipy.spatial.transform import Rotation

        r_o = r_des.reshape(nf, 3, 3)
        rel = Rotation.from_matrix(np.transpose(r_o, (0, 2, 1)) @ np.asarray(rot_target, dtype=np.float64).reshape(3, 3))
        r_des = (r_o @ Rotation.from_rotvec(rel.as_rotvec() * w[f0 : f1 + 1, None]).as_matrix()).reshape(nf, 9)
        wt = float(10.0 * c.w_rot if w_rot_target is None else w_rot_target)
        wrot = c.w_rot + (wt - c.w_rot) * w[f0 : f1 + 1]
        rep["rot_target_deg"] = float(np.degrees(np.linalg.norm(rel.as_rotvec()[int(np.clip(cf - f0, 0, nf - 1))])))
    p_vel = np.zeros((nf + 1, nf))  # (D d)_k = d_k - d_{k-1}, zero padding outside the window
    for k in range(nf + 1):
        if k < nf:
            p_vel[k, k] = 1.0
        if k > 0:
            p_vel[k, k - 1] = -1.0
    p_acc = np.zeros((nf + 2, nf))  # row k+1: d_{k+1} - 2 d_k + d_{k-1} for centres k = -1..nf
    for k in range(-1, nf + 1):
        for off, coef in ((1, 1.0), (0, -2.0), (-1, 1.0)):
            if 0 <= k + off < nf:
                p_acc[k + 1, k + off] += coef
    a_vel, a_acc = np.kron(p_vel, eye), np.kron(p_acc, eye)  # act on d.ravel() (frame-major)
    a_reg = np.eye(nf * nv)
    dv_orig = np.diff(qext, axis=0) * fps  # (nf+1, nv) original joint velocities incl. the window edges
    t_idx = np.arange(nf)

    def residuals(d: np.ndarray, w_vlim: float) -> tuple[np.ndarray, np.ndarray]:
        q_win = q0[f0 : f1 + 1].copy()
        q_win[:, free] = base + d
        tip_w, rot_w, jac, jrot = ch.tip_pose_jac(q_win)
        dv = d.ravel()
        j_pos = np.zeros((nf, 3, nf, nv))
        j_pos[t_idx, :, t_idx, :] = wpos[:, None, None] * jac
        j_rot = np.zeros((nf, 9, nf, nv))
        j_rot[t_idx, :, t_idx, :] = wrot[:, None, None] * jrot
        v = dv_orig + (a_vel @ dv).reshape(nf + 1, nv) * fps
        over = np.maximum(np.abs(v) - vmax, 0.0)
        gate = (over > 0) * np.sign(v)
        res = np.concatenate([
            (wpos[:, None] * (tip_w - p_des)).ravel(), (wrot[:, None] * (rot_w.reshape(nf, 9) - r_des)).ravel(), c.w_reg * dv,
            c.w_vel * (a_vel @ dv), c.w_acc * (a_acc @ dv), w_vlim * over.ravel(),
        ])  # fmt: skip
        jac_full = np.vstack([
            j_pos.reshape(3 * nf, nf * nv), j_rot.reshape(9 * nf, nf * nv), c.w_reg * a_reg, c.w_vel * a_vel, c.w_acc * a_acc,
            (w_vlim * fps * gate.ravel())[:, None] * a_vel,
        ])  # fmt: skip
        return res, jac_full

    def run_lm(d: np.ndarray) -> tuple[np.ndarray, int]:
        """Projected LM from ``d``; the velocity-bound weight grows x4 (up to 3 times) while the bound is violated."""
        w_vlim, n_it = c.w_vlim, 0
        for attempt in range(4):
            mu = 1e-3
            res, jac = residuals(d, w_vlim)
            cost = float(res @ res)
            for _it in range(c.max_iters):
                n_it += 1
                g = jac.T @ res
                hmat = jac.T @ jac
                dflat, lo_f, hi_f = d.ravel(), lo_eff.ravel(), hi_eff.ravel()
                at_bound = ((dflat <= lo_f + 1e-12) & (g > 0)) | ((dflat >= hi_f - 1e-12) & (g < 0))  # projected-Newton active set
                fr = ~at_bound
                improved, small = False, False
                for _ in range(14):
                    step = np.zeros_like(dflat)
                    if fr.any():
                        hff = hmat[np.ix_(fr, fr)]
                        step[fr] = -np.linalg.solve(hff + mu * np.eye(hff.shape[0]), g[fr])
                    dn = np.clip(d + step.reshape(nf, nv), lo_eff, hi_eff)
                    rn, jn = residuals(dn, w_vlim)
                    cn = float(rn @ rn)
                    if cn < cost:
                        small = (cost - cn) < 1e-10 * max(cost, 1e-12) or np.abs(dn - d).max() < c.tol_step
                        d, res, jac, cost, mu, improved = dn, rn, jn, cn, max(mu / 3, 1e-9), True
                        break
                    mu *= 4
                if not improved or small:
                    break
            v = (np.diff(qext, axis=0) + np.diff(np.vstack([np.zeros((1, nv)), d, np.zeros((1, nv))]), axis=0)) * fps
            if np.all(np.abs(v) <= vmax * (1 + 1e-3)) or attempt == 3:
                break
            w_vlim *= 4
        return d, n_it

    kc = cf - f0  # contact frame index inside the window (w = 1 there, so it is always inside)

    def contact_err(d: np.ndarray) -> float:
        qq = q0[cf : cf + 1].copy()
        qq[0, free] = base[kc] + d[kc]
        return float(np.linalg.norm(ch.tip_pos(qq)[0] - target))

    d, iters = run_lm(np.zeros((nf, nv)))
    rep["restarted"] = False
    if contact_err(d) > c.residual_tol_m and c.restart_seeds > 0:
        # local minimum: seed from a static position IK at the contact frame (multi-start, same joint box), choose the solution
        # closest to the original arm configuration, blend it in with the envelope, and run the same LM again
        lo_abs, hi_abs = base[kc] + lo_eff[kc], base[kc] + hi_eff[kc]
        rng = np.random.default_rng(0)
        seeds = np.vstack([base[kc], base[kc] + d[kc], rng.uniform(lo_abs, hi_abs, (c.restart_seeds, nv))])
        qs = np.repeat(q0[cf : cf + 1], len(seeds), axis=0)
        qs[:, free] = seeds
        qn, err = ch.ik_position(qs, np.tile(target, (len(seeds), 1)), lo_abs, hi_abs, iters=100)
        ok = err < 0.5 * c.residual_tol_m
        rep["restart_static_solutions"] = int(ok.sum())
        if ok.any():
            xs = qn[ok][:, free]
            best = xs[np.argmin(np.abs(xs - base[kc]).sum(axis=1))]
            d2, it2 = run_lm(np.clip(w[f0 : f1 + 1, None] * (best - base[kc]), lo_eff, hi_eff))
            iters += it2
            if contact_err(d2) < contact_err(d):
                d, rep["restarted"] = d2, True
    # ---- assemble + report -----------------------------------------------------------------
    qc = q0.copy()
    qc[f0 : f1 + 1, free] = base + d
    p_new = ch.tip_pos(qc)
    resid_contact = float(np.linalg.norm(p_new[cf] - target))
    resid_win = np.linalg.norm(p_new[f0 : f1 + 1] - p_des, axis=1)
    sp_new = np.abs(np.diff(qc[:, free], axis=0)) * fps
    _, r_new = ch.tip_pos_rot(qc[cf : cf + 1])
    _, r_old = ch.tip_pos_rot(q0[cf : cf + 1])
    ang = float(np.degrees(np.arccos(np.clip(np.sum(r_new[0, :, 0] * r_old[0, :, 0]), -1, 1))))
    rot_deg = float(np.degrees(np.arccos(np.clip((np.trace(r_old[0].T @ r_new[0]) - 1) / 2, -1, 1))))
    rep.update(
        iters=iters, residual_m=resid_contact, residual_window_max_m=float(resid_win.max()),
        max_joint_speed_rad_s=float(sp_new.max()), max_joint_speed_orig_rad_s=float(np.abs(dq0).max()),
        max_joint_speed_window_rad_s=float(sp_new[max(f0 - 1, 0) : f1 + 1].max()),
        max_joint_speed_window_orig_rad_s=float(np.abs(dq0)[max(f0 - 1, 0) : f1 + 1].max()),
        speed_bound_rad_s=float(vmax.max()),
        limit_violations=_count_violations(qc), limit_violations_original=_count_violations(q0),
        margin_violations=_count_violations(qc[f0 : f1 + 1][:, :], c.joint_margin_rad)
        - _count_violations(q0[f0 : f1 + 1][:, :], c.joint_margin_rad),
        max_abs_correction_rad=float(np.abs(d).max()), hand_x_axis_change_deg=ang, hand_rot_change_deg=rot_deg, free_joints=[int(i) for i in free],
    )  # fmt: skip
    rep["limits_ok"] = rep["limit_violations"] <= rep["limit_violations_original"]
    new_target = dict(motion.target)
    new_target["pelvis"] = target.tolist()
    from agentic_humanoids.frames import quat_to_mat

    rc = quat_to_mat(np.asarray(motion.root_quat[cf], dtype=np.float64))
    new_target["world"] = (rc @ target + motion.root_pos[cf].astype(np.float64)).tolist()
    out = motion.copy(q=qc.astype(np.float32), target=new_target)
    if resid_contact > c.residual_tol_m:
        return finish(out, "residual_above_tol", target_unreachable(
            f"contact-frame tip error {1000 * resid_contact:.1f} mm exceeds {1000 * c.residual_tol_m:.1f} mm",
            stage="ik_correct", detail={"reason": "ik_residual_above_tol", "residual_m": resid_contact}))  # fmt: skip
    return finish(out, "corrected", None)
