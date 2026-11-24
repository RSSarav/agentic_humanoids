"""Kinematic feasibility validator (issue 043): limits, velocity, acceleration, discontinuity, NaN.

Pure functions on arrays (``check_*``) each return a list of :class:`~.report.Issue`; :func:`validate`
composes them into a :class:`~.report.ValidationReport` (optionally adding the 044 contact checks);
:func:`repair` is opt-in, never silent (every repair is logged in ``report.repairs``).

Codes and thresholds are listed in :data:`agentic_humanoids.adapter.report.CODES` and
``configs/adapter/adapter.yaml`` (``validation:``, ``strict:``). The strict 27+zeros contract (binding user decision) is part
of every validation: non-zero waist roll/pitch (MuJoCo idx 13, 14) is a ``WAIST_NONZERO`` error (a warning only on the
measured-state blend frames of :func:`~agentic_humanoids.adapter.blend.blend_from_state`), and the
:func:`~agentic_humanoids.adapter.strict.mapping_report` is attached as ``report.mapping`` (``validation["mapping"]``). Limits default to the SONIC MJCF table
(``schemas.g1``); the shipped-data study can switch to the DC URDF table with ``limits="urdf"`` (the two
tables are identical to 1e-4 rad, checked in the tests). Velocity limits are the per-joint URDF values
(20-37 rad/s); SONIC's deploy stack aborts at |dq| > 35 rad/s.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> m = CanonicalMotion.standing(60, fps=20.0)
    >>> rep = validate(m)
    >>> rep.passed, sorted(rep.codes()), rep.mapping["waist_policy"]
    (True, [], 'zero')
    >>> q = m.q.copy(); q[:, 13], q[:, 14] = 0.3, -0.2            # approval_adapter.md reproduction: now rejected
    >>> rep = validate(m.copy(q=q)); rep.passed, sorted(rep.codes()), rep.mapping["waist_zero"]
    (False, ['WAIST_NONZERO'], False)
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.adapter import g1_kinematics as K
from agentic_humanoids.adapter.config import AdapterConfig, load_adapter_config
from agentic_humanoids.adapter.report import Issue, ValidationReport
from agentic_humanoids.adapter.strict import check_waist, mapping_report, measured_blend_frames
from agentic_humanoids.schemas import CanonicalMotion
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES, JOINT_LOWER, JOINT_UPPER

__all__ = [
    "check_shapes",
    "check_finite",
    "check_joint_limits",
    "check_velocity",
    "check_acceleration",
    "check_root_speed",
    "check_jump",
    "check_quat_continuity",
    "check_duration",
    "validate",
    "validate_arrays",
    "repair",
    "limits_table",
    "velocity_limits",
]

_NAMES = G1_JOINT_NAMES
_LIMIT_TOL = 1e-5  # rad; float32 round-off must not turn a clamped value into an error


def limits_table(source: str = "mjcf") -> tuple[np.ndarray, np.ndarray]:
    """``(lower (29,), upper (29,))`` joint limits in MuJoCo order from ``mjcf`` or ``urdf``.

    Example:
        >>> lo, hi = limits_table(); lo.shape, round(float(hi[3]), 4)   # left knee upper
        ((29,), 2.8798)
    """
    if source == "urdf":
        return np.asarray(K.URDF_LOWER, float), np.asarray(K.URDF_UPPER, float)
    return np.asarray(JOINT_LOWER, float), np.asarray(JOINT_UPPER, float)


def velocity_limits() -> np.ndarray:
    """Per-joint velocity limits ``(29,)`` rad/s (DC URDF values: 20-37).

    Example:
        >>> v = velocity_limits(); float(v.min()), float(v.max())
        (20.0, 37.0)
    """
    return np.asarray(K.URDF_VELOCITY_LIMIT, float)


def _first(idx: np.ndarray, n: int = 5) -> list[int]:
    return [int(i) for i in np.unique(idx)[:n]]


# ------------------------------------------------------------------ core checks
def check_shapes(q, root_pos, root_quat, names=_NAMES) -> list[Issue]:
    """SHAPE: ``q (T,29)``, ``root_pos (T,3)``, ``root_quat (T,4)`` agree on T; names match.

    Example:
        >>> [i.code for i in check_shapes(np.zeros((215, 29)), np.zeros((195, 3)), np.zeros((215, 4)))]
        ['SHAPE']
    """
    out = []
    q, p, r = (np.asarray(x) for x in (q, root_pos, root_quat))
    ok = q.ndim == 2 and q.shape[1] == 29 and p.ndim == 2 and p.shape[1] == 3
    ok = ok and r.ndim == 2 and r.shape[1] == 4 and q.shape[0] == p.shape[0] == r.shape[0]
    if not ok:
        out.append(
            Issue("SHAPE", "error", f"inconsistent shapes q{q.shape} pos{p.shape} quat{r.shape}")
        )
    if tuple(names) != _NAMES:
        out.append(Issue("SHAPE", "error", "joint names differ from the 29 MuJoCo-order names"))
    return out


def check_finite(q, root_pos, root_quat) -> list[Issue]:
    """NAN_INF: any non-finite value.

    Example:
        >>> q = np.zeros((4, 29)); q[2, 5] = np.nan
        >>> i = check_finite(q, np.zeros((4, 3)), np.ones((4, 4)))[0]; i.code, i.frames
        ('NAN_INF', [2])
    """
    bad = []
    for nm, a in (("q", q), ("root_pos", root_pos), ("root_quat", root_quat)):
        a = np.asarray(a, dtype=float)
        m = ~np.isfinite(a)
        if m.any():
            fr = np.where(m.reshape(a.shape[0], -1).any(1))[0]
            bad.append(
                Issue(
                    "NAN_INF",
                    "error",
                    f"non-finite values in {nm}",
                    frames=_first(fr),
                    count=int(m.sum()),
                )
            )
    return bad


def check_joint_limits(
    q, lower, upper, margin_warn: float = 0.02, names=_NAMES, tol: float = _LIMIT_TOL
) -> list[Issue]:
    """JOINT_LIMIT per joint: error if outside ``[lower, upper]`` by more than ``tol``; warning within ``margin_warn``.

    ``max_value`` is the worst overshoot in rad (error) or the smallest remaining margin deficit (warning).

    Example:
        >>> lo, hi = limits_table(); q = np.zeros((5, 29)); q[3, 3] = hi[3] + 0.1   # left knee
        >>> i = check_joint_limits(q, lo, hi)[0]; i.severity, i.joints, i.frames, round(i.max_value, 3)
        ('error', ['left_knee_joint'], [3], 0.1)
    """
    q = np.asarray(q, dtype=float)
    out = []
    over = np.maximum(q - upper, lower - q)  # >0 -> violation (float32 storage noise tolerated)
    for j in range(q.shape[1]):
        e = over[:, j] > tol
        if e.any():
            out.append(
                Issue(
                    "JOINT_LIMIT", "error", f"{names[j]} outside limits", joints=[names[j]],
                    frames=_first(np.where(e)[0]), count=int(e.sum()), max_value=float(over[e, j].max()),
                )
            )  # fmt: skip
        else:
            w = over[:, j] > -margin_warn
            if w.any():
                out.append(
                    Issue(
                        "JOINT_LIMIT", "warning", f"{names[j]} within {margin_warn} rad of a limit",
                        joints=[names[j]], frames=_first(np.where(w)[0]), count=int(w.sum()),
                        max_value=float(over[w, j].max() + margin_warn),
                    )
                )  # fmt: skip
    return out


def _vel(q, fps):
    return np.diff(np.asarray(q, dtype=float), axis=0) * fps


def check_velocity(q, fps: float, vmax, warn_fraction: float = 0.8, names=_NAMES) -> list[Issue]:
    """JOINT_VEL per joint: finite-difference speed > ``vmax`` (error) or > ``warn_fraction*vmax`` (warning).

    Example:
        >>> q = np.zeros((10, 29)); q[5:, 25] = 3.0          # 3 rad step at 20 Hz = 60 rad/s
        >>> i = check_velocity(q, 20.0, velocity_limits())[0]; i.code, i.joints, round(i.max_value)
        ('JOINT_VEL', ['right_elbow_joint'], 60)
    """
    v = np.abs(_vel(q, fps))
    vmax = np.asarray(vmax, float)
    out = []
    for j in range(v.shape[1]):
        e = v[:, j] > vmax[j]
        w = (v[:, j] > warn_fraction * vmax[j]) & ~e
        if e.any():
            out.append(Issue("JOINT_VEL", "error", f"{names[j]} speed above limit", joints=[names[j]],
                             frames=_first(np.where(e)[0]), count=int(e.sum()),
                             max_value=float(v[e, j].max()), limit=float(vmax[j])))  # fmt: skip
        elif w.any():
            out.append(Issue("JOINT_VEL", "warning", f"{names[j]} speed above {warn_fraction:.1f}x limit",
                             joints=[names[j]], frames=_first(np.where(w)[0]), count=int(w.sum()),
                             max_value=float(v[w, j].max()), limit=float(vmax[j])))  # fmt: skip
    return out


def check_acceleration(q, fps: float, warn_rad_s2: float, names=_NAMES) -> list[Issue]:
    """JOINT_ACC (warning only): second finite difference above ``warn_rad_s2``.

    Example:
        >>> q = np.zeros((10, 29)); q[5:, 0] = 3.0         # step -> huge acceleration
        >>> check_acceleration(q, 20.0, 800.0)[0].code
        'JOINT_ACC'
    """
    if np.asarray(q).shape[0] < 3:
        return []
    a = np.abs(np.diff(np.asarray(q, dtype=float), n=2, axis=0)) * fps * fps
    out = []
    for j in range(a.shape[1]):
        e = a[:, j] > warn_rad_s2
        if e.any():
            out.append(Issue("JOINT_ACC", "warning", f"{names[j]} acceleration high", joints=[names[j]],
                             frames=_first(np.where(e)[0] + 1), count=int(e.sum()),
                             max_value=float(a[e, j].max()), limit=warn_rad_s2))  # fmt: skip
    return out


def _quat_ang_speed(root_quat, fps):
    q = np.asarray(root_quat, float)
    dot = np.abs(np.clip(np.sum(q[1:] * q[:-1], axis=1), -1.0, 1.0))
    return 2.0 * np.arccos(dot) * fps


def check_root_speed(
    root_pos, root_quat, fps: float, lin_max: float, ang_max: float
) -> list[Issue]:
    """ROOT_SPEED: linear (m/s) and angular (rad/s) finite-difference speed over the limits.

    Example:
        >>> p = np.zeros((6, 3)); p[3:, 0] = 1.0            # 1 m step at 20 Hz = 20 m/s
        >>> q = np.tile([1.0, 0, 0, 0], (6, 1))
        >>> check_root_speed(p, q, 20.0, 3.0, 6.0)[0].code
        'ROOT_SPEED'
    """
    out = []
    lin = np.linalg.norm(np.diff(np.asarray(root_pos, float), axis=0), axis=1) * fps
    ang = _quat_ang_speed(root_quat, fps)
    if (lin > lin_max).any():
        i = np.where(lin > lin_max)[0]
        out.append(Issue("ROOT_SPEED", "error", "root linear speed above limit", frames=_first(i),
                         count=int(len(i)), max_value=float(lin.max()), limit=lin_max))  # fmt: skip
    if (ang > ang_max).any():
        i = np.where(ang > ang_max)[0]
        out.append(Issue("ROOT_SPEED", "error", "root angular speed above limit", frames=_first(i),
                         count=int(len(i)), max_value=float(ang.max()), limit=ang_max))  # fmt: skip
    return out


def check_jump(q, fps: float, vmax, factor: float = 2.0, names=_NAMES) -> list[Issue]:
    """JUMP: a single-frame step with ``|dq|*fps > factor * vmax`` (a gross discontinuity, not just fast).

    Example:
        >>> q = np.zeros((10, 29)); q[5:, 25] = 5.0
        >>> check_jump(q, 20.0, velocity_limits())[0].code      # 100 rad/s > 2 x 37
        'JUMP'
    """
    v = np.abs(_vel(q, fps))
    thr = factor * np.asarray(vmax, float)
    out = []
    for j in range(v.shape[1]):
        e = v[:, j] > thr[j]
        if e.any():
            out.append(Issue("JUMP", "error", f"{names[j]} discontinuity", joints=[names[j]],
                             frames=_first(np.where(e)[0]), count=int(e.sum()),
                             max_value=float(v[e, j].max()), limit=float(thr[j])))  # fmt: skip
    return out


def check_quat_continuity(root_quat) -> list[Issue]:
    """QUAT_FLIP: consecutive root quaternions with negative dot product (sign flip, same rotation).

    Example:
        >>> q = np.tile([1.0, 0, 0, 0], (5, 1)); q[3:] *= -1
        >>> check_quat_continuity(q)[0].frames
        [2]
    """
    q = np.asarray(root_quat, float)
    d = np.sum(q[1:] * q[:-1], axis=1)
    i = np.where(d < 0)[0]
    if len(i):
        return [
            Issue("QUAT_FLIP", "error", "root quaternion sign flip", frames=_first(i), count=len(i))
        ]
    return []


def check_duration(num_frames: int, fps: float, tmin: float, tmax: float) -> list[Issue]:
    """DURATION: warning when ``T/fps`` is outside ``[tmin, tmax]``.

    Example:
        >>> check_duration(10, 20.0, 2.0, 30.0)[0].code
        'DURATION'
    """
    d = num_frames / fps
    if d < tmin or d > tmax:
        return [
            Issue("DURATION", "warning", f"duration {d:.2f}s outside [{tmin}, {tmax}]", value=d)
        ]
    return []


# ------------------------------------------------------------------ composition
def validate_arrays(
    q, root_pos, root_quat, fps: float, cfg: AdapterConfig | None = None, limits: str = "mjcf",
    names=_NAMES, waist_exempt=None,
) -> ValidationReport:  # fmt: skip
    """Run all kinematic checks on raw arrays (works for data that is not a valid CanonicalMotion yet).

    Stops after SHAPE / NAN_INF errors (later checks would be meaningless). ``names`` must equal the 29 MuJoCo-order
    names (else SHAPE). ``waist_exempt`` (bool ``(T,)``): frames whose non-zero waist is only a ``WAIST_NONZERO``
    warning (measured-state blend). ``report.mapping`` always holds the strict mapping report.

    Example:
        >>> r = validate_arrays(np.zeros((195, 29)), np.zeros((215, 3)), np.ones((215, 4)), 20.0)
        >>> r.passed, sorted(r.codes())
        (False, ['SHAPE'])
        >>> q = np.zeros((60, 29)); q[:, 14] = 0.05
        >>> r = validate_arrays(q, np.zeros((60, 3)), np.tile([1.0, 0, 0, 0], (60, 1)), 20.0)
        >>> sorted(r.codes("error")), r.mapping["waist_nonzero_frames"]
        (['WAIST_NONZERO'], 60)
    """
    cfg = cfg or load_adapter_config()
    v = cfg.validation
    rep = ValidationReport()
    qa = np.asarray(q)
    rep.mapping = mapping_report(qa if qa.ndim == 2 and qa.shape[-1] == 29 else None, names, cfg, waist_exempt)
    rep.extend(check_shapes(q, root_pos, root_quat, names))
    if rep.errors:
        return rep
    rep.extend(check_finite(q, root_pos, root_quat))
    if rep.errors:
        return rep
    q = np.asarray(q, float)
    lo, hi = limits_table(limits)
    vmax = velocity_limits()
    rep.extend(check_waist(q, cfg.strict.waist_tol_rad, waist_exempt))
    rep.extend(check_joint_limits(q, lo, hi, v.limit_margin_warn_rad, tol=v.limit_tol_rad))
    rep.extend(check_velocity(q, fps, vmax, v.vel_warn_fraction))
    rep.extend(check_acceleration(q, fps, v.acc_warn_rad_s2))
    rep.extend(check_jump(q, fps, vmax, v.jump_speed_factor))
    rep.extend(
        check_root_speed(
            root_pos, root_quat, fps, v.root_lin_speed_max_m_s, v.root_ang_speed_max_rad_s
        )
    )
    rep.extend(check_quat_continuity(root_quat))
    rep.extend(check_duration(q.shape[0], fps, v.duration_min_s, v.duration_max_s))
    sp = np.abs(_vel(q, fps)) if q.shape[0] > 1 else np.zeros((1, 29))
    over = np.maximum(q - hi, lo - q)
    rep.stats.update(
        {
            "num_frames": int(q.shape[0]),
            "fps": float(fps),
            "duration_s": q.shape[0] / fps,
            "limit_source": limits,
            "max_joint_speed_rad_s": float(sp.max()),
            "max_joint_speed_joint": _NAMES[int(sp.max(0).argmax())],
            "max_limit_overshoot_rad": float(max(over.max(), 0.0)),
            "root_lin_speed_max_m_s": float(
                (np.linalg.norm(np.diff(np.asarray(root_pos, float), axis=0), axis=1) * fps).max(
                    initial=0.0
                )
            ),
        }
    )
    return rep


def validate(
    motion: CanonicalMotion,
    cfg: AdapterConfig | None = None,
    limits: str = "mjcf",
    contact: bool = False,
    attach: bool = False,
) -> ValidationReport | tuple[ValidationReport, CanonicalMotion]:
    """Validate a CanonicalMotion (kinematics incl. the strict waist rule, optionally + foot/contact 044).

    The blend frames prepended by :func:`~agentic_humanoids.adapter.blend.blend_from_state` (which start at the robot's
    measured waist) only warn ``WAIST_NONZERO`` when ``strict.allow_measured_blend`` is on.

    Args:
        contact: also run :func:`agentic_humanoids.adapter.contact.check_contact` and merge its codes/stats.
        attach: also return a copy of the motion whose ``validation`` field holds the report.

    Example:
        >>> m = CanonicalMotion.standing(60, fps=20.0, pelvis_height_m=0.7919)
        >>> validate(m, contact=True).passed
        True
    """
    cfg = cfg or load_adapter_config()
    exempt = measured_blend_frames(motion) if cfg.strict.allow_measured_blend else None
    rep = validate_arrays(
        motion.q, motion.root_pos, motion.root_quat, motion.fps, cfg, limits, motion.joint_names, exempt
    )
    if contact:
        from agentic_humanoids.adapter.contact import check_contact

        stats, issues = check_contact(motion, cfg)
        rep.extend(issues)
        rep.stats["contact"] = stats
    if attach:
        return rep, motion.copy(validation=rep.to_dict())
    return rep


def repair(
    motion: CanonicalMotion, cfg: AdapterConfig | None = None, limits: str = "mjcf"
) -> tuple[CanonicalMotion, list[dict]]:
    """Opt-in repairs, each logged: clamp joint overshoot <= ``repair_max_overshoot_rad``; unwrap quaternion signs.

    Larger overshoots are left untouched (they stay flagged by :func:`validate`).

    Returns:
        ``(repaired_motion, repairs)`` where each repair is ``{"kind", "joint"?, "count", "max_delta"}``.

    Example:
        >>> lo, hi = limits_table(); m = CanonicalMotion.standing(60)
        >>> q = m.q.copy(); q[:, 3] = hi[3] - 0.01; q[4, 3] = hi[3] + 0.05     # one-frame overshoot
        >>> fixed, log = repair(m.copy(q=q))
        >>> log[0]["kind"], log[0]["joint"], validate(fixed).passed
        ('clamp_joint', 'left_knee_joint', True)
    """
    cfg = cfg or load_adapter_config()
    lo, hi = limits_table(limits)
    q = motion.q.astype(np.float64).copy()
    log: list[dict] = []
    thr = cfg.validation.repair_max_overshoot_rad
    for j in range(29):
        over = np.maximum(q[:, j] - hi[j], lo[j] - q[:, j])
        m = (over > _LIMIT_TOL) & (over <= thr)
        if m.any():
            q[m, j] = np.clip(q[m, j], lo[j] + 1e-6, hi[j] - 1e-6)
            log.append({"kind": "clamp_joint", "joint": _NAMES[j], "count": int(m.sum()),
                        "max_delta": float(over[m].max())})  # fmt: skip
    rq = motion.root_quat.astype(np.float64).copy()
    flips = 0
    for t in range(1, len(rq)):
        if np.dot(rq[t], rq[t - 1]) < 0:
            rq[t] *= -1.0  # sequential unwrap: compare against the already-unwrapped previous frame
            flips += 1
    if flips:
        log.append({"kind": "unwrap_quat", "count": flips, "max_delta": 0.0})
    out = motion.copy(q=q, root_quat=rq)
    out.provenance.setdefault("repairs", []).extend(log)
    return out, log
