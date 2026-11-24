"""Press-frame selection for DreamControl press clips.

Measured on the stand-in-place bank (``Button_Press_real2``): DreamControl's ``contact_frame`` (``grab_idx``, defined on
the palm/``rubber_hand`` point) is *not* where the fingers are deepest: the hand's front collision surface is 4-6 cm
further forward (and higher) about 17 frames earlier, then drops back to ``grab_idx``. With a wall behind the button the
fingers hit the wall at that earlier frame and jam (first sim probe: 74 mm pelvis-relative error, cap 4.8 mm). So the
press is planned at the frame where the hand's front surface is deepest along the press direction, with an IK ramp
that starts ``ramp_frames`` before it.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
    >>> m = CanonicalMotion.standing(60); m.q[:, 22] = -1.2 * np.sin(np.linspace(0, np.pi, 60))   # arm sweeps up and back
    >>> m = m.copy(contact_frame=40, end_effector="right_rubber_hand")
    >>> f = press_frame(m, "right", [1.0, 0.0, 0.0], before=30, after=10)
    >>> f == 10 + int(np.argmax(front_depths(m, "right", [1.0, 0.0, 0.0], range(10, 51))))   # the deepest frame in the window
    True
    >>> p = with_press_frame(m, 30, ramp_frames=20); p.contact_frame, [(x.name, x.start, x.end) for x in p.phases]
    (30, [('hold', 0, 10), ('reach', 10, 30), ('contact', 30, 31), ('retract', 31, 60)])
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.orchestrator.geometry import load_hand_vertices_cached
from agentic_humanoids.schemas import CanonicalMotion, Phase

__all__ = ["press_frame", "with_press_frame", "front_depths", "front_depths_q", "insert_press_stroke", "restroke",
           "retreat_press_block"]

_DECIMATE = 25  # vertex stride for the depth scan (85k hand vertices -> ~3.4k)


def front_depths(m: CanonicalMotion, side: str, press_dir_pelvis, frames) -> np.ndarray:
    """Depth (m) of the hand's front-most collision vertex along ``press_dir_pelvis`` (pelvis frame) per frame.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> front_depths(CanonicalMotion.standing(5), "right", [1, 0, 0], [0, 4]).shape
        (2,)
    """
    fr = np.asarray(list(frames), dtype=int)
    return front_depths_q(np.asarray(m.q[fr], dtype=np.float64), side, press_dir_pelvis)


def front_depths_q(q, side: str, press_dir_pelvis) -> np.ndarray:
    """:func:`front_depths` for raw joint rows ``q`` ``(n, 29)`` or ``(29,)`` (e.g. *measured* joints); returns ``(n,)``.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(2)
        >>> bool(np.allclose(front_depths_q(m.q, "right", [1, 0, 0]), front_depths(m, "right", [1, 0, 0], [0, 1])))
        True
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    d = np.asarray(press_dir_pelvis, dtype=np.float64)
    d = d / np.linalg.norm(d)
    v = load_hand_vertices_cached(side)[::_DECIMATE]
    wp, wr = ArmChain(side, (0.0, 0.0, 0.0)).tip_pos_rot(np.atleast_2d(np.asarray(q, dtype=np.float64)))
    pts = np.einsum("nij,kj->nki", wr, v) + wp[:, None, :]
    return (pts @ d).max(axis=1)


def press_frame(m: CanonicalMotion, side: str, press_dir_pelvis, before: int = 25, after: int = 6) -> int:
    """Frame in ``[contact - before, contact + after]`` where the hand's front surface is deepest.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> press_frame(CanonicalMotion.standing(20).copy(contact_frame=10), "right", [1, 0, 0])   # static: earliest max
        0
    """
    c = int(m.contact_frame if m.contact_frame is not None else m.num_frames // 2)
    lo, hi = max(0, c - before), min(m.num_frames - 1, c + after)
    frames = np.arange(lo, hi + 1)
    dep = front_depths(m, side, press_dir_pelvis, frames)
    return int(frames[int(np.argmax(dep))])


def with_press_frame(m: CanonicalMotion, c: int, ramp_frames: int = 20) -> CanonicalMotion:
    """Copy of ``m`` with ``contact_frame = c`` and phases ``hold / reach (ramp) / contact / retract`` for the IK.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> with_press_frame(CanonicalMotion.standing(10), 3, ramp_frames=5).phases[0].name
        'reach'
    """
    c = int(np.clip(c, 1, m.num_frames - 2))
    s = max(0, c - int(ramp_frames))
    ph = ([Phase("hold", 0, s)] if s > 0 else []) + [Phase("reach", s, c), Phase("contact", c, c + 1), Phase("retract", c + 1, m.num_frames)]
    prov = dict(m.provenance)
    prov["press_frame"] = {"dc_contact_frame": m.contact_frame, "press_frame": c, "ramp_frames": int(ramp_frames)}
    return m.copy(contact_frame=c, phases=ph, provenance=prov)


def insert_press_stroke(m: CanonicalMotion, side: str, tip_local, target_pelvis, press_dir_pelvis, *, standoff_m: float = 0.06,
                        settle_s: float = 0.3, speed_mps: float = 0.15, dwell_s: float = 0.4, retract_s: float = 0.4,
                        ) -> tuple[CanonicalMotion, dict]:  # fmt: skip
    """Turn the clip's press frame (hand already at the *pre-press* point ``target - standoff * d``) into a straight press:
    hold ``settle_s`` (SONIC's arm settles; the first sim probes overshot 7-10 cm upward during the fast DreamControl
    rise and slid over the cap), move along ``d`` to ``target`` at ``speed_mps`` (arm IK per frame, warm-started),
    dwell, retract to the pre-press pose, then continue with the clip's remaining frames. ``contact_frame`` becomes the
    first dwell frame.

    Example:
        >>> import numpy as np
        >>> from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
        >>> from agentic_humanoids.orchestrator.fakes import synthetic_press_clip, TIP_LOCAL
        >>> m = synthetic_press_clip((0.40, -0.18, 0.15))                 # press frame 30: tip at the pre-press point
        >>> out, rep = insert_press_stroke(m, "right", TIP_LOCAL, [0.46, -0.18, 0.15], [1, 0, 0], standoff_m=0.06)
        >>> c = out.contact_frame
        >>> err = np.linalg.norm(ArmChain("right", TIP_LOCAL).tip_pos(out.q[c:c + 1].astype(float))[0] - [0.46, -0.18, 0.15])
        >>> bool(err < 1e-3), out.num_frames - m.num_frames == rep["inserted_frames"]
        (True, True)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    c = int(m.contact_frame)
    fps = float(m.fps)
    ch = ArmChain(side, tuple(np.asarray(tip_local, dtype=float).tolist()))
    q_pre = np.asarray(m.q[c], dtype=np.float64)
    p_pre = ch.tip_pos(q_pre[None])[0]
    tgt = np.asarray(target_pelvis, dtype=np.float64)
    n_settle = max(0, int(round(settle_s * fps)))
    dist = float(np.linalg.norm(tgt - p_pre))
    n_stroke = max(2, int(np.ceil(dist / max(speed_mps, 1e-3) * fps)))
    n_dwell = max(1, int(round(dwell_s * fps)))
    n_ret = max(2, int(round(retract_s * fps)))
    u = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n_stroke + 1)[1:])  # smooth start/stop
    q_prev, stroke, errs = q_pre[None].copy(), [], []
    for s in u:
        q_k, e = ch.ik_position(q_prev, (p_pre + s * (tgt - p_pre))[None], iters=60)
        stroke.append(q_k[0])
        errs.append(float(e[0]))
        q_prev = q_k
    stroke = np.asarray(stroke)
    q_press = stroke[-1]
    ret = q_press + (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n_ret + 1)[1:]))[:, None] * (q_pre - q_press)
    block = np.vstack([np.repeat(q_pre[None], n_settle, 0), stroke, np.repeat(q_press[None], n_dwell, 0), ret])
    n_ins = len(block)
    q_new = np.vstack([np.asarray(m.q[: c + 1], dtype=np.float64), block, np.asarray(m.q[c + 1 :], dtype=np.float64)])
    rep_ = lambda a: np.vstack([a[: c + 1], np.repeat(a[c : c + 1], n_ins, 0), a[c + 1 :]])  # noqa: E731
    contact = c + n_settle + n_stroke
    T = len(q_new)
    ph = [p for p in m.phases if p.end <= c + 1 and p.name not in ("contact", "retract")]
    ph = [Phase(p.name, p.start, min(p.end, c + 1)) for p in ph if min(p.end, c + 1) > p.start]
    ph += [Phase("approach", c + 1, contact), Phase("contact", contact, contact + n_dwell), Phase("retract", contact + n_dwell, T)]
    rep = {"pre_press_frame": c, "contact_frame": contact, "standoff_m": round(dist, 4), "stroke_frames": n_stroke,
           "settle_frames": n_settle, "dwell_frames": n_dwell, "retract_frames": n_ret, "inserted_frames": n_ins,
           "stroke_ik_err_max_m": round(max(errs), 5), "press_dir_pelvis": [float(x) for x in np.asarray(press_dir_pelvis, float)]}  # fmt: skip
    prov = dict(m.provenance)
    prov["press_stroke"] = rep
    out = m.copy(q=q_new.astype(np.float32), root_pos=rep_(np.asarray(m.root_pos)), root_quat=rep_(np.asarray(m.root_quat)),
                 contact_frame=contact, phases=ph, provenance=prov)  # fmt: skip
    return out, rep


def restroke(m: CanonicalMotion, f: int, side: str, tip_local, target_pelvis, *, standoff_m: float | None = None,
             q_back=None, stroke_frames: int | None = None) -> CanonicalMotion:  # fmt: skip
    """Re-solve the press block of a clip made by :func:`insert_press_stroke` from frame ``f`` (inside the settle hold) for a
    new pelvis-frame contact target: settle at the new pre-press point, straight stroke, dwell, retract back to the original
    pre-press pose (so the clip's own retract continues unchanged). Frame count and phases are unchanged.

    ``standoff_m`` (default: the clip's own ``press_stroke.standoff_m``) puts the new pre-press point that far before the
    target (the executed clearance guard retreats it); ``q_back`` (default: the clip's frame ``pre_press_frame``) is the pose
    the retract returns to, for callers that already overwrote that frame. ``stroke_frames`` (default: the clip's) lets a
    longer stroke start earlier in the settle hold (same contact frame; written back to ``press_stroke.stroke_frames``).

    Example:
        >>> import numpy as np
        >>> from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
        >>> from agentic_humanoids.orchestrator.fakes import synthetic_press_clip, TIP_LOCAL
        >>> m, rep = insert_press_stroke(synthetic_press_clip((0.40, -0.18, 0.15)), "right", TIP_LOCAL, [0.46, -0.18, 0.15], [1, 0, 0])
        >>> r = restroke(m, rep["pre_press_frame"] + 2, "right", TIP_LOCAL, [0.46, -0.18, 0.12])     # 3 cm lower
        >>> c = r.contact_frame
        >>> bool(np.linalg.norm(ArmChain("right", TIP_LOCAL).tip_pos(r.q[c:c + 1].astype(float))[0] - [0.46, -0.18, 0.12]) < 2e-3), r.num_frames == m.num_frames
        (True, True)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    rep = dict(m.provenance.get("press_stroke") or {})
    c, contact = int(rep["pre_press_frame"]), int(rep["contact_frame"])
    n_stroke, n_dwell, n_ret = int(rep["stroke_frames"]), int(rep["dwell_frames"]), int(rep["retract_frames"])
    if stroke_frames is not None:
        n_stroke = int(np.clip(stroke_frames, 2, contact - max(int(f), c) - 1)) if contact - max(int(f), c) - 1 >= 2 else n_stroke
    d = np.asarray(rep["press_dir_pelvis"], dtype=np.float64)
    ch = ArmChain(side, tuple(np.asarray(tip_local, dtype=float).tolist()))
    tgt = np.asarray(target_pelvis, dtype=np.float64)
    p_pre = tgt - float(rep["standoff_m"] if standoff_m is None else standoff_m) * d
    q = np.asarray(m.q, dtype=np.float64).copy()
    f = int(np.clip(f, c, contact - 1))
    q_pre_new, _ = ch.ik_position(q[f][None], p_pre[None], iters=80)
    s0 = contact - n_stroke  # first stroke frame
    q[f:s0] = q_pre_new[0]
    u = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n_stroke + 1)[1:])
    q_prev = q_pre_new
    for i, s_ in enumerate(u):
        q_prev, _ = ch.ik_position(q_prev, (p_pre + s_ * (tgt - p_pre))[None], iters=60)
        q[s0 + i] = q_prev[0]
    q_press = q_prev[0]
    q[contact : contact + n_dwell] = q_press
    q_back = np.asarray(m.q[c] if q_back is None else q_back, dtype=np.float64)  # original pre-press pose: the clip's retract continues from it
    w = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n_ret + 1)[1:]))[:, None]
    q[contact + n_dwell : contact + n_dwell + n_ret] = q_press + w * (q_back - q_press)
    prov = dict(m.provenance)
    prov["press_restroke"] = list(prov.get("press_restroke", [])) + [{"from_frame": f, "target_pelvis": tgt.round(4).tolist()}]
    if n_stroke != int(rep["stroke_frames"]):
        prov["press_stroke"] = rep | {"stroke_frames": n_stroke, "stroke_frames_planned": int(rep.get("stroke_frames_planned", rep["stroke_frames"]))}
    return m.copy(q=q.astype(np.float32), provenance=prov)


def retreat_press_block(m: CanonicalMotion, f: int, side: str, tip_local, target_pelvis, standoff_m: float, *,
                        q_back=None, speed_mps: float | None = None) -> CanonicalMotion:  # fmt: skip
    """Move the pre-press point of a clip made by :func:`insert_press_stroke` to ``standoff_m`` before the (pelvis-frame)
    contact target, from frame ``f`` on (the executed clearance guard of :class:`~.drift_warp.ArmServo`).

    Inside the settle hold (``f >= pre_press_frame``) this is :func:`restroke`. Earlier (during the reach rise), the
    settle, stroke, dwell and retract are re-solved from ``pre_press_frame`` and the rise frames ``(f, pre_press_frame)``
    get a smooth (smoothstep) share of the pre-press shift by per-frame arm IK, so the reference has no jump. The stroke
    still ends at ``target_pelvis`` (it only starts further back); frame count, phases and contact frame are unchanged.
    With ``speed_mps`` the longer stroke keeps (at most) that speed: it gets more frames and starts earlier in the settle
    hold (a faster stroke pushed the pelvis back and ended shallow in sim).

    Example:
        >>> from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
        >>> from agentic_humanoids.orchestrator.fakes import synthetic_press_clip, TIP_LOCAL
        >>> m, rep = insert_press_stroke(synthetic_press_clip((0.40, -0.18, 0.15)), "right", TIP_LOCAL, [0.46, -0.18, 0.15], [1, 0, 0])
        >>> r = retreat_press_block(m, 10, "right", TIP_LOCAL, [0.46, -0.18, 0.15], 0.09)   # 3 cm further back, from the rise
        >>> tip = ArmChain("right", TIP_LOCAL).tip_pos(r.q.astype(float))
        >>> c, k = rep["pre_press_frame"], r.contact_frame
        >>> round(float(tip[c, 0]), 3), round(float(tip[k, 0]), 3), bool(np.abs(np.diff(tip[10:c + 1, 0])).max() < 0.02)
        (0.37, 0.46, True)
        >>> s = retreat_press_block(m, 10, "right", TIP_LOCAL, [0.46, -0.18, 0.15], 0.09, speed_mps=0.15)
        >>> rep["stroke_frames"], s.provenance["press_stroke"]["stroke_frames"], s.contact_frame == k   # 9 cm at 0.15 m/s
        (9, 12, True)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    rep = dict(m.provenance.get("press_stroke") or {})
    c = int(rep["pre_press_frame"])
    n_st = None
    if speed_mps:
        n_st = max(int(rep["stroke_frames"]), int(np.ceil(float(standoff_m) / float(speed_mps) * float(m.fps) - 1e-9)))
    if f >= c:
        return restroke(m, f, side, tip_local, target_pelvis, standoff_m=standoff_m, q_back=q_back, stroke_frames=n_st)
    f = max(int(f), 0)
    out = restroke(m, c, side, tip_local, target_pelvis, standoff_m=standoff_m, q_back=m.q[c] if q_back is None else q_back,
                   stroke_frames=n_st)  # fmt: skip
    ch = ArmChain(side, tuple(np.asarray(tip_local, dtype=float).tolist()))
    q = np.asarray(out.q, dtype=np.float64).copy()
    delta = ch.tip_pos(q[c : c + 1])[0] - ch.tip_pos(np.asarray(m.q[c : c + 1], dtype=np.float64))[0]
    if c - f >= 2 and float(np.linalg.norm(delta)) > 1e-6:
        idx = np.arange(f + 1, c)
        s = (idx - f) / float(c - f)
        w = s * s * (3.0 - 2.0 * s)
        q_old = np.asarray(m.q[idx], dtype=np.float64)
        q_new, _ = ch.ik_position(q_old, ch.tip_pos(q_old) + w[:, None] * delta[None], iters=60)
        q[idx] = q_new
    prov = dict(out.provenance)
    prov["press_retreat"] = list(prov.get("press_retreat", [])) + [{"from_frame": int(f), "standoff_m": round(float(standoff_m), 4)}]
    return out.copy(q=q.astype(np.float32), provenance=prov)
