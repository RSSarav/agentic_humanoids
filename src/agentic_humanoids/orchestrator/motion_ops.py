"""Small pure-numpy edits of ``CanonicalMotion`` used by the orchestrator: contact dwell, approach truncation (arms
kept at a walking/standing pose), reach arm lead-in from the measured arms, whole-body reach lead-in (pre-pose
segment + in-clip blend of every joint and the pelvis height/tilt from the measured state), re-anchoring and the
tracker arguments.

Example:
    >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
    >>> m = CanonicalMotion.standing(40).copy(contact_frame=20, phases=[Phase("reach", 10, 20), Phase("contact", 20, 21),
    ...                                                                  Phase("retract", 21, 40)])
    >>> d = add_dwell(m, 0.4)                  # 0.4 s at 20 fps = 8 extra frames holding the contact pose
    >>> d.num_frames, d.contact_frame, [(p.name, p.start, p.end) for p in d.phases][1]
    (48, 20, ('contact', 20, 29))
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.frames import Pose, quat_mul
from agentic_humanoids.schemas import CanonicalMotion, Phase

__all__ = ["add_dwell", "truncate_for_approach", "blend_arms_from", "blend_body_from", "body_leadin_motion", "pelvis_pitch_deg",
           "arm_raise_onset", "wrist_rise", "reanchor", "tracker_args", "phase_range", "ARM_IDX"]

#: MuJoCo-order indices of both arms (left 15-21, right 22-28).
ARM_IDX = np.arange(15, 29)


def phase_range(m: CanonicalMotion, name: str) -> tuple[int, int] | None:
    """``(start, end_exclusive)`` of the first phase called ``name`` or None.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
        >>> phase_range(CanonicalMotion.standing(10).copy(phases=[Phase("reach", 2, 5)]), "reach")
        (2, 5)
    """
    for p in m.phases:
        if p.name == name:
            return int(p.start), int(p.end)
    return None


def add_dwell(m: CanonicalMotion, dwell_s: float) -> CanonicalMotion:
    """Repeat the contact frame for ``dwell_s`` (press-and-hold); later phases shift, ``contact_frame`` stays.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> add_dwell(CanonicalMotion.standing(10).copy(contact_frame=4), 0.25).num_frames    # 5 frames at 20 fps
        15
    """
    c = m.contact_frame
    n = int(round(dwell_s * m.fps))
    if c is None or n <= 0:
        return m
    rep = lambda a: np.concatenate([a[: c + 1], np.repeat(a[c : c + 1], n, axis=0), a[c + 1 :]], axis=0)  # noqa: E731
    phases = []
    for p in m.phases:
        s = p.start + (n if p.start > c else 0)
        e = p.end + (n if p.end > c else 0)
        phases.append(Phase(p.name, s, e))
    prov = dict(m.provenance)
    prov["dwell"] = {"seconds": n / m.fps, "frames": n, "at_frame": int(c)}
    return m.copy(q=rep(m.q), root_pos=rep(m.root_pos), root_quat=rep(m.root_quat), phases=phases, provenance=prov)


def wrist_rise(m: CanonicalMotion) -> np.ndarray:
    """``(T, 2)`` height of the (left, right) wrist above the pelvis (world z difference), minus its frame-0 value.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(3); m.q[2, 22] = -1.5            # right shoulder pitch forward: arm raised
        >>> np.round(wrist_rise(m)[:, 1], 2).tolist()
        [0.0, 0.0, 0.37]
    """
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies

    pos, _ = fk_bodies(m.q, m.root_pos, m.root_quat)
    dz = pos[:, [BODY_NAMES.index("left_wrist_yaw_link"), BODY_NAMES.index("right_wrist_yaw_link")], 2] - pos[:, :1, 2]
    return dz - dz[:1]


def arm_raise_onset(m: CanonicalMotion, rise_m: float = 0.05) -> int | None:
    """Frame at which an arm starts to rise: the last local minimum of :func:`wrist_rise` (either wrist) before the
    first frame where it exceeds ``rise_m``; None when no wrist ever rises that much.

    DreamControl walk-up clips start raising the pressing arm inside the labelled ``approach`` phase (86_n: rise
    above 5 cm at frame 30, onset frame 24, labelled ``reach`` only from frame 79), so the label is not enough.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(30); m.q[12:, 22] = np.linspace(0.0, -1.5, 18)   # raise from frame 12
        >>> arm_raise_onset(m), arm_raise_onset(CanonicalMotion.standing(30))
        (12, None)
    """
    r = wrist_rise(m)
    hit = np.nonzero((r > rise_m).any(axis=1))[0]
    if len(hit) == 0:
        return None
    c = int(hit[0])
    side = int(np.argmax(r[c]))
    f = max(c - 1, 0)
    while f > 0 and r[f - 1, side] < r[f, side]:
        f -= 1
    return f


def _cos_ramp(n: int) -> np.ndarray:
    """``n`` weights rising smoothly from 0 (excl.) to 1 (incl.)."""
    return 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n + 1)[1:])


def truncate_for_approach(m: CanonicalMotion, stop_frame: int | None = None, hold_s: float = 1.0,
                          stand_blend_s: float = 0.0, *, arm_pose: str = "walking", arm_rise_m: float = 0.05,
                          arm_blend_s: float = 0.5, stand_tilt: bool = False) -> CanonicalMotion:  # fmt: skip
    """Walking prefix of a walk-up clip (issue 140): frames ``[0, stop_frame]``, then ``hold_s`` of the last frame.

    Arms (``arm_pose``):

    - ``walking`` (default, approach-arm fix): the arms follow the clip only until the arm-raise onset
      (:func:`arm_raise_onset` with ``arm_rise_m``, at the latest the frame before the ``reach`` phase, at the latest
      the stop), then blend over ``arm_blend_s`` to the clip's frame-0 standing arm pose (the pose every reach clip
      starts from) and stay there through the hold. No raised arm is held through settle / generation.
    - ``reach_freeze`` (pre-fix behaviour): both arms frozen at their values just before the ``reach`` phase or at
      the stop frame. For 86_n stopped at frame 36 that holds the right wrist ~0.15 m above the pelvis.

    ``stop_frame`` defaults to the contact frame (where the pelvis has stopped in DreamControl's walk-up clips).
    ``stand_blend_s > 0`` blends legs + waist (and pelvis height) to the clip's frame-0 standing pose over that time
    after the stop (a stop mid-walk otherwise freezes a stride; the first walk-up probe fell that way).
    ``stand_tilt`` (reach lead-in fix; ``approach.stand_tilt``) also blends the pelvis roll/pitch to the clip's frame-0
    (upright) tilt over the same time, keeping the stop frame's yaw: without it the hold keeps the stop frame's pitch
    (86_n@36: -3.2 deg) and the pelvis swings 15-40 mm when a later upright reference straightens it.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
        >>> m = CanonicalMotion.standing(30).copy(contact_frame=20, phases=[Phase("approach", 0, 15), Phase("reach", 15, 20)])
        >>> m.q[15:, 22] = -1.0                                      # the arm rises during reach
        >>> a = truncate_for_approach(m, hold_s=0.5)
        >>> a.num_frames, float(a.q[-1, 22]), a.contact_frame
        (31, 0.0, None)
        >>> m.q[8:, 22] = np.linspace(0.0, -1.5, 22)                 # ... or already inside the walk (86_n-like)
        >>> new, old = truncate_for_approach(m, 18, 0.5), truncate_for_approach(m, 18, 0.5, arm_pose="reach_freeze")
        >>> new.provenance["approach_prefix"]["arms_frozen_from"], round(float(new.q[-1, 22]), 2), round(float(old.q[-1, 22]), 2)
        (8, 0.0, -0.43)
        >>> m.root_quat[10:] = [np.cos(-0.028), 0.0, np.sin(-0.028), 0.0]           # stopped leaning back 3.2 deg
        >>> [round(pelvis_pitch_deg(truncate_for_approach(m, 18, 1.0, 0.8, stand_tilt=t).root_quat[-1]), 1) for t in (False, True)]
        [-3.2, 0.0]
    """
    if arm_pose not in ("walking", "reach_freeze"):
        raise ValueError(f"arm_pose must be 'walking' or 'reach_freeze', got {arm_pose!r}")
    sf = int(m.contact_frame if stop_frame is None else stop_frame)
    sf = int(np.clip(sf, 1, m.num_frames - 1))
    n = int(round(hold_s * m.fps))
    q = np.array(m.q[: sf + 1], dtype=np.float32)
    q = np.concatenate([q, np.repeat(q[-1:], n, axis=0)])
    r = phase_range(m, "reach")
    onset, nba = None, 0
    if arm_pose == "reach_freeze":
        a0 = min(int(r[0]) if r else sf, sf)
        q[a0:, ARM_IDX] = q[max(a0 - 1, 0), ARM_IDX]
    else:
        onset = arm_raise_onset(m, arm_rise_m)
        a0 = min(sf, onset if onset is not None else sf, max(int(r[0]) - 1, 0) if r else sf)
        q_from, q_st = q[a0, ARM_IDX].copy(), np.asarray(m.q[0, ARM_IDX], dtype=np.float32)
        nba = int(np.clip(round(arm_blend_s * m.fps), 1, max(len(q) - 1 - a0, 1)))
        q[a0 + 1 : a0 + 1 + nba, ARM_IDX] = q_from + _cos_ramp(nba)[: len(q) - a0 - 1, None] * (q_st - q_from)
        q[a0 + 1 + nba :, ARM_IDX] = q_st
    rp = np.concatenate([m.root_pos[: sf + 1], np.repeat(m.root_pos[sf : sf + 1], n, axis=0)])
    nb = min(n, int(round(stand_blend_s * m.fps)))
    if nb > 0:
        u = _cos_ramp(nb)[:, None]
        body = np.arange(0, 15)  # legs 0-11 + waist 12-14
        q_end, q_st = q[sf, body].copy(), np.asarray(m.q[0, body], dtype=np.float32)
        q[sf + 1 : sf + 1 + nb, body] = q_end + u * (q_st - q_end)
        q[sf + 1 + nb :, body] = q_st
        z_end, z_st = float(m.root_pos[sf, 2]), float(m.root_pos[0, 2])
        rp = rp.copy()
        rp[sf + 1 : sf + 1 + nb, 2] = z_end + u[:, 0] * (z_st - z_end)
        rp[sf + 1 + nb :, 2] = z_st
    rq = np.concatenate([m.root_quat[: sf + 1], np.repeat(m.root_quat[sf : sf + 1], n, axis=0)])
    tilt_from = None
    if stand_tilt and nb > 0:
        from agentic_humanoids.frames import quat_from_yaw, quat_yaw

        rq = np.asarray(rq, dtype=np.float64).copy()
        q_sf = rq[sf]
        y_sf = quat_from_yaw(float(quat_yaw(q_sf)))
        d_tilt = quat_mul(_tilt(np.asarray(m.root_quat[0], dtype=np.float64)), _inv(_tilt(q_sf)))  # stop tilt -> frame-0 tilt
        u1 = _cos_ramp(nb)
        for i in range(n):
            w = float(u1[i]) if i < nb else 1.0
            rq[sf + 1 + i] = quat_mul(y_sf, quat_mul(_quat_pow(d_tilt, w), _tilt(q_sf)))
        tilt_from = round(pelvis_pitch_deg(q_sf), 3)
    prov = dict(m.provenance)
    prov["approach_prefix"] = {"stop_frame": sf, "arms_frozen_from": a0, "hold_s": n / m.fps, "stand_blend_s": nb / m.fps,
                               "arm_pose": arm_pose, "arm_raise_onset": onset, "arm_blend_s": nba / m.fps,
                               "stand_tilt": bool(stand_tilt and nb > 0), "stop_pitch_deg": tilt_from}  # fmt: skip
    return CanonicalMotion(q=q, root_pos=rp, root_quat=rq, fps=m.fps, joint_names=m.joint_names,
                           phases=[Phase("approach", 0, sf + 1), Phase("hold", sf + 1, sf + 1 + n)] if n else
                           [Phase("approach", 0, sf + 1)], provenance=prov, frame_id=m.frame_id)  # fmt: skip


def blend_arms_from(m: CanonicalMotion, q_arms_now, blend_s: float = 1.0, min_dev_rad: float = 1e-3) -> CanonicalMotion:
    """Start the arms of ``m`` at the *measured* arm joints ``q_arms_now`` (14 values, :data:`ARM_IDX` order): the
    offset ``q_arms_now - m.q[0, arms]`` decays to zero with a cosine over ``blend_s`` (never past the start of the
    ``reach`` phase or the contact frame), so the reach starts continuous with the measured arm state and the clip
    is unchanged from the end of the blend on. A deviation below ``min_dev_rad`` (or ``blend_s = 0``) returns ``m``.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
        >>> m = CanonicalMotion.standing(40).copy(contact_frame=30, phases=[Phase("hold", 0, 28), Phase("reach", 28, 30)])
        >>> now = np.zeros(14); now[7] = 0.4                       # right shoulder pitch measured 0.4 rad off
        >>> b = blend_arms_from(m, now, 1.0)                       # 20 frames at 20 fps
        >>> [round(float(b.q[i, 22]), 3) for i in (0, 10, 20, 39)], b.provenance["arm_lead_in"]["frames"]
        ([0.4, 0.2, 0.0, 0.0], 20)
    """
    off = np.asarray(q_arms_now, dtype=np.float64).reshape(-1) - np.asarray(m.q[0, ARM_IDX], dtype=np.float64)
    nb = int(round(blend_s * m.fps))
    r = phase_range(m, "reach")
    if r is not None and r[0] > 0:
        nb = min(nb, int(r[0]))
    if m.contact_frame is not None:
        nb = min(nb, int(m.contact_frame))
    nb = min(nb, m.num_frames - 1)
    if nb < 1 or float(np.abs(off).max()) < min_dev_rad:
        return m
    w = 0.5 + 0.5 * np.cos(np.pi * np.arange(nb) / nb)  # 1 at frame 0 -> 0 at frame nb
    q = np.array(m.q, dtype=np.float32)
    q[:nb, ARM_IDX] += (w[:, None] * off).astype(np.float32)
    prov = dict(m.provenance)
    prov["arm_lead_in"] = {"frames": nb, "seconds": nb / m.fps, "max_offset_rad": round(float(np.abs(off).max()), 4)}
    return m.copy(q=q, provenance=prov)


def pelvis_pitch_deg(quat_wxyz) -> float:
    """Pelvis pitch (deg, + = leaning forward: the pelvis x axis points down) of a wxyz quaternion.

    Example:
        >>> from agentic_humanoids.frames import quat_from_yaw
        >>> q = np.array([np.cos(0.025), 0.0, np.sin(0.025), 0.0])        # 0.05 rad about +y
        >>> round(pelvis_pitch_deg(q), 2), pelvis_pitch_deg(quat_from_yaw(1.0)) == 0.0
        (2.86, True)
    """
    from agentic_humanoids.frames import quat_to_mat

    r = quat_to_mat(np.asarray(quat_wxyz, dtype=np.float64))
    return float(np.degrees(np.arcsin(np.clip(-r[2, 0], -1.0, 1.0)))) + 0.0


def _tilt(q: np.ndarray) -> np.ndarray:
    """Yaw-free part ``t`` of a wxyz quaternion (``q = yaw(q) * t``)."""
    from agentic_humanoids.frames import quat_from_yaw, quat_yaw

    return quat_mul(quat_from_yaw(-float(quat_yaw(q))), q)


def _quat_pow(q: np.ndarray, w: float) -> np.ndarray:
    """``q ** w`` for a unit wxyz quaternion (same axis, ``w`` x the angle)."""
    q = np.asarray(q, dtype=np.float64)
    if q[0] < 0:
        q = -q
    s = float(np.linalg.norm(q[1:]))
    if s < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    th = 2.0 * np.arctan2(s, q[0])
    return np.concatenate([[np.cos(w * th / 2)], np.sin(w * th / 2) * q[1:] / s])


def blend_body_from(m: CanonicalMotion, q_now, root_quat_now=None, root_z_now: float | None = None, blend_s: float = 1.0,
                    min_dev_rad: float = 1e-3) -> CanonicalMotion:  # fmt: skip
    """Whole-body version of :func:`blend_arms_from`: frame 0 of ``m`` becomes the *measured* state (all 29 joints,
    pelvis height ``root_z_now`` and pelvis tilt = roll/pitch of ``root_quat_now``; yaw and xy are left to the
    tracker's re-grounding) and the offsets decay to zero with a cosine over ``blend_s`` (never past the start of the
    ``reach`` phase or the contact frame). Every frame from the end of the blend on is unchanged.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
        >>> m = CanonicalMotion.standing(40).copy(contact_frame=30, phases=[Phase("hold", 0, 28), Phase("reach", 28, 30)])
        >>> now = np.array(m.q[0], dtype=float); now[3] = 0.2; now[22] = 0.4         # knee + shoulder off the reference
        >>> pitch = np.array([np.cos(0.025), 0.0, np.sin(0.025), 0.0])                # 2.9 deg forward
        >>> b = blend_body_from(m, now, pitch, float(m.root_pos[0, 2]) - 0.01, 1.0)
        >>> [round(float(b.q[i, 3]), 3) for i in (0, 10, 20)], round(pelvis_pitch_deg(b.root_quat[0]), 2), round(pelvis_pitch_deg(b.root_quat[20]), 2)
        ([0.2, 0.1, 0.0], 2.86, 0.0)
        >>> b.provenance["body_lead_in"]["frames"], round(float(m.root_pos[0, 2] - b.root_pos[0, 2]), 3)
        (20, 0.01)
    """
    q_now = np.asarray(q_now, dtype=np.float64).reshape(-1)
    off = q_now - np.asarray(m.q[0], dtype=np.float64)
    nb = int(round(blend_s * m.fps))
    r = phase_range(m, "reach")
    if r is not None and r[0] > 0:
        nb = min(nb, int(r[0]))
    if m.contact_frame is not None:
        nb = min(nb, int(m.contact_frame))
    nb = min(nb, m.num_frames - 1)
    dz = 0.0 if root_z_now is None else float(root_z_now) - float(m.root_pos[0, 2])
    d_tilt = None
    if root_quat_now is not None:
        d_tilt = quat_mul(_tilt(np.asarray(root_quat_now, dtype=np.float64)), _inv(_tilt(np.asarray(m.root_quat[0], dtype=np.float64))))
    tilt_deg = 0.0 if d_tilt is None else float(np.degrees(2 * np.arccos(np.clip(abs(d_tilt[0]), 0.0, 1.0))))
    if nb < 1 or (float(np.abs(off).max()) < min_dev_rad and abs(dz) < 1e-4 and tilt_deg < 0.05):
        return m
    w = 0.5 + 0.5 * np.cos(np.pi * np.arange(nb) / nb)  # 1 at frame 0 -> 0 at frame nb
    q = np.array(m.q, dtype=np.float32)
    q[:nb] += (w[:, None] * off).astype(np.float32)
    rp = np.array(m.root_pos, dtype=np.float32)
    rp[:nb, 2] += (w * dz).astype(np.float32)
    rq = np.array(m.root_quat, dtype=np.float64)
    if d_tilt is not None:
        from agentic_humanoids.frames import quat_from_yaw, quat_yaw

        for f in range(nb):
            yq = quat_from_yaw(float(quat_yaw(rq[f])))
            rq[f] = quat_mul(yq, quat_mul(_quat_pow(d_tilt, float(w[f])), _tilt(rq[f])))
    prov = dict(m.provenance)
    prov["body_lead_in"] = {"frames": nb, "seconds": nb / m.fps, "max_offset_rad": round(float(np.abs(off).max()), 4),
                            "root_dz_m": round(dz, 4) + 0.0, "tilt_offset_deg": round(tilt_deg, 3)}  # fmt: skip
    return m.copy(q=q, root_pos=rp, root_quat=rq.astype(np.float32), provenance=prov)


def _inv(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def body_leadin_motion(m: CanonicalMotion, q_now, root_pos_now, root_quat_now, blend_s: float = 1.0,
                       settle_s: float = 1.0) -> CanonicalMotion:  # fmt: skip
    """Pre-pose segment before a reach (reach lead-in fix): from the *measured* state (``q_now`` 29 joints, pelvis pose)
    to frame 0 of ``m`` (every joint, pelvis height and tilt; xy and yaw stay at the measured pelvis) with
    :func:`agentic_humanoids.adapter.blend.blend_from_state` (quintic, speed-capped, ``blend_s``), then ``settle_s``
    holding that frame. The robot changes posture here, *before* the pelvis is measured for the reach plan.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(30)
        >>> now = np.array(m.q[0], dtype=float); now[4] = 0.1                         # ankle pitch off the reference
        >>> back = np.array([np.cos(-0.028), 0.0, np.sin(-0.028), 0.0])               # leaning back 3.2 deg
        >>> pre = body_leadin_motion(m, now, [1.0, 2.0, 0.771], back, blend_s=1.0, settle_s=0.5)
        >>> pre.num_frames, [(p.name, p.start, p.end) for p in pre.phases], round(pelvis_pitch_deg(pre.root_quat[0]), 1)
        (31, [('blend', 0, 20), ('hold', 20, 31)], -3.2)
        >>> bool(np.allclose(pre.q[0], now, atol=1e-6)), bool(np.allclose(pre.q[-1], m.q[0])), [round(float(x), 3) for x in pre.root_pos[0]]
        (True, True, [1.0, 2.0, 0.771])
    """
    from agentic_humanoids.adapter.blend import blend_from_state

    n = max(1, int(round(settle_s * m.fps))) + 1
    static = CanonicalMotion(q=np.repeat(np.asarray(m.q[:1], dtype=np.float32), n, 0),
                             root_pos=np.repeat(np.asarray(m.root_pos[:1], dtype=np.float32), n, 0),
                             root_quat=np.repeat(np.asarray(m.root_quat[:1], dtype=np.float32), n, 0), fps=m.fps,
                             joint_names=m.joint_names, phases=[Phase("hold", 0, n)], frame_id=m.frame_id)  # fmt: skip
    out = blend_from_state(static, np.asarray(q_now, dtype=np.float64), (np.asarray(root_pos_now, dtype=np.float64),
                                                                         np.asarray(root_quat_now, dtype=np.float64)),
                           duration_s=blend_s)  # fmt: skip
    b = out.provenance.get("blend", {})
    prov = {"body_leadin": {"blend_s": round(float(b.get("duration_s", blend_s)), 3), "settle_s": round((n - 1) / m.fps, 3),
                            "max_joint_offset_rad": round(float(np.abs(np.asarray(q_now, dtype=np.float64) - m.q[0]).max()), 4),
                            "pitch_from_deg": round(pelvis_pitch_deg(root_quat_now), 3),
                            "pitch_to_deg": round(pelvis_pitch_deg(m.root_quat[0]), 3),
                            "z_from_m": round(float(np.asarray(root_pos_now)[2]), 4), "z_to_m": round(float(m.root_pos[0, 2]), 4)}}  # fmt: skip
    return out.copy(provenance=prov)


def reanchor(m: CanonicalMotion, new_frame0: Pose) -> CanonicalMotion:
    """Rigidly move the motion so its frame-0 *yaw-only* root frame (z kept) lands on ``new_frame0`` (xy + yaw).

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> from agentic_humanoids.frames import quat_from_yaw
        >>> r = reanchor(CanonicalMotion.standing(3), Pose([1.0, 2.0, 0.0], quat_from_yaw(0.5)))
        >>> r.root_pos[0].round(3).tolist()[:2]
        [1.0, 2.0]
    """
    from agentic_humanoids.orchestrator.geometry import robot_base_pose

    src = robot_base_pose(Pose(m.root_pos[0], m.root_quat[0]))
    dst = Pose([new_frame0.pos[0], new_frame0.pos[1], 0.0], robot_base_pose(new_frame0).quat)
    t = dst @ src.inverse()
    rp = t.apply(m.root_pos.astype(np.float64))
    rq = np.stack([quat_mul(t.quat, q) for q in m.root_quat.astype(np.float64)])
    return m.copy(root_pos=rp.astype(np.float32), root_quat=rq.astype(np.float32))


def tracker_args(m: CanonicalMotion) -> dict:
    """Arrays the tracker's ``set_reference`` takes (MuJoCo order, wxyz).

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> sorted(tracker_args(CanonicalMotion.standing(3)))
        ['fps', 'q', 'root_pos', 'root_quat']
    """
    return {"q": np.asarray(m.q, dtype=np.float64), "root_pos": np.asarray(m.root_pos, dtype=np.float64),
            "root_quat": np.asarray(m.root_quat, dtype=np.float64), "fps": float(m.fps)}  # fmt: skip
