"""Small pure-numpy edits of ``CanonicalMotion`` used by the orchestrator: contact dwell, approach truncation (arms
kept at a walking/standing pose), reach arm lead-in from the measured arms (optionally padded to its full length),
whole-body reach lead-in (pre-pose segment + in-clip blend of every joint and the pelvis height/tilt from the measured
state), the segment hand-off (lead-in from the last tracked reference frame instead of the measured state), frame
prepending with every frame index shifted, re-anchoring and the tracker arguments.

Example:
    >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
    >>> m = CanonicalMotion.standing(40).copy(contact_frame=20, phases=[Phase("reach", 10, 20), Phase("contact", 20, 21),
    ...                                                                  Phase("retract", 21, 40)])
    >>> d = add_dwell(m, 0.4)                  # 0.4 s at 20 fps = 8 extra frames holding the contact pose
    >>> d.num_frames, d.contact_frame, [(p.name, p.start, p.end) for p in d.phases][1]
    (48, 20, ('contact', 20, 29))
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose, quat_mul
from agentic_humanoids.schemas import CanonicalMotion, Phase

__all__ = ["add_dwell", "truncate_for_approach", "blend_arms_from", "blend_body_from", "body_leadin_motion", "pelvis_pitch_deg",
           "handover_gap",
           "arm_raise_onset", "wrist_rise", "reanchor", "tracker_args", "phase_range", "prepend_frames", "reference_lead_in",
           "reference_lead_steps", "reference_root_pos", "handoff_reference", "ARM_IDX", "FRAME_INDEX_FIELDS"]

#: MuJoCo-order indices of both arms (left 15-21, right 22-28).
ARM_IDX = np.arange(15, 29)

#: ``provenance`` entries holding absolute frame indices of the clip (written by the press pipeline before execution);
#: :func:`prepend_frames` moves them with the frames. Counts (``stroke_frames``, ``dwell_frames``, ...) do not move.
FRAME_INDEX_FIELDS = {"press_stroke": ("pre_press_frame", "contact_frame"), "press_frame": ("press_frame", "dc_contact_frame"),
                      "regrounding": ("press_frame",), "ik_correction": ("contact_frame",), "clearance": ("until_frame",),
                      "dwell": ("at_frame",)}  # fmt: skip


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


def _blend_frames(m: CanonicalMotion, blend_s: float) -> tuple[int, int]:
    """``(wanted, available)`` in-clip blend frames: ``round(blend_s * fps)``, and that capped at the ``reach`` phase
    start (when > 0), the contact frame and the last frame."""
    want = int(round(blend_s * m.fps))
    nb = want
    r = phase_range(m, "reach")
    if r is not None and r[0] > 0:
        nb = min(nb, int(r[0]))
    if m.contact_frame is not None:
        nb = min(nb, int(m.contact_frame))
    return want, min(nb, m.num_frames - 1)


def blend_arms_from(m: CanonicalMotion, q_arms_now, blend_s: float = 1.0, min_dev_rad: float = 1e-3,
                    fit: str = "cut") -> CanonicalMotion:  # fmt: skip
    """Start the arms of ``m`` at the *measured* arm joints ``q_arms_now`` (14 values, :data:`ARM_IDX` order): the
    offset ``q_arms_now - m.q[0, arms]`` decays to zero with a cosine over ``blend_s`` (never past the start of the
    ``reach`` phase or the contact frame), so the reach starts continuous with the measured arm state and the clip
    is unchanged from the end of the blend on. A deviation below ``min_dev_rad`` (or ``blend_s = 0``) returns ``m``.

    ``fit`` (``execution.reach_arm_blend_fit``) when the clip's pre-reach hold is shorter than ``blend_s``: ``cut`` (M4
    behaviour) ends the blend at the ``reach`` start, so it is shorter and faster (DreamControl clips: hold = press
    frame - ``press.ik_ramp_frames``, 8-19 frames in 62 of 124 E3 API-1 runs); ``pad`` first holds frame 0 for the missing
    frames (:func:`prepend_frames`: the reach, contact and press-stroke frames move later by that many), so the blend
    always lasts ``blend_s`` (provenance ``arm_lead_in.pad_frames``).

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
        >>> m = CanonicalMotion.standing(40).copy(contact_frame=30, phases=[Phase("hold", 0, 28), Phase("reach", 28, 30)])
        >>> now = np.zeros(14); now[7] = 0.4                       # right shoulder pitch measured 0.4 rad off
        >>> b = blend_arms_from(m, now, 1.0)                       # 20 frames at 20 fps
        >>> [round(float(b.q[i, 22]), 3) for i in (0, 10, 20, 39)], b.provenance["arm_lead_in"]["frames"]
        ([0.4, 0.2, 0.0, 0.0], 20)
        >>> s = m.copy(phases=[Phase("hold", 0, 8), Phase("reach", 8, 30)])                 # only 8 hold frames
        >>> c, p = blend_arms_from(s, now, 1.0), blend_arms_from(s, now, 1.0, fit="pad")
        >>> c.provenance["arm_lead_in"]["frames"], p.provenance["arm_lead_in"]["frames"], p.provenance["arm_lead_in"]["pad_frames"]
        (8, 20, 12)
        >>> p.num_frames, p.contact_frame, phase_range(p, "reach")
        (52, 42, (20, 42))
    """
    if fit not in ("cut", "pad"):
        raise ValueError(f"fit must be 'cut' or 'pad', got {fit!r}")
    off = np.asarray(q_arms_now, dtype=np.float64).reshape(-1) - np.asarray(m.q[0, ARM_IDX], dtype=np.float64)
    want, nb = _blend_frames(m, blend_s)
    pad = want - nb if fit == "pad" and want >= 1 else 0
    if (nb < 1 and pad < 1) or float(np.abs(off).max()) < min_dev_rad:
        return m
    if pad > 0:  # hold frame 0 for the missing frames: every cap moves later by ``pad``, so the full blend fits
        m = prepend_frames(m, np.repeat(m.q[:1], pad, 0), np.repeat(m.root_pos[:1], pad, 0), np.repeat(m.root_quat[:1], pad, 0))
        nb = _blend_frames(m, blend_s)[1]
    w = 0.5 + 0.5 * np.cos(np.pi * np.arange(nb) / nb)  # 1 at frame 0 -> 0 at frame nb
    q = np.array(m.q, dtype=np.float32)
    q[:nb, ARM_IDX] += (w[:, None] * off).astype(np.float32)
    prov = dict(m.provenance)
    prov["arm_lead_in"] = {"frames": nb, "seconds": nb / m.fps, "max_offset_rad": round(float(np.abs(off).max()), 4)}
    if fit == "pad":
        prov["arm_lead_in"] |= {"fit": "pad", "pad_frames": int(pad)}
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


#: Peak speed of a quintic (minimum-jerk) blend over a unit distance in unit time.
_QUINTIC_PEAK = 1.875


def handover_gap(m: CanonicalMotion, q_now, arm_blend_s: float, lead_in_s: float, max_speed_rad_s: float) -> dict[str, Any]:
    """How far the pose SONIC holds (``q_now``, 29 joints) is from frame 0 of the clip ``m``, as the peak joint speed the
    short lead-ins would need to close it: arms blend over ``arm_blend_s``, every other joint over the tracker's
    ``lead_in_s`` (both quintic, peak = 1.875 x distance / time). ``needed`` says the gap is too large for them
    (above ``max_speed_rad_s``; 0 = never), so the hand-over must use the speed-capped whole-body pre-pose
    (:func:`body_leadin_motion`) instead.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(30); now = np.array(m.q[0], dtype=float)
        >>> now[3] += 0.2; handover_gap(m, now, 1.0, 0.5, 2.0)["needed"]          # SONIC's usual knee offset
        False
        >>> now[22] -= 2.0; g = handover_gap(m, now, 1.0, 0.5, 2.0)                # right arm raised
        >>> g["needed"], g["joint"], g["max_gap_rad"], g["peak_speed_rad_s"]
        (True, 22, 2.0, 3.75)
    """
    dq = np.abs(np.asarray(q_now, dtype=np.float64).reshape(29) - np.asarray(m.q[0], dtype=np.float64))
    t = np.full(29, max(float(lead_in_s), 1e-3))
    t[ARM_IDX] = max(float(arm_blend_s), float(lead_in_s), 1e-3)
    speed = _QUINTIC_PEAK * dq / t
    j = int(np.argmax(speed))
    return {"needed": bool(max_speed_rad_s > 0 and speed[j] > max_speed_rad_s), "joint": j,
            "max_gap_rad": round(float(dq.max()), 4), "peak_speed_rad_s": round(float(speed[j]), 3),
            "limit_rad_s": float(max_speed_rad_s)}  # fmt: skip


def prepend_frames(m: CanonicalMotion, q, root_pos, root_quat, phase: str = "hold") -> CanonicalMotion:
    """``n`` new frames (``q (n, 29)``, ``root_pos (n, 3)``, ``root_quat (n, 4)`` wxyz) before frame 0 of ``m``. They
    form phase ``phase`` (merged into a first phase of that name starting at frame 0); later phases, ``contact_frame``
    and the frame indices in :data:`FRAME_INDEX_FIELDS` move ``n`` frames later. The frames of ``m`` are unchanged.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
        >>> m = CanonicalMotion.standing(30).copy(contact_frame=20, phases=[Phase("hold", 0, 8), Phase("reach", 8, 20)],
        ...                                       provenance={"press_stroke": {"contact_frame": 20, "stroke_frames": 4}})
        >>> p = prepend_frames(m, m.q[:5], m.root_pos[:5], m.root_quat[:5])
        >>> p.num_frames, p.contact_frame, [(x.name, x.start, x.end) for x in p.phases], p.provenance["press_stroke"]
        (35, 25, [('hold', 0, 13), ('reach', 13, 25)], {'contact_frame': 25, 'stroke_frames': 4})
    """
    n = len(q)
    if n == 0:
        return m
    ph = [Phase(p.name, p.start + n, p.end + n) for p in m.phases]
    if ph and ph[0].name == phase and m.phases[0].start == 0:
        ph[0] = Phase(phase, 0, ph[0].end)
    else:
        ph.insert(0, Phase(phase, 0, n))
    prov = dict(m.provenance)
    for key, fields in FRAME_INDEX_FIELDS.items():
        rec = prov.get(key)
        if isinstance(rec, dict) and any(isinstance(rec.get(f), (int, np.integer)) for f in fields):
            prov[key] = {k: (int(v) + n if k in fields and isinstance(v, (int, np.integer)) else v) for k, v in rec.items()}
    cat = lambda a, b: np.concatenate([np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)])  # noqa: E731
    return m.copy(q=cat(q, m.q), root_pos=cat(root_pos, m.root_pos), root_quat=cat(root_quat, m.root_quat), phases=ph,
                  contact_frame=None if m.contact_frame is None else int(m.contact_frame) + n, provenance=prov)  # fmt: skip


def _smoothstep(u: np.ndarray) -> np.ndarray:
    """Quintic 0 -> 1 with zero velocity and acceleration at both ends (the tracker's lead-in profile)."""
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


def reference_lead_in(m: CanonicalMotion, ref_q, ref_root_pos, ref_root_quat, n_frames: int, *,
                      align: bool = True) -> CanonicalMotion:  # fmt: skip
    """``n_frames`` lead-in frames (phase ``blend``, :func:`prepend_frames`) before frame 0 of ``m`` that start at a
    *reference* frame: joints ``ref_q``, pelvis height ``ref_root_pos[2]``, pelvis roll/pitch of ``ref_root_quat``,
    reaching frame 0 with the tracker's quintic smoothstep. Pelvis xy and yaw: with ``align=True`` (the runtime
    re-grounds the motion, as the tracker's ``set_reference(align=True)`` does) they are frame 0's, moved with the
    motion to the robot's pelvis; with ``align=False`` (open loop: the motion is installed as is, in the env-local frame
    of ``ref_root_pos`` / ``ref_root_quat``) they blend from the reference as well, so the pelvis reference does not
    jump to frame 0's xy/yaw. Installed with no tracker lead-in, the reference SONIC follows then continues from the
    frame it tracked last instead of stepping to the measured state (``execution.lead_in_from: reference``,
    :func:`handoff_reference`).

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(20); m.q[:, 3] = 0.42                      # the clip stands with the knee at 0.42
        >>> ref = (np.zeros(29), [0.3, 0.0, 0.793], [1.0, 0.0, 0.0, 0.0])            # last tracked reference: knee 0, x 0.3 m
        >>> r, o = reference_lead_in(m, *ref, 10), reference_lead_in(m, *ref, 10, align=False)
        >>> r.num_frames, [round(float(r.q[i, 3]), 3) for i in (0, 5, 10)], [(p.name, p.start, p.end) for p in r.phases]
        (30, [0.0, 0.21, 0.42], [('blend', 0, 10)])
        >>> [round(float(r.root_pos[i, 0]), 3) for i in (0, 5, 10)], [round(float(o.root_pos[i, 0]), 3) for i in (0, 5, 10)]
        ([0.0, 0.0, 0.0], [0.3, 0.15, 0.0])
    """
    from agentic_humanoids.frames import quat_from_yaw, quat_yaw

    n = int(n_frames)
    if n < 1:
        return m
    u = _smoothstep(np.arange(n) / n)  # 0 at the reference frame; frame 0 of ``m`` follows at u = 1
    q0 = np.asarray(m.q[0], dtype=np.float64)
    q = (1.0 - u)[:, None] * np.asarray(ref_q, dtype=np.float64).reshape(1, -1) + u[:, None] * q0[None]
    p_ref, p0 = np.asarray(ref_root_pos, dtype=np.float64).reshape(3), np.asarray(m.root_pos[0], dtype=np.float64)
    rp = np.repeat(p0[None], n, 0)
    lo = 2 if align else 0  # blend z only (re-grounded) or xyz (open loop)
    rp[:, lo:] = (1.0 - u)[:, None] * p_ref[None, lo:] + u[:, None] * p0[None, lo:]
    rq_ref, f0 = np.asarray(ref_root_quat, dtype=np.float64), np.asarray(m.root_quat[0], dtype=np.float64)
    t_ref = _tilt(rq_ref)
    d_tilt = quat_mul(_tilt(f0), _inv(t_ref))  # reference tilt -> frame-0 tilt
    yaw0, yaw_ref = float(quat_yaw(f0)), float(quat_yaw(rq_ref))
    dyaw = 0.0 if align else (yaw0 - yaw_ref + np.pi) % (2.0 * np.pi) - np.pi  # shortest way to frame 0's yaw
    yaws = np.full(n, yaw0) if align else yaw_ref + u * dyaw
    rq = np.stack([quat_mul(quat_from_yaw(float(y)), quat_mul(_quat_pow(d_tilt, float(x)), t_ref)) for x, y in zip(u, yaws)])
    out = prepend_frames(m, q, rp, rq, phase="blend")
    prov = dict(out.provenance)
    prov["reference_lead_in"] = {"frames": n, "seconds": round(n / m.fps, 4), "align": bool(align),
                                 "max_joint_offset_rad": round(float(np.abs(q0 - q[0]).max()), 4),
                                 "root_dz_m": round(float(p0[2] - p_ref[2]), 4) + 0.0}  # fmt: skip
    if not align:
        prov["reference_lead_in"] |= {"root_dxy_m": round(float(np.linalg.norm(p0[:2] - p_ref[:2])), 4),
                                      "dyaw_deg": round(float(np.degrees(dyaw)), 3) + 0.0}  # fmt: skip
    return out.copy(provenance=prov)


def _lead_frames(lead_s: float, fps: float, time_scale: float) -> int:
    """Whole clip frames of a ``lead_s`` reference lead-in (at least 1)."""
    return max(1, int(round(lead_s * fps * time_scale)))


def reference_lead_steps(lead_s: float, fps: float, time_scale: float = 1.0, step_hz: float = 50.0) -> int:
    """Control steps from a segment's start to frame 0 of its motion when :func:`handoff_reference` prepends a ``lead_s``
    reference lead-in: ``n = max(1, round(lead_s * fps * time_scale))`` whole clip frames, played in
    ``round(n * step_hz / (fps * time_scale))`` steps (0 when ``lead_s <= 0``). The tracker's own lead-in (measured
    state) takes ``round(lead_s * step_hz)`` steps; the two differ when ``lead_s * fps * time_scale`` is not a whole
    number (``slow_down_factor != 1``). The online correctors (``ArmServo``, ``DriftWarper``) map steps to clip frames
    with the count the runtime uses.

    Example:
        >>> reference_lead_steps(0.5, 20.0), reference_lead_steps(0.5, 30.0), reference_lead_steps(0.0, 20.0)
        (25, 25, 0)
        >>> reference_lead_steps(0.5, 20.0, time_scale=0.65)      # 6 frames at 13 frames/s (tracker lead-in: 25 steps)
        23
    """
    if lead_s <= 0:
        return 0
    return int(round(_lead_frames(lead_s, fps, time_scale) * step_hz / (fps * time_scale)))


def reference_root_pos(ref_frame: dict, ground_fix_m: float = 0.0) -> np.ndarray:
    """Pelvis position (3,) of a tracked reference frame (``{q, root_pos, root_quat}``, env-local) in the frame of the
    motions the orchestrator installs: the tracker adds ``ground_fix_m`` (``execution.ground_fix_m``) to every installed
    pelvis height (``SonicTracker.set_reference``), so it is removed here.

    Example:
        >>> reference_root_pos({"root_pos": [0.1, 0.0, 0.828]}, ground_fix_m=0.035).round(3).tolist()
        [0.1, 0.0, 0.793]
    """
    p = np.array(ref_frame["root_pos"], dtype=np.float64).reshape(3)
    p[2] -= float(ground_fix_m)
    return p


def handoff_reference(m: CanonicalMotion, lead_s: float, *, time_scale: float = 1.0, ref_frame: dict | None = None,
                      lead_from: str = "measured", ground_fix_m: float = 0.0, align: bool = True,
                      step_hz: float = 50.0) -> tuple[CanonicalMotion, float, int]:  # fmt: skip
    """What a runtime installs for a segment with a ``lead_s`` lead-in: ``(motion, tracker lead-in s, lead-in steps
    inside the motion)``.

    - ``measured`` (M4 behaviour): ``m`` unchanged, the tracker's lead-in (``SonicTracker.set_reference``) starts at
      the robot's *measured* state, so the tracked reference steps by SONIC's tracking error at the hand-off (E3:
      0.17-0.24 rad at a knee in every run, holding the straight-knee standing pose).
    - ``reference``, with the reference frame tracked at the last control step (``ref_frame`` = ``{q, root_pos,
      root_quat}``, :meth:`IsaacButtonRuntime.reference_frame`) and ``lead_s > 0``: :func:`reference_lead_in` over
      ``round(lead_s * fps * time_scale)`` frames (:func:`reference_lead_steps` control steps) and no tracker lead-in,
      so the tracked reference is continuous. ``align`` is the runtime's re-grounding flag for this segment: with
      ``False`` (open loop) the lead-in also blends pelvis xy and yaw from the reference. Without a reference frame
      (first segment after a reset) it falls back to ``measured``.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(20)
        >>> ref = {"q": np.zeros(29), "root_pos": [0.0, 0.0, 0.793], "root_quat": [1.0, 0.0, 0.0, 0.0]}
        >>> a, b = handoff_reference(m, 0.5), handoff_reference(m, 0.5, ref_frame=ref, lead_from="reference")
        >>> (a[0] is m, a[1], a[2]), (b[0].num_frames, b[1], b[2])
        ((True, 0.5, 0), (30, 0.0, 25))
    """
    if lead_from not in ("measured", "reference"):
        raise ValueError(f"lead_from must be 'measured' or 'reference', got {lead_from!r}")
    if lead_from == "measured" or ref_frame is None or lead_s <= 0:
        return m, float(lead_s), 0
    n = _lead_frames(lead_s, m.fps, time_scale)
    out = reference_lead_in(m, ref_frame["q"], reference_root_pos(ref_frame, ground_fix_m), ref_frame["root_quat"], n, align=align)
    return out, 0.0, reference_lead_steps(lead_s, m.fps, time_scale, step_hz)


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
