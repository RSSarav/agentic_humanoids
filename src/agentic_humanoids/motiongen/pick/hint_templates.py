"""Pick hint templates (issues 038/039/040), registered in :data:`agentic_humanoids.motiongen.hints.TEMPLATES`.

Same contract as the button templates: ``f(target_hml (3,), n_frames) -> (control (J, n, 3), joint_ids (J,), t_contact)``
in HumanML3D axes (x lateral, y up, z forward, human scale); pure numpy, no RNG. Numbers come from
``configs/motiongen/pick.yaml`` (``hint_templates``). SMPL joints: 0 pelvis, 19 right elbow, 21 right wrist.

==========================  ==========================================================================================
template                    schedule (frames at 20 Hz, 196 total; t = contact frame)
==========================  ==========================================================================================
``wrist_lift_stand``        generalises ``wrist_text_lift_real`` (``text_control_example.py:1227``; upstream samples only
                            lateral -0.2..0.1, forward 0.25..0.35 at up = 1.25): wrist = target on ``[t, t+40)`` with a
                            0.15 m lift ramp on ``[t+20, t+40)``, target + 0.15 up from ``t+40``; elbow = wrist - 0.26
                            (cos 45, sin 45) in (lateral, forward) on ``[t, t+20)``; pelvis (0, 0.95, 0) every frame.
                            Bit-identical to upstream at upstream targets (unit test).
``wrist_top_lift_stand``    039 (new): wrist hovers ``hover_m`` above the target, descends over ``descend_frames``, then
                            the ``wrist_lift_stand`` grasp + lift; elbow ~0.2 m ABOVE the wrist target over
                            ``[t-10, t+20)`` (forearm pointing down); pelvis (0, 0.95, 0) every frame.
``wrist_ground_pick``       040 (new): wrist = target on ``[t, t+20)``; pelvis on the same frames at height 0.55 (<= 0.6,
                            spec), 0.35 m behind and 0.15 m toward the midline of the wrist target; wrist = target +
                            0.45 up from ``t+40`` (stand up holding). ``t`` grows with the forward distance (walk).
==========================  ==========================================================================================

Example:
    >>> ctl, ids, t = wrist_lift_stand(np.array([-0.1, 1.25, 0.3]), 196)
    >>> ctl.shape, ids.tolist(), t, ctl[0, t].tolist(), round(float(ctl[0, 100, 1]), 2)
    ((3, 196, 3), [21, 19, 0], 30, [-0.1, 1.25, 0.3], 1.4)
"""

from __future__ import annotations

import numpy as np

from .config import load_pick_config

__all__ = ["wrist_lift_stand", "wrist_top_lift_stand", "wrist_ground_pick", "PICK_TEMPLATES"]


def _tp(name: str) -> dict:
    return load_pick_config()["hint_templates"][name]


def _check(t0: int, t1: int, n_frames: int, name: str) -> None:
    if t0 < 0 or t1 > n_frames:
        from agentic_humanoids.common.errors import AHError, invalid_request

        raise AHError(invalid_request(f"{name}: hint window [{t0}, {t1}) outside {n_frames} frames", stage="request"))


def _lift_block(hint: np.ndarray, pt: list, t: int, hold: int, ramp: int, lift: float) -> None:
    """Upstream ``wrist_text_lift_real`` wrist block: target on [t, t+hold), lift ramp on the last ``ramp`` frames of it,
    target + lift from t+hold (in place)."""
    hint[t:t + hold] = pt
    hint[t + hold - ramp:t + hold, 1] += lift * np.arange(ramp) / float(ramp)
    hint[t + hold:] = pt
    hint[t + hold:, 1] += lift


def wrist_lift_stand(target: np.ndarray, n_frames: int):
    """Stand-in-place side grasp + lift (generalised upstream ``wrist_text_lift_real``).

    Example:
        >>> ctl, ids, t = wrist_lift_stand(np.array([0.0, 1.2, 0.3]), 196)
        >>> int((ctl[0].sum(-1) != 0).sum()), int((ctl[1].sum(-1) != 0).sum()), int((ctl[2].sum(-1) != 0).sum())
        (166, 20, 196)
    """
    p = _tp("wrist_lift_stand")
    x, y, z = (float(v) for v in target)
    t, hold, ramp = int(p["t_contact"]), int(p["hold_frames"]), int(p["lift_ramp_frames"])
    _check(t, t + hold, n_frames, "wrist_lift_stand")
    th = np.deg2rad(float(p["elbow_angle_deg"]))
    off = float(p["elbow_offset_m"])
    pt = [x, y, z]
    pt_elbow = [x - off * np.cos(th), y, z - off * np.sin(th)]
    hint = np.zeros((n_frames, 3))
    hint_elbow = np.zeros((n_frames, 3))
    hint_pelvis = np.zeros((n_frames, 3))
    hint_pelvis[:, 1] = float(p["pelvis_height_m"])
    _lift_block(hint, pt, t, hold, ramp, float(p["lift_m"]))
    hint_elbow[t:t + int(p["elbow_frames"])] = pt_elbow
    return np.stack([hint, hint_elbow, hint_pelvis]), np.array([21, 19, 0]), t


def wrist_top_lift_stand(target: np.ndarray, n_frames: int):
    """Stand-in-place top grasp (039): hover above, descend, grasp, lift; elbow above the wrist.

    Example:
        >>> ctl, ids, t = wrist_top_lift_stand(np.array([-0.1, 1.1, 0.3]), 196)
        >>> ids.tolist(), t, [round(float(v), 3) for v in ctl[0, t - 10]], [round(float(v), 3) for v in ctl[1, t]]
        ([21, 19, 0], 30, [-0.1, 1.22, 0.3], [-0.15, 1.3, 0.3])
    """
    p = _tp("wrist_top_lift_stand")
    x, y, z = (float(v) for v in target)
    t, hold, ramp = int(p["t_contact"]), int(p["hold_frames"]), int(p["lift_ramp_frames"])
    hv, d = int(p["hover_frames"]), int(p["descend_frames"])
    e0, e1 = t + int(p["elbow_from"]), t + int(p["elbow_to"])
    _check(min(t - d - hv, e0), max(t + hold, e1), n_frames, "wrist_top_lift_stand")
    pt = [x, y, z]
    hint = np.zeros((n_frames, 3))
    hint_elbow = np.zeros((n_frames, 3))
    hint_pelvis = np.zeros((n_frames, 3))
    hint_pelvis[:, 1] = float(p["pelvis_height_m"])
    hover = float(p["hover_m"])
    hint[t - d - hv:t - d] = [x, y + hover, z]
    hint[t - d:t] = pt
    hint[t - d:t, 1] += hover * (1.0 - np.arange(d) / float(d))
    _lift_block(hint, pt, t, hold, ramp, float(p["lift_m"]))
    hint_elbow[e0:e1] = [x + float(p["elbow_lateral_m"]), y + float(p["elbow_up_m"]), z + float(p["elbow_forward_m"])]
    return np.stack([hint, hint_elbow, hint_pelvis]), np.array([21, 19, 0]), t


def ground_contact_frame(forward_hml: float) -> int:
    """Contact frame of ``wrist_ground_pick`` for a forward (hml z) distance (longer walks reach later).

    Example:
        >>> ground_contact_frame(0.6), ground_contact_frame(1.6), ground_contact_frame(10.0)
        (60, 100, 130)
    """
    p = _tp("wrist_ground_pick")
    t = int(round(float(p["t_base"]) + float(p["t_per_m"]) * (float(forward_hml) - float(p["fwd_ref_m"]))))
    return int(np.clip(t, int(p["t_min"]), int(p["t_max"])))


def wrist_ground_pick(target: np.ndarray, n_frames: int):
    """Walk forward, bend down, pick from (near) the ground (040): wrist + crouched pelvis in the contact window.

    Example:
        >>> ctl, ids, t = wrist_ground_pick(np.array([-0.15, 0.3, 0.9]), 196)
        >>> ids.tolist(), t, [round(float(v), 3) for v in ctl[1, t]], [round(float(v), 3) for v in ctl[0, t + 40]]
        ([21, 0], 72, [0.0, 0.55, 0.55], [-0.15, 0.75, 0.9])
    """
    p = _tp("wrist_ground_pick")
    x, y, z = (float(v) for v in target)
    t = ground_contact_frame(z)
    hold, after = int(p["hold_frames"]), int(p["lift_after_frames"])
    _check(t, t + after, n_frames, "wrist_ground_pick")
    hint = np.zeros((n_frames, 3))
    hint_pelvis = np.zeros((n_frames, 3))
    hint[t:t + hold] = [x, y, z]
    hint[t + after:] = [x, y + float(p["lift_m"]), z]
    hint_pelvis[t:t + hold] = [x + float(p["pelvis_lateral_m"]), float(p["pelvis_height_m"]), z - float(p["pelvis_back_m"])]
    return np.stack([hint, hint_pelvis]), np.array([21, 0]), t


#: template id -> function (merged into ``motiongen.hints.TEMPLATES``)
PICK_TEMPLATES = {
    "wrist_lift_stand": wrist_lift_stand,
    "wrist_top_lift_stand": wrist_top_lift_stand,
    "wrist_ground_pick": wrist_ground_pick,
}
