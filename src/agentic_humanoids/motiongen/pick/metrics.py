"""Grasp classification of a pick motion at its contact frame (039 top-approach classifier, 040 crouch check).

Computed with the adapter's numpy FK (any env) on a :class:`CanonicalMotion` whose ``end_effector`` is
``{right,left}_rubber_hand`` (the grasp point = palm point of the attachment grasp):

* ``fingers_z``: world z of the unit vector ``*_wrist_yaw_link -> *_rubber_hand`` (spec 039's classifier: <= -0.8 means
  the fingers point down);
* ``palm_z``: world z of the palm normal (right hand +y / left hand -y of the wrist_yaw frame; measured on the shipped
  clips: Pick_Top_real1 palm normal z = -1.0, Pick_sim2 / Pick_real2 side grasps about 0): <= -0.8 means palm down
  (the upstream ``refine_motions_top.py`` top grasp, fingers forward);
* ``top``: ``palm_z <= top_palm_down_z`` or ``fingers_z <= top_fingers_down_z``;
* ``approach_dir``: unit grasp-point displacement over ``approach_frames`` before contact; ``lift_m``: grasp-point z rise
  over ``lift_frames`` after the contact window; ``pelvis_z_contact`` / ``pelvis_z_min``: pelvis origin height.

Example:
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> m = CanonicalMotion.standing(40).copy(contact_frame=20, end_effector="right_rubber_hand")
    >>> g = grasp_metrics(m)
    >>> g["top"], abs(round(g["palm_z"], 2)), abs(round(g["fingers_z"], 2)), round(g["pelvis_z_contact"], 3)
    (False, 0.0, 0.0, 0.793)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.schemas import CanonicalMotion

from .config import load_pick_config

__all__ = ["grasp_metrics"]


def grasp_metrics(m: CanonicalMotion, pcfg: dict | None = None, contact_end: int | None = None) -> dict[str, Any]:
    """Grasp orientation / approach / lift / crouch numbers at ``m.contact_frame`` (see module docs).

    Args:
        m: motion (any world frame) with ``contact_frame`` and a ``*_rubber_hand`` end effector.
        pcfg: pick config (default ``configs/motiongen/pick.yaml``; section ``grasp_metrics``).
        contact_end: end of the contact window (default: end of the ``contact`` phase, else contact + 1).

    Returns:
        ``{fingers_z, palm_z, top, top_palm_down, top_fingers_down, approach_dir [3], approach_z, lift_m,
        pelvis_z_contact, pelvis_z_min, side}`` (floats rounded to 4 decimals).

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(30).copy(contact_frame=12, end_effector="left_rubber_hand")
        >>> grasp_metrics(m)["side"]
        'left'
    """
    from agentic_humanoids.adapter.fk import BODY_NAMES, RUBBER_HAND_OFFSET, fk_bodies

    gm = (pcfg or load_pick_config())["grasp_metrics"]
    side = (m.end_effector or "right_rubber_hand").split("_")[0]
    q, rp, rq = (np.asarray(a, dtype=np.float64) for a in (m.q, m.root_pos, m.root_quat))
    pos, rot = fk_bodies(q, rp, rq)
    w = BODY_NAMES.index(f"{side}_wrist_yaw_link")
    off = RUBBER_HAND_OFFSET[side]
    gp = pos[:, w] + np.einsum("tij,j->ti", rot[:, w], off)        # grasp point trajectory (T,3)
    T = gp.shape[0]
    c = int(np.clip(m.contact_frame or 0, 0, T - 1))
    rc = rot[c, w]
    fingers = rc @ (off / np.linalg.norm(off))
    palm = rc[:, 1] * (1.0 if side == "right" else -1.0)
    n = int(gm["approach_frames"])
    app = gp[c] - gp[max(0, c - n)]
    app_dir = app / max(float(np.linalg.norm(app)), 1e-9)
    if contact_end is None:
        ph = [p for p in m.phases if p.name == "contact"]
        contact_end = ph[0].end if ph else c + 1
    ce = int(np.clip(contact_end, c, T - 1))
    seg = gp[ce:min(T, ce + int(gm["lift_frames"])), 2]
    lift = float(seg.max() - gp[c, 2]) if seg.size else 0.0
    pd = bool(palm[2] <= float(gm["top_palm_down_z"]))
    fd = bool(fingers[2] <= float(gm["top_fingers_down_z"]))
    r4 = lambda v: round(float(v), 4)  # noqa: E731
    return {"side": side, "fingers_z": r4(fingers[2]), "palm_z": r4(palm[2]), "top": pd or fd, "top_palm_down": pd,
            "top_fingers_down": fd, "approach_dir": [r4(v) for v in app_dir], "approach_z": r4(app_dir[2]),
            "approach_m": r4(np.linalg.norm(app)), "lift_m": r4(lift), "pelvis_z_contact": r4(rp[c, 2]),
            "pelvis_z_min": r4(rp[:, 2].min())}  # fmt: skip
