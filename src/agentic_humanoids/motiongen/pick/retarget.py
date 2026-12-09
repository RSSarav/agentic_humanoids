"""Pick contact detection + upstream filters (M2: a thin wrapper over the ``nearest_to_constraint`` contact rule).

The rule itself (moved verbatim from here) lives in :func:`agentic_humanoids.motiongen.retarget.rule_nearest_to_constraint`;
this wrapper maps a ``configs/motiongen/pick.yaml`` profile onto its parameters (the same mapping as
:func:`agentic_humanoids.motiongen.profiles.rule_params` for a ``pick_profile`` bundle). Upstream sources:
``TrajGen/sample/{Pick_real,Pick_sim,Ground_Pick_sim}/retarget.py`` (DreamControl commit ``ec28b508``, read-only).
Runs only in ``.envs/trajgen``.

Example (trajgen env, after ``rt = Retargeter()``)::

    post = make_pick_postprocess(rt.chain, rt.rc, motion_xyz, targets_hml, profile_cfg("side_stand"))
    outs = rt.retarget(motion_xyz, denormalize_hint(hints), "stand", post)
    outs[0].grab_idx, outs[0].reject_reason, outs[0].meta["pick_dist_hml_m"]     # (31, None, 0.06)
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as onp

from ..retarget import RetargetOut, make_postprocess

__all__ = ["make_pick_postprocess", "pick_rule_params"]


def pick_rule_params(scfg: dict[str, Any]) -> dict[str, Any]:
    """``nearest_to_constraint`` parameters of a ``pick.yaml`` profile.

    Example (trajgen env; pure dict mapping)::

        pick_rule_params({"freeze_for": 10, "contact_search_frames": 140, "max_pick_dist_hml_m": 0.15})["search"]  # 140
    """
    return {"freeze_for": int(scfg["freeze_for"]), "search": int(scfg["contact_search_frames"]),
            "filters": [{"max_contact_dist_m": float(scfg["max_pick_dist_hml_m"])},
                        {"min_wrist_height_m": scfg.get("min_wrist_height_hml_m")},
                        {"heading_max_deg": scfg.get("max_heading_deg")},
                        {"forward_margin_m": scfg.get("forward_margin_m")}]}


def make_pick_postprocess(chain, rc: dict[str, Any], motion_xyz: onp.ndarray, targets_hml: onp.ndarray,
                          scfg: dict[str, Any]) -> Callable[..., RetargetOut]:  # fmt: skip
    """``postprocess(i, global_position, global_orientation, joints)`` for ``Retargeter.retarget``.

    Args:
        chain: pytorch_kinematics chain of the 27-DoF G1 (``Retargeter.chain``).
        rc: ``retarget`` config section (``right_hand_index`` 21, ``right_hand_joint_index`` 38).
        motion_xyz: (K, 22, 3, 196) sampler output (HumanML3D, human scale).
        targets_hml: (K, 3) grasp hint per sample (HumanML3D).
        scfg: the ``pick.yaml`` profile.

    Returns:
        the hook; each :class:`RetargetOut` has ``grab_idx`` = pick frame, ``hit_pos`` = right_rubber_hand at it (ground
        shifted), ``reject_reason`` (``pick_distance_too_far`` | ``hand_too_low`` | ``heading_too_large`` |
        ``moving_forward_after_grab`` | None) and ``meta`` {pick_dist_hml_m, min_wrist_y_hml_m, max_heading_deg}.

    Example (trajgen env)::

        post = make_pick_postprocess(chain, rc, motion, targets, scfg); out = post(0, gp, go, jt)   # RetargetOut
    """
    return make_postprocess("nearest_to_constraint", chain=chain, effector_joint=int(rc["right_hand_joint_index"]),
                            wrist_index=int(rc["right_hand_index"]), motion_xyz=motion_xyz, targets_gen=targets_hml,
                            **pick_rule_params(scfg))  # fmt: skip
