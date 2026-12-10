"""FROZEN pre-M2 post-processes: the parity oracle of tests/unit/test_motiongen_postprocess_parity.py. Never edit.

Copied verbatim (only renamed; ``self.chain`` / ``self.rc`` became arguments) from commit 21eaf7e (wave4/m1-finish):
  * ``oracle_press_postprocess``        = ``upstream_adapted/button_retarget.py ButtonRetargeter._postprocess``
  * ``oracle_make_pick_postprocess``    = ``pick/retarget.py make_pick_postprocess``
  * ``oracle_make_free_postprocess``    = ``free_probe.py make_free_postprocess``
Their outputs are compared bit for bit with the contact rules of ``motiongen/retarget.py``. trajgen env only.
"""

# ruff: noqa
# fmt: off
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import numpy as onp
import torch

from agentic_humanoids.motiongen.trajgen_env import ensure_retarget_helpers_on_path

ensure_retarget_helpers_on_path()

from isaac_utils.rotations import quaternion_to_matrix  # noqa: E402
from retarget_helpers._utils import get_keypts, transform_keypts  # noqa: E402

from agentic_humanoids.motiongen.retarget import JOINT_NAMES_27, RetargetOut  # noqa: E402


def oracle_press_postprocess(chain, rc, global_position, global_orientation, joints, variant: str, freeze_for: int,
                 hand_joint: int) -> RetargetOut:
    """Grab-frame detection, ground shift, freeze-after-press and (approach only) heading/pelvis filters."""
    pk2_robot = chain
    keypts = get_keypts(joints, JOINT_NAMES_27, pk2_robot=pk2_robot)
    global_keypts = transform_keypts(keypts, global_orientation, global_position)
    bt = int(onp.argmax(global_keypts[:, hand_joint, 0]))
    min_z = torch.min(global_keypts[:, :, 2], dim=1).values
    grab_pos = global_keypts[bt, hand_joint, :]
    global_position[:, 2] -= min_z
    grab_pos[2] -= min_z[bt]
    motion_len = joints.shape[0]
    F = freeze_for
    global_position[bt + F:] = global_position[bt:motion_len - F].clone()
    global_orientation[bt + F:] = global_orientation[bt:motion_len - F].clone()
    joints[bt + F:] = joints[bt:motion_len - F].clone()
    global_position[bt:bt + F] = global_position[bt]
    global_orientation[bt:bt + F] = global_orientation[bt]
    joints[bt:bt + F] = joints[bt]
    reason = None
    if variant == "approach":
        rot_matrix = quaternion_to_matrix(global_orientation)
        x_axis = rot_matrix[:, :, 0]
        angle_with_world_x = torch.acos(torch.clamp(x_axis[:, 0], -.99, .99))
        max_head = float(torch.max(angle_with_world_x))
        keypts = get_keypts(joints, JOINT_NAMES_27, pk2_robot=pk2_robot)
        max_pos_x = torch.max(global_position[:, 0])
        global_keypts = transform_keypts(keypts, global_orientation, global_position)
        min_z = torch.min(global_keypts[:, :, 2], dim=1).values
        grab_pos = global_keypts[bt, hand_joint, :]
        global_position[:, 2] -= min_z
        grab_pos[2] -= min_z[bt]
        if max_head > onp.deg2rad(rc["max_heading_deg_approach"]):
            reason = "heading_too_large"
        elif float(max_pos_x) + rc["forward_margin_m_approach"] > float(grab_pos[0]):
            reason = "pelvis_near_or_past_hand"
    return RetargetOut(global_position=global_position.numpy().astype(onp.float32),
                       global_orientation=global_orientation.numpy().astype(onp.float32),
                       joints=joints.numpy().astype(onp.float32),
                       hit_pos=grab_pos.detach().numpy().astype(onp.float32), grab_idx=bt,
                       reject_reason=reason)


def oracle_make_pick_postprocess(chain, rc: dict[str, Any], motion_xyz: onp.ndarray, targets_hml: onp.ndarray,
                          scfg: dict[str, Any]) -> Callable[..., RetargetOut]:  # fmt: skip
    """Build the ``postprocess(i, global_position, global_orientation, joints)`` hook of ``ButtonRetargeter.retarget``.

    Args:
        chain: pytorch_kinematics chain of the 27-DoF G1 (``ButtonRetargeter.chain``).
        rc: ``retarget`` config section (``right_hand_index`` 21, ``right_hand_joint_index`` 38).
        motion_xyz: (K, 22, 3, 196) sampler output (HumanML3D, human scale).
        targets_hml: (K, 3) grasp hint per sample (HumanML3D).
        scfg: the skill's ``configs/motiongen/pick.yaml`` entry.

    Returns:
        the hook; each :class:`RetargetOut` has ``grab_idx`` = pick frame, ``hit_pos`` = right_rubber_hand at it (ground
        shifted), ``reject_reason`` (``pick_distance_too_far`` | ``hand_too_low`` | ``heading_too_large`` |
        ``moving_forward_after_grab`` | None) and ``meta`` {pick_dist_hml_m, min_wrist_y_hml_m, max_heading_deg}.

    Example (trajgen env)::

        post = make_pick_postprocess(chain, rc, motion, targets, scfg); out = post(0, gp, go, jt)   # RetargetOut
    """
    kp_all = onp.asarray(motion_xyz).transpose((0, 3, 1, 2))      # (K, 196, 22, 3), unrotated HumanML3D (upstream)
    wrist = int(rc["right_hand_index"])
    hand_joint = int(rc["right_hand_joint_index"])
    n_search = int(scfg["contact_search_frames"])
    freeze = int(scfg["freeze_for"])
    max_d = float(scfg["max_pick_dist_hml_m"])
    min_y = scfg.get("min_wrist_height_hml_m")
    max_head = scfg.get("max_heading_deg")
    fwd_margin = scfg.get("forward_margin_m")

    def post(i: int, global_position, global_orientation, joints) -> RetargetOut:
        kp = kp_all[i]
        dists = onp.linalg.norm(kp[:n_search, wrist] - onp.asarray(targets_hml[i])[None], axis=-1)
        T = int(joints.shape[0])
        pick_t = int(min(int(onp.argmin(dists)), T - 1))
        d_min = float(dists[int(onp.argmin(dists))])
        y_min = float(onp.min(kp[:, wrist, 1]))
        reasons: list[str] = []
        if d_min > max_d:
            reasons.append("pick_distance_too_far")
        if min_y is not None and y_min < float(min_y):
            reasons.append("hand_too_low")
        F = freeze                                                    # freeze for F frames at pick_t (upstream block)
        if pick_t + F < T:
            global_position[pick_t + F:] = global_position[pick_t:T - F].clone()
            global_orientation[pick_t + F:] = global_orientation[pick_t:T - F].clone()
            joints[pick_t + F:] = joints[pick_t:T - F].clone()
        global_position[pick_t:pick_t + F] = global_position[pick_t]
        global_orientation[pick_t:pick_t + F] = global_orientation[pick_t]
        joints[pick_t:pick_t + F] = joints[pick_t]
        keypts = get_keypts(joints, JOINT_NAMES_27, pk2_robot=chain)
        gk = transform_keypts(keypts, global_orientation, global_position)
        min_z = torch.min(gk[:, :, 2], dim=1).values
        global_position[:, 2] -= min_z                                 # every frame: lowest link origin at z = 0
        grab_pos = gk[pick_t, hand_joint, :].clone()
        grab_pos[2] -= min_z[pick_t]
        x_axis = quaternion_to_matrix(global_orientation)[:, :, 0]
        heading = float(torch.max(torch.acos(torch.clamp(x_axis[:, 0], -.99, .99))))
        if max_head is not None and heading > onp.deg2rad(float(max_head)):
            reasons.append("heading_too_large")
        if fwd_margin is not None and float(torch.max(global_position[:, 0])) + float(fwd_margin) > float(grab_pos[0]):
            reasons.append("moving_forward_after_grab")
        return RetargetOut(global_position=global_position.numpy().astype(onp.float32),
                           global_orientation=global_orientation.numpy().astype(onp.float32),
                           joints=joints.numpy().astype(onp.float32),
                           hit_pos=grab_pos.detach().numpy().astype(onp.float32), grab_idx=pick_t,
                           reject_reason=reasons[0] if reasons else None,
                           meta={"pick_dist_hml_m": d_min, "min_wrist_y_hml_m": y_min,
                                 "max_heading_deg": float(onp.rad2deg(heading)), "all_reasons": reasons})  # fmt: skip

    return post


def oracle_make_free_postprocess(chain, hand_joint: int, ground: str = "per_frame",
                          contact_frame_fraction: float = 0.5) -> Callable[..., Any]:  # fmt: skip
    """Generic ``postprocess(i, global_position, global_orientation, joints)`` hook for ``ButtonRetargeter.retarget``.

    Unlike the button / pick hooks it detects nothing, freezes nothing and rejects nothing: the solve output is kept,
    only shifted so the lowest link origin sits at z = 0 (``per_frame``: every frame, the upstream convention;
    ``clip_min``: one constant shift, which keeps flight phases). ``grab_idx`` is a nominal frame
    (``contact_frame_fraction`` of the clip) and ``hit_pos`` the right rubber hand there, so the adapter importer's
    tag/FK target check is consistent. trajgen env only.

    Example (trajgen env, after ``rt = ButtonRetargeter()``)::

        post = make_free_postprocess(rt.chain, rt.rc["right_hand_joint_index"])
        outs = rt.retarget(motion_xyz, None, "approach", postprocess=post)    # text-only samples
        outs[0].joints.shape, outs[0].grab_idx, outs[0].reject_reason          # ((195, 27), 97, None)
    """
    if ground not in ("per_frame", "clip_min"):
        raise ValueError(f"ground must be per_frame|clip_min, got {ground}")
    import torch


    def post(i: int, global_position, global_orientation, joints) -> RetargetOut:
        keypts = get_keypts(joints, JOINT_NAMES_27, pk2_robot=chain)
        gk = transform_keypts(keypts, global_orientation, global_position)
        min_z = torch.min(gk[:, :, 2], dim=1).values                  # (T,) lowest link origin per frame
        shift = min_z if ground == "per_frame" else torch.full_like(min_z, float(torch.min(min_z)))
        global_position[:, 2] -= shift
        T = int(joints.shape[0])
        c = int(min(T - 1, max(0, round(contact_frame_fraction * (T - 1)))))
        hit = gk[c, hand_joint, :].clone()
        hit[2] -= shift[c]
        return RetargetOut(global_position=global_position.numpy().astype(np.float32),
                           global_orientation=global_orientation.numpy().astype(np.float32),
                           joints=joints.numpy().astype(np.float32),
                           hit_pos=hit.detach().numpy().astype(np.float32), grab_idx=c, reject_reason=None,
                           meta={"ground": ground, "ground_shift_range_m": [float(shift.min()), float(shift.max())],
                                 "height_span_m": float(min_z.max() - min_z.min())})  # fmt: skip

    return post
