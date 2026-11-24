"""Pick contact detection + upstream filters, applied after the (unchanged) PyRoki retarget solve.

ADAPTED FROM (read-only, never edited), DreamControl commit ``ec28b508``:
  * ``TrajGen/sample/Pick_real/retarget.py``   (stand side grasp): contact ``pick_t`` = frame (of the first 140) where the
    SMPL right wrist is nearest the wrist hint; reject when that distance > 0.15 m or the wrist ever dips below
    y = 0.7 m (human scale); freeze 10 frames at ``pick_t``; ground every frame (lowest link at z = 0);
  * ``TrajGen/sample/Pick_sim/retarget.py``    (walk-up side grasp): the same, plus reject a heading > 45 deg or a pelvis
    that comes within 0.15 m (x) of the grasp point ("moving forward after grabbing");
  * ``TrajGen/sample/Ground_Pick_sim/retarget.py`` (ground): upstream used a fixed ``pick_t`` (100) on one hand-picked
    sample; here the nearest frame to the hint over the whole clip, no wrist-height filter, heading <= 60 deg.

Differences from upstream: the grasp hint is the request target given to the template (the upstream scan "first
frame whose wrist hint z > 0" would hit the top-grasp hover point); reasons are returned, not ``continue``; numbers come
from ``configs/motiongen/pick.yaml``. Runs only in ``.envs/trajgen`` (torch, pytorch_kinematics, isaac_utils).

Example (trajgen env, after ``ButtonRetargeter``)::

    post = make_pick_postprocess(rt.chain, rt.rc, motion_xyz, targets_hml, skill_cfg("pick_side_table_stand"))
    outs = rt.retarget(motion_xyz, denormalize_hint(hints), "stand", postprocess=post)
    outs[0].grab_idx, outs[0].reject_reason, outs[0].meta["pick_dist_hml_m"]     # (31, None, 0.06)
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as onp
import torch

from ..trajgen_env import ensure_retarget_helpers_on_path

ensure_retarget_helpers_on_path()

from isaac_utils.rotations import quaternion_to_matrix  # noqa: E402
from retarget_helpers._utils import get_keypts, transform_keypts  # noqa: E402

from ..upstream_adapted.button_retarget import JOINT_NAMES_27, RetargetOut  # noqa: E402

__all__ = ["make_pick_postprocess"]


def make_pick_postprocess(chain, rc: dict[str, Any], motion_xyz: onp.ndarray, targets_hml: onp.ndarray,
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
