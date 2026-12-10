"""PyRoki retargeting of OmniControl button-press motions to the 27-DoF G1, as an in-process library.

ADAPTED FROM (read-only, never edited), DreamControl commit ``ec28b508``:
  * ``submodules/DreamControl/TrajGen/sample/Button_Press_sim/retarget.py``   (walk-up / ``approach`` variant)
  * ``submodules/DreamControl/TrajGen/sample/Button_Press_real/retarget.py``  (stand-in-place / ``stand`` variant)
  * the solver itself is imported unchanged from ``TrajGen/sample/retarget_helpers/_utils.py``
    (``solve_retargeting``, ``foot_detect``, ``create_conn_tree``, ``get_humanoid_retarget_indices_g1_27dof``, ...).

Differences from upstream (the retarget maths is untouched):
  * a function on arrays instead of a script reading ``results.npy`` / writing pkls; no cwd-relative paths;
  * no viser server (``VIS=False`` path only), weights come from ``configs/motiongen/motiongen.yaml``;
  * rejected samples are *returned with a reason* instead of being silently skipped (``continue``);
  * outputs are plain numpy (no jaxlie/torch objects), so they can cross processes/environments;
  * the JAX-jitted solver is kept warm across calls (fixed 195 frames).

Runs only in ``.envs/trajgen`` (jax, pyroki, torch, pytorch_kinematics).

Example (GPU, a few seconds per motion after the first compile)::

    rt = ButtonRetargeter()
    outs = rt.retarget(motion_xyz, hint_abs, variant="approach")   # (K,22,3,196), (K,196,22,3)
    outs[0].joints.shape, outs[0].reject_reason                     # (195, 27), None
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as onp

from ..config import load_config, resolve_path
from ..trajgen_env import ensure_retarget_helpers_on_path

ensure_retarget_helpers_on_path()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jaxlie  # noqa: E402
import pyroki as pk  # noqa: E402
import pytorch_kinematics as pk2  # noqa: E402
import torch  # noqa: E402
import yourdfpy  # noqa: E402
from isaac_utils.rotations import quaternion_to_matrix  # noqa: E402
from retarget_helpers._utils import (  # noqa: E402
    SMPL_JOINT_NAMES,
    RetargetingWeights,
    create_conn_tree,
    foot_detect,
    get_humanoid_retarget_indices_g1_27dof,
    get_keypts,
    solve_retargeting,
    transform_keypts,
)

__all__ = ["ButtonRetargeter", "RetargetOut", "JOINT_NAMES_27", "right_hand_fk"]

#: URDF/pytorch_kinematics order of the 27 actuated joints (identical list in every upstream script)
JOINT_NAMES_27 = [
    'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 'left_knee_joint',
    'left_ankle_pitch_joint', 'left_ankle_roll_joint', 'right_hip_pitch_joint', 'right_hip_roll_joint',
    'right_hip_yaw_joint', 'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint',
    'waist_yaw_joint', 'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
    'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint',
    'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint',
    'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint']


@dataclass
class RetargetOut:
    """Retarget result for one motion (plain numpy).

    ``global_position`` (T,3) / ``global_orientation`` (T,4, wxyz) / ``joints`` (T,27) are in DreamControl's generation
    world (z up, x forward, lowest link origin at z=0); ``hit_pos`` (3,) is the right_rubber_hand position at
    ``grab_idx``. ``reject_reason`` is None when the sample passed the upstream retarget-stage filters.

    Example (trajgen env; jax/pyroki are imported by this module)::

        o = RetargetOut(np.zeros((195, 3)), np.tile([1.0, 0, 0, 0], (195, 1)), np.zeros((195, 27)),
                        np.array([0.3, -0.15, 1.0]), grab_idx=40)
        o.joints.shape, o.grab_idx, o.reject_reason        # ((195, 27), 40, None)
    """

    global_position: onp.ndarray
    global_orientation: onp.ndarray
    joints: onp.ndarray
    hit_pos: onp.ndarray
    grab_idx: int
    reject_reason: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def right_hand_fk(chain, q27: onp.ndarray, root_pos: onp.ndarray, root_quat_wxyz: onp.ndarray,
                  link: str = "right_rubber_hand") -> onp.ndarray:
    """FK of ``link`` in the generation world for a (T,27) trajectory (pytorch_kinematics, CPU).

    Example (GPU env)::

        right_hand_fk(chain, out.joints, out.global_position, out.global_orientation)[out.grab_idx]  # (3,)
    """
    q = torch.as_tensor(onp.asarray(q27), dtype=torch.float32)
    qd = {n: q[:, i] for i, n in enumerate(JOINT_NAMES_27)}
    tf = chain.forward_kinematics(qd)[link].get_matrix()[:, :3, 3]
    rot = quaternion_to_matrix(torch.as_tensor(onp.asarray(root_quat_wxyz), dtype=torch.float32))
    p = torch.bmm(tf.unsqueeze(1), rot.transpose(2, 1))[:, 0] + torch.as_tensor(onp.asarray(root_pos),
                                                                                  dtype=torch.float32)
    return p.numpy()


class ButtonRetargeter:
    """Holds the robot model and warm JAX solver; retargets batches of OmniControl motions.

    Example (GPU)::

        rt = ButtonRetargeter()
        outs = rt.retarget(motion_xyz, hint_abs, variant="stand")
    """

    def __init__(self, cfg: dict | None = None):
        self.cfg = load_config(cfg)
        rc = self.cfg["retarget"]
        cache = rc.get("jax_cache_dir")
        if cache:  # persistent XLA cache: the first solve compiles for ~3.5 min, later processes reuse it
            cache_dir = resolve_path(cache)
            cache_dir.mkdir(parents=True, exist_ok=True)
            jax.config.update("jax_compilation_cache_dir", str(cache_dir))
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        urdf_path = str(resolve_path(self.cfg["paths"]["g1_urdf"]))
        t0 = time.time()
        urdf = yourdfpy.URDF.load(urdf_path)
        self.robot = pk.Robot.from_urdf(urdf)
        self.robot_coll = pk.collision.RobotCollision.from_urdf(urdf)
        self.chain = pk2.build_chain_from_urdf(open(urdf_path).read())
        self.smpl_idx, self.g1_idx = get_humanoid_retarget_indices_g1_27dof()
        self.smpl_mask = create_conn_tree(self.robot, self.g1_idx)
        self.rot_mat = onp.array(rc["rot_mat"])
        self.rc = rc
        self.init_s = time.time() - t0

    def _weights(self, variant: str) -> RetargetingWeights:
        return self.rc["weights_stand" if variant == "stand" else "weights_approach"]

    def retarget(self, motion_xyz: onp.ndarray, hint_abs: onp.ndarray | None, variant: str,
                 postprocess=None) -> list[RetargetOut]:  # fmt: skip
        """Retarget K HumanML3D motions to the 27-DoF G1.

        Args:
            motion_xyz: (K, 22, 3, 196) sampler output (HumanML3D axes).
            hint_abs: (K, 196, 22, 3) denormalised hints (``hints.denormalize_hint``), HumanML3D axes, or None for
                text-only samples (the solver's ``pick_point`` then stays at the origin; upstream never reads it).
            variant: ``"approach"`` (walk-up; applies the upstream heading / pelvis-near-hand filters) or ``"stand"``.
            postprocess: optional ``callable(i, global_position, global_orientation, joints) -> RetargetOut`` (torch
                tensors of sample ``i``) replacing the button grab detection / filters (the pick skills use it,
                ``motiongen.pick.retarget``); the solve and the ``variant`` weights are unchanged.

        Returns:
            list of K :class:`RetargetOut` (rejected ones keep their data and carry ``reject_reason``).

        Example (trajgen env, GPU; the first call of a process compiles the solver for ~2-3 min)::

            motion, _ = sampler.sample([text] * 2, hints, SamplingParams(seed=0, respacing="ddim100"))  # (2,22,3,196)
            outs = rt.retarget(motion, denormalize_hint(hints), "stand")
            [(o.joints.shape, o.grab_idx, o.reject_reason) for o in outs]
            # [((195, 27), 41, None), ((195, 27), 38, None)]
        """
        if variant not in ("approach", "stand"):
            raise ValueError(f"variant must be approach|stand, got {variant}")
        rc = self.rc
        freeze_for = int(rc["freeze_for"][variant])
        hints = hint_abs[:, 1:] if hint_abs is not None else onp.zeros((len(motion_xyz), 0, 22, 3))
        smpl_keypoints_ = motion_xyz.transpose((0, 3, 1, 2))
        smpl_keypoints = onp.einsum('ij, ankj -> anki', self.rot_mat, smpl_keypoints_.copy())
        is_left, is_right = foot_detect(smpl_keypoints, thres=rc["foot_thres"])
        smpl_keypoints = smpl_keypoints[:, 1:]
        heightmap = pk.collision.Heightmap(
            pose=jaxlie.SE3.identity(), size=jnp.array([0.01, 0.01, 1.0]),
            height_data=onp.zeros((100, 100), dtype=onp.float32))
        K, T = smpl_keypoints.shape[:2]
        lf = SMPL_JOINT_NAMES.index("left_foot")
        rf = SMPL_JOINT_NAMES.index("right_foot")
        left_kp = heightmap.project_points(smpl_keypoints[..., lf, :].reshape(-1, 3)).reshape(K, T, 3)
        right_kp = heightmap.project_points(smpl_keypoints[..., rf, :].reshape(-1, 3)).reshape(K, T, 3)
        weights = RetargetingWeights(**self._weights(variant))
        hand_idx = int(rc["right_hand_index"])
        hand_joint = int(rc["right_hand_joint_index"])

        outs: list[RetargetOut] = []
        for i in range(K):
            t0 = time.time()
            pick_point = jnp.array([0., 0., 0.])
            for joint_pos in hints[i]:                       # upstream quirk: raw (unrotated) HumanML3D hint
                right_hand_pos = joint_pos[hand_idx]
                if right_hand_pos[2] > 0.:
                    pick_point = jnp.array(right_hand_pos)
                    break
            Ts_world_root, joints = solve_retargeting(
                robot=self.robot, robot_coll=self.robot_coll, target_keypoints=smpl_keypoints[i],
                is_left_foot_contact=is_left[i], is_right_foot_contact=is_right[i],
                left_foot_keypoints=left_kp[i], right_foot_keypoints=right_kp[i],
                smpl_joint_retarget_indices=self.smpl_idx, g1_joint_retarget_indices=self.g1_idx,
                smpl_mask=self.smpl_mask, heightmap=heightmap, weights=weights, pick_point=pick_point)
            solve_s = time.time() - t0
            gp = torch.tensor(onp.array(Ts_world_root.translation())).float().clone()
            go = torch.tensor(onp.array(Ts_world_root.rotation().wxyz)).float().clone()
            jt = torch.tensor(onp.array(joints)).float()
            out = (self._postprocess(gp, go, jt, variant, freeze_for, hand_joint) if postprocess is None
                   else postprocess(i, gp, go, jt))  # fmt: skip
            out.meta["solve_s"] = solve_s
            outs.append(out)
        return outs

    def _postprocess(self, global_position, global_orientation, joints, variant: str, freeze_for: int,
                     hand_joint: int) -> RetargetOut:
        """Grab-frame detection, ground shift, freeze-after-press and (approach only) heading/pelvis filters."""
        pk2_robot = self.chain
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
            if max_head > onp.deg2rad(self.rc["max_heading_deg_approach"]):
                reason = "heading_too_large"
            elif float(max_pos_x) + self.rc["forward_margin_m_approach"] > float(grab_pos[0]):
                reason = "pelvis_near_or_past_hand"
        return RetargetOut(global_position=global_position.numpy().astype(onp.float32),
                           global_orientation=global_orientation.numpy().astype(onp.float32),
                           joints=joints.numpy().astype(onp.float32),
                           hit_pos=grab_pos.detach().numpy().astype(onp.float32), grab_idx=bt,
                           reject_reason=reason)
