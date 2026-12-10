"""Neutral PyRoki retargeter (OmniControl HumanML3D motion -> 27-DoF G1) + named contact rules (plan_generalist_mvp M2).

The retargeter knows nothing about buttons or picks: :meth:`Retargeter.retarget` runs the unchanged upstream JAX solve
per sample with a named weight set, then hands each solve output ``(i, global_position, global_orientation, joints)``
(torch tensors) to a *post-process* built by :func:`make_postprocess` from a contact rule registered in
:mod:`.profiles` (``register_contact_rule``). Built-in rules (moved verbatim from the code they replace; the CPU
parity test ``tests/unit/test_motiongen_postprocess_parity.py`` checks them bit for bit against frozen copies):

* ``max_forward_reach`` (press; was ``ButtonRetargeter._postprocess``): contact = frame of maximum forward reach of the
  effector; ground shift (lowest link origin at z = 0, every frame); freeze ``freeze_for`` frames at contact; with
  ``filters`` the clip is re-grounded and ``heading_max_deg`` / ``forward_margin_m`` are checked in the given order
  (first failure = ``heading_too_large`` | ``pelvis_near_or_past_hand``).
* ``nearest_to_constraint`` (pick; was ``pick.retarget.make_pick_postprocess``): contact = frame (of the first
  ``search``) where the SMPL wrist is nearest the generator-frame target; filters ``max_contact_dist_m``
  (``pick_distance_too_far``), ``min_wrist_height_m`` (``hand_too_low``), then after freeze + per-frame grounding
  ``heading_max_deg`` (``heading_too_large``) and ``forward_margin_m`` (``moving_forward_after_grab``); every reason
  is kept in ``meta["all_reasons"]``.
* ``none`` (free motion; was ``free_probe.make_free_postprocess``): no contact, freeze or rejection; ground shift only
  (``ground: per_frame | clip_min``), a nominal ``grab_idx`` at ``contact_frame_fraction`` of the clip.

ADAPTED FROM (read-only, never edited), DreamControl commit ``ec28b508``: ``TrajGen/sample/{Button_Press_sim,
Button_Press_real,Pick_sim,Pick_real,Ground_Pick_sim}/retarget.py``; the solver is imported unchanged from
``TrajGen/sample/retarget_helpers/_utils.py``. Differences: arrays in and out (no files, no viser), rejected samples are
returned with a reason, plain numpy outputs, the JAX solver stays warm (fixed 195 frames; the call is unchanged, so no
recompile; the unused ``pick_point`` is still passed).

Runs only in ``.envs/trajgen`` (jax, pyroki, torch, pytorch_kinematics).

Example (trajgen env, GPU; the first solve of a process compiles for ~2-3 min)::

    rt = Retargeter()
    post = make_postprocess("max_forward_reach", chain=rt.chain, effector_joint=38, freeze_for=20)
    outs = rt.retarget(motion_xyz, hint_abs, "stand", post)       # (K,22,3,196), (K,196,22,3) or None
    outs[0].joints.shape, outs[0].grab_idx, outs[0].reject_reason   # (195, 27), 41, None
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

import numpy as onp

from .config import load_config, resolve_path
from .trajgen_env import ensure_retarget_helpers_on_path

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

__all__ = ["Retargeter", "RetargetOut", "Postprocess", "JOINT_NAMES_27", "right_hand_fk", "make_postprocess",
           "rule_max_forward_reach", "rule_nearest_to_constraint", "rule_none"]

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
    world (z up, x forward, lowest link origin at z=0); ``hit_pos`` (3,) is the effector position at ``grab_idx``.
    ``reject_reason`` is None when the sample passed the rule's retarget-stage filters.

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


#: ``postprocess(i, global_position, global_orientation, joints) -> RetargetOut`` (torch tensors of sample ``i``;
#: the tensors may be modified in place)
Postprocess = Callable[[int, Any, Any, Any], RetargetOut]


def right_hand_fk(chain, q27: onp.ndarray, root_pos: onp.ndarray, root_quat_wxyz: onp.ndarray,
                  link: str = "right_rubber_hand") -> onp.ndarray:
    """FK of ``link`` in the generation world for a (T,27) trajectory (pytorch_kinematics, CPU).

    Example (trajgen env)::

        right_hand_fk(chain, out.joints, out.global_position, out.global_orientation)[out.grab_idx]  # (3,)
    """
    q = torch.as_tensor(onp.asarray(q27), dtype=torch.float32)
    qd = {n: q[:, i] for i, n in enumerate(JOINT_NAMES_27)}
    tf = chain.forward_kinematics(qd)[link].get_matrix()[:, :3, 3]
    rot = quaternion_to_matrix(torch.as_tensor(onp.asarray(root_quat_wxyz), dtype=torch.float32))
    p = torch.bmm(tf.unsqueeze(1), rot.transpose(2, 1))[:, 0] + torch.as_tensor(onp.asarray(root_pos),
                                                                                  dtype=torch.float32)
    return p.numpy()


class Retargeter:
    """Robot model + warm JAX solver; retargets batches of OmniControl motions with a named weight set.

    Example (trajgen env)::

        rt = Retargeter()
        sorted(rt.rc["weights_stand"])[:2], rt.chain.get_joint_parameter_names()[0]
        # (['floor_contact', 'foot_skating'], 'left_hip_pitch_joint')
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

    def weights(self, name: str) -> dict[str, float]:
        """The weight set ``retarget.weights_<name>`` of ``configs/motiongen/motiongen.yaml`` (``stand``, ``approach``).

        Example (trajgen env)::

            Retargeter().weights("approach")["foot_skating"]      # 2.0
        """
        key = f"weights_{name}"
        if key not in self.rc:
            raise ValueError(f"unknown retarget weight set {name!r} (motiongen.yaml retarget.{key} is missing)")
        return self.rc[key]

    def solve(self, motion_xyz: onp.ndarray, hint_abs: onp.ndarray | None,
              weights: str) -> Iterator[tuple[int, Any, Any, Any, float]]:  # fmt: skip
        """Yield ``(i, global_position, global_orientation, joints, solve_s)`` per sample: the unchanged upstream JAX
        solve (torch float tensors, generation world, before any post-process). :meth:`retarget` consumes it; tests
        replace it with stored solve outputs.

        Example (trajgen env, GPU)::

            i, gp, go, jt, s = next(rt.solve(motion, hint_abs, "stand")); gp.shape, jt.shape    # (195, 3), (195, 27)
        """
        rc = self.rc
        w = self.weights(weights)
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
        weights_ = RetargetingWeights(**w)
        hand_idx = int(rc["right_hand_index"])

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
                smpl_mask=self.smpl_mask, heightmap=heightmap, weights=weights_, pick_point=pick_point)
            solve_s = time.time() - t0
            gp = torch.tensor(onp.array(Ts_world_root.translation())).float().clone()
            go = torch.tensor(onp.array(Ts_world_root.rotation().wxyz)).float().clone()
            jt = torch.tensor(onp.array(joints)).float()
            yield i, gp, go, jt, solve_s

    def retarget(self, motion_xyz: onp.ndarray, hint_abs: onp.ndarray | None, weights: str,
                 postprocess: Postprocess) -> list[RetargetOut]:  # fmt: skip
        """Retarget K HumanML3D motions to the 27-DoF G1: :meth:`solve`, then ``postprocess`` per sample.

        Args:
            motion_xyz: (K, 22, 3, 196) sampler output (HumanML3D axes).
            hint_abs: (K, 196, 22, 3) denormalised hints (``hints.denormalize_hint``), HumanML3D axes, or None for
                text-only samples (the solver's ``pick_point`` then stays at the origin; upstream never reads it).
            weights: weight-set name (``retarget.weights_<name>``; a bundle's ``retarget`` profile).
            postprocess: ``(i, global_position, global_orientation, joints) -> RetargetOut`` (:func:`make_postprocess`).

        Returns:
            list of K :class:`RetargetOut` (rejected ones keep their data and carry ``reject_reason``); ``meta["solve_s"]``.

        Example (trajgen env, GPU)::

            post = make_postprocess("max_forward_reach", chain=rt.chain, effector_joint=38, freeze_for=20)
            outs = rt.retarget(motion, denormalize_hint(hints), "stand", post)
            [(o.joints.shape, o.grab_idx, o.reject_reason) for o in outs]
            # [((195, 27), 41, None), ((195, 27), 38, None)]
        """
        outs: list[RetargetOut] = []
        for i, gp, go, jt, solve_s in self.solve(motion_xyz, hint_abs, weights):
            out = postprocess(i, gp, go, jt)
            out.meta["solve_s"] = solve_s
            outs.append(out)
        return outs


def make_postprocess(rule: str, *, chain, effector_joint: int, wrist_index: int = 21,
                     motion_xyz: onp.ndarray | None = None, targets_gen: onp.ndarray | None = None,
                     **params: Any) -> Postprocess:  # fmt: skip
    """Build the post-process of the contact rule ``rule`` (looked up in :mod:`.profiles`, kind ``contact_rule``).

    Args:
        rule: ``max_forward_reach`` | ``nearest_to_constraint`` | ``none`` | any registered rule.
        chain: pytorch_kinematics chain of the 27-DoF G1 (``Retargeter.chain``).
        effector_joint: index of the effector link in the chain's FK dict (``right_rubber_hand`` = 38,
            ``retarget.right_hand_joint_index``).
        wrist_index: SMPL joint the constraint rule measures (21 = right wrist, ``retarget.right_hand_index``).
        motion_xyz: (K, 22, 3, 196) sampler output (``nearest_to_constraint``).
        targets_gen: (K, 3) generator-frame (HumanML3D) target per sample (``nearest_to_constraint``).
        **params: the rule's parameters (a bundle's :func:`agentic_humanoids.motiongen.profiles.rule_params`:
            ``freeze_for``, ``search``, ``filters`` ...).

    Example (trajgen env)::

        post = make_postprocess("nearest_to_constraint", chain=rt.chain, effector_joint=38, motion_xyz=motion,
                                targets_gen=targets, freeze_for=10, search=140, filters=[{"max_contact_dist_m": 0.15}])
        post(0, gp, go, jt).grab_idx                                      # 31
    """
    from .profiles import resolve

    factory = resolve("contact_rule", rule)
    return factory(chain=chain, effector_joint=int(effector_joint), wrist_index=int(wrist_index),
                   motion_xyz=motion_xyz, targets_gen=targets_gen, **params)


def _filter_values(filters: Sequence[dict[str, Any]] | None) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    for f in filters or []:
        out += [(k, v) for k, v in f.items()]
    return out


def rule_max_forward_reach(*, chain, effector_joint: int, freeze_for: int, filters: Sequence[dict] | None = None,
                           **_unused: Any) -> Postprocess:  # fmt: skip
    """Press contact rule (see module docs); moved from ``ButtonRetargeter._postprocess`` (the ``approach`` branch is
    "``filters`` given").

    Example (trajgen env)::

        post = rule_max_forward_reach(chain=chain, effector_joint=38, freeze_for=10,
                                      filters=[{"heading_max_deg": 60.0}, {"forward_margin_m": 0.05}])
        post(0, gp, go, jt).reject_reason        # None | 'heading_too_large' | 'pelvis_near_or_past_hand'
    """
    checks = _filter_values(filters)
    unknown = [k for k, _ in checks if k not in ("heading_max_deg", "forward_margin_m")]
    if unknown:
        raise ValueError(f"max_forward_reach does not implement filters {unknown}")
    hand_joint = int(effector_joint)
    F = int(freeze_for)

    def post(i: int, global_position, global_orientation, joints) -> RetargetOut:
        pk2_robot = chain
        keypts = get_keypts(joints, JOINT_NAMES_27, pk2_robot=pk2_robot)
        global_keypts = transform_keypts(keypts, global_orientation, global_position)
        bt = int(onp.argmax(global_keypts[:, hand_joint, 0]))
        min_z = torch.min(global_keypts[:, :, 2], dim=1).values
        grab_pos = global_keypts[bt, hand_joint, :]
        global_position[:, 2] -= min_z
        grab_pos[2] -= min_z[bt]
        motion_len = joints.shape[0]
        global_position[bt + F:] = global_position[bt:motion_len - F].clone()
        global_orientation[bt + F:] = global_orientation[bt:motion_len - F].clone()
        joints[bt + F:] = joints[bt:motion_len - F].clone()
        global_position[bt:bt + F] = global_position[bt]
        global_orientation[bt:bt + F] = global_orientation[bt]
        joints[bt:bt + F] = joints[bt]
        reason = None
        if checks:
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
            for name, val in checks:
                if val is None:
                    continue
                if name == "heading_max_deg" and max_head > onp.deg2rad(val):
                    reason = "heading_too_large"
                    break
                if name == "forward_margin_m" and float(max_pos_x) + val > float(grab_pos[0]):
                    reason = "pelvis_near_or_past_hand"
                    break
        return RetargetOut(global_position=global_position.numpy().astype(onp.float32),
                           global_orientation=global_orientation.numpy().astype(onp.float32),
                           joints=joints.numpy().astype(onp.float32),
                           hit_pos=grab_pos.detach().numpy().astype(onp.float32), grab_idx=bt,
                           reject_reason=reason)

    return post


def rule_nearest_to_constraint(*, chain, effector_joint: int, wrist_index: int, motion_xyz: onp.ndarray,
                               targets_gen: onp.ndarray, freeze_for: int, search: int,
                               filters: Sequence[dict] | None = None, **_unused: Any) -> Postprocess:  # fmt: skip
    """Constraint contact rule (see module docs); moved from ``pick.retarget.make_pick_postprocess``.

    Example (trajgen env)::

        post = rule_nearest_to_constraint(chain=chain, effector_joint=38, wrist_index=21, motion_xyz=motion,
                                          targets_gen=targets, freeze_for=10, search=140,
                                          filters=[{"max_contact_dist_m": 0.15}, {"min_wrist_height_m": 0.7}])
        o = post(0, gp, go, jt); o.grab_idx, o.meta["pick_dist_hml_m"]     # (31, 0.06)
    """
    if motion_xyz is None or targets_gen is None:
        raise ValueError("nearest_to_constraint needs motion_xyz and targets_gen")
    vals = dict(_filter_values(filters))
    unknown = sorted(set(vals) - {"max_contact_dist_m", "min_wrist_height_m", "heading_max_deg", "forward_margin_m"})
    if unknown:
        raise ValueError(f"nearest_to_constraint does not implement filters {unknown}")
    kp_all = onp.asarray(motion_xyz).transpose((0, 3, 1, 2))      # (K, 196, 22, 3), unrotated HumanML3D (upstream)
    wrist = int(wrist_index)
    hand_joint = int(effector_joint)
    n_search = int(search)
    freeze = int(freeze_for)
    max_d = vals.get("max_contact_dist_m")
    min_y = vals.get("min_wrist_height_m")
    max_head = vals.get("heading_max_deg")
    fwd_margin = vals.get("forward_margin_m")

    def post(i: int, global_position, global_orientation, joints) -> RetargetOut:
        kp = kp_all[i]
        dists = onp.linalg.norm(kp[:n_search, wrist] - onp.asarray(targets_gen[i])[None], axis=-1)
        T = int(joints.shape[0])
        pick_t = int(min(int(onp.argmin(dists)), T - 1))
        d_min = float(dists[int(onp.argmin(dists))])
        y_min = float(onp.min(kp[:, wrist, 1]))
        reasons: list[str] = []
        if max_d is not None and d_min > float(max_d):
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


def rule_none(*, chain, effector_joint: int, ground: str = "per_frame", contact_frame_fraction: float = 0.5,
              **_unused: Any) -> Postprocess:  # fmt: skip
    """No-contact rule for target-free motions (see module docs); moved from ``free_probe.make_free_postprocess``.

    Example (trajgen env)::

        post = rule_none(chain=chain, effector_joint=38)
        outs = rt.retarget(motion_xyz, None, "approach", post)    # text-only samples
        outs[0].joints.shape, outs[0].grab_idx, outs[0].reject_reason          # ((195, 27), 97, None)
    """
    if ground not in ("per_frame", "clip_min"):
        raise ValueError(f"ground must be per_frame|clip_min, got {ground}")
    hand_joint = int(effector_joint)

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
        return RetargetOut(global_position=global_position.numpy().astype(onp.float32),
                           global_orientation=global_orientation.numpy().astype(onp.float32),
                           joints=joints.numpy().astype(onp.float32),
                           hit_pos=hit.detach().numpy().astype(onp.float32), grab_idx=c, reject_reason=None,
                           meta={"ground": ground, "ground_shift_range_m": [float(shift.min()), float(shift.max())],
                                 "height_span_m": float(min_z.max() - min_z.min())})  # fmt: skip

    return post
