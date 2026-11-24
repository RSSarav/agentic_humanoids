"""Refinement of retargeted button-press motions (hold + blend from the default pose, press-and-retract).

ADAPTED FROM (read-only, never edited), DreamControl commit ``ec28b508``:
  * ``submodules/DreamControl/TrajGen/sample/Button_Press_sim1/refine_motions.py``   -> :func:`refine_approach`
  * ``submodules/DreamControl/TrajGen/sample/Button_Press_real1/refine_motions.py``  -> :func:`refine_stand`

Differences from upstream (the maths is copied; control flow is re-expressed as functions):
  * per-motion functions on numpy arrays (no ``glob`` over pkls, no viser, no ``os.chdir``-style relative paths);
  * ``refine_approach``: identical operations; the "press frame too late" skip is returned as a reject reason.
  * ``refine_stand_batch`` (ours, not upstream): the same per-candidate optimisation for K candidates in ONE batched
    Adam loop (the cost is a sum of independent per-candidate means and Adam is elementwise, so each candidate follows
    its sequential trajectory; finished candidates are frozen exactly like the sequential ``break``). The constant
    reference rewrite around ``grab_idx`` is precomputed once instead of every iteration.
  * ``refine_stand``: upstream refines ONE hand-picked ``base.pkl`` for each point of a wrist-shift grid
    (``SHIFT_X/Y/Z`` offsets of the reference wrist path, warm-started from the nearest grid neighbour). Here every
    generated candidate is its own base with shift (0, 0, 0): the optimisation straightens the wrist path into a pure
    forward push and retract (reference rewritten around ``grab_idx``), holds the legs at the default pose and the pelvis
    at the origin. ``grab_idx`` is taken from the candidate (upstream hard-codes 19 for its base after ``START_FROM``).
    The cost function is copied verbatim.

Runs only in ``.envs/trajgen`` (torch, pytorch_kinematics).

Example (CPU for approach; stand uses cuda:0 when visible)::

    r = refine_approach(chain, out.global_position, out.global_orientation, out.joints, out.grab_idx, cfg)
    r["joints"].shape            # (215, 27) = 195 + 10 hold + 10 blend frames
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.optim as optim
from isaac_utils.rotations import quaternion_to_matrix, slerp

from .button_retarget import JOINT_NAMES_27

__all__ = ["refine_approach", "refine_stand", "refine_stand_batch"]


def _prepend_hold_blend(joints_new_, target_trans, target_quats, chain, init_joint_angles, pause_amt, interp_amt,
                        device):
    """Shared block (identical in both upstream refine scripts): hold at default pose, blend into the motion."""
    P, I = pause_amt, interp_amt
    dt = joints_new_.dtype
    joints_new = torch.zeros((joints_new_.shape[0] + I + P, joints_new_.shape[1]), dtype=dt, device=device)
    trans_new = torch.zeros((joints_new_.shape[0] + I + P, 3), dtype=dt, device=device)
    quats_new = torch.zeros((joints_new_.shape[0] + I + P, 4), dtype=dt, device=device)
    trans_new[I + P:, :] = target_trans.clone()
    quats_new[I + P:, :] = target_quats.clone()
    joints_new[I + P:, :] = joints_new_.clone()
    quats_new[:I + P, 0] = 1.0
    joints_new[:P, :] = torch.tensor(init_joint_angles, device=device).unsqueeze(0).repeat(P, 1)
    joints_new[P:P + I, :] = joints_new[P - 1:P, :] + (joints_new[P + I:P + I + 1, :] - joints_new[P - 1:P, :]) * \
        torch.linspace(0, 1, I, device=device).unsqueeze(1)
    return joints_new, trans_new, quats_new


def _ground_and_blend_root(joints_new, trans_new, quats_new, chain, pause_amt, interp_amt, device):
    """Shared block: place the hold frames on the ground below the first motion frame and blend the root."""
    P, I = pause_amt, interp_amt
    q_dict = {name: joints_new[:, i] for i, name in enumerate(JOINT_NAMES_27)}
    rot_matrix = quaternion_to_matrix(quats_new)
    fk_results = chain.forward_kinematics(q_dict)
    pos_right_ankle = fk_results["right_ankle_roll_link"].get_matrix()[:, :3, 3]
    pos_right_ankle = torch.bmm(pos_right_ankle.unsqueeze(1), rot_matrix.transpose(2, 1))[:, 0] + trans_new
    pos_left_ankle = fk_results["left_ankle_roll_link"].get_matrix()[:, :3, 3]
    pos_left_ankle = torch.bmm(pos_left_ankle.unsqueeze(1), rot_matrix.transpose(2, 1))[:, 0] + trans_new
    ankle = pos_right_ankle if pos_right_ankle[P + I, 0] < pos_left_ankle[P + I, 0] else pos_left_ankle
    trans_new[:P, 2] -= ankle[:P, 2]
    trans_new[:P, :2] = ankle[P + I:P + I + 1, :2] - ankle[:P, :2]
    trans_new[P:P + I, :] = trans_new[P - 1:P, :] + (trans_new[P + I:P + I + 1, :] - trans_new[P - 1:P, :]) * \
        torch.linspace(0, 1, I, device=device).unsqueeze(1)
    quats_new[P:P + I, :] = slerp(quats_new[P - 1:P, :], quats_new[P + I:P + I + 1, :],
                                  torch.linspace(0, 1, I, device=device).unsqueeze(1))


def refine_approach(chain, global_position: np.ndarray, global_orientation: np.ndarray, joints: np.ndarray,
                    grab_idx: int, cfg: dict) -> dict[str, Any]:
    """Walk-up variant refinement (port of ``Button_Press_sim1/refine_motions.py``).

    Prepends ``pause_amt`` frames at the default pose and ``interp_amt`` blend frames, lowers the hold frames to the
    ground, and after the press (+10 frames) retracts the right arm to the default pose and freezes the root.

    Args:
        chain: ``pytorch_kinematics`` chain of the 27-DoF G1 (CPU).
        global_position / global_orientation (wxyz) / joints: retarget output (T,3)/(T,4)/(T,27).
        grab_idx: retarget-stage grab frame.
        cfg: motiongen config (``refine`` section).

    Returns:
        dict with ``joints`` (T+20, 27), ``root_pos`` (T+20, 3), ``root_quat`` (T+20, 4 wxyz), ``grab_idx`` (retarget
        grab + 20), ``press_t`` (first stationary frame), ``press_end``, or ``{"reject": reason}``.

    Example (needs a chain)::

        r = refine_approach(chain, out.global_position, out.global_orientation, out.joints, out.grab_idx, cfg)
        r["joints"].shape, r["grab_idx"] == out.grab_idx + 20      # ((215, 27), True)
    """
    rc = cfg["refine"]
    P, I, BACK = int(rc["pause_amt"]), int(rc["interp_amt"]), int(rc["back_to_base_time"])
    init = rc["init_joint_angles"]
    right_arm_ids = [JOINT_NAMES_27.index(n) for n in JOINT_NAMES_27 if n.startswith("right_shoulder")
                     or n in ("right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
                              "right_wrist_yaw_joint")]
    tt = torch.tensor(global_position).clone()
    tq = torch.tensor(global_orientation).clone()
    tj = torch.tensor(joints).clone()
    joints_new, trans_new, quats_new = _prepend_hold_blend(tj, tt, tq, chain, init, P, I, "cpu")
    _ground_and_blend_root(joints_new, trans_new, quats_new, chain, P, I, "cpu")

    press_t = P + I
    for i in range(press_t, trans_new.shape[0] - 1):
        if trans_new[i, 0] == trans_new[i + 1, 0] and trans_new[i, 1] == trans_new[i + 1, 1] and \
                trans_new[i, 2] == trans_new[i + 1, 2]:
            press_t = i
            break
    if press_t > int(cfg["filters"]["max_press_frame_approach"]):
        return {"reject": "press_frame_too_late"}
    press_end = press_t + int(rc["press_hold"])
    press_end_ = min(press_end + BACK, trans_new.shape[0] - 1)
    init_t = torch.tensor(init)
    joints_new[press_end:press_end_, right_arm_ids] = joints_new[press_end - 1:press_end, right_arm_ids].clone() + \
        (init_t[right_arm_ids].unsqueeze(0) - joints_new[press_end - 1:press_end, right_arm_ids]) * \
        torch.linspace(0, 1, BACK).unsqueeze(1)
    trans_new[press_end_:, :] = trans_new[press_end_ - 1:press_end_, :].clone()
    quats_new[press_end_:, :] = quats_new[press_end_ - 1:press_end_, :].clone()
    joints_new[press_end_:, right_arm_ids] = joints_new[press_end_ - 1:press_end_, right_arm_ids].clone()
    return {"joints": joints_new.numpy().astype(np.float32), "root_pos": trans_new.numpy().astype(np.float32),
            "root_quat": quats_new.numpy().astype(np.float32), "grab_idx": int(grab_idx) + P + I,
            "press_t": int(press_t), "press_end": int(press_end), "retract_end": int(press_end_)}


def refine_stand(chain, joints: np.ndarray, grab_idx: int, cfg: dict, device: str = "cuda:0",
                 shift: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> dict[str, Any]:
    """Stand-in-place refinement (port of ``Button_Press_real1/refine_motions.py`` for one base motion).

    The root is held at the origin and the legs at the default pose; the right arm is optimised (Adam) so the wrist
    follows a straight forward push to ``grab_idx`` and a straight retract, matching the reference's frame-to-frame step
    lengths. Left arm is fixed to the default pose.

    Args:
        chain: pytorch_kinematics chain (moved to ``device`` here).
        joints: (T,27) retarget output of the candidate (this is the "base"); ``grab_idx`` its grab frame.
        cfg: motiongen config; ``refine.stand`` has ``start_from``, ``max_iters``, ``cost_stop``, ``lr``.
        device: torch device.
        shift: reference wrist shift (upstream grid point); default (0, 0, 0).

    Returns:
        dict like :func:`refine_approach` plus ``n_iters`` and ``final_cost``; ``{"reject": ...}`` when the grab frame
        leaves too little context around it.

    Example (GPU)::

        r = refine_stand(chain, out.joints, out.grab_idx, cfg)
        r["joints"].shape, r["n_iters"]         # ((205, 27), 1800)
    """
    rc = cfg["refine"]
    sc = rc["stand"]
    P, I = int(rc["pause_amt"]), int(rc["interp_amt"])
    START_FROM = int(sc["start_from"])
    init = rc["init_joint_angles"]
    joint_names = JOINT_NAMES_27
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    chain = chain.to(device=dev)
    grab = int(grab_idx) - START_FROM
    T = joints.shape[0] - START_FROM
    if grab - 10 < 0 or grab + 20 > T:
        return {"reject": "grab_frame_without_context"}

    SHIFT_X, SHIFT_Y, SHIFT_Z = shift
    target_trans = torch.zeros((T, 3), device=dev)
    target_quats = torch.zeros((T, 4), device=dev)
    target_quats[:, 0] = 1.
    target_joint_angles = torch.tensor(np.array(joints), device=dev).clone()[START_FROM:]
    target_joint_angles[:, :12] = torch.tensor(init, device=dev).unsqueeze(0)[:, :12]
    q_dict = {name: target_joint_angles[:, i] for i, name in enumerate(joint_names)}
    rot_matrix = quaternion_to_matrix(target_quats)
    fk_results = chain.forward_kinematics(q_dict)
    pos_right_ankle = fk_results["right_ankle_roll_link"].get_matrix()[:, :3, 3]
    pos_right_ankle = torch.bmm(pos_right_ankle.unsqueeze(1), rot_matrix.transpose(2, 1))[:, 0] + target_trans
    target_trans[:, 2] -= pos_right_ankle[:, 2]
    inactive_joint_names = ['left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint']
    active_joint_ids = [i for i, n in enumerate(joint_names) if n not in inactive_joint_names]
    active_joint_names = [n for n in joint_names if n not in inactive_joint_names]
    inactive_joint_ids = [i for i, n in enumerate(joint_names) if n in inactive_joint_names]
    fk_results_ref = chain.forward_kinematics({name: target_joint_angles[:, i] for i, name in enumerate(joint_names)})
    target_trans[:, :] = target_trans[:1, :]
    target_quats[:, :] = target_quats[:1, :]
    joint_angles = torch.nn.Parameter(target_joint_angles[:, active_joint_ids].clone())
    trans, quats = target_trans.clone(), target_quats.clone()

    fk_wrist = fk_results_ref["right_wrist_pitch_link"].get_matrix()[:, :3, 3]
    rot_q = quaternion_to_matrix(quats)
    wrist_keypts = torch.bmm(fk_wrist.unsqueeze(1), rot_q.transpose(2, 1))[:, 0] + trans
    ref_dists = torch.norm(wrist_keypts[1:] - wrist_keypts[:-1], dim=1)
    rot_mat_ref = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=torch.float32, device=dev).T

    def compute_cost(joint_angles):
        # verbatim port of upstream compute_cost (l2_cost has weight 0 upstream)
        l2_cost = 0. * torch.nn.functional.mse_loss(joint_angles, target_joint_angles[:, active_joint_ids])
        qd = {name: joint_angles[:, i] for i, name in enumerate(active_joint_names)}
        for idx in inactive_joint_ids:
            qd[joint_names[idx]] = target_joint_angles[:, idx]
        fk = chain.forward_kinematics(qd)
        cost2 = torch.zeros(joint_angles.shape[0], device=dev)
        rot_m = quaternion_to_matrix(quats)
        for i, (link_name, tf) in enumerate(fk.items()):
            if i == 36:
                pos = tf.get_matrix()[:, :3, 3]
                pos_ref = fk_results_ref[link_name].get_matrix()[:, :3, 3]
                cost2 += 0. * torch.mean(torch.norm(pos[1:] - pos[:-1], dim=1))
                tk = torch.bmm(pos.unsqueeze(1), rot_m.transpose(2, 1))[:, 0] + trans
                tk_ref = torch.bmm(pos_ref.unsqueeze(1), rot_m.transpose(2, 1))[:, 0] + trans
                tk_ref[:, 0] += SHIFT_X
                tk_ref[:, 1] += SHIFT_Y
                tk_ref[:, 2] += SHIFT_Z
                rel_dists = torch.norm(tk[1:] - tk[:-1], dim=1)
                vals = rel_dists - ref_dists
                cost2[1:-1] += torch.abs(vals[1:] - vals[:-1])
                cost2[1:] += torch.abs(vals)
                cost2[1:] += 10 * vals ** 2
                cost2[0] += torch.norm(tk[0] - tk_ref[0], p=2)
                tk_ref[grab - 10:grab] = tk_ref[grab - 1:grab]
                for j in range(1, 10):
                    tk_ref[grab - j - 1:grab - j, 0] = tk_ref[grab - j:grab - j + 1, 0] - ref_dists[grab - j - 1]
                for j in range(1, 20):
                    tk_ref[grab + j:grab + j + 1, 0] = tk_ref[grab + j - 1:grab + j, 0] - ref_dists[grab + j - 1]
                cost2[grab - 10:grab + 20] += torch.norm(tk[grab - 10:grab + 20] - tk_ref[grab - 10:grab + 20],
                                                         dim=1, p=2)
            elif i == 38:
                rm = tf.get_matrix()[:, :3, :3]
                rm = torch.bmm(rot_m, rm)
                rm = torch.bmm(rm, rot_mat_ref.unsqueeze(0).expand(rm.shape[0], -1, -1))
                angle = torch.acos(torch.clamp((rm[:, 0, 0] + rm[:, 1, 1] + rm[:, 2, 2] - 1) / 2, -0.999, .999))
                cost2 += 0.3 * angle
            elif i > 38:
                break
        return l2_cost + torch.mean(cost2)

    t0 = time.time()
    optimizer = optim.Adam([joint_angles], lr=float(sc["lr"]))
    n_iters, cost_val = 0, float("nan")
    for j in range(int(sc["max_iters"])):
        optimizer.zero_grad()
        cost = compute_cost(joint_angles)
        cost.backward()
        cost_val, n_iters = float(cost.item()), j
        if cost_val < float(sc["cost_stop"]):
            break
        optimizer.step()
    opt_s = time.time() - t0

    joints_new_ = target_joint_angles.clone()
    joints_new_[:, active_joint_ids] = joint_angles.data
    joints_new, trans_new, quats_new = _prepend_hold_blend(joints_new_, target_trans, target_quats, chain, init,
                                                           P, I, dev)
    joints_new[:, 13:20] = 0.
    joints_new[:, 13] = 0.35
    joints_new[:, 14] = 0.16
    joints_new[:, 16] = 0.87
    _ground_and_blend_root(joints_new, trans_new, quats_new, chain, P, I, dev)
    chain.to(device="cpu")
    return {"joints": joints_new.cpu().numpy().astype(np.float32), "root_pos": trans_new.cpu().numpy().astype(np.float32),
            "root_quat": quats_new.cpu().numpy().astype(np.float32), "grab_idx": grab + P + I,
            "press_t": grab + P + I, "press_end": grab + P + I + int(rc["press_hold"]),
            "retract_end": joints_new.shape[0] - 1, "n_iters": n_iters, "final_cost": cost_val, "opt_s": opt_s}


def _stand_setup(chain, joints: np.ndarray, grab_idx: int, cfg: dict, dev, shift=(0.0, 0.0, 0.0)) -> dict[str, Any]:
    """Per-candidate constants of :func:`refine_stand` (reference FK, step lengths, rewritten wrist reference)."""
    rc = cfg["refine"]
    sc = rc["stand"]
    START_FROM = int(sc["start_from"])
    init = rc["init_joint_angles"]
    names = JOINT_NAMES_27
    grab = int(grab_idx) - START_FROM
    T = joints.shape[0] - START_FROM
    if grab - 10 < 0 or grab + 20 > T:
        return {"reject": "grab_frame_without_context"}
    trans = torch.zeros((T, 3), device=dev)
    quats = torch.zeros((T, 4), device=dev)
    quats[:, 0] = 1.0
    tja = torch.tensor(np.array(joints), device=dev).clone()[START_FROM:]
    tja[:, :12] = torch.tensor(init, device=dev).unsqueeze(0)[:, :12]
    rot = quaternion_to_matrix(quats)
    fk0 = chain.forward_kinematics({n: tja[:, i] for i, n in enumerate(names)})
    ank = fk0["right_ankle_roll_link"].get_matrix()[:, :3, 3]
    ank = torch.bmm(ank.unsqueeze(1), rot.transpose(2, 1))[:, 0] + trans
    trans[:, 2] -= ank[:, 2]
    trans[:, :] = trans[:1, :].clone()
    inactive = ["left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"]
    active_ids = [i for i, n in enumerate(names) if n not in inactive]
    keys = list(fk0.keys())
    wrist_link, hand_link = keys[36], keys[38]
    pos_ref = fk0[wrist_link].get_matrix()[:, :3, 3]
    fk_wrist = fk0["right_wrist_pitch_link"].get_matrix()[:, :3, 3]
    wk = torch.bmm(fk_wrist.unsqueeze(1), rot.transpose(2, 1))[:, 0] + trans
    ref_dists = torch.norm(wk[1:] - wk[:-1], dim=1)
    tk_ref = torch.bmm(pos_ref.unsqueeze(1), rot.transpose(2, 1))[:, 0] + trans
    tk_ref = tk_ref + torch.tensor(shift, dtype=tk_ref.dtype, device=dev)
    tk_ref0 = tk_ref[0].clone()
    tk_ref[grab - 10:grab] = tk_ref[grab - 1:grab]
    for j in range(1, 10):
        tk_ref[grab - j - 1:grab - j, 0] = tk_ref[grab - j:grab - j + 1, 0] - ref_dists[grab - j - 1]
    for j in range(1, 20):
        tk_ref[grab + j:grab + j + 1, 0] = tk_ref[grab + j - 1:grab + j, 0] - ref_dists[grab + j - 1]
    return {"grab": grab, "T": T, "trans": trans, "quats": quats, "tja": tja, "active_ids": active_ids,
            "inactive_ids": [i for i, n in enumerate(names) if n in inactive], "wrist_link": wrist_link,
            "hand_link": hand_link, "ref_dists": ref_dists, "tk_ref": tk_ref, "tk_ref0": tk_ref0}


def _stand_finish(chain, joint_angles: torch.Tensor, su: dict[str, Any], cfg: dict, dev) -> dict[str, Any]:
    """Prepend hold + blend, reset the left arm, ground and blend the root (as the tail of :func:`refine_stand`)."""
    rc = cfg["refine"]
    P, I = int(rc["pause_amt"]), int(rc["interp_amt"])
    init = rc["init_joint_angles"]
    joints_new_ = su["tja"].clone()
    joints_new_[:, su["active_ids"]] = joint_angles
    joints_new, trans_new, quats_new = _prepend_hold_blend(joints_new_, su["trans"], su["quats"], chain, init, P, I, dev)
    joints_new[:, 13:20] = 0.
    joints_new[:, 13] = 0.35
    joints_new[:, 14] = 0.16
    joints_new[:, 16] = 0.87
    _ground_and_blend_root(joints_new, trans_new, quats_new, chain, P, I, dev)
    g = su["grab"]
    return {"joints": joints_new.cpu().numpy().astype(np.float32), "root_pos": trans_new.cpu().numpy().astype(np.float32),
            "root_quat": quats_new.cpu().numpy().astype(np.float32), "grab_idx": g + P + I, "press_t": g + P + I,
            "press_end": g + P + I + int(rc["press_hold"]), "retract_end": joints_new.shape[0] - 1}


def refine_stand_batch(chain, joints_list: list[np.ndarray], grab_list: list[int], cfg: dict,
                       device: str = "cuda:0") -> list[dict[str, Any]]:
    """Batched :func:`refine_stand` (shift 0) for K candidates: one Adam loop over a (K, T, 24) parameter.

    Each candidate's loss is the verbatim upstream per-candidate cost (wrist step-length terms on link 36, the forward
    push/retract reference around its own ``grab_idx`` on frames ``grab-10 .. grab+20``, 0.3 x hand orientation angle on
    link 38), averaged over its frames; the batch loss is their sum, so gradients and Adam updates are per-candidate.
    A candidate whose cost falls below ``cost_stop`` is frozen at that iteration (same as the sequential ``break``).

    Returns one dict per input (like :func:`refine_stand`: ``joints, root_pos, root_quat, grab_idx, press_t, press_end,
    n_iters, final_cost, opt_s``) or ``{"reject": ...}``.

    Example (GPU)::

        rs = refine_stand_batch(chain, [o.joints for o in outs], [o.grab_idx for o in outs], cfg)
        [r["n_iters"] for r in rs]          # e.g. [612, 1840, 455, ...]
    """
    sc = cfg["refine"]["stand"]
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    chain = chain.to(device=dev)
    sus = [_stand_setup(chain, np.asarray(j), int(g), cfg, dev) for j, g in zip(joints_list, grab_list)]
    ok = [i for i, su in enumerate(sus) if "reject" not in su]
    out: list[dict[str, Any]] = [dict(su) if "reject" in su else {} for su in sus]
    if not ok:
        chain.to(device="cpu")
        return out
    names = JOINT_NAMES_27
    K, T = len(ok), sus[ok[0]]["T"]
    act = sus[ok[0]]["active_ids"]
    inact = sus[ok[0]]["inactive_ids"]
    act_names = [names[i] for i in act]
    wl, hl = sus[ok[0]]["wrist_link"], sus[ok[0]]["hand_link"]
    tja = torch.stack([sus[i]["tja"] for i in ok])                       # (K,T,27)
    trans = torch.stack([sus[i]["trans"] for i in ok])                   # (K,T,3)
    ref_d = torch.stack([sus[i]["ref_dists"] for i in ok])               # (K,T-1)
    tk_ref = torch.stack([sus[i]["tk_ref"] for i in ok])                 # (K,T,3)
    tk_ref0 = torch.stack([sus[i]["tk_ref0"] for i in ok])               # (K,3)
    win = torch.zeros((K, T), dtype=torch.bool, device=dev)
    for k, i in enumerate(ok):
        g = sus[i]["grab"]
        win[k, g - 10:g + 20] = True
    inact_vals = {names[i]: tja[:, :, i].reshape(-1) for i in inact}
    rot_ref = torch.eye(3, dtype=torch.float32, device=dev)
    x = torch.nn.Parameter(tja[:, :, act].clone())
    opt = optim.Adam([x], lr=float(sc["lr"]))
    stop, max_it = float(sc["cost_stop"]), int(sc["max_iters"])
    done = torch.zeros(K, dtype=torch.bool, device=dev)
    frozen = x.data.clone()
    n_it = [max_it - 1] * K
    final = [float("nan")] * K
    t0 = time.time()

    def costs(xv: torch.Tensor) -> torch.Tensor:
        qd = {n: xv[:, :, j].reshape(-1) for j, n in enumerate(act_names)}
        qd.update(inact_vals)
        fk = chain.forward_kinematics(qd)
        tk = fk[wl].get_matrix()[:, :3, 3].reshape(K, T, 3) + trans  # identity root rotation (quats = 1, 0, 0, 0)
        rel = torch.norm(tk[:, 1:] - tk[:, :-1], dim=2)
        vals = rel - ref_d
        c2 = torch.zeros((K, T), device=dev)
        c2[:, 1:-1] += torch.abs(vals[:, 1:] - vals[:, :-1])
        c2[:, 1:] += torch.abs(vals) + 10 * vals ** 2
        c2[:, 0] += torch.norm(tk[:, 0] - tk_ref0, dim=1)
        c2 += torch.where(win, torch.norm(tk - tk_ref, dim=2), torch.zeros_like(c2))
        rm = fk[hl].get_matrix()[:, :3, :3] @ rot_ref
        ang = torch.acos(torch.clamp((rm[:, 0, 0] + rm[:, 1, 1] + rm[:, 2, 2] - 1) / 2, -0.999, .999))
        c2 += 0.3 * ang.reshape(K, T)
        return c2.mean(dim=1)

    for j in range(max_it):
        opt.zero_grad()
        ck = costs(x)
        cv = ck.detach().cpu().numpy()
        newly = (~done) & torch.as_tensor(cv < stop, device=dev)
        for k in torch.nonzero(newly).flatten().tolist():
            n_it[k], final[k] = j, float(cv[k])
            frozen[k] = x.data[k]
        done |= newly
        for k in torch.nonzero(~done).flatten().tolist():
            n_it[k], final[k] = j, float(cv[k])
        if bool(done.all()):
            break
        (ck * (~done).float()).sum().backward()
        opt.step()
        x.data[done] = frozen[done]
    opt_s = time.time() - t0
    for k, i in enumerate(ok):
        r = _stand_finish(chain, x.data[k], sus[i], cfg, dev)
        r.update(n_iters=n_it[k], final_cost=final[k], opt_s=opt_s)
        out[i] = r
    chain.to(device="cpu")
    return out
