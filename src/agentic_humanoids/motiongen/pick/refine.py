"""Light refinement of retargeted pick motions (hold + blend from the default pose; held pelvis / left arm).

ADAPTED FROM (read-only, never edited), DreamControl commit ``ec28b508``:
  * the hold/blend prepend + grounding block shared by every upstream ``refine_motions.py`` (reused from
    :mod:`agentic_humanoids.motiongen.upstream_adapted.button_refine`: 10 frames at the default pose, 10 blend frames);
  * ``TrajGen/sample/Pick_real1/refine_motions.py`` (stand): legs at the default pose, pelvis held at the start
    (identity orientation, ankles on the floor), left arm overwritten with the constant pose (13..19 =
    0.35, 0.16, 0, 0.87, 0, 0, 0); ``Pick_sim1/refine_motions.py`` (walk-up) also overwrites the left arm;
  * ``TrajGen/sample/Ground_Pick_sim1/refine_motions.py`` (ground): prepend + grounding only (no optimisation).

Difference from upstream (documented in the README): the upstream table-pick refines run 3000 (Pick_sim1) / up to 10000
(Pick_real1) / 1500 (top) Adam iterations that re-shape the wrist path toward a SHIFTED copy of one hand-picked base
motion and push the hand out of a table box. Here every generated candidate is its own base and the target-correcting
arm IK post-pass (130) moves the grasp point onto the exact target afterwards, so no Adam loop runs (< 0.1 s per
candidate instead of ~80 s). Table-collision avoidance of the upstream cost is therefore not reproduced; the clearance
is reported, not optimised.

Runs only in ``.envs/trajgen`` (torch, pytorch_kinematics).

Example (trajgen env)::

    r = refine_pick(chain, out.global_position, out.global_orientation, out.joints, out.grab_idx, scfg, cfg)
    r["joints"].shape, r["grab_idx"] - out.grab_idx, r["phases"][-1][0]      # ((215, 27), 20, 'retract')
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from isaac_utils.rotations import quaternion_to_matrix

from ..upstream_adapted.button_refine import _ground_and_blend_root, _prepend_hold_blend
from ..upstream_adapted.button_retarget import JOINT_NAMES_27

__all__ = ["refine_pick"]

_LEFT_ARM = slice(13, 20)   # left shoulder pitch .. left wrist yaw (27-DoF URDF order)


def refine_pick(chain, global_position: np.ndarray, global_orientation: np.ndarray, joints: np.ndarray,
                grab_idx: int, scfg: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:  # fmt: skip
    """Refine one retargeted pick motion (see module docs).

    Args:
        chain: pytorch_kinematics chain of the 27-DoF G1 (CPU).
        global_position / global_orientation (wxyz) / joints: retarget output (T,3)/(T,4)/(T,27), DC generation world.
        grab_idx: retarget-stage pick frame.
        scfg: the skill's ``pick.yaml`` entry (``hold_root``, ``hold_left_arm``, ``freeze_for``).
        cfg: motiongen config (``refine`` section: pause/interp frames, default pose).

    Returns:
        ``{joints (T+20,27), root_pos (T+20,3), root_quat (T+20,4 wxyz), grab_idx (+20), contact_end, phases
        [(name, start, end)]}`` (float32 numpy).

    Example (trajgen env)::

        r = refine_pick(chain, gp, go, jt, 33, skill_cfg("pick_side_table_stand"), load_config())
        float(np.ptp(r["root_pos"][:, 0])), r["contact_end"] - r["grab_idx"]          # (0.0, 10)
    """
    rc = cfg["refine"]
    P, I = int(rc["pause_amt"]), int(rc["interp_amt"])
    init = torch.tensor(rc["init_joint_angles"], dtype=torch.float32)
    tt = torch.tensor(np.asarray(global_position), dtype=torch.float32).clone()
    tq = torch.tensor(np.asarray(global_orientation), dtype=torch.float32).clone()
    tj = torch.tensor(np.asarray(joints), dtype=torch.float32).clone()
    if scfg.get("hold_root"):
        tj[:, :12] = init[:12]                                         # legs at the default pose (Pick_real1)
        tq[:] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        tt[:] = 0.0
        q = {n: tj[:, i] for i, n in enumerate(JOINT_NAMES_27)}
        ank = chain.forward_kinematics(q)["right_ankle_roll_link"].get_matrix()[:, :3, 3]
        ank = torch.bmm(ank.unsqueeze(1), quaternion_to_matrix(tq).transpose(2, 1))[:, 0] + tt
        tt[:, 2] -= ank[:, 2]                                          # ankles on the floor (DC convention)
    if scfg.get("hold_left_arm"):
        tj[:, _LEFT_ARM] = init[_LEFT_ARM]
    jn, tn, qn = _prepend_hold_blend(tj, tt, tq, chain, rc["init_joint_angles"], P, I, "cpu")
    _ground_and_blend_root(jn, tn, qn, chain, P, I, "cpu")
    T = int(jn.shape[0])
    g = int(grab_idx) + P + I
    ce = min(g + int(scfg["freeze_for"]), T)
    r0 = max(P + I, g - 30)
    phases = [("hold", 0, P), ("blend", P, P + I), ("approach", P + I, r0), ("reach", r0, g), ("contact", g, ce),
              ("retract", ce, T)]
    return {"joints": jn.numpy().astype(np.float32), "root_pos": tn.numpy().astype(np.float32),
            "root_quat": qn.numpy().astype(np.float32), "grab_idx": g, "contact_end": ce,
            "phases": [ph for ph in phases if ph[2] > ph[1]]}
