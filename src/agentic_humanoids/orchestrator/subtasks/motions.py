"""Per-subtask motions, always generated from the robot's CURRENT measured state (joints + pelvis).

* :func:`ik_palm_motion`: arm IK motion (``pick.reference._solve_end`` = the pick's waypoint IK, then
  ``pick.place_correct.arm_move_reference`` = min-jerk arm move + hold, body fixed at the measured pelvis) that puts the
  palm point on a world target with the planned hand rotation. Pre-grasp correction, close stroke, lift, retreat.
* :func:`ik_held_object_motion`: the place IK (``pick.place_exec._solve``: the held object's centre on the target).
  Transport and lower.
* :func:`dreamcontrol_reach`: API-1 whole-body reach for the pre-grasp point (DreamControl pick clip, the agent's
  ``motion_prompt`` as text when the skill accepts free text), re-anchored on the measured pelvis and cut at the frame
  where the palm is nearest the pre-grasp point (and before the hand enters the table keep-out), plus a hold.

Every builder raises ``AHError`` (``TARGET_UNREACHABLE`` / ``GENERATION_FAILED``) when it has no motion; the chain turns
that into a structured result.

Example:
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
    >>> pcfg = load_pick_config(); sim = KinematicPickRuntime(pcfg, task_scene(pcfg, "t061")); _ = sim.reset(0)
    >>> p = sim.palm_pose("right").pos + [0.0, 0.0, 0.03]
    >>> m, info = ik_palm_motion(sim, pcfg, "right", p, None, move_s=0.5, hold_s=0.2)
    >>> m.num_frames > 10, info["pos_err_m"] < 0.01
    (True, True)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.common.errors import AHError, make_error
from agentic_humanoids.frames import Pose, quat_to_mat

__all__ = ["ik_palm_motion", "ik_held_object_motion", "dreamcontrol_reach", "with_window"]

FPS = 20.0


def with_window(m: Any, open_now: bool) -> Any:
    """Set the motion's grasp window: ``open_now`` opens it at frame 0; else the window state is left as it is.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> with_window(CanonicalMotion.standing(3), True).provenance["grasp_window"]
        {'open_frame': 0, 'release_frame': None}
    """
    prov = dict(m.provenance or {})
    prov["grasp_window"] = {"open_frame": 0 if open_now else None, "release_frame": None}
    m.provenance = prov
    return m


def ik_palm_motion(sim: Any, pcfg: Any, side: str, palm_target_w: Any, rot_target_w: Any, *, move_s: float, hold_s: float,
                   open_window: bool = False, source: str = "ik:subtask") -> tuple[Any, dict[str, Any]]:  # fmt: skip
    """Arm IK motion from the measured joints to the palm on ``palm_target_w`` (rotation ``rot_target_w`` or None).

    Example: see the module docstring.
    """
    from agentic_humanoids.orchestrator.pick.place_correct import arm_move_reference
    from agentic_humanoids.orchestrator.pick.reference import _solve_end

    ik = pcfg.grasp.ik
    q0 = np.asarray(sim.robot_state()["q"], dtype=np.float64)
    body = sim.pelvis_pose()
    Rb = quat_to_mat(body.quat)
    tp = body.inverse().apply(np.asarray(palm_target_w, dtype=np.float64))
    Rp = None if rot_target_w is None else Rb.T @ np.asarray(rot_target_w, dtype=np.float64)
    q1, info = _solve_end(side, q0, tp, Rp, ik, (ik.w_finger, ik.w_palm), q_nom=q0)
    info = {k: v for k, v in info.items() if np.isscalar(v)}
    if float(info.get("pos_err_m", 1.0)) > ik.path_max_err_m:
        raise AHError(make_error("TARGET_UNREACHABLE", f"no arm pose puts the palm on the target (IK error {1000 * info['pos_err_m']:.0f} mm)",
                                 stage="plan", detail={"reason": "ik", "ik_err_mm": round(1000 * float(info["pos_err_m"]), 1)}))  # fmt: skip
    m = arm_move_reference(q0, q1, body, side, FPS, move_s, hold_s, source)
    return with_window(m, open_window), info


def ik_held_object_motion(sim: Any, pcfg: Any, side: str, object_target_w: Any, approach_w: Any, *, move_s: float) -> tuple[Any, dict[str, Any]]:
    """Place IK: the held object's centre (palm + attach offset) on ``object_target_w``, from the measured joints.

    Example:
        >>> ik_held_object_motion.__name__
        'ik_held_object_motion'
    """
    from agentic_humanoids.orchestrator.pick.place_exec import _solve

    q0 = np.asarray(sim.robot_state()["q"], dtype=np.float64)
    rel = sim.attach_rel()
    relp = rel.pos if rel is not None else np.zeros(3)
    ref, info, palm = _solve(q0, sim.pelvis_pose(), side, np.asarray(object_target_w, float), np.asarray(approach_w, float), pcfg,
                             max_err_m=pcfg.grasp.ik.path_max_err_m, move_s=move_s)  # fmt: skip
    return ref, {k: v for k, v in info.items() if np.isscalar(v)} | {"palm_target_w": np.round(palm, 4).tolist()}


def dreamcontrol_reach(rt: Any, skill_id: str, side: str, pre_grasp_w: Any, *, seed: int | None, motion_prompt: str | None,
                       hold_s: float, pass_prompt: bool, keepout: dict | None = None) -> tuple[Any, dict[str, Any]]:  # fmt: skip
    """API-1 whole-body reach to the pre-grasp point from the current stance (see module docstring).

    Example:
        >>> dreamcontrol_reach.__name__
        'dreamcontrol_reach'
    """
    from agentic_humanoids.orchestrator.config import repo_root
    from agentic_humanoids.orchestrator.geometry import robot_base_pose
    from agentic_humanoids.orchestrator.motion_ops import reanchor
    from agentic_humanoids.orchestrator.pick.execute import _api1_default
    from agentic_humanoids.orchestrator.pick.reference import cut_frame, palm_pelvis
    from agentic_humanoids.schemas import load_npz

    sim, pc = rt.sim, rt.pcfg
    stance = robot_base_pose(sim.pelvis_pose())
    tgt_rb = stance.inverse().apply(np.asarray(pre_grasp_w, float))
    mreq: dict[str, Any] = {"skill_id": skill_id, "target": {"position": np.round(tgt_rb, 5).tolist(), "frame": "robot_base",
                            "frame_pose_world": {"pos": stance.pos.tolist(), "quat_wxyz": stance.quat.tolist()}},
                            "end_effector": f"{side}_rubber_hand", "seed": seed, "num_candidates": pc.motion_source.num_candidates,
                            "options": {"mode": pc.motion_source.mode, "variant": pc.motion_source.variant}}  # fmt: skip
    api1 = rt.api1 or _api1_default(pc)
    info: dict[str, Any] = {"target_rb": np.round(tgt_rb, 4).tolist(), "motion_prompt": motion_prompt, "motion_prompt_used": False}
    mres = None
    if motion_prompt and pass_prompt:
        mres = api1(mreq | {"text": motion_prompt})
        if mres.state.value == "SUCCEEDED" and mres.motion_path:
            info["motion_prompt_used"] = True
        else:
            info["motion_prompt_refused"] = None if mres.error is None else (mres.error.detail or {}).get("reason", mres.error.code.value)
            mres = None
    if mres is None:
        mres = api1(mreq)
    prov = getattr(mres, "provenance", None)
    ex = (prov.extra if prov is not None else None) or {}
    info |= {"state": mres.state.value, "source": ex.get("source"), "bank_distance_m": ex.get("bank_distance_m")}
    if mres.state.value != "SUCCEEDED" or not mres.motion_path:
        raise AHError(mres.error or make_error("GENERATION_FAILED", "API-1 returned no motion", stage="generate"))
    mp = Path(mres.motion_path)
    clip = reanchor(load_npz(mp if mp.is_absolute() else repo_root() / mp), sim.pelvis_pose())
    palms = palm_pelvis(side, np.asarray(clip.q, dtype=np.float64))
    world = np.stack([Pose(np.asarray(clip.root_pos[f], float), np.asarray(clip.root_quat[f], float)).apply(palms[f]) for f in range(clip.num_frames)])
    f_near = int(np.argmin(np.linalg.norm(world - np.asarray(pre_grasp_w, float), axis=1)))
    if keepout is not None:
        f_near = min(f_near, cut_frame(clip, side, keepout, 0, f_near))
    info |= {"cut_frame": f_near, "frames": clip.num_frames, "planned_palm_err_cm": round(100 * float(np.linalg.norm(world[f_near] - pre_grasp_w)), 1)}
    n_hold = max(1, int(round(hold_s * clip.fps)))
    idx = np.r_[np.arange(f_near + 1), np.full(n_hold, f_near)]
    from agentic_humanoids.schemas import CanonicalMotion, Phase

    m = CanonicalMotion(q=np.asarray(clip.q)[idx], root_pos=np.asarray(clip.root_pos)[idx], root_quat=np.asarray(clip.root_quat)[idx],
                        fps=clip.fps, phases=[Phase("reach", 0, f_near + 1), Phase("hold", f_near + 1, len(idx))], contact_frame=None,
                        end_effector=f"{side}_rubber_hand", provenance={"source": f"api1:{info.get('source')}", "subtask": "approach"})  # fmt: skip
    return with_window(m, False), info
