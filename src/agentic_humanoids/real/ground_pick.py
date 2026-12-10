"""Ground pick plan for the real G1: SONIC planner walk, then DreamControl's top-grasp crouch with the feet planted.

:func:`plan_ground_pick` takes the grasp point (top centre of the object, robot_base: x forward, y left, z up from the
floor) and returns:

* ``walk``: a ``plan_walk`` command plan that brings the grasp point to where the planted clip's hand goes (its
  ``goal_xy_m``), or ``needed: False`` when it already is (within ``walk.min_distance_m``);
* ``motion``: the planted clip (``real.planted``) with the arm re-solved (``motiongen.ik.correct_motion``) so the hand
  reaches the grasp point from the stance predicted after the walk;
* ``arrays`` / ``info`` / ``safety``: the whole-body SONIC export and its checks (``safety.whole_body``);
* ``ok``: walk planned, IK within 5 mm, checks pass. Measured 2026-12-09 on the top-grasp clip: grasp points 0.30-0.35 m
  high plan fine; 0.25 m high misses by 38 mm (the crouched arm does not reach lower than the clip's 0.32 m by much).

The grasp itself is not modelled here (the sim has fixed fingers): the hand schedule (close at the grasp frame) is
Justin's HD-03/HD-09 work. Disclose that in every result.

Example (synthetic clip; the object is 0.5 m further than the clip's grasp point and 3 cm higher: walk, then IK):
    >>> from agentic_humanoids.real.config import load_real_config
    >>> cfg = load_real_config(overrides={"ground_pick": {"clip_npz": "<demo>"}})
    >>> g = np.asarray(planted_clip(cfg).target["world"])
    >>> p = plan_ground_pick(g + [0.5, 0.0, 0.03], cfg)
    >>> p["walk"]["needed"], p["ik"]["ok"], p["ik"]["delta_m"], p["safety"]["passed"], p["ok"]
    (True, True, 0.03, True, True)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.frames import quat_to_mat
from agentic_humanoids.real.config import RealConfig, REPO_ROOT
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["planted_clip", "plan_ground_pick"]

_CACHE: dict[tuple, CanonicalMotion] = {}


def planted_clip(cfg: RealConfig) -> CanonicalMotion:
    """The planted top-grasp clip (cached per config). ``clip_npz: "<demo>"`` uses ``real.planted._demo_clip``.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> m = planted_clip(load_real_config(overrides={"ground_pick": {"clip_npz": "<demo>"}}))
        >>> m.provenance["planted"]["max_foot_error_m"] < 1e-3
        True
    """
    from agentic_humanoids.real.planted import _demo_clip, plant_feet

    g = cfg.ground_pick
    key = (g.clip_npz, g.dc_task, g.plant.model_dump_json(), tuple(cfg.export.controller_default_q_mj),
           cfg.export.slow_down_factor, cfg.safety.whole_body.wrist_extra_mass_kg,
           cfg.safety.whole_body.wrist_extra_offset_m)
    if key not in _CACHE:
        if g.clip_npz == "<demo>":
            src = _demo_clip()
        else:
            from agentic_humanoids.adapter.import_dc import import_dc_dict

            z = np.load(REPO_ROOT / g.clip_npz)
            d = {k: z[k] for k in z.files if k != "source"}
            if "ground_grab_pos" not in d and "ground_grab_pos_new" in d:  # Ground_Pick_Top names its tag *_new
                d["ground_grab_pos"] = d["ground_grab_pos_new"]
            src = import_dc_dict(d, g.dc_task, "sim", str(z["source"]), run_validation=False)
        _CACHE[key] = plant_feet(src, g.plant, cfg.export.controller_default_q_mj, time_scale=cfg.export.slow_down_factor,
                                 wrist_extra_mass_kg=cfg.safety.whole_body.wrist_extra_mass_kg,
                                 wrist_extra_offset_m=cfg.safety.whole_body.wrist_extra_offset_m)  # fmt: skip
    return _CACHE[key]


def plan_ground_pick(grasp_rb: Any, cfg: RealConfig, walk_overrides: list[str] | None = None,
                     allow_walk: bool = True) -> dict[str, Any]:  # fmt: skip
    """Walk plan + planted, IK-corrected, exported and checked ground pick for a grasp point (see the module doc).

    ``allow_walk=False``: plan from where the robot stands (the arm IK absorbs the offset, up to
    ``ground_pick.max_ik_correction_m``); used after a walk, with the grasp point corrected by the measured walk.
    """
    from agentic_humanoids.motiongen.ik.correct import correct_motion
    from agentic_humanoids.orchestrator.walk import load_walk_config, plan_walk
    from agentic_humanoids.real.export import safety_check, sonic_arrays

    g = cfg.ground_pick
    m = planted_clip(cfg)
    goal = np.asarray(m.target["world"], float)
    p = np.asarray(grasp_rb, float)
    ov = list(walk_overrides if walk_overrides is not None else cfg.walk.overrides)
    walk = plan_walk(p, load_walk_config(ov + [f"goal_xy_m=[{goal[0]:.4f},{goal[1]:.4f}]"]))
    if not allow_walk:
        walk = {**walk, "needed": False, "segments": [], "note": "walk not allowed (allow_walk=False)"}
    after = np.asarray(walk["point_after_m"] if walk["needed"] else p, float)
    after = np.array([after[0], after[1], p[2]])
    out: dict[str, Any] = {"grasp_rb": p.round(4).tolist(), "clip_grasp_rb": goal.round(4).tolist(), "walk": walk,
                           "grasp_after_walk_rb": after.round(4).tolist(), "grasp": "not modelled (fixed sim fingers); "
                           "close the hand at the grasp frame (HD-03/HD-09)"}  # fmt: skip
    delta = float(np.linalg.norm(after - goal))
    c = int(m.contact_frame)
    Rc = quat_to_mat(np.asarray(m.root_quat[c], float))
    tgt_pelvis = Rc.T @ (after - np.asarray(m.root_pos[c], float))
    if delta > g.max_ik_correction_m:
        out["ik"] = {"ok": False, "delta_m": round(delta, 4), "error": f"grasp point {delta:.3f} m from the clip's "
                     f"> ground_pick.max_ik_correction_m {g.max_ik_correction_m}"}  # fmt: skip
        mc = m
    else:
        res = correct_motion(m, tgt_pelvis, arm=g.arm, check_workspace=False)
        mc = res.motion
        out["ik"] = {"ok": res.ok, "delta_m": round(delta, 4), **{k: res.report.get(k) for k in ("residual_m", "iters")},
                     "error": None if res.error is None else res.error.message}  # fmt: skip
    arrays, info = sonic_arrays(mc, cfg.export, whole_body=True)
    out.update({"motion": mc, "arrays": arrays, "info": info, "safety": safety_check(arrays, info, cfg.safety)})
    out["ok"] = bool((not walk.get("error") or not allow_walk) and out["ik"]["ok"] and out["safety"]["passed"])
    out["grasp_time_s"] = info["press_time_s"]  # from the first exported frame (the stream starts there)
    return out
