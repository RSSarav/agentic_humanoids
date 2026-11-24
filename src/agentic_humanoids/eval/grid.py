"""Button grid v2 (protocol amendment 2): classify every grid cell with the SAME workspace query API-2 runs.

API-2 (``orchestrator.execute_skill``) refuses a press as ``TARGET_UNREACHABLE`` / ``out_of_workspace`` when
``orchestrator.regrounding.workspace_verdict`` says so: ``motiongen.ik.reachable_set.button_reachability`` of the
commanded contact point (button face + ``press.penetration_m``) minus ``reach.palm_to_patch_m`` along the press direction,
in the stance frame, which also requires the point ``benchmark.press_depth_m`` (2 cm) deeper to be reachable. Grid v1 used
``is_reachable`` of the cell alone, so cells that API-2 refuses (z 1.20, y +-0.40) were in the benchmark set.

Grid v2 calls ``workspace_verdict`` itself, for the two stances API-2 uses:

* ``stand`` (stand-in-place arms): the robot at the nominal spawn pose; the button face at ``cell + button_face_offset_m``
  along +x (protocol ``fixed_settings``), so the query point is the cell itself;
* ``walkup`` (walk-up arms A, C): the button ``walkup_extra_m`` further ahead and the stance API-2 aims its approach at
  (button face at ``approach.standoff_xy`` in robot_base; same formula as ``execute_skill``).

A cell is in the benchmark set when both queries are reachable AND the stand margin is at least ``stance_margin_m``: API-2
queries from the MEASURED stance after the reset + settle, which differs from the nominal spawn by the per-seed spawn
perturbation plus a few cm of settling (pilot runs: median 28 mm, max 56 mm). Pilot refusals happened only at cells whose
nominal margin was below 0.02 m (one 2 cm voxel of the 037 map), never at cells with margin >= 0.018 m.

Example:
    >>> from agentic_humanoids.eval.protocol import load_protocol
    >>> v = classify_cell(1.0, -0.2, 0.30, load_protocol().fixed_settings)
    >>> v["reachable"], v["hand"], v["reason"], v["query_robot_base"]
    (True, 'right', 'ok', [0.3, -0.2, 1.0])
    >>> classify_cell(1.2, -0.4, 0.30, load_protocol().fixed_settings)["reason"]     # API-2 refuses it (press point too deep)
    'out_of_reach'
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["STANCE_MARGIN_M", "api2_queries", "classify_cell", "spread"]

#: Required stand margin (m) inside API-2's reachable set: one 2 cm voxel of the 037 map (boundary uncertainty).
STANCE_MARGIN_M = 0.02


def _orch_cfg(orch_cfg: Any = None) -> Any:
    if orch_cfg is not None:
        return orch_cfg
    from agentic_humanoids.orchestrator.config import load_orchestrator_config

    return load_orchestrator_config()


def api2_queries(z: float, y: float, depth: float, fixed_settings: dict[str, Any], orch_cfg: Any = None) -> dict[str, dict]:
    """API-2's 037 verdicts for one cell: ``{"stand": verdict, "walkup": verdict}`` (``workspace_verdict`` dicts with
    ``reachable, reason, margin_m, arm, tip_robot_base``), button and robot as the M4 backend places them.

    Example:
        >>> from agentic_humanoids.eval.protocol import load_protocol
        >>> q = api2_queries(1.0, -0.2, 0.30, load_protocol().fixed_settings)
        >>> q["stand"]["tip_robot_base"], q["walkup"]["tip_robot_base"]
        ([0.3, -0.2, 1.0], [0.2955, -0.2, 1.0])
    """
    from agentic_humanoids.frames import Pose, quat_from_yaw
    from agentic_humanoids.orchestrator.regrounding import workspace_verdict

    cfg = _orch_cfg(orch_cfg)
    off = float(fixed_settings.get("button_face_offset_m", 0.0))
    extra = float(fixed_settings.get("walkup_extra_m", 0.0))
    d = np.array([1.0, 0.0, 0.0])
    face = np.array([depth + off, y, z], dtype=np.float64)
    stand = workspace_verdict(face, d, Pose(), cfg)
    face_w = face + np.array([extra, 0.0, 0.0])
    sx, sy = cfg.approach.standoff_xy
    stance = Pose([float(face_w[0] - sx), float(face_w[1] - sy), 0.0], quat_from_yaw(0.0))
    walk = workspace_verdict(face_w, d, stance, cfg)
    return {"stand": stand, "walkup": walk}


def classify_cell(z: float, y: float, depth: float, fixed_settings: dict[str, Any], orch_cfg: Any = None,
                  stance_margin_m: float = STANCE_MARGIN_M) -> dict[str, Any]:  # fmt: skip
    """Grid-v2 verdict of one cell: ``reachable`` (benchmark set), ``reason`` (``ok`` | the stand query's reason |
    ``below_stance_margin`` | ``walkup_<reason>``), ``hand`` (API-2's arm), ``margin_m`` (stand), ``walkup_margin_m``.

    Example:
        >>> from agentic_humanoids.eval.protocol import load_protocol
        >>> v = classify_cell(1.0, -0.4, 0.30, load_protocol().fixed_settings); v["reachable"], v["reason"], v["margin_m"]
        (False, 'below_stance_margin', 0.0071)
    """
    q = api2_queries(z, y, depth, fixed_settings, orch_cfg)
    st, wk = q["stand"], q["walkup"]
    if not st["reachable"]:
        reason = str(st["reason"])
    elif st["margin_m"] < stance_margin_m:
        reason = "below_stance_margin"
    elif not wk["reachable"]:
        reason = f"walkup_{wk['reason']}"
    else:
        reason = "ok"
    return {"reachable": reason == "ok", "reason": reason, "hand": str(st["arm"]), "margin_m": round(float(st["margin_m"]), 4),
            "walkup_margin_m": round(float(wk["margin_m"]), 4), "query_robot_base": [float(v) for v in st["tip_robot_base"]]}  # fmt: skip


def spread(ids: list[str], k: int) -> list[str]:
    """``k`` ids evenly spread over ``ids`` (all of them when there are at most ``k``).

    Example:
        >>> spread(list("abcdefg"), 3), spread(list("ab"), 5)
        (['a', 'd', 'g'], ['a', 'b'])
    """
    if len(ids) <= k:
        return list(ids)
    idx = np.unique(np.round(np.linspace(0, len(ids) - 1, k)).astype(int))
    return [ids[i] for i in idx]
