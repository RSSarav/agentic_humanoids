"""Per-run press metrics + the error decomposition of issue 139 (generation / tracking / drift), from the
orchestrator's step recorder (pure numpy).

* ``predicted_error_mm`` (generation, kinematic): plan's predicted contact vs the commanded contact point.
* ``tracking_err_mm`` (tracking; computed in ``execute_skill``): hand tip from the *measured* joints vs from the
  *reference* joints at the contact step (forward kinematics in the pelvis frame: SONIC's joint tracking only).
* ``drift_mm``: pelvis position at the contact step vs the pelvis the plan assumed.
* ``ee_err_pelvis_mm``: hand press tip at the contact step in the measured pelvis frame (same convention as the plan:
  ``yaw_only`` = pelvis position + heading) vs the planned pelvis-frame target. It includes tracking error *and* any
  deliberate online shift (servo / warp), so it is not the tracking term.
* ``ee_err_world_mm_at_contact``: tip vs commanded contact point in world (all of the above together);
  ``depth_err_mm`` (+ = past the target along the press direction) and ``lateral_err_mm`` split it.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.frames import Pose
    >>> T = 10
    >>> arr = {"root_pos": np.tile([0.0, 0, 0.78], (T, 1)), "root_quat": np.tile([1.0, 0, 0, 0], (T, 1)),
    ...        "hand_tip": np.tile([[0, 0.2, 1.0], [0.5, -0.2, 1.0]], (T, 1, 1)), "button_travel": np.zeros(T),
    ...        "terminated": np.zeros(T, bool), "time_s": np.arange(T) * 0.02}
    >>> m = press_metrics(arr, contact_step=5, target_world=[0.51, -0.2, 1.0], face_world=[0.49, -0.2, 1.0],
    ...                   press_dir=[1, 0, 0], plan_pelvis=Pose([0, 0, 0.78]), target_pelvis=[0.51, -0.2, 0.22], side="right")
    >>> m["ee_err_world_mm_at_contact"], m["depth_err_mm"], m["drift_mm"]
    (10.0, -10.0, 0.0)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose, quat_from_yaw, quat_yaw
from agentic_humanoids.orchestrator.geometry import pelvis_pose, to_pelvis

__all__ = ["press_metrics", "wilson_ci"]


def _r(x: float | None, nd: int = 2) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def press_metrics(arr: dict[str, np.ndarray], *, contact_step: int | None, target_world, face_world, press_dir,
                  plan_pelvis: Pose | None, target_pelvis, side: str = "right", start_step: int = 0,
                  plan_frame: str = "yaw_only") -> dict[str, Any]:  # fmt: skip
    """Metrics for one press segment (``start_step`` = first recorder row of the reach segment; ``plan_frame`` =
    ``yaw_only`` | ``full``, the pelvis-frame convention of the plan).

    Example:
        >>> press_metrics({}, contact_step=None, target_world=[0, 0, 0], face_world=[0, 0, 0], press_dir=[1, 0, 0],
        ...               plan_pelvis=None, target_pelvis=[0, 0, 0])["ee_err_world_mm_at_contact"] is None
        True
    """
    out: dict[str, Any] = {k: None for k in ("ee_err_world_mm_at_contact", "ee_err_pelvis_mm", "drift_mm", "depth_err_mm",
                                             "lateral_err_mm", "min_ee_target_dist_mm", "min_ee_face_dist_mm", "max_travel_mm")}  # fmt: skip
    if not arr or "hand_tip" not in arr or len(arr["hand_tip"]) == 0:
        return out
    hi = 1 if side == "right" else 0
    tips = np.asarray(arr["hand_tip"], dtype=np.float64)[start_step:, hi]
    tw, fw = np.asarray(target_world, dtype=np.float64), np.asarray(face_world, dtype=np.float64)
    d = np.asarray(press_dir, dtype=np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)
    out["min_ee_target_dist_mm"] = _r(1000 * np.linalg.norm(tips - tw, axis=1).min())
    out["min_ee_face_dist_mm"] = _r(1000 * np.linalg.norm(tips - fw, axis=1).min())
    out["max_travel_mm"] = _r(1000 * float(np.max(arr["button_travel"][start_step:])) if len(arr["button_travel"][start_step:]) else None)
    out["max_depth_past_face_mm"] = _r(1000 * float(np.max((tips - fw) @ d)))
    if contact_step is None:
        return out
    k = int(np.clip(contact_step, start_step, len(arr["hand_tip"]) - 1))
    tip = np.asarray(arr["hand_tip"][k, hi], dtype=np.float64)
    e = tip - tw
    out["ee_err_world_mm_at_contact"] = _r(1000 * np.linalg.norm(e))
    out["depth_err_mm"] = _r(1000 * float(e @ d))
    out["lateral_err_mm"] = _r(1000 * float(np.linalg.norm(e - (e @ d) * d)))
    pk = pelvis_pose(arr["root_pos"][k], arr["root_quat"][k])
    if plan_frame == "yaw_only":
        pk = Pose(pk.pos, quat_from_yaw(float(quat_yaw(pk.quat))))
    out["ee_err_pelvis_mm"] = _r(1000 * np.linalg.norm(to_pelvis(pk, tip) - np.asarray(target_pelvis, dtype=np.float64)))
    if plan_pelvis is not None:
        dv = pk.pos - plan_pelvis.pos
        out["drift_mm"] = _r(1000 * np.linalg.norm(dv))
        out["drift_along_press_mm"] = _r(1000 * float(dv @ d))
    out["contact_step"] = k
    return out


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion.

    Example:
        >>> [round(x, 3) for x in wilson_ci(1, 6)]
        [0.03, 0.564]
    """
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))
