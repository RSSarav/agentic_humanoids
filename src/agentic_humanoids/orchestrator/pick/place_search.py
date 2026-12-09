"""083 place: the closest reachable release point above the container opening (``place.fallback: closest_reachable``).

The place first tries its ordered release points (opening centre, half-way to the hand's side, near edge, at
``release_heights_m`` above the rim) with the exact IK tolerance. When none of them has a hand pose (t083_v3: IK 13-24 mm
off at the centre), :func:`closest_reachable_release` scans a grid over the opening (``search_grid`` x ``search_grid``
points, at least ball radius + ``opening_margin_m`` inside the inner walls) at ``search_heights_m``, solves each with a
relaxed tolerance (``search_max_err_m``) and predicts where the held object would hang for the pose the IK actually
reaches (palm + hand rotation @ attach offset). Points whose predicted object centre is inside the opening (same margin)
and at least ``min_clear_m`` above the rim are reachable; the one nearest the opening centre wins. When no point keeps that
margin, the BasketDetector's own bound is used (object centre inside the inner walls by its radius; ``margin_tier``
``detector``); when none is inside even that, nothing is planned and every tried point is reported.

Example (pure numpy; a hand that holds a ball 2 cm under the palm):
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> grid = opening_grid([0.2, -0.5, 0.0], [0.5, -0.2, 0.15], 0.04, load_pick_config())
    >>> len(grid), [round(float(v), 3) for v in grid[0]]
    (36, [0.35, -0.35, 0.74])
    >>> inside_opening([0.35, -0.35, 0.5], [0.2, -0.5, 0.0], [0.5, -0.2, 0.15], 0.04, load_pick_config())
    True
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.frames import Pose, quat_to_mat

__all__ = ["opening_grid", "inside_opening", "closest_reachable_release"]


def opening_grid(lo, hi, r: float, cfg: Any) -> list[np.ndarray]:
    """Release points (held object centre, world) over the opening: ``search_grid``^2 xy points inside the walls by
    ``r + opening_margin_m`` times ``search_heights_m`` above the rim; ordered centre first, then by distance from it.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> g = opening_grid([0, 0, 0], [0.3, 0.3, 0.15], 0.04, load_pick_config()); round(float(g[0][2]), 3)
        0.74
    """
    pc = cfg.place
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    m = r + pc.opening_margin_m
    xs = np.linspace(lo[0] + m, hi[0] - m, pc.search_grid)
    ys = np.linspace(lo[1] + m, hi[1] - m, pc.search_grid)
    c = 0.5 * (lo[:2] + hi[:2])
    xy = sorted(((float(x), float(y)) for x in xs for y in ys), key=lambda p: (round(float(np.hypot(p[0] - c[0], p[1] - c[1])), 6), p))
    if pc.search_grid % 2 == 0:  # an even grid has no centre point: add it
        xy = [(float(c[0]), float(c[1]))] + xy
    return [np.array([x, y, hi[2] + r + h]) for h in pc.search_heights_m for (x, y) in xy]


def inside_opening(p, lo, hi, r: float, cfg: Any, margin_m: float | None = None) -> bool:
    """Object centre ``p`` inside the opening footprint (by ``r + margin_m``, default ``opening_margin_m``) and
    ``min_clear_m`` above the rim.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> c = load_pick_config()
        >>> inside_opening([0.25, 0.1, 0.5], [0, 0, 0], [0.3, 0.3, 0.15], 0.04, c), inside_opening([0.25, 0.1, 0.5], [0, 0, 0], [0.3, 0.3, 0.15], 0.04, c, 0.0)
        (False, True)
    """
    p, lo, hi = (np.asarray(v, dtype=np.float64) for v in (p, lo, hi))
    m = r + (cfg.place.opening_margin_m if margin_m is None else float(margin_m))
    return bool(np.all(p[:2] >= lo[:2] + m - 1e-9) and np.all(p[:2] <= hi[:2] - m + 1e-9) and p[2] >= hi[2] + r + cfg.place.min_clear_m)


def closest_reachable_release(q_from, root_pos, root_quat, side: str, relp, approach, lo, hi, r: float, cfg: Any, release: bool = True,
                              ) -> tuple[Any, dict | None, np.ndarray | None, list[dict]]:  # fmt: skip
    """Grid search (module docstring). Returns ``(reference | None, place_info | None, predicted object centre | None,
    tried)``; ``tried`` lists every point with its IK residual, predicted centre and verdict.

    Example:
        >>> closest_reachable_release.__name__
        'closest_reachable_release'
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.orchestrator.pick.grasp import hand_axes_world, palm_offset
    from agentic_humanoids.orchestrator.pick.reference import place_reference

    pc = cfg.place
    body = Pose(np.asarray(root_pos, dtype=np.float64), np.asarray(root_quat, dtype=np.float64))
    Rb = quat_to_mat(body.quat)
    relp = np.asarray(relp, dtype=np.float64)
    ch = ArmChain(side, tuple(palm_offset(side)))
    c = 0.5 * (np.asarray(lo, dtype=np.float64)[:2] + np.asarray(hi, dtype=np.float64)[:2])
    best: tuple[float, Any, Any, np.ndarray] | None = None
    best_det: tuple[float, Any, Any, np.ndarray] | None = None  # inside only by the detector's own bound (no extra margin)
    tried: list[dict] = []
    for cand in opening_grid(lo, hi, r, cfg):
        palm_tgt = cand - hand_axes_world(approach) @ relp
        try:
            ref, info = place_reference(q_from, root_pos, root_quat, 20.0, side, palm_tgt, approach, cfg, max_err_m=pc.search_max_err_m,
                                        stop_rel=pc.search_stop_rel, release=release)  # fmt: skip
            p, R = ch.tip_pos_rot(np.asarray(ref.q[-1], dtype=np.float64)[None])
            obj = body.apply(p[0]) + (Rb @ R[0]) @ relp
        except AHError as e:
            tried.append({"object_target_w": np.round(cand, 3).tolist(), "error": (e.info.detail or {}).get("reason")})
            continue
        ok = inside_opening(obj, lo, hi, r, cfg)
        ok_det = inside_opening(obj, lo, hi, r, cfg, margin_m=0.0)
        d = float(np.linalg.norm(obj[:2] - c))
        tried.append({"object_target_w": np.round(cand, 3).tolist(), "predicted_w": np.round(obj, 3).tolist(), "ik_err_mm": info["ik_err_mm"],
                      "inside": ok, "inside_detector_bound": ok_det, "from_centre_mm": round(1000 * d, 1)})  # fmt: skip
        if ok and (best is None or d < best[0] - 1e-6):
            best = (d, ref, info, obj)
        if ok_det and (best_det is None or d < best_det[0] - 1e-6):
            best_det = (d, ref, info, obj)
    tier = "margin" if best is not None else "detector"
    best = best if best is not None else best_det
    if best is None:
        return None, None, None, tried
    return best[1], best[2] | {"search": "closest_reachable", "margin_tier": tier, "from_centre_mm": round(1000 * best[0], 1)}, best[3], tried
