"""037 reachability for the pick skills (out-of-workspace targets answer TARGET_UNREACHABLE before any sampling).

Uses WS-ik's voxel maps (:func:`agentic_humanoids.motiongen.ik.workspace.is_reachable`, waist fixed, joint margin
0.05 rad) on the RIGHT-handed generation target (a left-arm request is mirrored first, like the button skills).
Models (``configs/motiongen/pick.yaml`` ``profiles.<name>.reach`` and section ``reach``):

* ``stand``: standing pelvis (0.778 m); the grasp point AND the point ``lift_check_m`` above it (the lift, or the
  top-grasp hover) must be reachable;
* ``approach``: the same two points from at least one stance ``target - (d, 0, 0)``, ``d`` in ``approach_walk_m``;
* ``ground``: from at least one crouched contact pelvis pose (height, forward pitch; measured on the shipped
  ``Ground_Pick_sim2`` clip) placed at ``target - (dx, dy)`` within ``ground_walk_max_m`` of the start, the grasp point
  expressed in that pelvis frame must be reachable (no lift check: the lift is the robot standing up).

Pure numpy; any env.

Example:
    >>> check_pick_reachability("side_stand", [0.30, -0.15, 0.92])["reachable"]
    True
    >>> r = check_pick_reachability("side_stand", [0.50, -0.15, 0.92]); r["reachable"], r["reason"]
    (False, 'out_of_reach')
    >>> check_pick_reachability("ground", [0.7, -0.15, 0.05])["reason"]
    'out_of_reach'
    >>> select_profile("pick_side_table", [0.30, -0.15, 0.92])[:2], select_profile("pick_side_table", [1.0, -0.15, 0.92])[:2]
    (('stand', 'side_stand'), ('approach', 'side_approach'))
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from .config import load_pick_config, profile_cfg

__all__ = ["check_pick_reachability", "select_profile"]


def _ry(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def check_pick_reachability(profile: str, gen_target_rb: Sequence[float], pcfg: dict | None = None) -> dict[str, Any]:
    """Reachability gate of one pick generation profile for a RIGHT-handed robot_base target (mirror left-arm targets).

    Returns ``{"reachable", "reason" (ok | near_limit | out_of_reach | below_floor | skipped), "margin_m", "model",
    "check_ms", ...}`` (+ ``stance_walk_m`` for ``approach``, ``pelvis_pose`` for ``ground``); ``skipped`` when the
    workspace map is unavailable (generation then proceeds, like the button gate).

    Example:
        >>> r = check_pick_reachability("side_approach", [1.1, -0.1, 0.92]); r["reachable"], r["model"]
        (True, 'approach')
        >>> check_pick_reachability("top_stand", [0.30, -0.15, 0.60])["reachable"]
        False
    """
    t0 = time.perf_counter()
    pcfg = pcfg or load_pick_config()
    model = str(profile_cfg(profile, pcfg)["reach"])
    rc = pcfg["reach"]
    t = np.asarray(gen_target_rb, dtype=float).reshape(3)
    try:
        from ..ik.workspace import is_reachable
    except Exception as exc:  # noqa: BLE001 - map module missing: do not block generation
        return {"reachable": True, "reason": "skipped", "model": model, "detail": f"{type(exc).__name__}: {exc}"}
    up = np.array([0.0, 0.0, float(rc["lift_check_m"])])
    try:
        if model == "stand":
            out = _two_point(is_reachable, t, up)
        elif model == "approach":
            lo, hi = rc["approach_walk_m"]
            best = None
            for d in np.linspace(float(lo), float(hi), int(rc["approach_walk_steps"])):
                r = _two_point(is_reachable, t - np.array([d, 0.0, 0.0]), up)
                r["stance_walk_m"] = float(d)
                if best is None or r["margin_m"] > best["margin_m"]:
                    best = r
                if r["reachable"]:
                    break
            out = best
        elif model == "ground":
            out = _ground(is_reachable, t, rc)
        else:  # pragma: no cover - config error
            raise ValueError(f"unknown reach model {model!r}")
    except Exception as exc:  # noqa: BLE001 - e.g. workspace asset not built
        return {"reachable": True, "reason": "skipped", "model": model, "detail": f"{type(exc).__name__}: {exc}"[:200]}
    out.update(model=model, arm="right", check_ms=(time.perf_counter() - t0) * 1000.0)
    return out


def select_profile(skill_id: str, gen_target_rb: Sequence[float], variant: str | None = None,
                   pcfg: dict | None = None) -> tuple[str, str, dict[str, Any]]:  # fmt: skip
    """Choose the generation profile of a pick request: ``variant`` (``stand`` | ``approach`` | ``auto`` | None = the
    skill default from ``pick.yaml``). ``auto`` takes the first variant (stand before approach) whose reachability gate
    passes, else the last one tried (its unreachable verdict is returned). Raises ``ValueError`` for a variant the skill
    does not have.

    Returns:
        ``(variant, profile, reach)`` where ``reach`` is :func:`check_pick_reachability` of that profile
        (``reach["auto_tried"]`` lists the variants tried by ``auto``).

    Example:
        >>> select_profile("pick_ground", [0.7, -0.15, 0.3])[:2]
        ('approach', 'ground')
        >>> select_profile("pick_side_table", [0.30, -0.15, 0.92], "approach")[1]
        'side_approach'
    """
    pcfg = pcfg or load_pick_config()
    sk = pcfg["skills"][skill_id]
    var = variant or sk["default"]
    if var != "auto":
        if var not in sk["variants"]:
            raise ValueError(f"skill {skill_id!r} has no variant {var!r} (variants: {sorted(sk['variants'])}, or auto)")
        prof = sk["variants"][var]
        return var, prof, check_pick_reachability(prof, gen_target_rb, pcfg)
    order = [v for v in ("stand", "approach") if v in sk["variants"]] + \
            [v for v in sk["variants"] if v not in ("stand", "approach")]
    tried: list[str] = []
    out = None
    for v in order:
        prof = sk["variants"][v]
        r = check_pick_reachability(prof, gen_target_rb, pcfg)
        tried.append(v)
        out = (v, prof, r)
        if r.get("reachable", True):
            break
    out[2]["auto_tried"] = tried
    return out


def _two_point(is_reachable, t: np.ndarray, up: np.ndarray) -> dict[str, Any]:
    """Both the grasp point and the lift point must be reachable (standing pelvis); worst margin is reported."""
    r1 = is_reachable(t, "robot_base", "right")
    r2 = is_reachable(t + up, "robot_base", "right")
    bad = r1 if not r1.reachable else r2
    return {"reachable": bool(r1.reachable and r2.reachable), "reason": "ok" if r1.reachable and r2.reachable
            else bad.reason, "margin_m": float(min(r1.margin_m, r2.margin_m)),
            "failed_point": None if r1.reachable and r2.reachable else ("grasp" if not r1.reachable else "lift")}  # fmt: skip


def _ground(is_reachable, t: np.ndarray, rc: dict) -> dict[str, Any]:
    if t[2] < 0.0:
        return {"reachable": False, "reason": "below_floor", "margin_m": float(t[2])}
    n = int(rc["ground_stance_steps"])
    best: dict[str, Any] | None = None
    for pose in rc["ground_pelvis_poses"]:
        rot = _ry(float(pose["pitch_deg"]))
        for dx in np.linspace(*map(float, rc["ground_stance_dx_m"]), n):
            px = t[0] - dx
            if px < 0.0 or px > float(rc["ground_walk_max_m"]):
                continue
            for dy in np.linspace(*map(float, rc["ground_stance_dy_m"]), n):
                pel = np.array([px, t[1] - dy, float(pose["height_m"])])
                r = is_reachable(rot.T @ (t - pel), "pelvis", "right")
                if best is None or r.margin_m > best["margin_m"]:
                    best = {"reachable": bool(r.reachable), "reason": r.reason, "margin_m": float(r.margin_m),
                            "pelvis_pose": {"pos": pel.round(4).tolist(), "pitch_deg": float(pose["pitch_deg"])}}
                if r.reachable:
                    return best
    if best is None:
        return {"reachable": False, "reason": "out_of_reach", "margin_m": float("-inf"), "detail": "no stance within the walk range"}
    return best
