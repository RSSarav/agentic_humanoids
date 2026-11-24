"""Adapter between the sweep's arm configs and the orchestrator's API-2 as built (``orchestrator.execute_skill``).

The orchestrator keeps the H1 switches in its runtime config, not in ``SkillRequest.options``: ``cfg.regrounding.pose_source``
(``gt`` | ``perception``; open loop forces ``nominal`` itself), ``cfg.regrounding.ik_postpass`` (bool), ``cfg.drift_warp.enabled``
and ``cfg.approach.enabled`` (walk-up). So per run the adapter (1) resets the simulator with the run's sim seed, (2) installs a
fresh copy of the base config with the arm's switches, and (3) places the button at the TRUE target itself (the orchestrator
would place it at the request target, which is the noisy one in E4) and asks API-2 not to move it (``place_button: False``).

After the call, :func:`true_target_ee` recomputes the EE error at API-2's contact step against the TRUE commanded contact
point (true button face + ``press.penetration_m`` along the press direction), from the simulator's step recorder; API-2's
own ``ee_err_world_mm_at_contact`` is measured against the request target, which is the noisy one in E4 (issue 095).

Every arm names its condition (``options["condition"]``; API-2 refuses a run whose effective label differs). API-2 (stream 1)
expresses ``motion_source`` fresh / cache / ik, ``selector: all`` (one ``candidate_index`` per run) and the perception
target / pelvis when the runtime carries the perception providers (``runtime: {perception_pose: true, target_perception:
true}`` -> :func:`make_orchestrator_runtime` builds ``orchestrator.live_perception.make_c3p_runtime``; run such jobs with
``isolate: bwrap``). Switches API-2 still cannot express are refused by :func:`unsupported_switches` (preflight), so no run
is ever mislabelled: ``target_source`` agent / llm_xyz, and perception sources without the providers.

Example:
    >>> from agentic_humanoids.eval.arms import load_arms
    >>> arms = load_arms()
    >>> unsupported_switches(arms["B"], {}), unsupported_switches(arms["G"], {}), unsupported_switches(arms["M"], {})
    ([], [], ['target_source=agent'])
    >>> rt = make_orchestrator_runtime({"fake": True, "domain_randomization": False, "seed": 0})
    >>> base = rt.cfg.model_copy(deep=True); configure_for_arm(rt, base, arms["A"])
    >>> rt.cfg.approach.enabled, rt.cfg.regrounding.ik_postpass, rt.cfg.drift_warp.enabled
    (True, True, False)
    >>> configure_for_arm(rt, base, arms["I"]); rt.cfg.approach.enabled, rt.cfg.regrounding.ik_postpass
    (False, False)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["make_orchestrator_runtime", "unsupported_switches", "configure_for_arm", "place_true_button", "true_button_pose",
           "true_target_ee", "ee_error_vs_target"]


def make_orchestrator_runtime(cfg: dict[str, Any]) -> Any:
    """``OrchestratorRuntime.from_config`` with the DR condition, or the orchestrator's kinematic fake (``fake: true``, CPU).

    Keys: ``domain_randomization``, ``seed``, ``fake``, ``fake_kwargs`` (e.g. ``drift_per_s``), ``tracker_overrides``,
    ``perception_pose`` / ``target_perception`` (GPU: ``orchestrator.live_perception.make_c3p_runtime`` with
    ``perception_backend`` (default ``oracle``): RTX torso camera + perception's pelvis estimator / target perceiver; needs
    ``AH_ISOLATE=bwrap``, i.e. sweep ``isolate: bwrap``).

    Example:
        >>> make_orchestrator_runtime({"fake": True, "fake_kwargs": {"drift_per_s": [0.01, 0.0, 0.0]}}).sim.__class__.__name__
        'KinematicRuntime'
    """
    if cfg.get("fake"):
        from agentic_humanoids.orchestrator.fakes import make_fake_runtime

        kw = dict(cfg.get("fake_kwargs") or {})
        if "drift_per_s" in kw:
            kw["drift_per_s"] = tuple(kw["drift_per_s"])
        return make_fake_runtime(**kw)
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime

    over = {"domain_randomization": bool(cfg.get("domain_randomization", True)), "push_events": False, "seed": int(cfg.get("seed", 0)),
            **(cfg.get("tracker_overrides") or {})}  # fmt: skip
    if cfg.get("perception_pose") or cfg.get("target_perception"):
        from agentic_humanoids.orchestrator.live_perception import make_c3p_runtime

        orch, _pcfg = make_c3p_runtime(backend=str(cfg.get("perception_backend", "oracle")), tracker_overrides=over,
                                       target_perception=bool(cfg.get("target_perception")))  # fmt: skip
        return orch
    return OrchestratorRuntime.from_config(tracker_overrides=over, runs_dir=None)


def unsupported_switches(arm, runtime_cfg: dict[str, Any]) -> list[str]:
    """Arm switches API-2 has no way to apply with this runtime (the run is refused instead of silently mislabelled).

    Example:
        >>> from agentic_humanoids.eval.arms import load_arms
        >>> unsupported_switches(load_arms()["D"], {}), unsupported_switches(load_arms()["D"], {"perception_pose": True})
        (['pose_source=perception'], [])
        >>> unsupported_switches(load_arms()["L"], {}), unsupported_switches(load_arms()["L"], {"target_perception": True})
        (['target_source=perception'], [])
    """
    bad = []
    if arm.target_source == "perception" and not runtime_cfg.get("target_perception"):
        bad.append("target_source=perception")
    elif arm.target_source not in ("gt", "manual", "perception"):
        bad.append(f"target_source={arm.target_source}")
    if arm.pose_source == "perception" and not runtime_cfg.get("perception_pose"):
        bad.append("pose_source=perception")
    return bad


def configure_for_arm(runtime: Any, base_cfg: Any, arm) -> None:
    """Install a deep copy of ``base_cfg`` carrying the arm's switches into ``runtime.cfg``.

    Example:
        >>> from agentic_humanoids.eval.arms import load_arms
        >>> rt = make_orchestrator_runtime({"fake": True}); b = rt.cfg.model_copy(deep=True)
        >>> configure_for_arm(rt, b, load_arms()["C"]); rt.cfg.drift_warp.enabled, rt.cfg.approach.enabled
        (True, True)
    """
    cfg = base_cfg.model_copy(deep=True)
    cfg.regrounding.pose_source = "perception" if arm.pose_source == "perception" else "gt"
    cfg.regrounding.ik_postpass = arm.ik_postpass != "off"
    cfg.drift_warp.enabled = arm.execution_mode == "drift_warp"
    cfg.approach.enabled = arm.variant == "walk_up"
    runtime.cfg = cfg


def true_button_pose(runtime: Any, true_target_rb: list[float], spawn_pose: dict[str, Any] | None = None) -> dict[str, Any]:
    """Where the button face is when the target is ``true_target_rb`` (``robot_base`` of the spawn pose), with the
    orchestrator's own target resolution; nothing is placed.

    Example:
        >>> rt = make_orchestrator_runtime({"fake": True}); _ = rt.sim.reset(0)
        >>> true_button_pose(rt, [0.3, -0.2, 1.0])
        {'button_face_world': [0.3, -0.2, 1.0], 'button_yaw': 0.0}
    """
    from agentic_humanoids.orchestrator.execute_skill import resolve_target
    from agentic_humanoids.orchestrator.geometry import yaw_of_dir
    from agentic_humanoids.schemas.api import PoseModel, SkillRequest, TargetSpec

    pose = PoseModel(**(spawn_pose or {"pos": [0.0, 0.0, 0.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}))
    req = SkillRequest(skill_id="press_button_stand", target=TargetSpec(position=list(true_target_rb), frame="robot_base", frame_pose_world=pose))
    face, d = resolve_target(req, runtime.sim.pelvis_pose())
    yaw = float(yaw_of_dir(d))
    return {"button_face_world": [round(float(x), 6) for x in face], "button_yaw": round(yaw, 6) + 0.0}


def place_true_button(runtime: Any, true_target_rb: list[float], spawn_pose: dict[str, Any] | None = None) -> dict[str, Any]:
    """Place the button at the true target with the orchestrator's own target resolution (so un-noised runs match exactly).

    Example:
        >>> rt = make_orchestrator_runtime({"fake": True}); _ = rt.sim.reset(0)
        >>> place_true_button(rt, [0.3, -0.2, 1.0])["button_face_world"]
        [0.3, -0.2, 1.0]
    """
    b = true_button_pose(runtime, true_target_rb, spawn_pose)
    runtime.sim.place_button(np.asarray(b["button_face_world"], dtype=np.float64), b["button_yaw"])
    return b


def ee_error_vs_target(tip_world, target_world, press_dir) -> dict[str, float]:
    """Hand-tip error vs a contact point: total, along the press direction (+ = past it) and lateral, in mm.

    Example:
        >>> ee_error_vs_target([0.32, -0.2, 1.03], [0.3175, -0.2, 1.0], [1, 0, 0])
        {'ee_err_mm': 30.1, 'depth_err_mm': 2.5, 'lateral_err_mm': 30.0}
    """
    e = np.asarray(tip_world, dtype=np.float64) - np.asarray(target_world, dtype=np.float64)
    d = np.asarray(press_dir, dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    dep = float(e @ d)
    return {"ee_err_mm": round(1000.0 * float(np.linalg.norm(e)), 2), "depth_err_mm": round(1000.0 * dep, 2) + 0.0,
            "lateral_err_mm": round(1000.0 * float(np.linalg.norm(e - dep * d)), 2)}  # fmt: skip


def _side(run_dir: Any, arr: dict, k: int, metrics: dict, request_contact: np.ndarray | None) -> str | None:
    plan = Path(run_dir) / "plan.json" if run_dir is not None else None
    if plan is not None and plan.exists():
        try:
            side = json.loads(plan.read_text()).get("side")
            if side in ("left", "right"):
                return side
        except (OSError, ValueError):
            pass
    api = metrics.get("ee_err_world_mm_at_contact")
    if api is None or request_contact is None:
        return None
    errs = [1000.0 * float(np.linalg.norm(np.asarray(arr["hand_tip"][k, i], dtype=np.float64) - request_contact)) for i in (0, 1)]
    return ("left", "right")[int(np.argmin([abs(x - float(api)) for x in errs]))]


def true_target_ee(runtime: Any, result: dict[str, Any], button: dict[str, Any], run_dir: Any = None) -> dict[str, Any]:
    """EE error at API-2's contact step against the TRUE commanded contact point (095), from ``runtime.sim.recorder``.

    ``button`` = :func:`true_button_pose` output. The hand is the plan's side (``<run_dir>/plan.json``), else the hand whose
    error reproduces API-2's own value. Returns ``{ee_err_mm, depth_err_mm, lateral_err_mm, contact_step, side,
    target_world}`` or ``{ee_err_mm: None, reason}``.

    Example:
        >>> rt = make_orchestrator_runtime({"fake": True}); _ = rt.sim.reset(0)
        >>> true_target_ee(rt, {"metrics": {}}, {"button_face_world": [0.3, 0, 1], "button_yaw": 0.0})["reason"]
        'API-2 reported no contact step'
    """
    m = dict(result.get("metrics") or {})
    k = m.get("contact_step")
    if k is None:
        return {"ee_err_mm": None, "reason": "API-2 reported no contact step"}
    try:
        arr = runtime.sim.recorder.arrays()
    except Exception as e:  # noqa: BLE001 - a runtime without a recorder: fall back to API-2's value
        return {"ee_err_mm": None, "reason": f"no step recorder: {type(e).__name__}"}
    if not arr or "hand_tip" not in arr or not len(arr["hand_tip"]):
        return {"ee_err_mm": None, "reason": "recorder has no hand_tip"}
    k = int(np.clip(int(k), 0, len(arr["hand_tip"]) - 1))
    yaw = float(button["button_yaw"])
    d = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    pen = float(getattr(getattr(getattr(runtime, "cfg", None), "press", None), "penetration_m", 0.0175))
    tw = np.asarray(button["button_face_world"], dtype=np.float64) + pen * d
    req_tw = None
    try:
        req_tw = np.asarray(json.loads((Path(run_dir) / "plan.json").read_text())["target_world"], dtype=np.float64)
    except (OSError, ValueError, KeyError, TypeError):
        req_tw = None
    side = _side(run_dir, arr, k, m, req_tw)
    if side is None:
        return {"ee_err_mm": None, "reason": "hand side unknown (no plan.json and no API-2 EE value)"}
    tip = np.asarray(arr["hand_tip"][k, 1 if side == "right" else 0], dtype=np.float64)
    return {**ee_error_vs_target(tip, tw, d), "contact_step": k, "side": side, "target_world": [round(float(x), 6) for x in tw],
            "tip_world": [round(float(x), 6) for x in tip]}  # fmt: skip
