"""Subtask chain runner: fresh perception -> pre-checks -> motion from the CURRENT state -> execute -> post-checks,
per subtask, stopping at the first failed check. Backend-agnostic: the real G1 (``real.subtask_runner``) and the
simulator (``subtasks.sim_backend``) plug in a :class:`SubtaskBackend`; checks read a ``SensorSource``.

Never raises: an ``AHError`` from a backend (no IK, generation failed) or any exception ends the chain with a
structured ``failed`` entry. The result (:func:`run_chain`) is what the agent sees:

``{"ok", "skill_id", "object_id", "subtasks": [{"name", "motion", "ok", "info", "checks": [...]}],
"failed": {"subtask", "check", "message", "measured", "thresholds", "error_code"} | None, "guard": {...},
"check_accuracy": {"graded", "agree"}}``

Example (fake backend + fake sensors; the palm ends 4.7 cm off the pre-grasp point, so the chain stops there):
    >>> from agentic_humanoids.orchestrator.subtasks.config import load_subtask_config
    >>> from agentic_humanoids.orchestrator.subtasks.guard import RetryGuard
    >>> from agentic_humanoids.orchestrator.subtasks.sensors import FakeSensorSource
    >>> cfg = load_subtask_config()
    >>> class B:
    ...     def prepare(self, skill_id, object_id, options, sensors):
    ...         return {"object_id": object_id, "side": "right", "grasp_rel_w": [0, 0, 0], "pre_grasp_rel_w": [-0.08, 0, 0],
    ...                 "approach_w": [1, 0, 0], "reach_fn": lambda pel, pos: {"in_band": True, "reason": "ok", "object_rb": [0.3, -0.2, 0.1]}}
    ...     def run(self, spec, ctx, options): return {"motion": spec.motion}
    >>> s = FakeSensorSource({"camera": {"pos": [0.5, 0, 0.9]}, "imu": {"tilt_deg": 1.0}, "odometry": {"pelvis_w": [0, 0, 0.78]},
    ...                       "joint_encoders": {"palm_w": [0.397, 0.041, 0.9]}})
    >>> out = run_chain("pick_side_table", "cube", B(), s, cfg, guard=RetryGuard(cfg.limits))
    >>> out["ok"], out["failed"]["subtask"], out["failed"]["check"], [x["name"] for x in out["subtasks"]]
    (False, 'pre_grasp', 'pre_grasp', ['stance', 'approach', 'pre_grasp'])
    >>> out["failed"]["message"]
    'palm 4.1 cm left, 2.3 cm short, 0.0 cm high: 4.7 cm from the pre-grasp point (limit 3.0 cm)'
"""

from __future__ import annotations

import time
from typing import Any, Callable, Protocol

import numpy as np

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.orchestrator.subtasks.checks import CheckResult, run_check
from agentic_humanoids.orchestrator.subtasks.guard import Attempt, RetryGuard

__all__ = ["SubtaskBackend", "run_chain", "select_subtasks", "chain_summary"]


class SubtaskBackend(Protocol):
    """What a robot (real or simulated) provides to the chain.

    ``prepare`` returns the plan facts the checks and motions need (``side``, ``grasp_rel_w`` / ``pre_grasp_rel_w``:
    grasp / pre-grasp point minus the object centre, ``approach_w``, optional ``rot_target_w``, ``reach_fn``,
    ``container_id``, ``pcfg``); ``run`` generates the subtask's motion from the current measured state, executes it
    and returns facts for the UI (raises ``AHError`` when it cannot).

    Example:
        >>> SubtaskBackend.__name__
        'SubtaskBackend'
    """

    def prepare(self, skill_id: str, object_id: str, options: dict, sensors: Any) -> dict[str, Any]: ...

    def run(self, spec: Any, ctx: dict[str, Any], options: dict) -> dict[str, Any]: ...


def select_subtasks(cfg: Any, skill_id: str, options: dict) -> list[Any]:
    """The subtasks to run: all (default), one (``options["subtask"]``) or from one on (``options["from_subtask"]``).

    Example:
        >>> from agentic_humanoids.orchestrator.subtasks.config import load_subtask_config
        >>> [s.name for s in select_subtasks(load_subtask_config(), "pick_side_table", {"from_subtask": "close"})]
        ['close', 'lift']
    """
    subs = list(cfg.skills.get(skill_id, []))
    names = [s.name for s in subs]
    one, frm = options.get("subtask"), options.get("from_subtask")
    if one:
        if one not in names:
            raise ValueError(f"unknown subtask {one!r} for {skill_id} (known: {names})")
        return [subs[names.index(one)]]
    if frm:
        if frm not in names:
            raise ValueError(f"unknown subtask {frm!r} for {skill_id} (known: {names})")
        return subs[names.index(frm):]
    return subs


def _vec(v: Any) -> list[float] | None:
    return None if v is None else [float(x) for x in v]


def _attempt(skill_id: str, object_id: str, ctx: dict, sensors: Any, options: dict, start: str | None) -> Attempt:
    od = sensors.read("odometry")
    q = od.get("quat_wxyz")
    yaw = float(od.get("yaw_rad", 0.0)) if q is None else float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
    off = [float(options.get(k, 0.0)) / 100.0 for k in ("aim_dx_cm", "aim_dy_cm", "aim_dz_cm")]
    return Attempt(object_id, skill_id, start, _vec(ctx.get("object_w")) or [0.0, 0.0, 0.0], [float(x) for x in od["pelvis_w"][:2]], yaw,
                   ctx.get("side"), off, None if options.get("grasp_yaw_deg") is None else float(np.radians(options["grasp_yaw_deg"])))  # fmt: skip


def _emit(emit: Callable[..., Any] | None, kind: str, **fields: Any) -> None:
    if emit is None:
        return
    try:
        emit(kind, **fields)
    except Exception:  # noqa: BLE001 - UI events never break the chain
        pass


def _check_event(r: CheckResult, skill_id: str, object_id: str, request_id: str | None) -> dict[str, Any]:
    num = {k: v for k, v in r.measured.items() if isinstance(v, (int, float, str, bool, list)) or v is None}
    return {"name": f"check:{r.check_id}", "subject": object_id, "passed": bool(r.passed), "value": num, "thresholds": r.thresholds,
            "request_id": request_id, "subtask": r.subtask, "message": r.message, "sensors": r.sensors, "gt_passed": r.gt_passed}  # fmt: skip


def run_chain(skill_id: str, object_id: str, backend: Any, sensors: Any, cfg: Any, *, guard: RetryGuard, options: dict | None = None,
              gt_sensors: Any = None, emit: Callable[..., Any] | None = None, request_id: str | None = None) -> dict[str, Any]:  # fmt: skip
    """Run the configured subtasks of ``skill_id`` for ``object_id`` (see module docstring). Never raises.

    ``gt_sensors`` (simulation only) grades every check; ``emit(kind, **fields)`` gets one ``skill_stage`` per subtask
    (``running`` then ``ok`` / ``failed``, with ``subtask``) and one ``detector_status`` per check (``check:<id>``).

    Example: see the module docstring.
    """
    opts = dict(options or {})
    out: dict[str, Any] = {"ok": False, "skill_id": skill_id, "object_id": object_id, "subtasks": [], "failed": None, "guard": None,
                           "check_accuracy": {"graded": 0, "agree": 0}, "options": {k: v for k, v in opts.items() if np.isscalar(v)}}  # fmt: skip

    def fail(subtask: str, check: str | None, message: str, code: str, measured: dict | None = None, thresholds: dict | None = None,
             **extra: Any) -> dict[str, Any]:  # fmt: skip
        out["failed"] = {"subtask": subtask, "check": check, "message": message, "error_code": code, "measured": measured or {},
                         "thresholds": thresholds or {}, **extra}  # fmt: skip
        return out

    try:
        subs = select_subtasks(cfg, skill_id, opts)
    except ValueError as e:
        return fail("request", None, str(e), "INVALID_REQUEST", reason="unknown_subtask")
    if not subs:
        return fail("request", None, f"no subtask chain configured for {skill_id}", "INVALID_REQUEST", reason="no_chain")
    try:
        ctx = dict(backend.prepare(skill_id, object_id, opts, sensors))
        ctx.setdefault("object_id", object_id)
        cam = sensors.read("camera", object_id=ctx.get("perceive_id", object_id))
        ctx["object_w"] = ctx["target_w"] = _vec(cam.get("pos")) or _vec(ctx.get("object_w"))
        attempt = _attempt(skill_id, object_id, ctx, sensors, opts, opts.get("subtask") or opts.get("from_subtask"))
    except AHError as e:
        return fail("prepare", None, e.info.message, e.info.code.value, measured={k: v for k, v in (e.info.detail or {}).items() if np.isscalar(v)})
    except Exception as e:  # noqa: BLE001 - API boundary
        return fail("prepare", None, f"{type(e).__name__}: {e}", "INTERNAL")
    refusal = guard.admit(attempt)
    if refusal is not None:
        out["guard"] = refusal
        return fail("request", None, refusal["message"], refusal["code"], reason=refusal["reason"], escalate=refusal["escalate"])

    failed_key: tuple[str, str] | None = None
    for spec in subs:
        t0 = time.time()
        row: dict[str, Any] = {"name": spec.name, "motion": spec.motion, "ok": False, "info": {}, "checks": []}
        out["subtasks"].append(row)
        _emit(emit, "skill_stage", request_id=request_id, skill=skill_id, stage=spec.stage, status="running", subtask=spec.name,
              title=f"{spec.name} ({spec.motion})", summary=f"subtask {spec.name}: {spec.motion} motion from the current state")  # fmt: skip
        cam = sensors.read("camera", object_id=ctx.get("perceive_id", object_id))  # fresh perception for this subtask
        if cam.get("pos") is not None:
            ctx["object_w"] = _vec(cam["pos"])
        checks = [(cid, cfg.checks[cid]) for cid in spec.checks]
        stop: CheckResult | None = None
        for cid, cs in [c for c in checks if c[1].when == "pre"]:
            r = run_check(cid, cs, sensors, ctx, gt_sensors=gt_sensors, subtask=spec.name)
            row["checks"].append(r.to_dict())
            _emit(emit, "detector_status", **_check_event(r, skill_id, object_id, request_id))
            if not r.passed:
                stop = r
                break
        if stop is None:
            try:
                j = sensors.read("joint_encoders", side=ctx.get("side") or "right")
                ctx["palm_before_w"] = _vec(j.get("palm_w"))
                ctx["object_before_w"] = _vec(ctx.get("object_w"))
                row["info"] = backend.run(spec, ctx, opts) or {}
            except AHError as e:
                row["info"] = {"error": e.info.code.value, **{k: v for k, v in (e.info.detail or {}).items() if np.isscalar(v)}}
                _emit(emit, "skill_stage", request_id=request_id, skill=skill_id, stage=spec.stage, status="failed", subtask=spec.name,
                      title=f"{spec.name} ({spec.motion})", summary=e.info.message[:200], duration_s=round(time.time() - t0, 3))  # fmt: skip
                failed_key = (spec.name, "motion")
                fail(spec.name, None, e.info.message, e.info.code.value, measured=row["info"])
                break
            except Exception as e:  # noqa: BLE001 - API boundary
                failed_key = (spec.name, "motion")
                fail(spec.name, None, f"{type(e).__name__}: {e}", "INTERNAL")
                break
            for cid, cs in [c for c in checks if c[1].when == "post"]:
                r = run_check(cid, cs, sensors, ctx, gt_sensors=gt_sensors, subtask=spec.name)
                row["checks"].append(r.to_dict())
                _emit(emit, "detector_status", **_check_event(r, skill_id, object_id, request_id))
                if not r.passed:
                    stop = r
                    break
        for c in row["checks"]:
            if c["gt_passed"] is not None:
                out["check_accuracy"]["graded"] += 1
                out["check_accuracy"]["agree"] += int(bool(c["agree"]))
        row["ok"] = stop is None
        _emit(emit, "skill_stage", request_id=request_id, skill=skill_id, stage=spec.stage, status="ok" if stop is None else "failed",
              subtask=spec.name, title=f"{spec.name} ({spec.motion})",
              summary="checks passed" if stop is None else f"{stop.check_id}: {stop.message}"[:300],
              numbers={k: v for k, v in (row["info"] or {}).items() if np.isscalar(v)}, duration_s=round(time.time() - t0, 3))  # fmt: skip
        if stop is not None:
            failed_key = (spec.name, stop.check_id)
            fail(spec.name, stop.check_id, stop.message, cfg.checks[stop.check_id].error_code, measured=stop.measured, thresholds=stop.thresholds)
            break
    else:
        out["ok"] = True
    out["guard"] = guard.record(attempt, ok=out["ok"], failed=failed_key)
    if out["failed"] is not None:
        out["failed"]["escalate"] = bool(out["guard"]["escalate"])
    return out


def chain_summary(out: dict[str, Any]) -> dict[str, Any]:
    """Compact view for the agent's tool result: per subtask ok + each check's verdict and message.

    Example:
        >>> chain_summary({"ok": True, "subtasks": [{"name": "lift", "ok": True, "checks": [{"check_id": "lift", "passed": True,
        ...     "message": "object rose 6.0 cm"}]}], "failed": None, "guard": {"replans": 0}})["subtasks"]
        [{'name': 'lift', 'ok': True, 'checks': [{'check': 'lift', 'passed': True, 'message': 'object rose 6.0 cm'}]}]
    """
    return {"ok": out["ok"], "failed": out.get("failed"), "guard": out.get("guard"),
            "subtasks": [{"name": s["name"], "ok": s["ok"], "checks": [{"check": c["check_id"], "passed": c["passed"], "message": c["message"]}
                                                                         for c in s["checks"]]} for s in out.get("subtasks", [])]}  # fmt: skip
