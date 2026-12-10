"""Orchestrator side of the UI event stream (ticket M7): wiring an :class:`~agentic_humanoids.common.events.EventEmitter`
to a runtime, and turning API-2 results, perception calls and detector outputs into event fields.

* :func:`attach_events` puts the emitter in ``runtime.extra["events"]`` (and the pick runtime's), binds simulator
  time and the run video's frame counter, makes ``task_complete`` stop the run video first (so the ``video`` stop
  event precedes it), and optionally sets a :class:`~agentic_humanoids.common.events.StateSampler` on the sim
  (``sim.state_sampler``). One emitter per run: events after ``task_complete`` are refused;
* :func:`perceiver_info` names the perception backend and algorithm behind a perceiver (the agent never picks it);
* :func:`perception_fields` / :func:`skill_result_fields` / :func:`detector_events` build event payloads.

Example (kinematic pick fake, no GPU):
    >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
    >>> pcfg = load_pick_config(); sim = KinematicPickRuntime(pcfg, task_scene(pcfg, "t_sort_probe")); _ = sim.reset(0)
    >>> rt = PickRuntime.from_config(sim, pcfg=pcfg, walk=False)
    >>> em = attach_events(rt, EventEmitter(MemorySink(), "r1")); _ = sim.hold(0.1)
    >>> rt.extra["events"] is em, em.emit("user_message", text="hi").t_sim
    (True, 0.1)
"""

from __future__ import annotations

from typing import Any

from agentic_humanoids.common.events import EventEmitter, StateSampler

__all__ = ["attach_events", "perceiver_info", "perception_fields", "skill_result_fields", "detector_events",
           "DETECTOR_KEYS"]  # fmt: skip

#: ``ExecutionResult.provenance.extra`` key -> detector name in ``detector_status`` events
DETECTOR_KEYS = {"pick_detector": "pick", "container_detector": "container", "basket_detector": "basket", "detector": "button"}
_SCALAR = (bool, int, float, str, type(None))


def _sim_of(runtime: Any) -> Any:
    from agentic_humanoids.orchestrator.pick.execute import pick_runtime_of

    prt = pick_runtime_of(runtime)
    return prt.sim if prt is not None else getattr(runtime, "sim", None)


def attach_events(runtime: Any, emitter: EventEmitter, state_sampler: StateSampler | None = None, *,
                  stop_video_on_complete: bool = True) -> EventEmitter:  # fmt: skip
    """Wire ``emitter`` (and an optional ``state_sampler``) to an API-2 runtime; returns the emitter.

    ``runtime.extra["events"]`` (``OrchestratorRuntime`` / ``PickRuntime``, and the ``PickRuntime`` inside
    ``extra["pick"]``) holds the emitter; ``sim.ui_events`` too, so the run video reports start / stop. Simulator time
    is ``sim._step * sim.step_s``; the video frame is the sim's :meth:`video_frame_index` when it has one.

    ``stop_video_on_complete`` (default True): when the sim has ``stop_video``, it is called just before
    ``task_complete`` is written, so the video's stop event comes before it and ``task_complete`` stays last; a later
    ``stop_video()`` (e.g. in ``close()``) finds nothing recording and emits nothing. An episode that wants to pass
    ``stop_video(**extra)`` itself sets it to False and registers its own ``emitter.on_task_complete`` hook.

    Example: see the module docstring.
    """
    from agentic_humanoids.orchestrator.pick.execute import pick_runtime_of

    for rt in {id(r): r for r in (runtime, pick_runtime_of(runtime)) if r is not None}.values():
        if isinstance(getattr(rt, "extra", None), dict):
            rt.extra["events"] = emitter
    sim = _sim_of(runtime)
    if sim is not None:
        sim.ui_events = emitter
        if hasattr(sim, "_step") and hasattr(sim, "step_s"):
            emitter.bind(sim_time=lambda: sim._step * sim.step_s)
        if callable(getattr(sim, "video_frame_index", None)):
            emitter.bind(video_frame=sim.video_frame_index)
        if stop_video_on_complete and callable(getattr(sim, "stop_video", None)):
            emitter.on_task_complete(sim.stop_video)
        if state_sampler is not None:
            if state_sampler.video_frame is None and callable(getattr(sim, "video_frame_index", None)):
                state_sampler.video_frame = sim.video_frame_index
            sim.state_sampler = state_sampler
    return emitter


def perceiver_info(perceiver: Any) -> dict[str, str | None]:
    """``{backend, algorithm, perceiver}`` of a perceiver: the configured backend name (``gt``, ``oracle``,
    ``learned``, ...), its description (``tier``) and the class.

    Example:
        >>> from types import SimpleNamespace
        >>> class GTPickPerceiver:
        ...     tier = "gt (privileged simulator state)"
        >>> perceiver_info(GTPickPerceiver())
        {'backend': 'gt', 'algorithm': 'gt (privileged simulator state)', 'perceiver': 'GTPickPerceiver'}
        >>> perceiver_info(SimpleNamespace(backend="learned", tier="owlv2 + sam2 + depth"))["backend"]
        'learned'
    """
    b = getattr(perceiver, "backend", None)
    tier = getattr(perceiver, "tier", None)
    if isinstance(b, str):
        name = b
    elif b is not None:
        name = getattr(b, "name", None) or type(b).__name__
    else:
        name = str(tier).split(" ")[0] if tier else None
    return {"backend": name or type(perceiver).__name__, "algorithm": None if tier is None else str(tier),
            "perceiver": type(perceiver).__name__}  # fmt: skip


def perception_fields(perceiver: Any, scene: Any, source: str, duration_s: float | None = None) -> dict[str, Any]:
    """Fields of a ``perception_result`` event for a scene graph returned by ``perceiver``.

    Example:
        >>> from agentic_humanoids.agent.fake_sort import FakeSortExecutor
        >>> f = perception_fields(object(), FakeSortExecutor().perceive(), "perceive", 0.01)
        >>> f["backend"], f["n_objects"], f["objects"][0]
        ('object', 6, {'id': 'cube_red', 'class': 'cube', 'color': 'red', 'xyz': [0.45, 0.23, 0.8], 'reachable': True})
    """
    objs = [{"id": o.object_id, "class": o.class_name, "color": o.color_name, "xyz": [float(x) for x in o.centroid],
             "reachable": o.reachable} for o in getattr(scene, "objects", [])]  # fmt: skip
    return {**perceiver_info(perceiver), "source": source, "frame": getattr(scene, "frame", None),
            "duration_s": None if duration_s is None else round(max(0.0, float(duration_s)), 4), "objects": objs,
            "n_objects": len(objs)}  # fmt: skip


def skill_result_fields(res: Any, duration_s: float, executor: str | None = None) -> dict[str, Any]:
    """Fields of a ``skill_result`` event for an ``ExecutionResult`` (scalar metrics only). ``why``: ``executor`` (the
    API-2 path that ran, as recorded by ``execute_skill``), ``motion_source`` (where the clip came from),
    ``profiles`` (API-1 profile / variant, pick profile), ``files`` (motion clip, telemetry, run folder) and the
    ``condition``; keys without a value are left out. wave6: ``motion_text`` (the text DreamControl sampled the clip
    from, ``motion_text_source`` ``request`` = the agent's ``motion_prompt`` / ``skill`` = the catalogue text),
    ``motion_mode`` (the API-1 mode asked), ``motion_prompt`` (``{prompt, applied, reason}`` when the agent sent one),
    ``motion_fallback`` (what failed when the bank served after a live request) and ``generation_s``.

    Example:
        >>> from agentic_humanoids.schemas import ExecutionResult, Provenance
        >>> ex = {"failure_mode": "drop", "grasp_mode": "attach", "api1": {"source": "bank", "profile": "side_stand"}}
        >>> r = ExecutionResult(request_id="q1", skill_id="place", status="TASK_FAILED", metrics={"success": False},
        ...                     motion_path="runs/x/motion.npz", provenance=Provenance(skill_id="place", extra=ex))
        >>> f = skill_result_fields(r, 1.5, executor="pick"); f["status"], f["failure_mode"], f["metrics"]
        ('TASK_FAILED', 'drop', {'success': False})
        >>> f["why"]
        {'executor': 'pick', 'motion_source': 'bank', 'profiles': {'api1': 'side_stand'}, 'files': {'motion': 'runs/x/motion.npz'}}
        >>> ex = {"api1": {"source": "live", "requested_mode": "live", "text": "a person grabs the cup gently",
        ...                "prompt_source": "request", "generation_s": 41.2},
        ...       "motion_prompt": {"prompt": "a person grabs the cup gently", "applied": True, "reason": "live generation"}}
        >>> w = skill_result_fields(ExecutionResult(request_id="q2", skill_id="pick_side_table", status="SUCCEEDED",
        ...                         provenance=Provenance(skill_id="pick_side_table", extra=ex)), 60.0)["why"]
        >>> w["motion_source"], w["motion_text"], w["motion_text_source"], w["motion_prompt"]["applied"], w["generation_s"]
        ('live', 'a person grabs the cup gently', 'request', True, 41.2)
    """
    ex = res.provenance.extra or {}
    api1 = ex.get("api1") if isinstance(ex.get("api1"), dict) else {}
    profiles = {"api1": api1.get("profile"), "api1_variant": api1.get("variant"),
                "pick": ex.get("profile") if isinstance(ex.get("profile"), str) else None}  # fmt: skip
    files = {"motion": res.motion_path or api1.get("motion_path"), "telemetry": getattr(res, "telemetry_path", None),
             "run_dir": res.run_dir}  # fmt: skip
    why = {"executor": executor, "motion_source": api1.get("source") or ex.get("motion_source"),
           "profiles": {k: v for k, v in profiles.items() if v is not None} or None,
           "files": {k: str(v) for k, v in files.items() if v is not None} or None,
           "condition": ex.get("condition"), "motion_mode": api1.get("requested_mode"), "motion_text": api1.get("text"),
           "motion_text_source": api1.get("prompt_source"), "motion_prompt": ex.get("motion_prompt"),
           "motion_fallback": api1.get("fallback"), "generation_s": api1.get("generation_s")}  # fmt: skip
    return {"request_id": res.request_id, "skill": res.skill_id, "status": res.status.value,
            "error_code": None if res.error is None else res.error.code.value,
            "message": None if res.error is None else res.error.message, "failure_mode": ex.get("failure_mode"),
            "duration_s": round(max(0.0, float(duration_s)), 4),
            "metrics": {k: v for k, v in (res.metrics or {}).items() if isinstance(v, _SCALAR) and v is not None},
            "grasp_mode": ex.get("grasp_mode"), "why": {k: v for k, v in why.items() if v is not None}}  # fmt: skip


def _scalars(d: Any) -> dict[str, Any] | None:
    if not isinstance(d, dict):
        return None
    out = {k: v for k, v in d.items() if isinstance(v, _SCALAR) and v is not None}
    return out or None


def detector_events(res: Any, subject: str | None = None) -> list[dict[str, Any]]:
    """``detector_status`` payloads for the detector results an ``ExecutionResult`` carries (pick, container,
    button): ``passed`` = the detector's ``success``, ``value`` = its scalar readings, ``thresholds`` = the scalar
    thresholds it echoes (None when it echoes none).

    Example:
        >>> from agentic_humanoids.schemas import ExecutionResult, Provenance
        >>> ex = {"pick_detector": {"success": True, "max_lift_m": 0.11, "trace": [1, 2], "thresholds": {"lift_m": 0.05}}}
        >>> r = ExecutionResult(request_id="q1", skill_id="pick_side_table", status="SUCCEEDED",
        ...                     provenance=Provenance(skill_id="pick_side_table", extra=ex))
        >>> d = detector_events(r, "cube_red"); d[0]["value"], d[0]["thresholds"], d[0]["passed"]
        ({'max_lift_m': 0.11}, {'lift_m': 0.05}, True)
    """
    ex = res.provenance.extra or {}
    out = []
    for key, name in DETECTOR_KEYS.items():
        d = ex.get(key)
        if not isinstance(d, dict) or not d:
            continue
        ok = d.get("success")
        out.append({"name": name, "subject": subject, "passed": None if ok is None else bool(ok),
                    "value": {k: v for k, v in d.items() if k != "success" and isinstance(v, _SCALAR) and v is not None},
                    "request_id": res.request_id, "thresholds": _scalars(d.get("thresholds"))})  # fmt: skip
    return out
