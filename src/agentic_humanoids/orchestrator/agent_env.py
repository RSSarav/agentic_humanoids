"""``SkillToolEnv``: the agent loop's ``ToolEnv`` backed by API-2 on a (simulated) pick runtime.

The closed tool loop (:class:`~agentic_humanoids.agent.loop.AgentLoop`) talks to a ``ToolEnv``: ``perceive()``,
``get_state()`` and ``run_skill(skill_id, object_id, arguments)``. ``FakeSortExecutor`` is the pure-Python one; this
is the one that drives the robot: every skill call becomes one ``execute_skill(SkillRequest, runtime)`` on the same
runtime without a reset, so a held object carries over from ``pick_side_table`` through ``rotate_wrist`` to ``place``.

* object skills (``pick_side_table``, ``place``): ``SkillRequest(skill_id, object_id, target={"position": <world
  position of the object id>, "frame": "world"})``; the id is the one the model named (never rewritten), the position
  comes from the simulator's object poses (privileged ground truth) or the scene spec (containers);
* object-less argument skills (``rotate_wrist``): ``SkillRequest(skill_id, options=arguments)`` with the model's
  semantic arguments verbatim (side / axis / angle_deg or target_deg; the tool schema already bounded them).

The ``ToolResult`` is ``ok`` only when the API-2 status is ``SUCCEEDED``; ``error_code`` / ``message`` come from the
``ExecutionResult`` error (or its ``failure_mode``), ``data["error_detail"]`` = the error's scalar ``detail`` entries (a
failed pick: ``reason`` no_attach / dropped / released / lift_short, ``failed_phase``, hand, object x / y in the robot frame,
``palm_obj_min_mm``, the attach thresholds, refused attach steps, ``align_frac``, drift, lift: see
``orchestrator.pick.failure``; a place ``out_of_reach``: ``err_xy_mm``, ``still_holding``), ``data`` carries ``state`` (``holding``, ``placed`` and the current
wrist joint angles ``wrist_deg``), the skill's compact metrics and, for ``rotate_wrist``, ``wrist`` (start, reached,
requested and limit angles: the model can choose a smaller angle near a limit). Pick / place / held-object rotate results
disclose ``grasp_mode`` (attachment grasp). Every call is kept in :attr:`SkillToolEnv.calls` (request, status, metrics).
Never raises for a failed skill.

UI events (M7): with an emitter (``events=`` or the runtime's ``extra["events"]``), :meth:`SkillToolEnv.perceive` emits
``perception_result`` (backend and algorithm from :func:`~agentic_humanoids.orchestrator.events.perceiver_info`, the
objects found, the duration) and every skill call emits API-2's ``skill_start`` / ``detector_status`` /
``skill_result`` (inside the agent's tool call, so they carry its ``call_id``).

Example (kinematic pick fake, no GPU; the rotation needs no motion bank):
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
    >>> pcfg = load_pick_config()
    >>> sim = KinematicPickRuntime(pcfg, task_scene(pcfg, "t_sort_probe", layout=0)); _ = sim.reset(0, (-0.5, 0.0, 0.0))
    >>> env = SkillToolEnv(PickRuntime.from_config(sim, pcfg=pcfg, walk=False))
    >>> sorted(o.object_id for o in env.perceive().objects)
    ['basket', 'cube_blue', 'cube_green', 'cube_red']
    >>> r = env.run_skill("rotate_wrist", None, {"side": "right", "axis": "roll", "angle_deg": 90})
    >>> r.ok, r.data["wrist"]["measured_final_deg"], r.data["state"]["wrist_deg"]["right_roll"]
    (True, 90.0, 90.0)
    >>> r = env.run_skill("rotate_wrist", None, {"side": "right", "axis": "roll", "angle_deg": 90})
    >>> r.ok, r.error_code, r.data["wrist"]["limits_deg"]
    (False, 'TARGET_UNREACHABLE', [-111.0, 111.0])
    >>> env.grasp_mode is None
    True
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.agent.loop import ToolResult
from agentic_humanoids.common.errors import AHError
from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus, SkillRequest

__all__ = ["SkillToolEnv", "WRIST_RESULT_KEYS", "wrist_angles_deg"]

#: rotate_wrist metrics the model sees in ``data["wrist"]``
WRIST_RESULT_KEYS = ("start_deg", "requested_target_deg", "commanded_target_deg", "measured_final_deg", "achieved_delta_deg",
                     "requested_error_deg", "clamped", "fell", "still_attached")  # fmt: skip
#: what the model sees of a skill result: measured values only (release_from_centre_mm is the FK plan, so it is not shown).
#: Metrics are numeric; the string facts (``hand``, ``container_reason``) come from provenance.extra (:func:`_facts`).
_METRIC_KEYS = ("success", "fell", "released", "still_holding", "lift_m", "release_measured_from_centre_mm",
                "release_clearance_above_rim_m", "final_obj_in_aabb",
                "shift_measured_dx_m", "shift_measured_dy_m", "shift_measured_yaw_deg")  # fmt: skip


def _facts(extra: dict[str, Any]) -> dict[str, Any]:
    """String facts of a skill result the model sees: the hand used, the container detector's verdict.

    Example:
        >>> _facts({"hand": "left", "container_detector": {"reason": "inside"}, "other": 1})
        {'hand': 'left', 'container_reason': 'inside'}
    """
    out = {"hand": extra.get("hand"), "container_reason": (extra.get("container_detector") or {}).get("reason")}
    return {k: v for k, v in out.items() if v is not None}


def wrist_angles_deg(q: Any) -> dict[str, float]:
    """``{"<side>_<axis>": deg}`` of the six G1 wrist joints from a 29-DoF joint vector (rad, MuJoCo order).

    Example:
        >>> q = np.zeros(29); q[26] = math.pi / 2
        >>> wrist_angles_deg(q)["right_roll"], len(wrist_angles_deg(q))
        (90.0, 6)
    """
    from agentic_humanoids.orchestrator.wrist import AXES, SIDES, wrist_joint_index

    q = np.asarray(q, dtype=np.float64)
    return {f"{s}_{a}": round(math.degrees(float(q[wrist_joint_index(s, a)])), 1) for s in SIDES for a in AXES}


class SkillToolEnv:
    """``ToolEnv`` over API-2 ``execute_skill`` on a ``PickRuntime`` / ``OrchestratorRuntime`` (see module docstring).

    Args:
        runtime: API-2 runtime (a ``PickRuntime``, or an ``OrchestratorRuntime`` with ``extra["pick"]``).
        perceiver: object with ``perceive() -> SceneGraph`` (default: ``GTPickPerceiver`` on the runtime's sim).
        run_dir: optional folder; call ``k`` writes its API-2 run under ``<run_dir>/call<k>_<skill_id>``.
        seed: ``SkillRequest.seed`` of every call.
        on_call: optional ``on_call(phase, info)`` hook, ``phase`` = ``start`` | ``end`` (e.g. a video label).
        events: optional UI :class:`~agentic_humanoids.common.events.EventEmitter`; it is attached to the runtime
            (``orchestrator.events.attach_events``). Default: the runtime's own emitter, if any.
        target_yaw: P1, with a camera perceiver: pass the perceived box yaw to pick skills (``target_yaw_rad``).
        vlm: P1 ``inspect`` model, ``vlm(png_bytes, question) -> {"answer", "reason", "model"}`` (None: no inspect tool).
        artifacts_dir: wave6 run folder for perception artifacts (``<dir>/perception/...``; paths in records and events
            are relative to it). None: no artifacts, no ``perception_trace`` / ``completion_check`` events.
        hide_sim_container_verdict: wave6 camera sort: leave the simulator container detector's verdict
            (``container_reason``, ``metrics.final_obj_in_aabb``) out of what the model sees of a place; the camera
            check (``camera_check``) is shown instead.

    Camera perceivers (P1; they have ``world_target(object_id)``, e.g. ``SortCameraPerceiver``): an object skill's target
    is the *perceived* world position from the last perception; an object the camera did not perceive fails with
    ``PERCEPTION_FAILED`` (never a simulator fallback), except the perceiver's ``fixture_classes`` (layout fixtures).

    Example:
        >>> SkillToolEnv.__name__, SkillToolEnv.emits_perception
        ('SkillToolEnv', True)
    """

    #: :meth:`perceive` emits its own ``perception_result`` (the agent loop does not emit a second one)
    emits_perception = True

    def __init__(self, runtime: Any, perceiver: Any = None, *, run_dir: str | Path | None = None, seed: int = 0,
                 on_call: Any = None, events: Any = None, target_yaw: bool = False, vlm: Any = None,
                 artifacts_dir: str | Path | None = None, hide_sim_container_verdict: bool = False) -> None:  # fmt: skip
        from agentic_humanoids.orchestrator.pick.execute import pick_runtime_of
        from agentic_humanoids.orchestrator.pick.instruction import GTPickPerceiver

        self.runtime = runtime
        prt = pick_runtime_of(runtime)
        self.sim = prt.sim if prt is not None else getattr(runtime, "sim", runtime)
        self.perceiver = perceiver if perceiver is not None else GTPickPerceiver(self.sim)
        self.run_dir = None if run_dir is None else Path(run_dir)
        self.seed = int(seed)
        self.on_call = on_call
        self.placed: dict[str, str] = {}
        self.calls: list[dict[str, Any]] = []
        self.target_yaw, self.vlm = bool(target_yaw), vlm
        self.last_scene: Any = None
        self.perception_calls: list[dict[str, Any]] = []
        self.artifacts_dir = None if artifacts_dir is None else Path(artifacts_dir)
        self.hide_sim_container_verdict = bool(hide_sim_container_verdict)
        self.perception_traces: list[dict[str, Any]] = []
        self.completion_checks: list[dict[str, Any]] = []
        if events is not None:
            from agentic_humanoids.orchestrator.events import attach_events

            attach_events(runtime, events)

    @property
    def events(self) -> Any:
        """The runtime's UI event emitter (None = no events).

        Example: see :meth:`perceive`.
        """
        from agentic_humanoids.common.events import emitter_of

        return emitter_of(self.runtime)

    @property
    def grasp_mode(self) -> str | None:
        """Grasp disclosure of the latest call that reported one (pick / place / held-object rotation), else None.

        Example: see the module docstring (``env.grasp_mode`` is None after the two wrist rotations of an empty hand).
        """
        return next((c["grasp_mode"] for c in reversed(self.calls) if c.get("grasp_mode")), None)

    def perception_info(self) -> dict[str, str | None]:
        """Backend / algorithm / class of the perceiver (``orchestrator.events.perceiver_info``).

        Example (``self.perceiver`` = ``GTPickPerceiver``): ``{"backend": "gt", "algorithm": "gt (privileged
        simulator state)", "perceiver": "GTPickPerceiver"}``.
        """
        from agentic_humanoids.orchestrator.events import perceiver_info

        return perceiver_info(self.perceiver)

    # --- ToolEnv -----------------------------------------------------------------------------------------------
    def perceive(self) -> Any:
        """Scene graph from the perceiver (the agent never chooses the backend); emits ``perception_result``.

        Example (kinematic pick fake, events in memory):
            >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.execute import PickRuntime
            >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> pcfg = load_pick_config(); sim = KinematicPickRuntime(pcfg, task_scene(pcfg, "t_sort_probe")); _ = sim.reset(0)
            >>> env = SkillToolEnv(PickRuntime.from_config(sim, pcfg=pcfg, walk=False), events=EventEmitter(MemorySink(), "r"))
            >>> _ = env.perceive(); e = env.events.sink.events[-1]
            >>> e.kind, e.backend, e.perceiver, e.n_objects
            ('perception_result', 'gt', 'GTPickPerceiver', 4)
        """
        import time

        t0 = time.time()
        scene = self.perceiver.perceive()
        self.last_scene = scene
        dt = time.time() - t0
        rec = self._trace("perceive")
        em = self.events
        if em is not None:
            from agentic_humanoids.orchestrator.events import perception_fields

            f = perception_fields(self.perceiver, scene, "perceive", dt)
            if rec is not None:
                f["image"] = rec["files"].get("overlay")
            em.emit("perception_result", **f)
            if rec is not None:
                from agentic_humanoids.orchestrator.perception_loop import trace_event_fields

                em.emit("perception_trace", **trace_event_fields(rec, len(self.perception_traces) - 1))
        return scene

    def _trace(self, source: str) -> dict[str, Any] | None:
        """wave6: write the trace of the camera perceiver's last frame (``perception_loop.trace_perceive``)."""
        if self.artifacts_dir is None:
            return None
        from agentic_humanoids.orchestrator.perception_loop import trace_perceive

        k = len(self.perception_traces)
        rec = trace_perceive(self.perceiver, self.artifacts_dir / "perception" / f"{source}{k:02d}", self.artifacts_dir,
                             source=source, info=self.perception_info())  # fmt: skip
        if rec is not None:
            self.perception_traces.append(rec)
        return rec

    def get_state(self) -> dict[str, Any]:
        """``{"holding": id | None, "placed": {object: container}, "wrist_deg": {"<side>_<axis>": deg}}``.

        Example: see the module docstring (``r.data["state"]``).
        """
        held = self.sim.attached() if hasattr(self.sim, "attached") else None
        return {"holding": held, "placed": dict(self.placed), "wrist_deg": wrist_angles_deg(self.sim.robot_state()["q"])}

    def run_skill(self, skill_id: str, object_id: str | None, arguments: dict[str, Any] | None = None) -> ToolResult:
        """One API-2 call; ``ok`` iff ``SUCCEEDED``.

        Example: see the module docstring.
        """
        from agentic_humanoids.orchestrator.execute_skill import execute_skill

        k = len(self.calls)
        rid = f"call{k}_{skill_id}"
        target_source = None
        if object_id is None:
            req = SkillRequest(skill_id=skill_id, options=dict(arguments or {}), seed=self.seed, request_id=rid)
        else:
            pos, yaw, src = self._target(object_id)
            if pos is None:
                code = "PERCEPTION_FAILED" if src == "not_perceived" else "INVALID_REQUEST"
                msg = (f"{object_id!r} was not perceived by the camera: call perceive() or locate() first"
                       if src == "not_perceived" else f"{object_id!r} is not in the scene")  # fmt: skip
                return ToolResult(ok=False, error_code=code, message=msg, data={"state": self.get_state()})
            opts = dict(arguments or {})
            if yaw is not None and self.target_yaw and skill_id.startswith("pick"):
                opts["target_yaw_rad"] = yaw
            req = SkillRequest(skill_id=skill_id, object_id=object_id, seed=self.seed, request_id=rid,
                               target={"position": pos, "frame": "world"}, options=opts)  # fmt: skip
            target_source = src
        held_before = self.get_state()["holding"]
        info = {"k": k, "skill_id": skill_id, "object_id": object_id, "arguments": dict(arguments or {})}
        if self.on_call is not None:
            self.on_call("start", info)
        res = execute_skill(req, self.runtime, run_dir=None if self.run_dir is None else self.run_dir / rid)
        ok = res.status == ExecutionStatus.SUCCEEDED
        if ok and skill_id == "place" and held_before is not None:
            self.placed[held_before] = object_id or ""
        out = self._tool_result(res, ok)
        if skill_id == "place" and held_before is not None and self.get_state()["holding"] is None and object_id is not None \
                and "verify_placed" in self.perception_tool_names() and self.perceiver.pcfg.tools.verify_placed.after_place:
            chk = self._check(held_before, object_id, "after_place")  # wave6: camera check after the object left the hand
            if chk is not None:
                from agentic_humanoids.orchestrator.perception_loop import model_view_of_check

                out.data["camera_check"] = model_view_of_check(chk)
        self.calls.append({**info, "status": res.status.value, "error": None if res.error is None else res.error.code.value,
                           "error_reason": None if res.error is None else (res.error.detail or {}).get("reason"),
                           "failure_mode": (res.provenance.extra or {}).get("failure_mode"), "ok": ok,
                           "metrics": dict(res.metrics),
                           "grasp_mode": (res.provenance.extra or {}).get("grasp_mode"), "target_source": target_source,
                           "target_error_mm": (res.provenance.extra or {}).get("target_error_mm"),
                           **_facts(res.provenance.extra or {})})  # fmt: skip
        if self.on_call is not None:
            self.on_call("end", {**info, "ok": ok, "status": res.status.value, "message": out.message})
        return out

    # --- P1 perception tools -------------------------------------------------------------------------------------
    def perception_tool_names(self) -> list[str]:
        """Perception tools this environment can serve: ``locate`` with a camera perceiver (``fresh_frame``), ``inspect``
        when a VLM is also set, ``verify_placed`` when the perceiver has the workspace camera (wave6). The gt perceiver
        has no camera, so none.

        Example:
            >>> class Cam:
            ...     def fresh_frame(self): return None
            >>> e = SkillToolEnv.__new__(SkillToolEnv); e.perceiver, e.vlm = object(), None
            >>> e.perception_tool_names()
            []
            >>> e.perceiver, e.vlm = Cam(), (lambda png, q: {}); e.perception_tool_names()
            ['locate', 'inspect']
        """
        if not callable(getattr(self.perceiver, "fresh_frame", None)):
            return []
        ws = ["verify_placed"] if getattr(self.perceiver, "has_workspace_camera", False) else []
        return ["locate"] + (["inspect"] if self.vlm is not None else []) + ws

    def locate(self, phrase: str) -> ToolResult:
        """``locate(phrase)``: a fresh camera frame -> configured grounder -> mask + sensor depth -> 3D point
        (:func:`agentic_humanoids.perception.tools.locate`); a found object joins the perceiver's targets
        (``add_located``) and the scene graph (``data["scene_object"]``).

        Example: GPU only (camera); see ``tests/unit/test_perception_tools.py`` for the CPU path with a fake perceiver.
        """
        import time

        from agentic_humanoids.perception.tools import locate

        if "locate" not in self.perception_tool_names():
            return ToolResult(ok=False, error_code="INVALID_REQUEST", message="locate needs a camera perceiver")
        t0 = time.time()
        frame = self.perceiver.fresh_frame()
        known = {}
        for o in (self.last_scene.objects if self.last_scene is not None else []):
            wt = self.perceiver.world_target(o.object_id)
            if wt is not None:
                known[o.object_id] = {"class_name": o.class_name, "position_w": wt["pos"]}
        taken = {o.object_id for o in (self.last_scene.objects if self.last_scene is not None else [])}
        r = locate(frame, phrase, self.perceiver.pcfg, known=known, taken=taken)
        rec = {"tool": "locate", "phrase": phrase, **{k: v for k, v in r.items() if not k.startswith("_")},
               "wall_s": round(time.time() - t0, 2)}  # fmt: skip
        gt = {o["object_id"]: o["pos_w"] for o in ((frame.extra or {}).get("sim_gt") or {}).get("objects", [])}
        if r.get("position_w") is not None and gt:  # evaluation only (never shown to the model): error vs the nearest truth
            d = {k: float(np.linalg.norm(np.asarray(v) - np.asarray(r["position_w"]))) for k, v in gt.items()}
            near = min(d, key=d.get)
            rec["eval_nearest_gt"], rec["eval_err_mm"] = near, round(1000 * d[near], 1)
        self.perception_calls.append(rec)
        if r["status"] != "ok":
            return ToolResult(ok=False, error_code="PERCEPTION_FAILED", message=f"{phrase!r}: {r['status']}",
                              data={"status": r["status"], "confidence": r.get("confidence")})  # fmt: skip
        from agentic_humanoids.perception.scene_graph import build_scene_graph
        from agentic_humanoids.perception.localize import TargetEstimate

        g = build_scene_graph([TargetEstimate(r["object_id"], r["class_name"], np.asarray(r["position_w"]), None, r["color_name"],
                                              extents=np.zeros(3))], frame.robot.pelvis_w, frame.obs.stamp_s, reachability=False)  # fmt: skip
        from agentic_humanoids.orchestrator.pick.instruction import pick_reachable

        so = g.objects[0].model_copy(update={"reachable": pick_reachable(g.objects[0].centroid)})
        if not r.get("merged") and callable(getattr(self.perceiver, "add_located", None)):
            self.perceiver.add_located(r["object_id"], r["position_w"], so, source=f"locate:{r['grounder']}")
        view = {"object_id": so.object_id, "class": so.class_name, "color": so.color_name, "centroid": list(so.centroid),
                "reachable": so.reachable, "confidence": r["confidence"], "already_known": bool(r.get("merged"))}  # fmt: skip
        return ToolResult(ok=True, message=f"located {so.object_id}", data={"object": view,
                                                                              "scene_object": so.model_dump(mode="json", by_alias=True)})

    def inspect(self, object_id: str, question: str) -> ToolResult:
        """``inspect(object_id, question)``: the VLM answers yes / no / unsure about a crop of a fresh camera frame around
        the object (perceived position; a layout fixture's position) - no coordinates come back.

        Example: GPU + VLM only; see ``tests/unit/test_perception_tools.py`` for the CPU path with fakes.
        """
        import time

        from agentic_humanoids.perception.tools import inspect

        if "inspect" not in self.perception_tool_names():
            return ToolResult(ok=False, error_code="INVALID_REQUEST", message="inspect needs a camera perceiver and a VLM")
        t0 = time.time()
        pos, _, _ = self._target(object_id)
        frame = self.perceiver.fresh_frame()
        try:
            r = inspect(frame, question, pos, self.perceiver.pcfg, vlm=self.vlm)
        except AHError as e:
            return ToolResult(ok=False, error_code=e.info.code.value, message=e.info.message[:300])
        png = r.pop("_png", None)
        if png is not None and self.run_dir is not None:
            d = self.run_dir / "inspect"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"inspect{len(self.perception_calls)}.png").write_bytes(png)
        self.perception_calls.append({"tool": "inspect", "object_id": object_id, "question": question, **r,
                                      "wall_s": round(time.time() - t0, 2)})  # fmt: skip
        return ToolResult(ok=True, message=f"{r['answer']}: {r['reason']}"[:300],
                          data={"answer": r["answer"], "reason": r["reason"], "model": r["model"]})

    def verify_placed(self, object_id: str, container_id: str) -> ToolResult:
        """``verify_placed(object_id, container_id)`` (wave6): the workspace camera judges whether the object is inside
        the container (``perception.container_check``); ``data`` = verdict, reason, method, camera and the measured
        opening / point counts. The simulator's verdict is recorded for evaluation only, never returned.

        Example: GPU only (workspace camera); see ``tests/unit/test_perception_loop.py`` for the CPU path with fakes.
        """
        from agentic_humanoids.orchestrator.perception_loop import model_view_of_check

        if "verify_placed" not in self.perception_tool_names():
            return ToolResult(ok=False, error_code="INVALID_REQUEST", message="verify_placed needs the workspace camera")
        chk = self._check(object_id, container_id, "verify_placed")
        if chk is None:
            return ToolResult(ok=False, error_code="INVALID_REQUEST",
                              message=f"no colour known for {object_id!r} or {container_id!r}: call perceive() first")  # fmt: skip
        return ToolResult(ok=True, message=f"{chk['verdict']}: {chk['reason']}"[:300], data=model_view_of_check(chk))

    def final_checks(self) -> list[dict[str, Any]]:
        """wave6 episode end: one camera check per object of the last scene graph that has a container of its colour
        (``trigger`` ``episode_end``), to compare with the SortDetector's final verdict (evaluation only).

        Example: GPU only; CPU path in ``tests/unit/test_perception_loop.py``.
        """
        if "verify_placed" not in self.perception_tool_names() or self.last_scene is None:
            return []
        fixtures = tuple(getattr(self.perceiver, "fixture_classes", ()))
        conts = {o.color_name: o.object_id for o in self.last_scene.objects if o.class_name in fixtures and o.color_name}
        out = []
        for o in self.last_scene.objects:
            if o.class_name not in fixtures and o.color_name in conts:
                c = self._check(o.object_id, conts[o.color_name], "episode_end")
                if c is not None:
                    out.append(c)
        return out

    def _check(self, object_id: str, container_id: str, trigger: str) -> dict[str, Any] | None:
        """Run, record and emit one completion check; None when a colour is unknown or there is no artifacts folder."""
        from agentic_humanoids.orchestrator.perception_loop import check_event_fields, completion_check

        col = {o.object_id: o.color_name for o in (self.last_scene.objects if self.last_scene is not None else [])}
        if self.artifacts_dir is None or not col.get(object_id) or not col.get(container_id):
            return None
        k = len(self.completion_checks)
        rec = completion_check(self.perceiver, self.sim, object_id, container_id, col[object_id], col[container_id],
                               self.artifacts_dir / "perception" / f"check{k:02d}_{object_id}_{container_id}",
                               rel_to=self.artifacts_dir, trigger=trigger)  # fmt: skip
        self.completion_checks.append(rec)
        em = self.events
        if em is not None:
            em.emit("completion_check", **check_event_fields(rec))
        return rec

    # --- internals -----------------------------------------------------------------------------------------------
    def _target(self, object_id: str) -> tuple[list[float] | None, float | None, str | None]:
        """``(world position, yaw or None, source)`` of an object skill's target: a camera perceiver's perceived target,
        a layout fixture, or (gt perceiver) the simulator; ``(None, None, "not_perceived")`` for a camera object the
        camera did not see."""
        wt = getattr(self.perceiver, "world_target", None)
        if callable(wt):
            t = wt(object_id)
            if t is not None:
                return list(t["pos"]), t.get("yaw_rad"), str(t.get("source"))
            fixtures = tuple(getattr(self.perceiver, "fixture_classes", ()))
            spec = getattr(self.sim, "spec", None)
            try:
                o = spec.get(object_id) if spec is not None else None
            except (KeyError, AttributeError):
                o = None
            if o is not None and o.class_name in fixtures:
                return [float(x) for x in o.pos], None, "layout"
            return None, None, ("not_perceived" if o is not None else None)
        pos = self._world_position(object_id)
        return pos, None, (None if pos is None else "gt")

    def _world_position(self, object_id: str) -> list[float] | None:
        objs = self.sim.objects() if hasattr(self.sim, "objects") else {}
        if object_id in objs:
            return [float(x) for x in objs[object_id]["pos"]]
        spec = getattr(self.sim, "spec", None)
        try:
            o = spec.get(object_id) if spec is not None else None
        except (KeyError, AttributeError):
            o = None
        return None if o is None else [float(x) for x in o.pos]

    def _tool_result(self, res: ExecutionResult, ok: bool) -> ToolResult:
        ex = res.provenance.extra or {}
        data: dict[str, Any] = {"state": self.get_state(), "status": res.status.value,
                                "metrics": {k: res.metrics[k] for k in _METRIC_KEYS if res.metrics.get(k) is not None},
                                **_facts(ex)}  # fmt: skip
        if self.hide_sim_container_verdict:  # wave6 camera sort: the camera check replaces the simulator's container verdict
            data.pop("container_reason", None)
            data["metrics"].pop("final_obj_in_aabb", None)
        if ex.get("grasp_mode"):
            data["grasp_mode"] = ex["grasp_mode"]
        if ex.get("failure_mode"):
            data["failure_mode"] = ex["failure_mode"]
        if res.error is not None and res.error.detail:  # e.g. place out_of_reach: err_xy_mm, still_holding
            data["error_detail"] = {k: v for k, v in res.error.detail.items() if isinstance(v, (str, int, float, bool)) or v is None}
        if res.skill_id == "rotate_wrist":
            data["wrist"] = {"side": ex.get("side"), "axis": ex.get("axis"), "limits_deg": ex.get("limits_deg"),
                             **{k: res.metrics.get(k) for k in WRIST_RESULT_KEYS if k in res.metrics}}  # fmt: skip
        if ok:
            return ToolResult(ok=True, message=f"{res.skill_id} succeeded", data=data)
        code = res.error.code.value if res.error is not None else "TRACKING_FAULT"
        msg = res.error.message if res.error is not None else f"{res.skill_id} failed ({ex.get('failure_mode') or res.status.value})"
        return ToolResult(ok=False, error_code=code, message=msg[:300], data=data)
