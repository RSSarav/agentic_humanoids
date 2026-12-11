"""``SkillToolEnv``: the agent loop's ``ToolEnv`` backed by API-2 on a (simulated) pick runtime.

The closed tool loop (:class:`~agentic_humanoids.agent.loop.AgentLoop`) talks to a ``ToolEnv``: ``perceive()``,
``get_state()`` and ``run_skill(skill_id, object_id, arguments)``. ``FakeSortExecutor`` is the pure-Python one; this
is the one that drives the robot: every skill call becomes one ``execute_skill(SkillRequest, runtime)`` on the same
runtime without a reset, so a held object carries over from ``pick_side_table`` through ``rotate_wrist`` to ``place``.

* object skills (``pick_side_table``, ``place``): ``SkillRequest(skill_id, object_id, target={"position": <world
  position of the object id>, "frame": "world"}, options=arguments)``; the id is the one the model named (never
  rewritten), the position comes from the simulator's object poses (privileged ground truth) or the scene spec
  (containers); the optional "how" arguments go to ``options`` verbatim (``hand``, ``release_point``, and the wave6
  ``motion_prompt``: the model's text for DreamControl, sent to API-1 when the pick is generated live);
* object-less argument skills (``rotate_wrist``): ``SkillRequest(skill_id, options=arguments)`` with the model's
  semantic arguments verbatim (side / axis / angle_deg or target_deg; the tool schema already bounded them).

The ``ToolResult`` is ``ok`` only when the API-2 status is ``SUCCEEDED``; ``error_code`` / ``message`` come from the
``ExecutionResult`` error (or its ``failure_mode``), ``data["error_detail"]`` = the error's scalar ``detail`` entries (a
failed pick: ``reason`` no_attach / dropped / released / lift_short, ``failed_phase``, hand, object x / y in the robot frame,
``palm_obj_min_mm``, the attach thresholds, refused attach steps, ``align_frac``, drift, lift: see
``orchestrator.pick.failure``; a place ``out_of_reach``: ``err_xy_mm``, ``still_holding``), ``data`` carries ``state`` (``holding``, ``placed`` and the current
wrist joint angles ``wrist_deg``), the skill's compact metrics and, for ``rotate_wrist``, ``wrist`` (start, reached,
requested and limit angles: the model can choose a smaller angle near a limit). Pick / place / held-object rotate results
disclose ``grasp_mode`` (attachment grasp). A skill with an API-1 motion also returns ``data["motion"]`` (wave6,
:func:`~agentic_humanoids.orchestrator.pick.motion_source.motion_facts`): the source that served (``live`` / ``cache`` /
``bank``), the text DreamControl sampled from and whether it was the model's ``motion_prompt``. Every call is kept in :attr:`SkillToolEnv.calls` (request, status, metrics).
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
from agentic_humanoids.orchestrator.pick.motion_source import motion_facts, motion_record
from agentic_humanoids.common.errors import AHError
from agentic_humanoids.orchestrator.sensor_calls import camera_sensor_call, perceiver_sensor_call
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
        if prt is not None and isinstance(getattr(prt, "extra", None), dict):  # the subtask chain re-perceives through it
            prt.extra.setdefault("perceiver", self.perceiver)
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
            >>> _ = env.perceive()
            >>> e = [x for x in env.events.sink.events if x.kind == "perception_result"][-1]
            >>> e.kind, e.backend, e.perceiver, e.n_objects
            ('perception_result', 'gt', 'GTPickPerceiver', 4)
            >>> [x.stage for x in env.events.sink.events if x.kind == "skill_stage"]
            ['perceive', 'segment', 'localize']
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

            fields = perception_fields(self.perceiver, scene, "perceive", dt)
            if rec is not None:
                fields["image"] = rec["files"].get("overlay")
            em.emit("perception_result", **fields)
            if rec is not None:
                from agentic_humanoids.orchestrator.perception_loop import trace_event_fields

                em.emit("perception_trace", **trace_event_fields(rec, len(self.perception_traces) - 1))
            try:  # pipeline stages (perceive / segment / localize) for the UI; camera pictures when the perceiver has them
                from agentic_humanoids.orchestrator.stages import emit_stages, live_frame_index, perception_stages, video_cameras

                fi = live_frame_index(self.sim)
                vf = None if fi is None or not fi.t else len(fi.t) - 1
                fx = getattr(self.perceiver, "fixture_classes", None)
                emit_stages(em, perception_stages(fields, getattr(self.perceiver, "last_stage_info", None), cameras=video_cameras(self.sim),
                                                  video_frame=vf, fixture_classes=None if fx is None else tuple(fx)))  # fmt: skip
            except Exception as e:  # noqa: BLE001 - UI events must not break the tool
                if len(em.errors) < em.cfg.max_errors_kept:
                    em.errors.append(f"skill_stage: perceive: {type(e).__name__}: {e}")
            self._sensor_call(lambda rd: perceiver_sensor_call(self.perceiver, fields, rd, "perceive", time.time() - t0))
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

    def _sensor_call(self, build: Any) -> None:
        """Emit the ``sensor_call`` that ``build(run_folder)`` returns (inline in the tool's chat card); never raises.

        Example:
            >>> from types import SimpleNamespace
            >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
            >>> e = SkillToolEnv.__new__(SkillToolEnv); em = EventEmitter(MemorySink(), "r")
            >>> e.runtime, e.run_dir = SimpleNamespace(extra={"events": em}), None
            >>> e._sensor_call(lambda rd: 1 / 0), em.errors[-1]                  # a failing builder never breaks the tool
            (None, 'sensor_call: ZeroDivisionError: division by zero')
        """
        em = self.events
        if em is None:
            return None
        try:
            from agentic_humanoids.orchestrator.sensor_calls import emit_sensor_call, run_folder_of

            rd = getattr(self, "run_dir", None)
            emit_sensor_call(em, build(run_folder_of(em, None if rd is None else Path(rd).parent)))
        except Exception as e:  # noqa: BLE001 - UI events must not break the tool
            if len(em.errors) < em.cfg.max_errors_kept:
                em.errors.append(f"sensor_call: {type(e).__name__}: {e}")
        return None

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
        if ok:  # a picked / placed located object is no longer where locate() saw it: drop its stored position
            self._forget_located(object_id if skill_id.startswith("pick") else (held_before if skill_id == "place" else None))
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
                           **_facts(res.provenance.extra or {}),
                           **motion_record(res.provenance.extra or {})})  # fmt: skip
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
        (``add_located``: world position, class, colour, yaw; the perceiver rebuilds its scene object from the current
        pelvis at every perception) and the returned scene graph entry (``data["scene_object"]``, this frame's pelvis).
        Ids in use and the merge rule cover both the last scene graph and the objects located before.

        Example: GPU only (camera); see ``tests/unit/test_perception_p1.py`` for the CPU path with a fake perceiver
        (two ``locate`` calls give ``located_1`` and ``located_2``).
        """
        import time

        from agentic_humanoids.perception.tools import locate

        if "locate" not in self.perception_tool_names():
            return ToolResult(ok=False, error_code="INVALID_REQUEST", message="locate needs a camera perceiver")
        t0 = time.time()
        frame = self.perceiver.fresh_frame()
        known: dict[str, dict[str, Any]] = {}
        scene_objs = self.last_scene.objects if self.last_scene is not None else []
        for o in scene_objs:
            wt = self.perceiver.world_target(o.object_id)
            if wt is not None:
                known[o.object_id] = {"class_name": o.class_name, "position_w": wt["pos"]}
        located = dict(getattr(self.perceiver, "located", None) or {})
        for oid, d in located.items():  # located since the last perceive(): not in last_scene yet
            known[oid] = {"class_name": d.get("class_name", "object"), "position_w": d["pos_w"]}
        taken = {o.object_id for o in scene_objs} | set(located)
        r = locate(frame, phrase, self.perceiver.pcfg, known=known, taken=taken)
        rec = {"tool": "locate", "phrase": phrase, **{k: v for k, v in r.items() if not k.startswith("_")},
               "wall_s": round(time.time() - t0, 2)}  # fmt: skip
        gt = {o["object_id"]: o["pos_w"] for o in ((frame.extra or {}).get("sim_gt") or {}).get("objects", [])}
        if r.get("position_w") is not None and gt:  # evaluation only (never shown to the model): error vs the nearest truth
            d = {k: float(np.linalg.norm(np.asarray(v) - np.asarray(r["position_w"]))) for k, v in gt.items()}
            near = min(d, key=d.get)
            rec["eval_nearest_gt"], rec["eval_err_mm"] = near, round(1000 * d[near], 1)
        self.perception_calls.append(rec)
        backend = f"locate:{r.get('grounder')}"
        if r["status"] != "ok":
            self._sensor_call(lambda rd: camera_sensor_call(
                frame, "locate", [], rd, backend=backend, request={"phrase": phrase}, status="failed",
                summary=f"{phrase!r}: {r['status']}", values={"status": r["status"], "confidence": r.get("confidence")},
                duration_s=time.time() - t0))  # fmt: skip
            return ToolResult(ok=False, error_code="PERCEPTION_FAILED", message=f"{phrase!r}: {r['status']}",
                              data={"status": r["status"], "confidence": r.get("confidence")})  # fmt: skip
        from agentic_humanoids.perception.scene_graph import build_scene_graph
        from agentic_humanoids.perception.localize import TargetEstimate

        g = build_scene_graph([TargetEstimate(r["object_id"], r["class_name"], np.asarray(r["position_w"]), None, r["color_name"],
                                              extents=np.zeros(3))], frame.robot.pelvis_w, frame.obs.stamp_s, reachability=False)  # fmt: skip
        from agentic_humanoids.orchestrator.pick.instruction import pick_reachable

        so = g.objects[0].model_copy(update={"reachable": pick_reachable(g.objects[0].centroid)})
        if not r.get("merged") and callable(getattr(self.perceiver, "add_located", None)):
            self.perceiver.add_located(r["object_id"], r["position_w"], class_name=r["class_name"], color_name=r["color_name"],
                                       yaw_rad=r.get("yaw_rad"), source=f"locate:{r['grounder']}")  # fmt: skip
        view = {"object_id": so.object_id, "class": so.class_name, "color": so.color_name, "centroid": list(so.centroid),
                "reachable": so.reachable, "confidence": r["confidence"], "already_known": bool(r.get("merged")),
                "point": r.get("point")}  # fmt: skip
        found = {"object_id": so.object_id, "class_name": so.class_name, "color_name": so.color_name, "position_w": r["position_w"],
                 "xyz": [round(float(v), 4) for v in so.centroid], "score": r["confidence"], "box": r.get("bbox"),
                 "box_source": "detector box", "yaw_rad": r.get("yaw_rad")}  # fmt: skip
        self._sensor_call(lambda rd: camera_sensor_call(
            frame, "locate", [found], rd, backend=backend, request={"phrase": phrase},
            summary=f"{phrase!r} -> {so.object_id} (confidence {r['confidence']}, {r.get('mask_px')} mask px)",
            values={"grounder": r.get("grounder"), "mask_px": r.get("mask_px"), "n_points": r.get("n_points"),
                    "point": r.get("point"), "already_known": bool(r.get("merged"))}, duration_s=time.time() - t0))  # fmt: skip
        return ToolResult(ok=True, message=f"located {so.object_id}", data={"object": view,
                                                                              "scene_object": so.model_dump(mode="json", by_alias=True)})

    def inspect(self, object_id: str, question: str) -> ToolResult:
        """``inspect(object_id, question)``: the VLM answers yes / no / unsure about a crop of a fresh camera frame around
        the object (perceived position; a layout fixture's position) - no coordinates come back. An object without a
        position, behind the camera or off the image is inspected on the whole frame (``data["crop"]`` =
        ``frame_fallback``, ``data["crop_note"]`` says why). Any failure (camera, VLM) is a structured error.

        Example: GPU + VLM only; see ``tests/unit/test_perception_p1.py`` for the CPU path with fakes.
        """
        import time

        from agentic_humanoids.perception.tools import inspect

        if "inspect" not in self.perception_tool_names():
            return ToolResult(ok=False, error_code="INVALID_REQUEST", message="inspect needs a camera perceiver and a VLM")
        t0 = time.time()
        try:
            pos, _, _ = self._target(object_id)
            frame = self.perceiver.fresh_frame()
            r = inspect(frame, question, pos, self.perceiver.pcfg, vlm=self.vlm)
        except AHError as e:
            return ToolResult(ok=False, error_code=e.info.code.value, message=e.info.message[:300])
        except Exception as e:  # noqa: BLE001  (a tool call never raises into the agent loop)
            self.perception_calls.append({"tool": "inspect", "object_id": object_id, "question": question,
                                          "error": f"{type(e).__name__}: {e}"[:300], "wall_s": round(time.time() - t0, 2)})  # fmt: skip
            return ToolResult(ok=False, error_code="INTERNAL", message=f"inspect failed: {type(e).__name__}: {e}"[:300])
        png = r.pop("_png", None)
        if png is not None and self.run_dir is not None:
            d = self.run_dir / "inspect"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"inspect{len(self.perception_calls)}.png").write_bytes(png)
        self.perception_calls.append({"tool": "inspect", "object_id": object_id, "question": question, **r,
                                      "wall_s": round(time.time() - t0, 2)})  # fmt: skip
        note = f" ({r['crop_note']})" if r.get("crop_note") else ""
        crop = {"object_id": object_id, "position_w": pos, "box": r.get("crop_px"),
                "box_source": f"crop sent to the VLM ({r.get('crop') or 'object'})"}  # fmt: skip
        self._sensor_call(lambda rd: camera_sensor_call(
            frame, "inspect", [crop], rd, backend=f"vlm:{r.get('model')}", request={"object_id": object_id, "question": question},
            summary=f"{r['answer']}: {r['reason']}{note}"[:200],
            values={"answer": r["answer"], "reason": r["reason"], "model": r.get("model"), "crop": r.get("crop"),
                    **({"crop_note": r["crop_note"]} if r.get("crop_note") else {})}, duration_s=time.time() - t0))  # fmt: skip
        return ToolResult(ok=True, message=f"{r['answer']}: {r['reason']}{note}"[:300],
                          data={"answer": r["answer"], "reason": r["reason"], "model": r["model"], "crop": r.get("crop"),
                                **({"crop_note": r["crop_note"]} if r.get("crop_note") else {})})  # fmt: skip

    # --- robot sensors (perception.sensors registry) --------------------------------------------------------------
    @property
    def sensors(self) -> Any:
        """The sensor suite of this environment: ``mode="sim"`` over the runtime's simulator and the perceiver
        (``perception.sensors``); built on first use, or set ``env.sensors`` to a real-robot suite.

        Example:
            >>> e = SkillToolEnv.__new__(SkillToolEnv); e.sim, e.perceiver = None, None
            >>> e.sensors.ctx.mode
            'sim'
        """
        if getattr(self, "_sensors", None) is None:
            from agentic_humanoids.perception.sensors import SensorContext, SensorSuite

            self._sensors = SensorSuite(SensorContext(mode="sim", sim=self.sim, perceiver=self.perceiver))
        return self._sensors

    @sensors.setter
    def sensors(self, suite: Any) -> None:
        self._sensors = suite

    def sensor_tool_names(self) -> list[str]:
        """Sensors this environment serves (the camera only with a camera perceiver; the rest need a simulator).

        Example:
            >>> e = SkillToolEnv.__new__(SkillToolEnv); e.sim, e.perceiver = object(), object()
            >>> e.sensor_tool_names()
            ['lidar', 'imu', 'joint_encoders', 'odometry', 'hand_force', 'hand_angles', 'battery', 'speaker']
        """
        s = self.sensors
        if s.ctx.mode != "sim":
            return s.names()
        cam = callable(getattr(self.perceiver, "fresh_frame", None))
        return [n for n in s.names() if (n != "camera" or cam) and self.sim is not None]

    def read_sensor(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        """Read one sensor through the registry; emits its ``sensor_call`` card (inline in the tool's card) and returns
        the LLM view (``SensorReading.tool_data``). A failed reading is a failed tool result with its error code.

        Example (kinematic pick fake):
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.execute import PickRuntime
            >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> pcfg = load_pick_config()
            >>> sim = KinematicPickRuntime(pcfg, task_scene(pcfg, "t_sort_probe", layout=0)); _ = sim.reset(0, (-0.5, 0.0, 0.0))
            >>> r = SkillToolEnv(PickRuntime.from_config(sim, pcfg=pcfg, walk=False)).read_sensor("imu")
            >>> r.ok, r.data["data"]["stable"]
            (True, True)
        """
        from agentic_humanoids.orchestrator.sensor_calls import reading_sensor_call

        args = dict(arguments or {})
        rd = self.sensors.read(name, **args)
        tool = self.sensors.cfg.sensors[name].tool_name(name) if name in self.sensors.cfg.sensors else name
        self._sensor_call(lambda rdir: reading_sensor_call(rd, tool, rdir, request=args))
        if rd.status != "ok":
            return ToolResult(ok=False, error_code=rd.error_code or "SENSOR_FAULT", message=rd.summary[:300], data=rd.tool_data())
        return ToolResult(ok=True, message=rd.summary[:300], data=rd.tool_data())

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
        if chk.get("error"):
            return ToolResult(ok=False, error_code="PERCEPTION_FAILED", message=chk["reason"], data=model_view_of_check(chk))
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
        """Run, record and emit one completion check; None when a colour is unknown or there is no artifacts folder.
        Never raises: a check that fails (camera, simulator, I/O) is recorded as verdict ``unsure`` with ``error``.

        Example: GPU only; CPU path in ``tests/unit/test_perception_loop.py``.
        """
        from agentic_humanoids.orchestrator.perception_loop import check_event_fields, completion_check

        col = {o.object_id: o.color_name for o in (self.last_scene.objects if self.last_scene is not None else [])}
        if self.artifacts_dir is None or not col.get(object_id) or not col.get(container_id):
            return None
        k = len(self.completion_checks)
        try:
            rec = completion_check(self.perceiver, self.sim, object_id, container_id, col[object_id], col[container_id],
                                   self.artifacts_dir / "perception" / f"check{k:02d}_{object_id}_{container_id}",
                                   rel_to=self.artifacts_dir, trigger=trigger)  # fmt: skip
        except Exception as e:  # noqa: BLE001 - a failed camera check is an "unsure" verdict, never a failed place
            err = f"{type(e).__name__}: {e}"[:300]
            rec = {"object_id": object_id, "container_id": container_id, "trigger": trigger, "verdict": "unsure",
                   "inside": None, "reason": f"camera check failed: {err}", "method": None, "error": err,
                   "files": {}, "evaluation": None}  # fmt: skip
        self.completion_checks.append(rec)
        em = self.events
        if em is not None:
            em.emit("completion_check", **check_event_fields(rec))
        return rec

    # --- internals -----------------------------------------------------------------------------------------------
    def _forget_located(self, object_id: str | None) -> None:
        """Drop a located object's stored position from the perceiver (``forget_located``), if it has one.

        Example:
            >>> class P:
            ...     located = {"located_1": {}}
            ...     def forget_located(self, oid): self.located.pop(oid, None)
            >>> e = SkillToolEnv.__new__(SkillToolEnv); e.perceiver = P(); e._forget_located("located_1"); e.perceiver.located
            {}
        """
        f = getattr(self.perceiver, "forget_located", None)
        if object_id and callable(f):
            f(object_id)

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
        motion = motion_facts(ex)
        if motion:
            data["motion"] = motion
        if ex.get("grasp_mode"):
            data["grasp_mode"] = ex["grasp_mode"]
        if ex.get("failure_mode"):
            data["failure_mode"] = ex["failure_mode"]
        if ex.get("subtasks"):  # subtask chain: per subtask ok + every check's verdict and message (orchestrator.subtasks)
            data["subtasks"] = ex["subtasks"]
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
