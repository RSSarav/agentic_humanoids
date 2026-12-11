"""UI events for a real-G1 run (the live real-robot page): the same ``events.jsonl`` stream the sim sort writes.

:class:`RealRunEvents` wraps the pieces of :func:`agentic_humanoids.real.plan.plan_instruction` (perceiver, agent
provider, executor) so each step of the real agent loop reaches the chat UI as it happens, with the existing event
types of :mod:`agentic_humanoids.schemas.ui_events` (nothing real-specific in the schema):

* **perceive** (tool card ``perceive``, ``tool_kind`` perception): ``sensor_call`` for the head D435i frame with the
  HSV grounder's masks, mask boxes, projected centres and labels (:func:`camera_card`); ``sensor_call`` for the
  captured ``rt/lowstate`` (joint states + IMU: pelvis height, tilt, feet; :func:`lowstate_card`); the
  ``perceive`` / ``segment`` / ``localize`` stages and ``perception_result``;
* **Claude** (``agent_prompt`` -> ``agent_text``): the prompt the driver sent, then Claude's reasoning, the plan it
  wrote and who decided (``claude_code`` or the keyword fallback, with the fallback reason). Any ``read_sensor`` call
  the provider makes (``ClaudeCodeProvider.on_sensor``, the ``perception.sensors`` registry) becomes a
  ``sensor_call`` card too (:meth:`RealRunEvents.instrument_provider`);
* **each plan step** (tool card per skill: ``tool_call_start``, ``skill_start``, stages, ``skill_result``): ``plan``
  (press / grasp geometry), ``generate`` (API-1: mode, source, the DreamControl text, bank entry; plus
  ``generation_status`` requested / done), ``refine`` (export + gantry checks), ``verify`` (the optional MuJoCo sim
  check, when a gate function is given and the step has a reference folder; ADVISORY: a failed sim check is shown, it
  never fails the step - only the user's approval blocks a motion);
* :meth:`RealRunEvents.execute_card` - the ``execute`` stage of a separate ``execute_on_robot`` card (push / stream or
  skipped in a dry run), and :meth:`RealRunEvents.finish` - ``task_complete``.

Every wrapper is no-op safe: a failing event never breaks the plan (the emitter drops invalid events).

Example (keyword agent, synthetic capture, a fake executor in place of API-1; events kept in memory):
    >>> import tempfile
    >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
    >>> from agentic_humanoids.real.capture import synthetic_capture
    >>> from agentic_humanoids.real.config import load_real_config
    >>> from agentic_humanoids.real.runtime import RealTabletopPerceiver, driver_factory
    >>> from agentic_humanoids.schemas import ExecutionResult
    >>> cfg = load_real_config(overrides={"agent": {"provider": "mock"}, "walk": {"enabled": False}})
    >>> sink = MemorySink(); ev = RealRunEvents(EventEmitter(sink, "r1"), tempfile.mkdtemp(), cfg)
    >>> p = ev.instrument_perceiver(RealTabletopPerceiver(synthetic_capture(), cfg)); _ = p.perceive()
    >>> fake = lambda req, k: ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="SUCCEEDED")
    >>> df = ev.instrument_provider(driver_factory(cfg)); ex = ev.instrument_executor(fake)
    >>> sc = [e for e in sink.events if e.kind == "sensor_call"]
    >>> sink.events[0].kind, [e.sensor for e in sc], len(sc[0].media[0].overlays) > 0, sink.events[-1].kind
    ('tool_call_start', ['head_rgbd', 'lowstate'], True, 'tool_call_result')
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["RealRunEvents", "camera_card", "lowstate_card", "grounder_masks", "step_stages", "gate_stage"]


def grounder_masks(perceiver: Any, cfg: Any) -> dict[str, np.ndarray]:
    """``{object_id: mask}`` for the objects of the perceiver's last result: the HSV grounder (the one perception used,
    :func:`~agentic_humanoids.real.runtime.union_grounder`) run once more on the frame, each object matched to the
    detection whose mask holds its projected centre (else the nearest mask centroid). ``{}`` when nothing matches.

    Example:
        >>> from agentic_humanoids.real.capture import synthetic_capture
        >>> from agentic_humanoids.real.config import load_real_config
        >>> from agentic_humanoids.real.runtime import RealTabletopPerceiver
        >>> cfg = load_real_config(); p = RealTabletopPerceiver(synthetic_capture(), cfg); _ = p.perceive()
        >>> m = grounder_masks(p, cfg); list(m), int(m["box_1"].sum()) > 100
        (['box_1'], True)
    """
    from agentic_humanoids.orchestrator.sensor_calls import _project
    from agentic_humanoids.real.runtime import union_grounder

    res, frame = getattr(perceiver, "last_result", None), getattr(perceiver, "frame", None)
    if res is None or frame is None:
        return {}
    rgb = frame.obs.rgb
    g = union_grounder(cfg)
    out: dict[str, np.ndarray] = {}
    dets: dict[str, list[Any]] = {}
    for oid, t in (res.targets or {}).items():
        cls = t.class_name
        if cls not in dets:
            try:
                dets[cls] = list(g.ground(rgb, cls))
            except Exception:  # noqa: BLE001 - a card without masks still shows the projected boxes
                dets[cls] = []
        if not dets[cls]:
            continue
        uv = _project(frame, np.asarray(t.center_w, float)[None])[0]
        best, best_d = None, float("inf")
        for d in dets[cls]:
            m = np.asarray(d.mask, bool)
            u, v = int(round(uv[0])), int(round(uv[1]))
            if 0 <= v < m.shape[0] and 0 <= u < m.shape[1] and m[v, u]:
                best = m
                break
            ys, xs = np.nonzero(m)
            dd = float(np.hypot(xs.mean() - uv[0], ys.mean() - uv[1])) if len(xs) else float("inf")
            if dd < best_d:
                best, best_d = m, dd
        if best is not None:
            out[oid] = best
    return out


def camera_card(perceiver: Any, cfg: Any, run_dir: str | Path | None, scene: Any = None,
                duration_s: float | None = None) -> dict[str, Any]:  # fmt: skip
    """``sensor_call`` fields of the head-camera frame the perceiver just used: image, HSV masks, mask boxes, projected
    centres and the robot_base position each object got (``orchestrator.sensor_calls.camera_sensor_call``).

    Example:
        >>> import tempfile
        >>> from agentic_humanoids.real.capture import synthetic_capture
        >>> from agentic_humanoids.real.config import load_real_config
        >>> from agentic_humanoids.real.runtime import RealTabletopPerceiver
        >>> cfg = load_real_config(); p = RealTabletopPerceiver(synthetic_capture(), cfg); g = p.perceive()
        >>> f = camera_card(p, cfg, tempfile.mkdtemp(), g); f["sensor"], f["backend"], f["media"][0]["path"]
        ('head_rgbd', 'hsv_grounder', 'sensors/s000/rgb.jpg')
        >>> sorted({o["type"] for o in f["media"][0]["overlays"]})
        ['box', 'mask', 'point', 'text']
    """
    from agentic_humanoids.orchestrator.sensor_calls import camera_sensor_call, tabletop_objects

    res = perceiver.last_result
    rb = {o.object_id: [round(float(v), 4) for v in o.centroid] for o in (getattr(scene, "objects", None) or [])}
    objs = tabletop_objects(res, perceiver.frame, getattr(perceiver, "pc", None), rb)
    table = getattr(res, "table", None)
    vals: dict[str, Any] = {"table_z_m": None if table is None else round(float(table.height_m), 4),
                            "notes": [e.message for e in (getattr(res, "errors", None) or [])][:5]}  # fmt: skip
    d = perceiver.frame.obs.depth
    if d is not None:
        vals["depth_valid_pct"] = round(100.0 * float(np.mean(np.isfinite(d) & (d > 0))), 1)
    cap = getattr(perceiver, "capture", None)
    if cap is not None and getattr(cap, "stamp", ""):
        vals["stamp"] = cap.stamp
    return camera_sensor_call(perceiver.frame, "perceive", objs, run_dir, backend="hsv_grounder",
                              masks=grounder_masks(perceiver, cfg), duration_s=duration_s, values=vals,
                              summary=f"{len(objs)} object(s) on the table; table top at {vals['table_z_m']} m",
                              caption="head D435i colour (aligned depth used for 3D)")  # fmt: skip


def lowstate_card(perceiver: Any) -> dict[str, Any]:
    """``sensor_call`` fields of the captured ``rt/lowstate`` the perceiver used: robot pose from the feet + IMU
    (pelvis height, torso tilt, sole height difference), the IMU quaternion and the 29 joint angles (deg).

    Example:
        >>> from agentic_humanoids.real.capture import synthetic_capture
        >>> from agentic_humanoids.real.config import load_real_config
        >>> from agentic_humanoids.real.runtime import RealTabletopPerceiver
        >>> f = lowstate_card(RealTabletopPerceiver(synthetic_capture(), load_real_config()))
        >>> f["sensor"], f["sensor_kind"], round(f["values"]["pelvis_height_m"], 3), len(f["values"]["q_deg"])
        ('lowstate', 'joint_states', 0.778, 29)
    """
    from agentic_humanoids.orchestrator.sensor_calls import sensor_call_fields

    cap = perceiver.capture
    diag = dict(perceiver.frame.extra.get("robot", {}))
    vals: dict[str, Any] = {k: (round(float(v), 4) if isinstance(v, (int, float)) else v) for k, v in diag.items()}
    vals["imu_quat_wxyz"] = [round(float(v), 4) for v in np.asarray(cap.imu_quat_wxyz).ravel()]
    vals["q_deg"] = [round(float(np.degrees(v)), 1) for v in np.asarray(cap.q29).ravel()]
    for k, v in (cap.meta or {}).items():
        if isinstance(v, (int, float, str)):
            vals[f"meta_{k}"] = v
    h, tilt = vals.get("pelvis_height_m"), vals.get("tilt_deg")
    return sensor_call_fields("perceive", "lowstate", "joint_states", backend="rt/lowstate (feet + IMU)",
                              summary=f"pelvis {h} m above the soles, torso tilt {tilt} deg", values=vals)  # fmt: skip


def _num(v: Any) -> Any:
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, (list, tuple)) and len(v) <= 8 and all(isinstance(x, (int, float)) for x in v):
        return [round(float(x), 4) for x in v]
    return json.dumps(v, default=str)[:200]


def step_stages(last: dict[str, Any], status: str) -> list[dict[str, Any]]:
    """``skill_stage`` bodies (without request_id / skill) for one planned step from the executor's ``last`` record:
    ``plan`` (geometry), ``generate`` (API-1), ``refine`` (export + gantry checks). Missing parts are left out.

    Example:
        >>> last = {"press_point": [0.3, -0.1, 0.97], "hand_target": [0.29, -0.1, 0.97], "api1": {"state": "SUCCEEDED",
        ...         "mode": "live", "source": "live", "prompt": "a person stands in place, gently touches a box",
        ...         "generation_s": 21.0}, "safety": {"passed": True, "failures": [], "metrics": {"max_joint_speed_rad_s": 2.1}},
        ...         "export": {"duration_s": 9.5}}
        >>> [(s["stage"], s["status"]) for s in step_stages(last, "SUCCEEDED")]
        [('plan', 'ok'), ('generate', 'ok'), ('refine', 'ok')]
        >>> step_stages(last, "SUCCEEDED")[1]["summary"]
        'API-1 live (live): "a person stands in place, gently touches a box"'
    """
    out: list[dict[str, Any]] = []
    geo = {k: _num(last[k]) for k in ("object_id", "box_center", "press_point", "grasp_point", "hand_target", "aim",
                                       "table_z_m", "after_walk_m", "walk_displacement_m", "walk_duration_s",
                                       "walk_needed") if last.get(k) is not None}  # fmt: skip
    if "walk_displacement_m" in geo:
        out.append({"stage": "plan", "status": "ok", "title": "walk plan (SONIC planner)", "source": "planner",
                    "summary": f"walk {geo['walk_displacement_m']} m (x fwd, y left) toward {geo.get('object_id')}", "numbers": geo})  # fmt: skip
    elif geo:
        out.append({"stage": "plan", "status": "ok", "title": "target geometry", "source": "perception",
                    "summary": f"hand target {geo.get('hand_target')} m (motion frame)", "numbers": geo})  # fmt: skip
    api1 = last.get("api1") or {}
    if api1:
        ok = api1.get("state") == "SUCCEEDED"
        txt = api1.get("prompt") or api1.get("text")
        summ = f"API-1 {api1.get('mode')} ({api1.get('source')})" + (f': "{txt}"' if txt else "")
        if api1.get("error"):
            summ += f" - {(api1['error'] or {}).get('message', '')}"[:200]
        out.append({"stage": "generate", "status": "ok" if ok else "failed", "title": "DreamControl (API-1)",
                    "source": str(api1.get("source") or api1.get("mode") or "api1"), "summary": summ,
                    "numbers": {k: _num(v) for k, v in api1.items() if k not in ("error",) and v is not None}})  # fmt: skip
    sf = last.get("safety") or {}
    if sf:
        ex = last.get("export") or {}
        nums = {f"export_{k}": _num(v) for k, v in ex.items() if isinstance(v, (int, float, str, bool))}
        nums |= {k: _num(v) for k, v in (sf.get("metrics") or {}).items()}
        out.append({"stage": "refine", "status": "ok" if sf.get("passed") else "failed", "title": "export + gantry checks",
                    "source": "ik", "summary": "checks pass" if sf.get("passed") else "; ".join(sf.get("failures") or [])[:300],
                    "numbers": nums})  # fmt: skip
    if not out and last.get("error"):
        out.append({"stage": "plan", "status": "failed", "title": "plan", "summary": str(last["error"])[:300]})
    return out


def gate_stage(gate: dict[str, Any] | None, reason: str | None = None) -> dict[str, Any]:
    """The ``verify`` stage of the advisory MuJoCo sim check from its ``gate.json`` (``passed``, ``failures``, ``metrics``), or
    ``skipped`` with ``reason``.

    Example:
        >>> gate_stage({"passed": True, "failures": [], "metrics": {"max_tilt_deg": 3.1}})["status"]
        'ok'
        >>> gate_stage(None, "dry run")["summary"]
        'sim check skipped: dry run'
        >>> gate_stage({"passed": False, "failures": ["reach short"]})["summary"]
        'sim check FAIL (advisory, does not block): reach short'
    """
    title = "sim check (advisory; MuJoCo + deploy)"
    if gate is None:
        return {"stage": "verify", "status": "skipped", "title": title, "source": "sim_gate",
                "summary": f"sim check skipped: {reason or 'not run'}"}  # fmt: skip
    ok = bool(gate.get("passed"))
    return {"stage": "verify", "status": "ok" if ok else "failed", "title": title, "source": "sim_gate",
            "summary": "sim check PASS" if ok else "sim check FAIL (advisory, does not block): " + "; ".join(map(str, gate.get("failures") or []))[:300],
            "numbers": {k: _num(v) for k, v in (gate.get("metrics") or {}).items()}}  # fmt: skip


class RealRunEvents:
    """Event wiring of one real run (see module docstring).

    Args:
        em: the run's :class:`~agentic_humanoids.common.events.EventEmitter`.
        run_dir: run folder (sensor pictures go to ``<run_dir>/sensors/``).
        cfg: real config (``RealConfig``).
        gate: optional ``step_dir -> (gate dict | None, reason)``: the advisory sim check, run on each step with a reference
            folder (``verify`` stage). None: the stage says it was skipped.
        approval: optional :class:`~agentic_humanoids.real.approval.ApprovalGate`: each plan step waits for the user's
            Approve / Reject before it runs (approval mode); a rejected step is not run and returns a structured
            "user rejected" result (``ABORTED``, ``extra.user_rejected``).

    Example: see the module docstring.
    """

    def __init__(self, em: Any, run_dir: str | Path, cfg: Any,
                 gate: Callable[[Path], tuple[dict[str, Any] | None, str | None]] | None = None,
                 approval: Any = None) -> None:  # fmt: skip
        self.em, self.run_dir, self.cfg, self.gate, self.approval = em, Path(run_dir), cfg, gate, approval
        self.turn = 0
        self.n_calls = 0
        self.gates: dict[str, dict[str, Any] | None] = {}  # step dir name -> gate.json contents (None: not run)
        self.n_failed = 0
        self.plan_text = ""  # Claude's reasoning + step list of the last decision (shown on approval cards)
        self.scene: Any = None  # last perceived scene graph (target positions for approval cards)
        self.prompts: dict[str, str] = {}  # step dir name -> DreamControl text that generated its motion

    def _emit(self, kind: str, **f: Any) -> Any:
        try:
            return self.em.emit(kind, **f)
        except Exception:  # noqa: BLE001 - an event must never break the run
            return None

    def _call_id(self, name: str) -> str:
        cid = f"c{self.turn}_{self.n_calls}_{name}"
        self.n_calls += 1
        return cid

    # ------------------------------------------------------------------------------------------------ perceive
    def instrument_perceiver(self, perceiver: Any) -> Any:
        """Make ``perceiver.perceive()`` emit its tool card (camera + lowstate sensor cards, stages, result).

        Example: see the module docstring.
        """
        from agentic_humanoids.orchestrator.events import perception_fields
        from agentic_humanoids.orchestrator.sensor_calls import emit_sensor_call

        inner = perceiver.perceive

        def perceive() -> Any:
            cid = self._call_id("perceive")
            with self.em.call_scope(cid):
                self._emit("tool_call_start", call_id=cid, turn=self.turn, skill="perceive", args={"sensors": ["head_rgbd", "lowstate"]},
                           tool_kind="perception", catalogue_ref="builtin:perceive")  # fmt: skip
                self._emit("skill_stage", skill="perceive", stage="perceive", status="running", title="head D435i + rt/lowstate")
                t0 = time.time()
                try:
                    scene = inner()
                except Exception as e:
                    self._emit("skill_stage", skill="perceive", stage="perceive", status="failed", summary=f"{type(e).__name__}: {e}"[:300])
                    self._emit("tool_call_result", call_id=cid, turn=self.turn, skill="perceive", status="failed",
                               error_code="PERCEPTION_FAILED", summary=str(e)[:300], duration_s=time.time() - t0)  # fmt: skip
                    raise
                dt = time.time() - t0
                emit_sensor_call(self.em, _safe(lambda: camera_card(perceiver, self.cfg, self.run_dir, scene, dt)))
                emit_sensor_call(self.em, _safe(lambda: lowstate_card(perceiver)))
                self.scene = scene
                objs = list(getattr(scene, "objects", []) or [])
                self._emit("skill_stage", skill="perceive", stage="perceive", status="ok", source="camera",
                           title="head D435i RGB-D + lowstate", summary="one aligned RGB-D frame + averaged lowstate")  # fmt: skip
                self._emit("skill_stage", skill="perceive", stage="segment", status="ok" if objs else "failed", source="camera",
                           title="HSV colour grounder", summary=f"{len(objs)} object mask(s)")  # fmt: skip
                self._emit("skill_stage", skill="perceive", stage="localize", status="ok" if objs else "failed", source="camera",
                           title="tabletop localisation (depth + table plane)",
                           summary="; ".join(f"{o.object_id} at {[round(float(v), 3) for v in o.centroid]}" for o in objs)[:300] or "nothing found",
                           numbers={o.object_id: [round(float(v), 3) for v in o.centroid] for o in objs[:12]})  # fmt: skip
                self._emit("perception_result", **perception_fields(perceiver, scene, "perceive", dt))
                self._emit("tool_call_result", call_id=cid, turn=self.turn, skill="perceive", status="ok" if objs else "failed",
                           error_code=None if objs else "PERCEPTION_FAILED", duration_s=dt,
                           summary=f"{len(objs)} object(s): " + ", ".join(f"{o.object_id} ({o.color_name} {o.class_name})" for o in objs)[:300],
                           data={"objects": [o.object_id for o in objs]})  # fmt: skip
            return scene

        perceiver.perceive = perceive
        return perceiver

    # ------------------------------------------------------------------------------------------------ agent
    def instrument_provider(self, driver_factory: Any, sensor_calls: list[dict[str, Any]] | None = None) -> Any:
        """Make the driver factory's provider emit ``agent_prompt`` before and ``agent_text`` after each decision, and
        any ``read_sensor`` reading (``provider.on_sensor``) as a ``sensor_call``. ``sensor_calls``: the list a
        sensor hook already appends ``sensor_call`` fields to (``claude_agent.attach_sensors``); its new entries are
        emitted. Returns ``driver_factory``.

        Example: see the module docstring.
        """
        from agentic_humanoids.orchestrator.sensor_calls import emit_sensor_call

        provider = getattr(driver_factory, "provider", None)
        if provider is None:
            return driver_factory
        inner = provider.complete
        prev_hook = getattr(provider, "on_sensor", None)
        if callable(prev_hook) or hasattr(provider, "on_sensor"):
            def on_sensor(rd: Any) -> None:
                n = len(sensor_calls) if sensor_calls is not None else 0
                if callable(prev_hook):
                    prev_hook(rd)
                if sensor_calls is not None and len(sensor_calls) > n:
                    emit_sensor_call(self.em, sensor_calls[-1])
                else:
                    from agentic_humanoids.orchestrator import sensor_calls as sc

                    build = getattr(sc, "reading_sensor_call", None)
                    if build is not None:
                        emit_sensor_call(self.em, _safe(lambda: build(rd, f"read_{rd.sensor}", self.run_dir)))

            provider.on_sensor = on_sensor

        def complete(messages, tools, images=None, temperature=0.0, seed=None, *, model=None, metadata=None):
            self.turn += 1
            names = [str(t.get("name") if isinstance(t, dict) else getattr(t, "name", t)) for t in (tools or [])]
            msgs = [{"role": m.get("role", "user") if m.get("role") in ("system", "user", "assistant", "tool") else "user",
                     "content": str(m.get("content", ""))[:6000], "chars": len(str(m.get("content", "")))}
                    for m in messages if isinstance(m, dict)]  # fmt: skip
            pname = str(getattr(provider, "name", type(provider).__name__))
            self._emit("agent_prompt", turn=self.turn, messages=msgs, n_messages=len(msgs), tool_names=names,
                       chars=sum(m["chars"] for m in msgs), model=getattr(provider, "model", None) or model, provider=pname)  # fmt: skip
            try:
                resp = inner(messages, tools, images, temperature, seed, model=model, metadata=metadata)
            except Exception as e:
                self._emit("error", code="PROVIDER_ERROR", message=f"{type(e).__name__}: {e}"[:500], recoverable=False)
                raise
            info = dict(getattr(provider, "last_info", None) or {})
            calls = [{"name": c.name, "arguments": c.arguments} for c in (getattr(resp, "tool_calls", None) or [])]
            lines = []
            if info.get("reasoning"):
                lines.append(str(info["reasoning"]))
            for c in calls:
                a = c["arguments"]
                if c["name"] == "plan_sequence":
                    for st in a.get("steps") or []:
                        mp = st.get("motion_prompt")
                        lines.append(f"step {st.get('step_id')}: {st.get('skill_id')}({st.get('object_id')})" + (f' - motion: "{mp}"' if mp else ""))
                else:
                    lines.append(f"{c['name']}: {a.get('reason') or a.get('question') or json.dumps(a)[:200]}")
            who = info.get("provider") or pname
            if info.get("fallback_reason"):
                lines.append(f"[decided by the keyword fallback: {info['fallback_reason']}]")
            self.plan_text = "\n".join(lines)
            self._emit("agent_text", turn=self.turn, text="\n".join(lines) or (getattr(resp, "text", None) or "(no text)"),
                       thinking=f"provider {who}; model {info.get('model') or getattr(resp, 'model', None)}; "
                                f"{info.get('duration_s', getattr(resp, 'latency_s', 0.0))} s" + (f"; cost ${info['cost_usd']}" if info.get("cost_usd") else ""))  # fmt: skip
            return resp

        provider.complete = complete
        return driver_factory

    # ------------------------------------------------------------------------------------------------ steps
    def step_details(self, req: Any, gen_mode: Any = None) -> dict[str, Any]:
        """What an approval card shows for a plan step: Claude's plan text, the target as perceived (class, colour,
        position in robot_base, reachable), the DreamControl text (the agent's ``motion_prompt`` or the skill's own)
        and the generation mode.

        Example:
            >>> from types import SimpleNamespace as N
            >>> ev = RealRunEvents(None, ".", None); ev.plan_text = "touch the box"
            >>> ev.scene = N(objects=[N(object_id="box_1", class_name="box", color_name="red", centroid=[0.4, -0.1, 0.9], reachable=True)])
            >>> d = ev.step_details(N(object_id="box_1", options={"motion_prompt": "gently"}), "live")
            >>> d["target"], d["dreamcontrol_text"]
            ({'object_id': 'box_1', 'class': 'box', 'colour': 'red', 'xyz_robot_base_m': [0.4, -0.1, 0.9], 'reachable': True}, 'gently')
        """
        tgt = None
        for o in getattr(self.scene, "objects", None) or []:
            if o.object_id == req.object_id:
                tgt = {"object_id": o.object_id, "class": o.class_name, "colour": o.color_name,
                       "xyz_robot_base_m": [round(float(v), 3) for v in o.centroid], "reachable": o.reachable}  # fmt: skip
        mp = (req.options or {}).get("motion_prompt")
        return {"plan": self.plan_text or None, "target": tgt, "dreamcontrol_text": mp or "(the skill's own text)",
                "generation_mode": gen_mode, "next": "build the motion (API-1 or joint targets) + export + gantry checks; nothing moves yet"}  # fmt: skip

    def _rejected(self, cid: str, req: Any, args: dict[str, Any], note: str | None) -> Any:
        """Tool card + structured result of a step the user rejected (not run)."""
        from agentic_humanoids.common.errors import make_error
        from agentic_humanoids.schemas import ExecutionResult, Provenance

        msg = "user rejected this step" + (f": {note}" if note else "")
        with self.em.call_scope(cid):
            self._emit("tool_call_start", call_id=cid, turn=self.turn, skill=str(req.skill_id), args=args, tool_kind="skill",
                       catalogue_ref=f"skill:{req.skill_id}")  # fmt: skip
            self._emit("tool_call_result", call_id=cid, turn=self.turn, skill=str(req.skill_id), status="rejected",
                       error_code="USER_REJECTED", summary=msg[:300], duration_s=0.0, data={"user_rejected": True, "note": note})  # fmt: skip
        self.n_failed += 1
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="ABORTED",
                               error=make_error("INVALID_REQUEST", msg, stage="approval"),
                               provenance=Provenance(skill_id=req.skill_id, extra={"user_rejected": True, "note": note,
                                                                                    "executed_on_robot": False}))  # fmt: skip

    def instrument_executor(self, executor: Any) -> Callable[[Any, int], Any]:
        """``(SkillRequest, k) -> ExecutionResult`` that runs ``executor`` inside a tool card: ``tool_call_start``,
        ``skill_start``, ``generation_status`` (requested / done), the step's stages (:func:`step_stages`), the sim
        gate (``verify``), ``skill_result``, ``tool_call_result``.

        Example: see the module docstring.
        """
        from agentic_humanoids.orchestrator.events import skill_result_fields

        def run(req: Any, k: int) -> Any:
            cid = self._call_id(str(req.skill_id))
            opts = dict(req.options or {})
            args = {"object_id": req.object_id, **{kk: v for kk, v in opts.items() if isinstance(v, (str, int, float, bool))}}
            gen_mode = getattr(getattr(self.cfg, "executor", None), "generation_mode", None)
            if self.approval is not None:  # approval mode: wait for the user before this step runs
                ok, note = self.approval.ask(str(req.skill_id), args, f"{req.skill_id}({req.object_id})", self.step_details(req, gen_mode))
                if not ok:
                    return self._rejected(cid, req, args, note)
            with self.em.call_scope(cid):
                self._emit("tool_call_start", call_id=cid, turn=self.turn, skill=str(req.skill_id), args=args, tool_kind="skill",
                           catalogue_ref=f"skill:{req.skill_id}")  # fmt: skip
                self._emit("skill_start", request_id=req.request_id, skill=str(req.skill_id), object_id=req.object_id,
                           options={kk: v for kk, v in opts.items() if isinstance(v, (str, int, float, bool))})  # fmt: skip
                self._emit("skill_stage", request_id=req.request_id, skill=str(req.skill_id), stage="generate", status="running",
                           title="DreamControl (API-1)", summary=f"API-1 {gen_mode} request")  # fmt: skip
                self._emit("generation_status", skill=str(req.skill_id), stage="requested", elapsed_s=0.0, request_id=req.request_id,
                           mode=gen_mode, text=opts.get("motion_prompt"), prompt_source="request" if opts.get("motion_prompt") else "skill")  # fmt: skip
                t0 = time.time()
                last_before = getattr(executor, "last", None)
                try:
                    res = executor(req, k)
                except Exception as e:
                    self._emit("skill_stage", request_id=req.request_id, skill=str(req.skill_id), stage="generate", status="failed",
                               summary=f"{type(e).__name__}: {e}"[:300])  # fmt: skip
                    self._emit("tool_call_result", call_id=cid, turn=self.turn, skill=str(req.skill_id), status="failed",
                               error_code="INTERNAL", summary=f"{type(e).__name__}: {e}"[:300], duration_s=time.time() - t0)  # fmt: skip
                    self.n_failed += 1
                    raise
                dt = time.time() - t0
                last = getattr(executor, "last", None)
                last = dict(last) if isinstance(last, dict) and last is not last_before else {}  # walk steps keep no `last`
                walk = ((getattr(getattr(res, "provenance", None), "extra", None) or {}).get("walk")) or None
                if walk and not last:
                    last = {"object_id": walk.get("object_id"), "walk_displacement_m": walk.get("displacement_m"),
                            "walk_duration_s": walk.get("duration_s"), "walk_needed": walk.get("needed")}
                api1 = last.get("api1") or {}
                self._emit("generation_status", skill=str(req.skill_id), stage="done" if api1.get("state") == "SUCCEEDED" else "failed",
                           elapsed_s=float(api1.get("generation_s") or 0.0), request_id=req.request_id, mode=api1.get("mode") or gen_mode,
                           source=api1.get("source"), text=api1.get("prompt"), state=api1.get("state"))  # fmt: skip
                stages = step_stages(last, str(getattr(res.status, "value", res.status)))
                if not any(s["stage"] == "generate" for s in stages):
                    stages.append({"stage": "generate", "status": "skipped", "title": "DreamControl (API-1)",
                                   "summary": "no API-1 motion for this step (walk / hand step / failed before generation)"})  # fmt: skip
                for s in stages:
                    self._emit("skill_stage", request_id=req.request_id, skill=str(req.skill_id), **s)
                step_dir = Path(res.run_dir) if getattr(res, "run_dir", None) else None
                ref = (last.get("export") or {}).get("reference_dir")
                gate, why = None, None
                if self.gate is None:
                    why = "off (opt in per run: --sim-gate / the page's Sim check toggle)"
                elif step_dir is None or not ref:
                    why = "the step has no reference folder"
                elif str(getattr(res.status, "value", res.status)) != "SUCCEEDED":
                    why = "the step did not plan"
                else:
                    self._emit("skill_stage", request_id=req.request_id, skill=str(req.skill_id), stage="verify", status="running",
                               title="sim check (advisory; MuJoCo + deploy)", summary="MuJoCo sim2sim with the deploy binary (~1-2 min)")  # fmt: skip
                    try:
                        gate, why = self.gate(step_dir)
                    except Exception as e:  # noqa: BLE001 - advisory: a broken sim check is a note, never an aborted run
                        gate, why = None, f"sim check error (advisory): {type(e).__name__}: {e}"[:300]
                if step_dir is not None:
                    self.gates[step_dir.name] = gate
                self._emit("skill_stage", request_id=req.request_id, skill=str(req.skill_id), **gate_stage(gate, why))
                self._emit("skill_result", **skill_result_fields(res, dt, executor="real." + type(executor).__name__))
                st = str(getattr(res.status, "value", res.status))
                ok = st == "SUCCEEDED"  # the sim check is advisory: it never fails the step
                self.n_failed += 0 if ok else 1
                err = getattr(res, "error", None)
                self._emit("tool_call_result", call_id=cid, turn=self.turn, skill=str(req.skill_id), status="ok" if ok else "failed",
                           error_code=None if ok else (err.code.value if err is not None else st),
                           summary=(err.message if err is not None else st)[:300] + ("" if gate is None else " + sim check " + ("PASS" if gate.get("passed") else "FAIL (advisory)")),
                           duration_s=dt, data={"status": st, "step_dir": None if step_dir is None else step_dir.name})  # fmt: skip
            return res

        return run

    # ------------------------------------------------------------------------------------------------ end
    def execute_card(self, status: str, summary: str, numbers: dict[str, Any] | None = None) -> None:
        """A separate ``execute_on_robot`` tool card with one ``execute`` stage (``status``: ok / failed / skipped).

        Example:
            >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
            >>> s = MemorySink(); RealRunEvents(EventEmitter(s, "r"), ".", None).execute_card("skipped", "dry run")
            >>> [e.kind for e in s.events], s.events[1].stage
            (['tool_call_start', 'skill_stage', 'tool_call_result'], 'execute')
        """
        cid = self._call_id("execute_on_robot")
        with self.em.call_scope(cid):
            self._emit("tool_call_start", call_id=cid, turn=self.turn, skill="execute_on_robot", args={}, tool_kind="skill")
            self._emit("skill_stage", skill="execute_on_robot", stage="execute", status=status, title="robot execution",
                       summary=summary[:500], numbers={k: _num(v) for k, v in (numbers or {}).items()}, source="robot")  # fmt: skip
            self._emit("tool_call_result", call_id=cid, turn=self.turn, skill="execute_on_robot",
                       status="ok" if status in ("ok", "skipped") else "failed", summary=summary[:300], duration_s=0.0,
                       error_code=None if status in ("ok", "skipped") else "EXECUTION_FAILED")  # fmt: skip

    def finish(self, summary: dict[str, Any], status: str, success: bool | None) -> None:
        """``session_state`` + ``task_complete`` (always the last event).

        Example:
            >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
            >>> s = MemorySink(); RealRunEvents(EventEmitter(s, "r"), ".", None).finish({"ready": True}, "done", True)
            >>> [e.kind for e in s.events], s.events[-1].success
            (['session_state', 'task_complete'], True)
        """
        self._emit("session_state", state="finished" if success else "failed", detail=status)
        self._emit("task_complete", status=status, stop_reason=status, success=success,
                   summary=str(summary.get("headline") or "")[:500] or None,
                   metrics={"turns": self.turn, "tool_calls": self.n_calls, "failed_calls": self.n_failed,
                            "ready": summary.get("ready"), "plan_status": summary.get("status")})  # fmt: skip


def _safe(fn: Callable[[], Any]) -> Any:
    """``fn()``, or None when it raises (a sensor card must not break perception).

    Example:
        >>> _safe(lambda: 1), _safe(lambda: 1 / 0)
        (1, None)
    """
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return None
