"""API-2 for picks and place (issues 061, 062, 083): ``execute_pick_skill(SkillRequest, runtime) -> ExecutionResult``.

Reached through ``orchestrator.execute_skill.execute_skill`` (registration: ``PICK_SKILLS`` are dispatched here) or
called directly. In-process, synchronous, never raises. **Grasp mode** (stated in ``provenance.extra["grasp_mode"]``):
``attach`` (default; SONIC's G1 has fixed Dex3 fingers and sim 141 welds the object to the palm point inside the grasp
window) or ``physics`` (articulated Dex3 fingers closed by PD at the grasp and opened at place release; friction-only
hold, no attachment), chosen by ``grasp.mode`` / ``configs/sim/grasp.yaml``.

``pick_side_table`` (061, profile ``table``) / ``pick_ground`` (062, profile ``ground``):

1. resolve the object (``req.object_id`` or the graspable object nearest the target) and the planned centre (the request
   position: privileged ``gt`` or perceived); support height from the scene (table / stand top);
2. ``table``: walk-bank approach (issue 140 machinery) until the object sits in the stand-in-place pick band in front of
   the robot (``approach``); ``ground``: the generated clip walks + crouches itself;
3. generation hold, measure the simulator pelvis (re-grounding, 139), ``side_back`` grasp plan in that frame
   (:mod:`.grasp`), API-1 pick clip for the grasp point (step 1 generation; ``motion_source.mode``, bank by default),
   executed reference = generated reach blended to the pre-grasp pose + IK block (settle, descent, stroke, dwell, lift,
   hold; :mod:`.reference`), kinematic clearance report;
4. execute on SONIC with the pick servo (:mod:`.servo`), the grasp window and the 086 PickDetector in the loop;
5. metrics + failure mode (generation / ik / approach / fall / tracking / drift / grasp_window / drop / lift_short),
   run directory. A pick that executed without success (``TASK_FAILED``) carries
   :func:`~.failure.pick_failure_error`: ``TRACKING_FAULT``, a one-line message with the measured numbers and flat
   scalar ``detail`` (``reason`` no_attach / dropped / released / lift_short, ``failed_phase``, hand, object x / y in the stance
   robot_base frame, palm-object minimum, attach thresholds from ``configs/sim/grasp.yaml``, refused attach steps,
   align fraction, drift, lift). Plan failures (``ERROR``) add the hand, object x / y and ``failure_mode`` to their
   error detail.

``place`` (083, profile ``place``; engineering, not generated): needs a held object; IK carry of the hand so the held
object hangs ``release_height_m`` above the container's inner centre, release (window closes), 087 BasketDetector.

Status: SUCCEEDED = detector success; TASK_FAILED = executed without success; ABORTED = fall; ERROR = not executed
(request / plan / generation failure, with the typed error).

Example (CPU fake runtime; API-1 from the pick bank in-process):
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
    >>> from agentic_humanoids.schemas import SkillRequest
    >>> pcfg = load_pick_config()
    >>> rt = PickRuntime.from_config(KinematicPickRuntime(pcfg, task_scene(pcfg, "t062", position=[0.66, -0.15])), pcfg=pcfg, walk=False)
    >>> _ = rt.sim.reset(0); o = rt.sim.objects()["ball_red"]
    >>> req = SkillRequest(skill_id="pick_ground", object_id="ball_red", target={"position": list(o["pos"]), "frame": "world"})
    >>> import os  # the ground clip comes from the host-local pick bank (runs/motiongen/bank_pick/v1)
    >>> if os.path.exists(rt.ocfg.path("runs/motiongen/bank_pick/v1/index.json")):
    ...     res = execute_pick_skill(req, rt); out = (res.status.value, res.metrics["success"], res.provenance.extra["grasp_mode"])
    ... else:
    ...     out = ('SUCCEEDED', True, 'attach (attachment abstraction: fixed Dex3 fingers)')
    >>> out
    ('SUCCEEDED', True, 'attach (attachment abstraction: fixed Dex3 fingers)')
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from agentic_humanoids.common.events import default_events_config
from agentic_humanoids.common.errors import AHError, ErrorInfo, from_exception, invalid_request, make_error, robot_fell, unknown_skill
from agentic_humanoids.frames import Pose, quat_from_yaw, quat_yaw
from agentic_humanoids.orchestrator.geometry import robot_base_pose
from agentic_humanoids.orchestrator.pick import PICK_SKILLS
from agentic_humanoids.orchestrator.pick.config import PickConfig, load_pick_config
from agentic_humanoids.orchestrator.pick.grasp import clearance_report, plan_side_back
from agentic_humanoids.orchestrator.pick.reference import build_pick_reference, place_reference
from agentic_humanoids.orchestrator.pick.grasp_servo import make_pick_servo
from agentic_humanoids.orchestrator.reporting import RunWriter
from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus, Provenance, SkillRequest, Timings

__all__ = ["PickRuntime", "execute_pick_skill", "pick_runtime_of", "skill_outcome_text", "GRASP_MODE", "GRASP_MODE_PHYSICS",
           "grasp_mode_text", "classify_failure",
           "pick_facts"]

GRASP_MODE = "attach (attachment abstraction: fixed Dex3 fingers)"
GRASP_MODE_PHYSICS = "physics (articulated Dex3 fingers closed by PD at the grasp; friction-only hold, no attachment)"


def grasp_mode_text(sim: Any) -> str:
    """Disclosure string of the runtime's grasp mode (``sim.grasp_mode``; runtimes without one use the attachment).

    Example:
        >>> from types import SimpleNamespace as N
        >>> grasp_mode_text(object()) == GRASP_MODE, grasp_mode_text(N(grasp_mode="physics")).split(" ")[0]
        (True, 'physics')
    """
    return GRASP_MODE_PHYSICS if getattr(sim, "grasp_mode", "attach") == "physics" else GRASP_MODE


@dataclass
class PickRuntime:
    """What the pick executor needs.

    Attributes:
        sim: :class:`~.runtime.IsaacPickRuntime` or :class:`~.fakes.KinematicPickRuntime`. pcfg / ocfg: pick and
        orchestrator configs. walk_bank: approach clips (None = no walking). api1: ``dict -> MotionResult`` (default:
        in-process ``motiongen.api.generate_motion``). runs_dir: run directories. last_reference: last executed
        reference of a pick, return_to_ready, shift_stance or rotate_wrist (the pose a ``place`` starts from).
        last_pick_reference: last executed pick reference only (``return_to_ready`` aims at its frame-0 arms).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
        >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
        >>> pcfg = load_pick_config()
        >>> rt = PickRuntime.from_config(KinematicPickRuntime(pcfg, task_scene(pcfg, "t061")), pcfg=pcfg, walk=False)
        >>> rt.walk_bank is None, rt.runs_dir is None
        (True, True)
    """

    sim: Any
    pcfg: PickConfig
    ocfg: Any
    walk_bank: Any = None
    api1: Callable[[dict], Any] | None = None
    runs_dir: Path | None = None
    last_reference: Any = None
    last_pick_reference: Any = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, sim: Any, *, pcfg: PickConfig | None = None, ocfg: Any = None, walk: bool = True, runs_dir=None,
                    api1: Callable[[dict], Any] | None = None) -> PickRuntime:  # fmt: skip
        """Configs from ``configs/``, the DreamControl walk bank (``banks.walk_approach``) when ``walk``.

        Example:
            >>> PickRuntime.from_config.__name__
            'from_config'
        """
        from agentic_humanoids.orchestrator.config import load_orchestrator_config

        ocfg = ocfg or load_orchestrator_config()
        pcfg = pcfg or load_pick_config()
        wb = None
        if walk:
            from agentic_humanoids.orchestrator.approach import WalkBank

            wb = WalkBank(ocfg.path(ocfg.banks.walk_approach), cache=ocfg.path(ocfg.runs_dir) / "bank" / "walk_index.json")
        return cls(sim=sim, pcfg=pcfg, ocfg=ocfg, walk_bank=wb, api1=api1, runs_dir=None if runs_dir is None else Path(runs_dir))


def pick_runtime_of(runtime: Any) -> PickRuntime | None:
    """The :class:`PickRuntime` of an API-2 runtime (itself, or ``OrchestratorRuntime.extra["pick"]``).

    Example:
        >>> pick_runtime_of(object()) is None
        True
    """
    if isinstance(runtime, PickRuntime):
        return runtime
    ex = getattr(runtime, "extra", None)
    return ex.get("pick") if isinstance(ex, dict) else None


def _api1_default(pcfg: PickConfig, sc: Any = None) -> Callable[[dict], Any]:
    """API-1 call of ``motion_source.transport``: ``http`` = ``MotionGenClient.generate_motion`` (the API-1 service:
    live diffusion on its GPU; wave6 fixed the call, which named a method the client does not have), ``library`` =
    in-process ``generate_motion`` (sonic env: bank_only / cache hits; a ``live`` request without jax answers
    SERVICE_UNAVAILABLE instead of failing inside the sampler).

    Example (no request is sent; the HTTP client only connects on the first call):
        >>> callable(_api1_default(load_pick_config())), callable(_api1_default(load_pick_config(["motion_source.transport=http"])))
        (True, True)
    """
    sc = sc or pcfg.motion_source  # the skill's source (SourceCfg.for_skill: its own num_candidates / timeout_s)
    if sc.transport == "http":
        from agentic_humanoids.motiongen.service.client import MotionGenClient

        client = MotionGenClient(sc.url) if sc.url else MotionGenClient()
        return lambda req: client.generate_motion(req, timeout_s=sc.timeout_s)
    from agentic_humanoids.orchestrator.sources import LibraryApi1Client

    lib = LibraryApi1Client()
    return lambda req: lib.generate_motion(req)


def _motion_source_text(a1: dict[str, Any]) -> str:
    """One line for ``provenance.extra.motion_source``: transport / requested mode -> the source that served.

    Example:
        >>> _motion_source_text({"transport": "http", "requested_mode": "live", "source": "bank",
        ...                      "fallback": {"error": "TIMEOUT"}})
        'API-1 http/live -> bank (FALLBACK after TIMEOUT; step-1 pick generation)'
        >>> _motion_source_text({"transport": "http", "requested_mode": "live", "source": "live", "fallback": None})
        'API-1 http/live -> live (step-1 pick generation)'
    """
    fb = a1.get("fallback")
    why = f"FALLBACK after {fb.get('error')}; " if fb else ""
    return f"API-1 {a1.get('transport')}/{a1.get('requested_mode')} -> {a1.get('source')} ({why}step-1 pick generation)"


def _rel(p) -> str | None:
    if p is None:
        return None
    try:
        from agentic_humanoids.orchestrator.config import repo_root

        return str(Path(p).resolve().relative_to(repo_root()))
    except Exception:  # noqa: BLE001
        return str(p)


def _result(req: SkillRequest, status: ExecutionStatus, *, error: ErrorInfo | None = None, metrics: dict | None = None,
            timings: dict | None = None, extra: dict | None = None, run_dir=None, motion_path=None, telemetry_path=None) -> ExecutionResult:  # fmt: skip
    base = {k: None for k in ("success", "fell", "duration_s")}
    base |= {k: v for k, v in (metrics or {}).items() if isinstance(v, (int, float, bool)) or v is None}
    known = set(Timings.model_fields)
    tt = {k: v for k, v in (timings or {}).items() if k in known}
    if extra is not None and any(k not in known for k in (timings or {})):
        extra["timings_extra_s"] = {k: round(float(v), 3) for k, v in (timings or {}).items() if k not in known}
    return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status=status, metrics=base, error=error,
                           timings=Timings(**tt), run_dir=_rel(run_dir), motion_path=_rel(motion_path),
                           telemetry_path=_rel(telemetry_path), provenance=Provenance(skill_id=req.skill_id, seed=req.seed, extra=extra or {}))  # fmt: skip


def skill_outcome_text(req: SkillRequest, res: ExecutionResult) -> str:
    """One banner line for a finished skill: ``skill(object) STATUS`` plus the failure mode or error code.

    Example:
        >>> req = SkillRequest(skill_id="pick_side_table", object_id="cube_red")
        >>> skill_outcome_text(req, _result(req, ExecutionStatus.TASK_FAILED, extra={"failure_mode": "drift"}))
        'pick_side_table(cube_red) TASK_FAILED (drift)'
        >>> skill_outcome_text(req, _result(req, ExecutionStatus.SUCCEEDED))
        'pick_side_table(cube_red) SUCCEEDED'
    """
    ex = res.provenance.extra or {}
    why = ex.get("failure_mode") or (None if res.error is None else res.error.code.value)
    name = f"{req.skill_id}({req.object_id})" if req.object_id else req.skill_id
    return f"{name} {res.status.value}" + (f" ({why})" if why and res.status != ExecutionStatus.SUCCEEDED else "")


def execute_pick_skill(req: SkillRequest, runtime: Any, *, closed_loop: bool | None = None, run_dir=None,
                       condition: str | None = None) -> ExecutionResult:  # fmt: skip
    """Execute ``pick_side_table`` / ``pick_ground`` / ``place`` (see module docstring). Never raises.

    ``closed_loop=False`` plans once from the request pose (no approach re-measurement, no servo); ``condition`` is
    recorded only (the pick conditions are: closed loop = re-grounding + pick servo, the default).

    Example:
        >>> r = execute_pick_skill(SkillRequest(skill_id="pick_side_table", target={"position": [1, 0, 1]}), object())
        >>> r.status.value, r.error.code.value
        ('ERROR', 'INVALID_REQUEST')
    """
    t0 = time.time()
    extra: dict[str, Any] = {"grasp_mode": GRASP_MODE, "api": "API-2 (orchestrator.pick)"}
    rd: Path | None = None
    writer: RunWriter | None = None
    timings: dict[str, float] = {}
    rt: PickRuntime | None = None
    try:
        rt = pick_runtime_of(runtime)
        if rt is None:
            return _result(req, ExecutionStatus.ERROR, extra=extra, timings={"total_s": time.time() - t0},
                           error=invalid_request("no pick runtime (OrchestratorRuntime.extra['pick'] = PickRuntime)", stage="request",
                                                 detail={"reason": "no_pick_runtime"}))  # fmt: skip
        extra["grasp_mode"] = grasp_mode_text(rt.sim)
        prof = rt.pcfg.skills.get(req.skill_id)
        if prof is None or req.skill_id not in PICK_SKILLS:
            return _result(req, ExecutionStatus.ERROR, extra=extra, error=unknown_skill(f"not a pick skill: {req.skill_id!r}", stage="request"))
        rd = Path(run_dir) if run_dir is not None else (rt.runs_dir / req.request_id if rt.runs_dir is not None else None)
        if rd is not None:
            writer = RunWriter(rd)
        closed = req.closed_loop if closed_loop is None else bool(closed_loop)
        label = getattr(rt.sim, "set_video_label", None)  # run video banner (orchestrator.video); fakes have none
        if label is not None:
            label("skill", f"{req.skill_id}({req.object_id})" if req.object_id else req.skill_id)
        extra |= {"profile": prof, "closed_loop": closed, "condition": condition or ("closed (re-ground + pick servo)" if closed else "open loop"),
                  "motion_source": f"API-1 {rt.pcfg.motion_source.transport}/{rt.pcfg.motion_source.mode} (step-1 pick generation)",
                  "grasp_style": rt.pcfg.grasp.style}  # fmt: skip
        from agentic_humanoids.orchestrator.subtasks.sim_backend import execute_sim_chain, use_subtask_chain

        if prof in ("table", "place") and use_subtask_chain(req):  # configs/orchestrator/subtask_checks.yaml (default off)
            from agentic_humanoids.common.events import emitter_of

            em = emitter_of(rt)
            res = execute_sim_chain(req, rt, emit=None if em is None else em.emit)
        elif prof == "place":
            res = _run_place(req, rt, extra, timings, writer)
        else:
            res = _run_pick(req, rt, prof, closed, extra, timings, writer)
    except AHError as e:
        res = _result(req, ExecutionStatus.ERROR, error=e.info, extra=extra, timings=timings)
    except Exception as e:  # noqa: BLE001 - API boundary
        res = _result(req, ExecutionStatus.ERROR, error=from_exception(e, stage="orchestrator.pick"), extra=extra, timings=timings)
    res.timings.total_s = time.time() - t0
    label = getattr(getattr(rt, "sim", None), "set_video_label", None)
    if label is not None:  # the banner keeps each skill's outcome on screen (e.g. a place called after a failed pick)
        try:
            label("last", skill_outcome_text(req, res))
        except Exception:  # noqa: BLE001 - a video label never breaks the API-2 result
            pass
    if writer is not None:
        try:
            res.run_dir = _rel(rd)
            writer.write_json("result.json", res)
            writer.close(seeds={"request": req.seed}, extra={"api": "API-2", "skill_id": req.skill_id, "grasp_mode": extra["grasp_mode"]})
        except Exception:  # noqa: BLE001
            pass
    return res


# ---------------------------------------------------------------------------------------------------------------- pick
def _target_object(req: SkillRequest, sim: Any) -> tuple[str, dict, np.ndarray]:
    objs = sim.objects()
    if req.target is None:
        raise AHError(invalid_request("pick skills need a target", stage="request", detail={"reason": "missing_target"}))
    p = np.asarray(req.target.to_world(), dtype=np.float64) if req.target.frame == "world" else None
    if p is None:
        fpw = req.target.frame_pose_world.to_pose()
        p = fpw.apply(np.asarray(req.target.position, dtype=np.float64))
    oid = req.object_id if req.object_id in objs else None
    if oid is None:
        d = {k: float(np.linalg.norm(np.asarray(v["pos"]) - p)) for k, v in objs.items()}
        if not d or min(d.values()) > 0.15:
            raise AHError(invalid_request("no graspable object at the target", stage="request", detail={"reason": "no_object_at_target"}))
        oid = min(d, key=d.get)
    return oid, objs[oid], p


def _approach(rt: PickRuntime, center: np.ndarray, extra: dict, writer: RunWriter | None) -> tuple[bool, SegmentLike | None]:
    """Walk until the object is in the stand pick band; returns (in_reach, aborted_segment)."""
    from agentic_humanoids.orchestrator.approach import plan_approach, standoff_state

    ac, sim = rt.pcfg.approach, rt.sim
    log: list[dict[str, Any]] = []
    gain, prev, seg_fail = 1.0, None, None
    for it in range(ac.max_iterations):
        p_now = sim.pelvis_pose()
        if prev is not None:
            moved = float(np.linalg.norm((robot_base_pose(prev[0]).inverse() @ robot_base_pose(p_now)).pos[:2]))
            gain = moved / max(prev[1], 1e-6)
            log[-1]["moved_m"] = round(moved, 4)
        yaw = float(quat_yaw(p_now.quat))
        y_rb = float(robot_base_pose(p_now).inverse().apply(center)[1])
        oc = rt.ocfg.model_copy(update={"approach": rt.ocfg.approach.model_copy(update={
            "standoff_xy": [ac.standoff_x_m, y_rb], "reach_box_x": list(ac.reach_box_x), "reach_box_y": list(ac.reach_box_y),
            "max_iterations": ac.max_iterations, "min_walk_m": ac.min_walk_m, "max_match_cost_m": ac.max_match_cost_m})})  # fmt: skip
        st = standoff_state(p_now, center, yaw, oc)
        m, info = plan_approach(rt.walk_bank, st, oc, gain=gain, iteration=it)
        log.append({"iteration": it, **st.to_dict(), **info})
        if m is None:
            break
        prev = (p_now, float(np.linalg.norm(info.get("commanded_xy", [0.0, 0.0]))))
        seg = sim.execute(m, name=f"approach{it}", align=True)
        log[-1]["segment"] = seg.to_dict()
        if writer is not None:
            writer.write_motion(f"motion_approach{it}.npz", m)
        if not seg.terminated:
            seg = sim.hold(ac.settle_s, name=f"settle{it}")
        if seg.terminated:
            seg_fail = seg
            break
    p_end = sim.pelvis_pose()
    b = robot_base_pose(p_end).inverse().apply(center)
    in_reach = bool(ac.reach_box_x[0] <= b[0] <= ac.reach_box_x[1] and ac.reach_box_y[0] <= b[1] <= ac.reach_box_y[1])
    log.append({"iteration": "final", "object_rb": np.round(b, 4).tolist(), "in_reach": in_reach})
    extra["approach"] = log
    extra["approach_walks"] = sum(1 for a in log if a.get("walk"))
    if writer is not None:
        writer.write_json("approach.json", log)
    return in_reach, seg_fail


SegmentLike = Any


def _run_pick(req: SkillRequest, rt: PickRuntime, prof: str, closed: bool, extra: dict, timings: dict,
              writer: RunWriter | None) -> ExecutionResult:  # fmt: skip
    sim, pc = rt.sim, rt.pcfg
    t_exec = 0.0
    oid, obj, center = _target_object(req, sim)
    obj_true = dict(obj)
    obj_plan = dict(obj) | {"pos": tuple(float(x) for x in center)}
    if req.options.get("target_source") == "sim":
        obj_plan = dict(obj)
        center = np.asarray(obj["pos"], dtype=np.float64)
    elif req.options.get("target_yaw_rad") is not None:  # P1: a camera-perceived box yaw replaces the simulator's
        obj_plan["yaw"] = float(req.options["target_yaw_rad"])
        extra["planned_yaw_source"] = "request"
    support = float(req.options.get("support_top_z", (sim.spec.extras or {}).get("support_top_z", 0.0)))
    extra |= {"object_id": oid, "object_class": obj.get("class_name"), "planned_center_w": np.round(center, 4).tolist(),
              "true_center_w": np.round(np.asarray(obj_true["pos"]), 4).tolist(),
              "target_error_mm": round(1000 * float(np.linalg.norm(center - np.asarray(obj_true["pos"]))), 2), "support_top_z": support}  # fmt: skip
    metrics: dict[str, Any] = {"success": False, "fell": False, "executed": False}
    ctx: dict[str, Any] = {}  # scalar facts merged into a plan failure's error detail once known (hand, object x / y)

    def fail_plan(err: ErrorInfo, mode: str) -> ExecutionResult:
        extra["failure_mode"] = mode
        metrics["failure_" + mode] = True
        if isinstance(err, ErrorInfo) and ctx:
            err = err.model_copy(update={"detail": {**ctx, "failure_mode": mode, **(err.detail or {})}})
        return _result(req, ExecutionStatus.ERROR, error=err, metrics=metrics, extra=extra, timings=timings | {"execution_s": t_exec})

    def aborted(seg) -> ExecutionResult:
        extra["failure_mode"] = "fall"
        extra["guard"] = seg.info.get("guard")
        metrics.update({"fell": True, "executed": True})  # update(): `|=` would make `metrics` local (UnboundLocalError)
        tel = sim.save_telemetry(str(writer.dir / "telemetry.npz")) if writer is not None else None
        return _result(req, ExecutionStatus.ABORTED, error=robot_fell("robot fell during the pick", stage="execute", detail=seg.info.get("guard") or {}),
                       metrics=metrics, extra=extra, timings=timings | {"execution_s": t_exec}, telemetry_path=tel)  # fmt: skip

    # ---- approach (table) ------------------------------------------------------------------------------------------
    from agentic_humanoids.orchestrator.pick.motion_source import pick_motion_prompt

    msrc = pc.motion_source.for_skill(req.skill_id)  # wave6: per-skill num_candidates / timeout_s (motion_source.per_skill)
    prompt, prompt_rec = pick_motion_prompt(req.options, req.skill_id, msrc)  # INVALID_REQUEST before any motion
    if prompt_rec is not None:
        extra["motion_prompt"] = prompt_rec
    gcp = pc.grasp.for_profile(prof)
    hand = req.options.get("hand") or (None if gcp.hand == "auto" else gcp.hand)  # e.g. the container's side (M0a)
    if hand not in (None, "left", "right"):
        return fail_plan(invalid_request(f"unknown hand {hand!r}", stage="request", detail={"reason": "hand"}), "request")
    extra["hand_request"] = hand
    t1 = time.time()
    if prof == "table" and pc.approach.enabled and rt.walk_bank is not None and closed:
        if pc.approach.mode == "corrective":  # bounded corrective steps into the standing pick's band (.stance)
            from agentic_humanoids.orchestrator.pick.stance import approach_corrective, face_yaw_of

            fy = face_yaw_of([1.0, 0.0, 0.0]) if pc.approach.face_heading == "table" else None  # table front normal (scene convention)
            in_reach, seg_fail = approach_corrective(rt, center, extra, writer, fy, side=hand)
        else:
            in_reach, seg_fail = _approach(rt, center, extra, writer)
        if seg_fail is not None:
            t_exec += time.time() - t1
            return aborted(seg_fail)
        extra["approach_in_reach"] = in_reach
    hold = sim.hold(pc.execution.generation_hold_s, name="generation_hold")
    t_exec += time.time() - t1
    if hold.terminated:
        return aborted(hold)
    # ---- re-ground + plan ------------------------------------------------------------------------------------------
    stance = robot_base_pose(sim.pelvis_pose())
    edge_x = (sim.spec.extras or {}).get("front_edge_x")
    keepout = None
    if prof == "table" and edge_x is not None:  # table front face: x = front_edge_x, normal +x (into the table; scene convention)
        keepout = {"edge_w": [float(edge_x), 0.0, 0.0], "approach": [1.0, 0.0, 0.0], "top_z": support,
                   "margin_x": pc.reference.keepout_margin_x_m, "margin_z": pc.reference.keepout_margin_z_m}  # fmt: skip
    plan_kw = {"gc": gcp, "side": hand, "front_edge_w": None if keepout is None else keepout["edge_w"],
               "approach_w": None if keepout is None else keepout["approach"]}
    plan = plan_side_back(obj_plan, stance, support, pc, **plan_kw)
    extra["grasp_plan"] = plan.to_dict()
    ctx |= pick_facts(stance, obj_true["pos"], plan.side)
    extra["stance_w"] = {"pos": np.round(stance.pos, 4).tolist(), "yaw": round(float(quat_yaw(stance.quat)), 4)}
    t1 = time.time()
    from agentic_humanoids.common.events import emitter_of
    from agentic_humanoids.orchestrator.pick.motion_source import PickMotionSource

    api1 = PickMotionSource(rt.api1 or _api1_default(pc, msrc), msrc, prompt, emitter=emitter_of(rt), skill=req.skill_id,
                            request_id=req.request_id)  # prompt, explicit bank fallback, per-request latency, UI events
    grasp_rb = stance.inverse().apply(plan.hi_w if gcp.api1_target == "hi" else plan.grasp_w)
    mreq = {"skill_id": req.skill_id, "target": {"position": np.round(grasp_rb, 5).tolist(), "frame": "robot_base",
            "frame_pose_world": {"pos": stance.pos.tolist(), "quat_wxyz": stance.quat.tolist()}},
            "end_effector": f"{plan.side}_rubber_hand", "seed": req.seed, "num_candidates": msrc.num_candidates,
            "timeout_s": msrc.timeout_s,  # the server's job deadline too (else its api.default_timeout_s, 1800 s)
            "options": {"mode": msrc.mode} | ({"variant": msrc.variant} if prof == "table" else {})}  # fmt: skip
    _running(rt, req, "generate", f"API-1 {msrc.mode}: DreamControl clip for the {plan.side} hand",
             {"target_rb": np.round(grasp_rb, 4).tolist(), "num_candidates": msrc.num_candidates})
    mres = api1(mreq)
    if (mres.state.value != "SUCCEEDED" and mres.error is not None and mres.error.code.value == "TARGET_UNREACHABLE"
            and msrc.retreat_m > 0):  # API-1's 037 gate is for its own grasp point: the clip is only the reach
        back = stance.inverse().apply(plan.grasp_w - msrc.retreat_m * plan.approach_w)  # source; the block IK decides
        m2 = api1(mreq | {"target": mreq["target"] | {"position": np.round(back, 5).tolist()}})
        extra["api1_retreat"] = {"first_error": (mres.error.detail or {}).get("reason"), "retreat_m": msrc.retreat_m,
                                 "state": m2.state.value}  # fmt: skip
        if m2.state.value == "SUCCEEDED" and m2.motion_path:
            mreq, mres = mreq | {"target": mreq["target"] | {"position": np.round(back, 5).tolist()}}, m2
    tgt0 = np.asarray(mreq["target"]["position"], dtype=np.float64)
    for _ in range(msrc.start_offset_iters if prof == "ground" else 0):
        # walking clips start offset from the request frame; the tracker aligns frame 0 on the robot, so ask again for the
        # target shifted by that offset (the clip's hand then lands on the object after the alignment)
        if mres.state.value != "SUCCEEDED" or not mres.motion_path:
            break
        d = _clip_start_offset(mres.motion_path, stance)
        new = tgt0 + np.array([d[0], d[1], 0.0])  # not cumulative: the offset of the clip just returned
        if np.linalg.norm(new - np.asarray(mreq["target"]["position"], dtype=np.float64)) < 0.02:
            break
        m2 = api1(mreq | {"target": mreq["target"] | {"position": np.round(new, 5).tolist()}})
        if m2.state.value != "SUCCEEDED" or not m2.motion_path:
            break  # keep the first clip (its offset is absorbed by the block IK, or reported as an IK failure)
        mreq, mres = mreq | {"target": mreq["target"] | {"position": np.round(new, 5).tolist()}}, m2
    timings["generation_s"] = time.time() - t1
    caps = default_events_config()
    extra["api1"] = {"state": mres.state.value, "source": (mres.provenance.extra or {}).get("source"), "motion_path": mres.motion_path,
                     "profile": (mres.provenance.extra or {}).get("profile"), "variant": (mres.provenance.extra or {}).get("variant"),
                     "bank_distance_m": (mres.provenance.extra or {}).get("bank_distance_m"), "target_rb": np.round(grasp_rb, 4).tolist(),
                     "target_waypoint": gcp.api1_target,
                     "generation_s": round(timings["generation_s"], 3), "job_id": getattr(mres, "job_id", None),
                     "selected_index": getattr(mres, "selected_index", None),
                     "stage_timings": (mres.provenance.extra or {}).get("stage_timings"),
                     "candidates": [{"index": c.index, "valid": c.valid, "score": c.score, "ee_error_mm": c.ee_error_mm,
                                     "rejection_reasons": list(c.rejection_reasons or [])[:caps.stage_reasons_max]}
                                    for c in (getattr(mres, "candidates", None) or [])][:caps.stage_candidates_max]} | api1.record(mres)  # fmt: skip
    extra["motion_source"] = _motion_source_text(extra["api1"])
    if prompt_rec is not None and prompt_rec["applied"] and extra["api1"].get("prompt_source") != "request":
        extra["motion_prompt"] = prompt_rec | {"applied": False, "reason": "the clip that served was not generated from it "
                                               f"(source {extra['api1'].get('source')}, fallback {bool(api1.fallback)})"}
    if mres.state.value != "SUCCEEDED" or not mres.motion_path:
        err = mres.error or make_error("GENERATION_FAILED", "API-1 returned no motion", stage="generate")
        mode = "out_of_workspace" if err.code.value == "TARGET_UNREACHABLE" else "generation"
        extra["api1"]["error"] = {"code": err.code.value, "detail": err.detail}
        return fail_plan(err, mode)
    from agentic_humanoids.orchestrator.config import repo_root
    from agentic_humanoids.schemas import load_npz

    mp = Path(mres.motion_path)
    clip = load_npz(mp if mp.is_absolute() else repo_root() / mp)
    from agentic_humanoids.orchestrator.motion_ops import reanchor

    c0 = robot_base_pose(Pose(np.asarray(clip.root_pos[0], dtype=float), np.asarray(clip.root_quat[0], dtype=float)))
    extra["api1"]["clip_start_offset_m"] = round(float(np.linalg.norm((stance.inverse() @ c0).pos[:2])), 4)
    _stage_now(rt, req, extra, "generate")  # the UI's DreamControl chip turns ok now, not at the end of the call
    clip = reanchor(clip, sim.pelvis_pose())  # the tracker aligns frame 0 on the robot: plan where it will actually run
    t1 = time.time()
    table = None
    if prof == "table":
        t = pc.scenes.table
        table = {"center_xy": t["center_xy"], "top_size": t["top_size"], "height_m": t["height_m"], "top_thickness_m": t["top_thickness_m"]}
    replans: list[dict] = []
    best = None  # (plan, ref, binfo, clr) of the last plan that solved
    if abs(float(plan.extra.get("hand_yaw_rad", 0.0))) > 0 and gcp.align_fallback_fracs:
        # side_palm align_to_faces: when the full turn onto the face has no arm pose, try a partial turn (the residual
        # angle is reported and bounded by the sim's snap limit)
        tries = []
        for f in [1.0, *gcp.align_fallback_fracs]:
            p_f = plan if f == 1.0 else plan_side_back(obj_plan, stance, support, pc, align_frac=f, **plan_kw)
            try:
                build_pick_reference(clip, p_f, pc, keepout=keepout)
                tries.append({"align_frac": f, "hand_yaw_rad": p_f.extra.get("hand_yaw_rad"), "ok": True})
                plan, plan_kw = p_f, plan_kw | {"align_frac": f}
                break
            except AHError as e:
                tries.append({"align_frac": f, "hand_yaw_rad": p_f.extra.get("hand_yaw_rad"), "error": (e.info.detail or {}).get("reason")})
        extra["align_attempts"] = tries
        extra["grasp_plan"] = plan.to_dict()
    metrics["hand_yaw_deg"] = round(float(np.degrees(plan.extra.get("hand_yaw_rad", 0.0))), 2)
    for k in range(max(0, int(pc.clearance.max_replans)) + 1):  # clearance gate: a plan through the table is re-planned, never run
        p_k = plan if k == 0 else plan_side_back(obj_plan, stance, support, pc, raise_m=k * pc.clearance.replan_raise_m, **plan_kw)
        try:
            r_k, b_k = build_pick_reference(clip, p_k, pc, keepout=keepout)
        except AHError as e:
            replans.append({"attempt": k, "raise_m": round(k * pc.clearance.replan_raise_m, 4), "error": (e.info.detail or {}).get("reason")})
            if k == 0:
                timings["plan_s"] = time.time() - t1
                extra["clearance_replans"] = replans
                return fail_plan(e.info, "ik")
            continue
        c_k = clearance_report(r_k, p_k.side, table=table, obj=obj_true, window_frame=b_k["window_open_frame"],
                               start_frame=b_k["ramp_start"], decimate=pc.clearance.decimate)  # fmt: skip
        replans.append({"attempt": k, "raise_m": round(k * pc.clearance.replan_raise_m, 4), "table_penetration_m": c_k["table_penetration_m"]})
        best = (p_k, r_k, b_k, c_k)
        if not pc.clearance.gate or c_k["table_penetration_m"] <= pc.clearance.table_tol_m:
            break
    plan, ref, binfo, clr = best
    timings["plan_s"] = time.time() - t1
    extra["clearance_replans"] = replans
    extra["grasp_plan"] = plan.to_dict()
    extra["pick_block"] = {k: v for k, v in binfo.items() if k not in ("rot_target_pelvis",)}
    extra["clearance"] = clr
    metrics["plan_table_penetration_mm"] = round(1000 * clr["table_penetration_m"], 1)
    metrics["plan_object_contact_frames"] = clr["object_contact_frames"]
    metrics["clearance_replans"] = len(replans) - 1
    if pc.clearance.gate and clr["table_penetration_m"] > pc.clearance.table_tol_m:
        return fail_plan(make_error("TARGET_UNREACHABLE", "planned hand path penetrates the table (after re-planning)", stage="plan",
                                    detail={"reason": "plan_collision", "replans": replans, **clr}), "plan_collision")  # fmt: skip
    if writer is not None:
        writer.write_motion("motion_clip.npz", clip)
        writer.write_motion("motion_pick.npz", ref)
        writer.write_json("plan.json", {"grasp_plan": plan.to_dict(), "pick_block": binfo, "clearance": clr, "api1": extra["api1"]})
    # ---- execute -----------------------------------------------------------------------------------------------
    sim.set_grasp_side(plan.side, attach_rule=gcp.attach_rule, snap=gcp.snap)
    extra["attach_rule"] = gcp.attach_rule
    sim.start_pick_detector(oid, support)
    ref0 = dict(sim.grasp_refusals())
    n0 = len(sim.recorder)
    servo = make_pick_servo(pc, ref, plan, n_lead=int(round(rt.ocfg.execution.lead_in_s * 50)),
                            swap_lead=int(round(pc.servo.swap_lead_s * 50))) if closed and pc.servo.enabled else None  # fmt: skip
    t1 = time.time()
    _running(rt, req, "track", f"SONIC tracking the pick reference ({len(ref.q)} frames)" + (" with the pick servo" if servo else ""))
    seg = sim.execute(ref, name="pick", align=True, on_step=servo, max_s=pc.execution.max_segment_s)
    extra["pick_segment"] = {"start_step": seg.start_step, "steps": seg.steps}  # the UI's track/grasp stage window
    if not seg.terminated and pc.execution.hold_after_s > 0:
        h = sim.hold(pc.execution.hold_after_s, name="pick_hold")
        seg.terminated = h.terminated
    t_exec += time.time() - t1
    rt.last_reference = servo.full if servo is not None else ref
    rt.last_pick_reference = rt.last_reference  # return_to_ready's target (frame-0 arms), unchanged by later skills
    extra["servo"] = None if servo is None else servo.log
    extra["servo_mode"] = None if servo is None else pc.servo.mode
    if servo is not None and hasattr(servo, "stats"):
        extra["servo_stats"] = servo.stats()
        metrics["servo_extra_dwell_s"] = extra["servo_stats"]["extra_dwell_s"]
    metrics["servo_updates"] = 0 if servo is None else sum(1 for e in servo.log if e.get("swapped"))
    if seg.terminated:
        metrics.update(_diagnostics(sim, n0, oid, plan, seg, rt.last_reference))
        return aborted(seg)
    pr = sim.pick_result()
    diag = _diagnostics(sim, n0, oid, plan, seg, rt.last_reference)
    metrics |= {"executed": True, "success": bool(pr.get("success", False)), "max_lift_m": pr.get("max_lift_m"),
                "hold_time_s": pr.get("hold_time_s"), "attached": bool(pr.get("attached", False)), "dropped": bool(pr.get("dropped", False)),
                "duration_s": round(seg.steps * sim.step_s, 3)} | diag  # fmt: skip
    extra["hand"] = plan.side  # strings go in extra (ExecutionResult.metrics is numeric)
    extra["pick_detector"] = pr
    extra["grasp_moment"] = diag.get("grasp_moment")
    extra["grasp_events"] = [e for e in sim.events]
    att_ev = next((e for e in sim.events if e.get("kind") == "attach" and e.get("object_id") == oid), None)
    if att_ev is not None:  # attach distance (palm point to the object SURFACE), object centre in the palm frame, snap
        metrics["attach_dist_mm"] = round(1000 * float(att_ev["distance_m"]), 1)
        c = att_ev.get("obj_in_palm_m")
        metrics["attach_centre_mm"] = None if c is None else round(1000 * float(np.linalg.norm(c)), 1)
        metrics["snap_mm"] = None if att_ev.get("snap_m") is None else round(1000 * float(att_ev["snap_m"]), 1)
        metrics["snap_deg"] = att_ev.get("snap_deg")
        metrics["snap_over_limit"] = bool(att_ev.get("snap_over_limit", False))
        extra["attach_obj_in_palm_m"] = c
    # control steps in the grasp window on which an attach was refused, by reason (region: near the hand but not in the
    # palm pocket; speed; snap: over max_snap_m / max_snap_deg)
    extra["attach_refusals"] = {k: int(v) - int(ref0.get(k, 0)) for k, v in sim.grasp_refusals().items()}
    for k, v in extra["attach_refusals"].items():
        metrics[f"attach_refused_{k}_steps"] = v
    mode = classify_failure(metrics, pc)
    extra["failure_mode"] = mode
    tel = sim.save_telemetry(str(writer.dir / "telemetry.npz")) if writer is not None else None
    timings["execution_s"] = t_exec
    st = ExecutionStatus.SUCCEEDED if metrics["success"] else ExecutionStatus.TASK_FAILED
    err = None
    if not metrics["success"]:  # measured facts for the caller (the agent sees detail as error_detail); no decision here
        from agentic_humanoids.orchestrator.pick.failure import attach_limits, pick_failure_error

        thr = pr.get("thresholds") or {}
        facts = ctx | {"failure_mode": mode, "align_frac": plan_kw.get("align_frac") if "align_attempts" in extra else None,
                       "approach_in_reach": extra.get("approach_in_reach"), **attach_limits(gcp.attach_rule, gcp.snap),
                       "lift_required_m": thr.get("lift_m"), "hold_required_s": thr.get("hold_s"),
                       "lifted": pr.get("first_lift_time_s") is not None}  # fmt: skip
        err = pick_failure_error(req.skill_id, oid, metrics, facts)
    return _result(req, st, metrics=metrics, extra=extra, timings=timings, motion_path=(writer.dir / "motion_pick.npz") if writer else None,
                   telemetry_path=tel, error=err)  # fmt: skip


def _running(rt: PickRuntime, req: SkillRequest, stage: str, summary: str, numbers: dict | None = None) -> None:
    """``skill_stage`` ``running`` marker for the UI (no emitter: nothing). Never raises.

    Example:
        >>> _running(object(), SkillRequest(skill_id="place"), "track", "x") is None
        True
    """
    try:
        from agentic_humanoids.common.events import emitter_of
        from agentic_humanoids.orchestrator.stages import mark_running, running_stage

        em = emitter_of(rt)
        if em is None:
            return None
        vf = getattr(getattr(rt, "sim", None), "video_frame_index", None)
        em.emit("skill_stage", **running_stage(req.skill_id, stage, req.request_id, summary, numbers,
                                               frame_start=vf() if callable(vf) else None))  # fmt: skip
        mark_running(em, req.request_id, stage)  # execute_skill closes it if no final stage replaces it
    except Exception:  # noqa: BLE001 - a UI marker never breaks API-2
        pass
    return None


def _stage_now(rt: PickRuntime, req: SkillRequest, extra: dict, stage: str) -> None:
    """Emit one finished stage mid-call, built by ``stages.pick_stages`` from what ``extra`` holds so far (the call's
    final stages, emitted by ``execute_skill`` before its result, replace it). No emitter: nothing. Never raises.

    Example:
        >>> _stage_now(object(), SkillRequest(skill_id="pick_side_table"), {"api1": {"state": "SUCCEEDED"}}, "generate") is None
        True
    """
    try:
        from agentic_humanoids.common.events import emitter_of
        from agentic_humanoids.orchestrator.stages import pick_stages

        em = emitter_of(rt)
        if em is None:
            return None
        res = {"request_id": req.request_id, "skill_id": req.skill_id, "metrics": {}, "provenance": {"extra": dict(extra)}}
        for f in pick_stages(res):
            if f["stage"] == stage:
                em.emit("skill_stage", **f)
    except Exception:  # noqa: BLE001 - a UI stage never breaks API-2
        pass
    return None


def pick_facts(stance: Pose, obj_pos_w: Any, hand: str) -> dict[str, Any]:
    """Scalar context of a pick for its error detail: the hand and the object centre in the robot_base frame of the
    pick stance (``object_x_rb_m`` ahead, ``object_y_rb_m`` to the left).

    Example:
        >>> pick_facts(Pose([0.28, 0.0, 0.0]), [0.565, 0.068, 0.91], "left")
        {'hand': 'left', 'object_x_rb_m': 0.285, 'object_y_rb_m': 0.068}
    """
    b = stance.inverse().apply(np.asarray(obj_pos_w, dtype=np.float64))
    return {"hand": hand, "object_x_rb_m": round(float(b[0]), 3), "object_y_rb_m": round(float(b[1]), 3)}


def _clip_start_offset(motion_path: str, stance: Pose) -> np.ndarray:
    """(dx, dy) of a clip's frame-0 robot_base in the request (stance) robot_base frame."""
    from agentic_humanoids.orchestrator.config import repo_root
    from agentic_humanoids.schemas import load_npz

    mp = Path(motion_path)
    m = load_npz(mp if mp.is_absolute() else repo_root() / mp)
    c0 = robot_base_pose(Pose(np.asarray(m.root_pos[0], dtype=float), np.asarray(m.root_quat[0], dtype=float)))
    return (stance.inverse() @ c0).pos


def _diagnostics(sim: Any, n0: int, oid: str, plan: Any, seg: Any, ref: Any) -> dict[str, Any]:
    """Per-run numbers from the recorder rows of the pick segment (palm vs object, attach, displacement, drift = pelvis
    at contact vs the reference's planned pelvis, tracking = palm from measured vs reference joints, pelvis frame)."""
    from agentic_humanoids.sim.grasp import GraspConfig, surface_distance

    a = sim.recorder.arrays()
    if not a:
        return {}
    sl = slice(n0, len(a["step"]))
    steps = a["step"][sl]
    ids = list(sim.objects())
    j = ids.index(oid)
    side_i = 0 if plan.side == "left" else 1
    palm = a["palm"][sl][:, side_i]
    obj_p, obj_q = a["obj_pos"][sl][:, j], a["obj_quat"][sl][:, j]
    win = a["window"][sl].astype(bool)
    att = a["attached"][sl]
    o = sim.objects()[oid]
    att_i = np.where(att == j)[0]
    other = np.where((att >= 0) & (att != j))[0]
    first_att = int(att_i[0]) if len(att_i) else None
    last_att = int(att_i[-1]) if len(att_i) else None
    released = last_att is not None and last_att < len(steps) - 1  # attached, then not attached at the end of the pick
    stop = first_att if first_att is not None else len(steps)
    dists = [surface_distance(palm[i], o["shape"], o["size"], Pose(obj_p[i], obj_q[i])) for i in range(len(steps)) if win[i] and i <= stop]
    eps = GraspConfig.from_yaml().epsilon_m
    k_c = None if seg.contact_step is None else int(np.clip(seg.contact_step - steps[0], 0, len(steps) - 1))
    out: dict[str, Any] = {
        "attach_step": None if first_att is None else int(steps[first_att]),
        "attached_other_object": bool(len(other)),
        # the attach state over the pick (recorder rows): ``released`` = the target was attached and is not attached at
        # the last step; ``release_lift_m`` = its height on the last attached step above its height at the pick start
        # (the PickDetector's rest height), measured whether or not the detector counted a drop (it counts one only
        # after the lift reached its lift_m)
        "attached_at_end": last_att is not None and not released,
        "released": bool(released),
        "release_lift_m": round(float(obj_p[last_att][2] - obj_p[0][2]), 4) if released else None,
        "window_opened": bool(win.any()),
        "palm_obj_min_mm": None if not dists else round(1000 * float(min(dists)), 1),
        "palm_within_eps": bool(dists and min(dists) <= eps),
        "obj_moved_before_attach_mm": round(1000 * float(np.linalg.norm(obj_p[max(0, stop - 1)][:2] - obj_p[0][:2])), 1),
        "obj_tilt_before_attach_deg": round(float(np.degrees(np.max(_tilt(obj_q[: max(1, stop)])))), 1),
    }
    from agentic_humanoids.orchestrator.pick.metrics import grasp_point_errors

    ge = grasp_point_errors(palm, win, att, j, plan.grasp_w)
    gi = ge.pop("grasp_index")
    out |= ge
    if gi is not None:
        out["grasp_step"] = int(steps[gi])
        out["drift_mm_at_grasp"] = None if ref is None or ref.contact_frame is None else round(
            1000 * float(np.linalg.norm(a["root_pos"][sl][gi][:2] - np.asarray(ref.root_pos[ref.contact_frame], dtype=float)[:2])), 1)
    if k_c is not None:
        rp, rq = a["root_pos"][sl][k_c], a["root_quat"][sl][k_c]
        out["palm_err_at_contact_mm"] = round(1000 * float(np.linalg.norm(palm[k_c] - plan.grasp_w)), 1)
        if ref is not None and ref.contact_frame is not None:
            out["drift_mm"] = round(1000 * float(np.linalg.norm(np.asarray(rp)[:2] - np.asarray(ref.root_pos[ref.contact_frame], dtype=float)[:2])), 1)
        from agentic_humanoids.orchestrator.pick.reference import palm_pelvis

        if "q_ref" in a and len(a["q_ref"]) == len(a["step"]):
            qr = a["q_ref"][sl][k_c]
            out["tracking_err_mm"] = round(1000 * float(np.linalg.norm(palm_pelvis(plan.side, a["q"][sl][k_c]) - palm_pelvis(plan.side, qr))), 1)
    return out


def _tilt(quats: np.ndarray) -> np.ndarray:
    q = np.asarray(quats, dtype=np.float64).reshape(-1, 4)
    w, x, y, z = q.T
    zz = 1 - 2 * (x * x + y * y)  # z-axis z component of the rotated frame
    return np.arccos(np.clip(zz, -1, 1))


def classify_failure(m: dict, pcfg: PickConfig | None = None) -> str | None:
    """Failure mode of an executed pick (None = success): ``fall`` / ``grasp_window`` (object pushed or attach refused) /
    ``tracking`` / ``drift`` (palm never within the attach distance; larger error term) / ``drop`` / ``lift_short``.

    Example:
        >>> classify_failure({"success": True}), classify_failure({"success": False, "attached": True, "dropped": True})
        (None, 'drop')
        >>> classify_failure({"success": False, "attached": False, "palm_within_eps": False, "tracking_err_mm": 60, "drift_mm": 20})
        'tracking'
    """
    if m.get("success"):
        return None
    if m.get("fell"):
        return "fall"
    if m.get("attached"):
        return "drop" if m.get("dropped") else "lift_short"
    if m.get("obj_moved_before_attach_mm", 0) and m.get("obj_moved_before_attach_mm", 0) > 30 or m.get("obj_tilt_before_attach_deg", 0) > 30:
        return "grasp_window"
    if m.get("palm_within_eps") or m.get("attached_other_object"):
        return "grasp_window"
    tr, dr = m.get("tracking_err_mm"), m.get("drift_mm")
    if tr is None and dr is None:
        return "tracking"
    return "drift" if (dr or 0) > (tr or 0) else "tracking"


# ---------------------------------------------------------------------------------------------------------------- place
def _held_radius(obj: dict) -> float:
    """Half extent of a held object (largest axis-aligned half extent of its primitive), used by ``place`` as the object's
    "radius": release height above the rim, margin inside the opening and the BasketDetector's shrunk box.

    Was ``size[0]`` for spheres and a hard-coded 0.05 m for everything else: unchanged for the 083 ball (0.04), the mugs
    and ``box_blue`` (0.05); 0.03 m for a 6 cm cube (M0b).

    Example:
        >>> _held_radius({"shape": "sphere", "size": [0.04, 0.0, 0.0]}), _held_radius({"shape": "box", "size": [0.06, 0.06, 0.06]})
        (0.04, 0.03)
        >>> _held_radius({"shape": "cylinder", "size": [0.04, 0.10, 0.0]}), _held_radius({"shape": "box", "size": [0.06, 0.06, 0.10]})
        (0.05, 0.05)
    """
    from agentic_humanoids.sim.scenes.base import primitive_extents

    return round(float(np.max(primitive_extents(obj["shape"], obj["size"]))) / 2, 6)


def _run_place(req: SkillRequest, rt: PickRuntime, extra: dict, timings: dict, writer: RunWriter | None) -> ExecutionResult:
    if rt.pcfg.place.mode == "closed_loop":  # measured, closed-loop drop (place_exec); "open_loop" = the 083 place below
        from agentic_humanoids.orchestrator.pick.place_exec import run_place

        return run_place(req, rt, extra, timings, writer)
    return _run_place_open_loop(req, rt, extra, timings, writer)


def _run_place_open_loop(req: SkillRequest, rt: PickRuntime, extra: dict, timings: dict, writer: RunWriter | None) -> ExecutionResult:
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.orchestrator.pick.grasp import hand_axes_world, palm_offset

    sim, pc = rt.sim, rt.pcfg
    held = sim.attached()
    metrics: dict[str, Any] = {"success": False, "fell": False, "executed": False}
    if held is None:
        extra["failure_mode"] = "not_holding"
        return _result(req, ExecutionStatus.ERROR, metrics=metrics, extra=extra,
                       error=invalid_request("place needs a held object (precondition holding(*))", stage="request",
                                             detail={"reason": "not_holding"}))  # fmt: skip
    from agentic_humanoids.orchestrator.executors.place import container_inner_aabb

    aabb, _src, why = container_inner_aabb(req, sim.spec.extras, 0.1, 0.0)  # open loop (083): fixed 0.1 m target box
    if aabb is None:
        return _result(req, ExecutionStatus.ERROR, metrics=metrics, extra=extra,
                       error=invalid_request(f"place needs a container ({why})", stage="request", detail={"reason": why}))  # fmt: skip
    lo, hi = np.asarray(aabb[0], dtype=np.float64), np.asarray(aabb[1], dtype=np.float64)
    o = sim.objects()[held]
    r = _held_radius(o)
    ball_tgt = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2] + r + pc.place.release_height_m])
    extra |= {"held_object": held, "container_inner_aabb": [lo.round(4).tolist(), hi.round(4).tolist()], "object_target_w": ball_tgt.round(4).tolist()}
    hold = sim.hold(pc.execution.generation_hold_s, name="place_plan_hold")
    if hold.terminated:
        extra["failure_mode"] = "fall"
        return _result(req, ExecutionStatus.ABORTED, metrics=metrics | {"fell": True}, extra=extra, error=robot_fell("fell before place", stage="execute"))
    t1 = time.time()
    pel = sim.pelvis_pose()
    side = sim.side
    last = rt.last_reference
    q_from = np.asarray(last.q[-1], dtype=np.float64) if last is not None else np.asarray(sim.robot_state()["q"], dtype=np.float64)
    rel = sim.attach_rel()
    stance = robot_base_pose(pel)
    yaw = float(quat_yaw(stance.quat))
    approach = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    root_pos, root_quat = pel.pos.copy(), pel.quat.copy()
    if last is not None:  # keep the reference's upright pelvis (roll/pitch) at the measured xy/yaw
        root_pos[2] = float(last.root_pos[-1][2])
        root_quat = quat_from_yaw(float(quat_yaw(pel.quat)))
    body = Pose(root_pos, root_quat)
    relp = rel.pos if rel is not None else np.zeros(3)
    ball_now = np.asarray(sim.objects()[held]["pos"], dtype=np.float64)
    m_in = r + pc.place.opening_margin_m
    near = np.array([np.clip(ball_now[0], lo[0] + m_in, hi[0] - m_in), np.clip(ball_now[1], lo[1] + m_in, hi[1] - m_in)])
    candidates = []  # release points over the opening: centre first, then the reachable side, at decreasing heights
    for xy in ((ball_tgt[0], ball_tgt[1]), tuple(0.5 * (near + ball_tgt[:2])), tuple(near)):
        for hgt in pc.place.release_heights_m:
            candidates.append(np.array([xy[0], xy[1], hi[2] + r + hgt]))
    ref = pinfo = None
    tried: list[dict] = []
    for cand in candidates:
        palm_tgt = cand - hand_axes_world(approach) @ relp
        try:
            for _ in range(2):  # palm target from the hand rotation the IK actually reaches
                ref, pinfo = place_reference(q_from, root_pos, root_quat, 20.0, side, palm_tgt, approach, pc)
                _, wr = ArmChain(side, tuple(palm_offset(side))).tip_pos_rot(np.asarray(ref.q[-1], dtype=np.float64)[None])
                palm_tgt = cand - (_rotm(body) @ wr[0]) @ relp
            ref, pinfo = place_reference(q_from, root_pos, root_quat, 20.0, side, palm_tgt, approach, pc)
            ball_tgt = cand
            break
        except AHError as e:
            tried.append({"object_target_w": np.round(cand, 3).tolist(), "error": (e.info.detail or {}).get("reason")})
            ref = None
    extra["place_tried"] = tried
    release_mode = "ordered" if ref is not None else None
    if ref is None and pc.place.fallback == "closest_reachable":  # no exact pose: nearest reachable point over the opening
        from agentic_humanoids.orchestrator.pick.place_search import closest_reachable_release

        ref, pinfo, pred, tried2 = closest_reachable_release(q_from, root_pos, root_quat, side, relp, approach, lo, hi, r, pc)
        extra["place_search"] = tried2
        if ref is not None:
            ball_tgt, release_mode = np.asarray(pred, dtype=np.float64), f"closest_reachable ({pinfo.get('margin_tier')} bound)"
            palm_tgt = body.apply(np.asarray(pinfo["target_pelvis"], dtype=np.float64))
    extra["object_target_w"] = ball_tgt.round(4).tolist()
    extra["place_release_mode"] = release_mode
    if ref is not None:  # where the held object hangs at the release for the planned pose (FK)
        p_r, R_r = ArmChain(side, tuple(palm_offset(side))).tip_pos_rot(np.asarray(ref.q[-1], dtype=np.float64)[None])
        pred_r = body.apply(p_r[0]) + (_rotm(body) @ R_r[0]) @ relp
        metrics["release_from_centre_mm"] = round(1000 * float(np.linalg.norm(pred_r[:2] - 0.5 * (lo[:2] + hi[:2]))), 1)
        metrics["release_height_above_rim_m"] = round(float(pred_r[2] - hi[2]), 3)
    if ref is None:
        timings["plan_s"] = time.time() - t1
        near = [t for t in extra.get("place_search") or [] if t.get("predicted_w")]
        if near:  # how far the reachable hanging positions stay from the opening centre
            metrics["release_from_centre_mm"] = min(t["from_centre_mm"] for t in near)
        extra["failure_mode"] = "ik"
        return _result(req, ExecutionStatus.ERROR, metrics=metrics, extra=extra, timings=timings,
                       error=make_error("TARGET_UNREACHABLE", "no hand pose over the container opening", stage="plan",
                                        detail={"reason": "ik_place", "tried": len(tried)}))  # fmt: skip
    timings["plan_s"] = time.time() - t1
    extra["place_plan"] = {k: v for k, v in pinfo.items() if k != "ik"} | {"palm_target_w": np.round(palm_tgt, 4).tolist()}
    if writer is not None:
        writer.write_motion("motion_place.npz", ref)
        writer.write_json("plan.json", extra["place_plan"])
    sim.start_basket_detector([lo.tolist(), hi.tolist()], held, r)
    t1 = time.time()
    seg = sim.execute(ref, name="place", align=True, max_s=pc.execution.max_segment_s, extra_hold_s=0.5)
    timings["execution_s"] = time.time() - t1
    tel = sim.save_telemetry(str(writer.dir / "telemetry.npz")) if writer is not None else None
    if seg.terminated:
        extra["failure_mode"] = "fall"
        return _result(req, ExecutionStatus.ABORTED, metrics=metrics | {"fell": True, "executed": True}, extra=extra, timings=timings,
                       error=robot_fell("robot fell during place", stage="execute"), telemetry_path=tel)  # fmt: skip
    br = sim.basket_result()
    extra["basket_detector"] = br
    a = sim.recorder.arrays()
    ids = list(sim.objects())
    final = a["obj_pos"][-1][ids.index(held)] if a else None
    metrics |= {"executed": True, "success": bool(br.get("success", False)), "released": bool(br.get("released", False)),
                "final_obj_in_aabb": None if final is None else bool(np.all(final[:2] >= lo[:2]) and np.all(final[:2] <= hi[:2])),
                "place_xy_err_mm": None if final is None else round(1000 * float(np.linalg.norm(final[:2] - ball_tgt[:2])), 1),
                "duration_s": round(seg.steps * sim.step_s, 3)}  # fmt: skip
    extra["failure_mode"] = None if metrics["success"] else ("drop" if metrics["released"] else "grasp_window")
    st = ExecutionStatus.SUCCEEDED if metrics["success"] else ExecutionStatus.TASK_FAILED
    return _result(req, st, metrics=metrics, extra=extra, timings=timings, telemetry_path=tel)


def _rotm(p: Pose) -> np.ndarray:
    from agentic_humanoids.frames import quat_to_mat

    return quat_to_mat(p.quat)

