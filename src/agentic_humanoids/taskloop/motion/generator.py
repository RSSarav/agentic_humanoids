"""``DreamControlGenerator``: the task loop's :class:`~agentic_humanoids.taskloop.interfaces.MotionGenerator`.

* :meth:`~DreamControlGenerator.feasibility` (R7) -- :func:`~.feasibility.check_feasibility` before anything is generated.
* :meth:`~DreamControlGenerator.generate` -- every motion is generated LIVE by DreamControl through API-1
  (:mod:`.backends`: local trajgen server on this computer's GPU by default, or a remote GPU host over ssh): reaches
  (target + standoff + Inspire palm point, :mod:`.request`), explore postures and steps, walks, retracts, any text.
  Whole-body clips (walks, explore moves) must do what was asked: their root displacement / turn / pelvis drop is
  measured and a clip off by more than ``whole_body.*_tol`` is re-sampled with the next seed (R12: never the same
  request twice; at most ``whole_body.max_seed_tries``). A DreamControl walk / explore step that overshoots is first
  TRIMMED (:mod:`.trim`, ``walk.trim``: cut at a double-support frame matching the request, blend to standing, hold)
  and the trimmed clip goes through the same check; ``GeneratedMotion.trim`` / ``meta.json`` ``walk_trim`` say so. The clip is then exported from the pose the controller holds
  (:mod:`.export`, hard checks). With ``walk.backend: planner`` a walk is instead a ``sonic_planner.py walk`` plan
  (``orchestrator.walk.plan_walk``; ``source="sonic_planner"``); with ``walk.explore_*: planner`` (default) explore
  steps are planner walks (:func:`explore_step_walk`), turns planner turns in place and look lower / stand tall a
  SONIC squat / stand (:func:`explore_planner_plan`: a ``sonic_planner.py`` plan with ``kind`` turn / posture).
* :meth:`~DreamControlGenerator.ik_correct` (R4 HERO) -- inside the window ``hero.pass_m <= |error| < hero.ik_max_m``:
  the arm-only IK motion of :mod:`.ik` (Inspire palm point moved by ``-shift_gain * error``), exported like the rest.
  ``error`` = measured palm - intended palm GOAL (target + shift - approach x standoff), not palm - object.
  Outside it the result is a refused motion naming what to do instead (``regenerate`` / nothing to correct).

Failures never raise: a motion that could not be generated or exported comes back with ``checks.ok = False`` and the
reason in ``checks.messages`` (the executor refuses it without a card).

Example (CPU: API-1 in-process with the FakeGenerator standing in for DreamControl):
    >>> import asyncio, tempfile
    >>> from agentic_humanoids.motiongen.api import LoadedModels
    >>> from agentic_humanoids.motiongen.generators.fake import FakeGenerator
    >>> from agentic_humanoids.taskloop.motion.backends import InprocBackend
    >>> d = tempfile.mkdtemp()
    >>> be = InprocBackend(LoadedModels(engine=None, generators={"dreamcontrol": FakeGenerator()}), cfg={"generation": {"out_dir": d}})
    >>> g = DreamControlGenerator(backend=be, out_dir=d, run_tag="t")
    >>> m = asyncio.run(g.generate(DCMotionSpec(text="a person stands up straight and still", kind="posture")))
    >>> m.motion_id, m.source, m.host, m.fps, m.ok
    ('t000_posture', 'dreamcontrol', 'inproc', 50.0, True)
    >>> c = asyncio.run(g.ik_correct((0.12, 0.0, 0.0), "right")); c.ok, c.checks.messages[0][:46]
    (False, 'error 0.120 m >= hero.ik_max_m 0.1: regenerate')
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.common.runs import repo_root
from agentic_humanoids.taskloop.config import TaskloopConfig, load_taskloop_config
from agentic_humanoids.taskloop.interfaces import (DCMotionSpec, ExploreMove, ExportChecks, FeasibilityReport, GeneratedMotion,
                                                   Hand, RobotStateObs, Vec3, WalkSpec)  # fmt: skip
from agentic_humanoids.taskloop.motion.config import MotionTrackConfig, load_motion_config
from agentic_humanoids.taskloop.motion.export import PoseTracker, export_motion
from agentic_humanoids.taskloop.motion.feasibility import check_feasibility
from agentic_humanoids.taskloop.motion.request import expected_displacement, plan_request
from agentic_humanoids.taskloop.motion.trim import trim_walk

__all__ = ["DreamControlGenerator", "clip_displacement", "cut_at_contact", "explore_step_walk", "explore_planner_plan"]


def clip_displacement(q: Any, root_pos: Any, root_quat: Any) -> tuple[float, float, float, float]:
    """``(dx_m, dy_m, dyaw_deg, pelvis_drop_m)`` of a clip in its first frame's yaw frame (drop = first z - lowest z).

    Example:
        >>> import numpy as np
        >>> rp = np.array([[0.0, 0.0, 0.78], [0.3, 0.1, 0.70]]); rq = np.array([[1.0, 0, 0, 0], [np.cos(0.2), 0, 0, np.sin(0.2)]])
        >>> [round(x, 2) for x in clip_displacement(None, rp, rq)]
        [0.3, 0.1, 22.92, 0.08]
    """
    rp, rq = np.asarray(root_pos, float), np.asarray(root_quat, float)

    def yaw(qq: np.ndarray) -> float:
        w, x, y, z = qq
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    y0 = yaw(rq[0])
    d = rp[-1, :2] - rp[0, :2]
    c, s = math.cos(-y0), math.sin(-y0)
    dyaw = (yaw(rq[-1]) - y0 + math.pi) % (2 * math.pi) - math.pi
    return (c * d[0] - s * d[1], s * d[0] + c * d[1], math.degrees(dyaw), float(rp[0, 2] - rp[:, 2].min()))


def cut_at_contact(m: Any, hold_s: float) -> tuple[Any, str]:
    """``m`` ended at its ``contact_frame`` (then that frame held ``hold_s``), and a note; ``m`` unchanged without one.

    A DreamControl pick clip reaches the object at its contact frame and then goes on (lift to the chest / face); the
    task loop's reach must stop at the object (the hand tool grasps, retract lifts).

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(100, fps=50.0); m.contact_frame = 40
        >>> c, note = cut_at_contact(m, 0.5); c.q.shape[0], c.contact_frame, note
        (66, 40, 'cut at contact frame 40 of 100 (+0.5 s hold)')
        >>> cut_at_contact(CanonicalMotion.standing(10, fps=50.0), 0.5)[1]
        'no contact frame: clip kept whole'
    """
    from dataclasses import replace

    from agentic_humanoids.schemas.motion import Phase

    k = m.contact_frame
    if k is None or not 0 <= k < m.q.shape[0]:
        return m, "no contact frame: clip kept whole"
    n_hold = int(round(hold_s * m.fps))
    idx = np.concatenate([np.arange(k + 1), np.full(n_hold, k)]).astype(int)
    phases = [Phase(p.name, p.start, min(p.end, k + 1)) for p in m.phases if p.start <= k]
    if n_hold:
        phases.append(Phase("hold", k + 1, k + 1 + n_hold))
    c = replace(m, q=m.q[idx], root_pos=m.root_pos[idx], root_quat=m.root_quat[idx], phases=phases, contact_frame=k)
    return c, f"cut at contact frame {k} of {m.q.shape[0]} (+{hold_s:g} s hold)"


def _off_request(got: tuple[float, float, float, float], want: tuple[float, float, float, float], mc: MotionTrackConfig) -> bool:
    """The what-was-asked check: ``got`` (:func:`clip_displacement`) is off ``want`` by more than ``whole_body.*_tol``.

    Example:
        >>> mc = MotionTrackConfig()
        >>> _off_request((3.5, 1.6, 8.0, 0.0), (0.1, 0.0, 0.0, 0.0), mc), _off_request((0.2, 0.0, 5.0, 0.0), (0.15, 0.0, 0.0, 0.0), mc)
        (True, False)
    """
    wb = mc.whole_body
    off = math.hypot(got[0] - want[0], got[1] - want[1])
    drop_off = abs(got[3] - want[3]) if want[3] > 0 else 0.0
    return off > wb.displacement_tol_m or abs(got[2] - want[2]) > wb.yaw_tol_deg or drop_off > wb.displacement_tol_m


def _refused(mid: str, spec: DCMotionSpec, msgs: list[str], host: str, source: str = "dreamcontrol") -> GeneratedMotion:
    return GeneratedMotion(motion_id=mid, spec=spec, source=source, npz_path="", fps=50.0, n_frames=1, host=host,  # type: ignore[arg-type]
                           checks=ExportChecks(ok=False, messages=msgs))  # fmt: skip


def explore_planner_plan(spec: DCMotionSpec, mc: MotionTrackConfig) -> dict[str, Any] | None:
    """The ``sonic_planner.py`` plan of an explore TURN (``kind: turn``) or LOOK LOWER / STAND TALL
    (``kind: posture``) when ``walk.explore_turn`` / ``walk.explore_posture`` is ``planner``; else None.
    ``duration_s`` is the longest the robot-side closed loop may take (the executor's timeout base).

    Example:
        >>> from agentic_humanoids.taskloop.interfaces import ExploreMove
        >>> mc = MotionTrackConfig()
        >>> t = explore_planner_plan(DCMotionSpec(text="x", kind="explore", explore=ExploreMove(kind="turn", magnitude=-30)), mc)
        >>> t["kind"], t["turn_deg"], t["closed_loop"]["tol_deg"], t["duration_s"]
        ('turn', -30.0, 6.0, 12.0)
        >>> q = explore_planner_plan(DCMotionSpec(text="x", kind="explore", explore=ExploreMove(kind="look_lower", magnitude=0.15)), mc)
        >>> q["kind"], q["posture"], q["height_m"], q["mode"]
        ('posture', 'squat', 0.639, 4)
        >>> explore_planner_plan(DCMotionSpec(text="x", kind="explore", explore=ExploreMove(kind="stand_tall", magnitude=0)), mc)["posture"]
        'stand'
        >>> explore_planner_plan(DCMotionSpec(text="x", kind="explore", explore=ExploreMove(kind="back", magnitude=0.3)), mc) is None
        True
    """
    e = spec.explore
    if spec.kind != "explore" or e is None:
        return None
    w = mc.walk
    if e.kind == "turn" and w.explore_turn == "planner":
        t = w.turn
        steps = math.ceil(abs(float(e.magnitude)) / t.step_deg - 1e-9) + t.max_corrections
        return {"kind": "turn", "turn_deg": float(e.magnitude), "mode": t.mode, "heartbeat_hz": 20.0, "step_deg": t.step_deg,
                "closed_loop": {"tol_deg": t.tol_deg, "settle_s": t.settle_s, "still_deg_s": t.still_deg_s, "step_max_s": t.step_max_s,
                                "min_correction_deg": t.min_correction_deg, "max_corrections": t.max_corrections},
                "duration_s": round(steps * t.step_max_s + 2.0, 2)}  # fmt: skip
    if e.kind in ("look_lower", "stand_tall") and w.explore_posture == "planner":
        q = w.squat
        if e.kind == "stand_tall":
            return {"kind": "posture", "posture": "stand", "transition_s": q.transition_s, "heartbeat_hz": 20.0,
                    "duration_s": q.transition_s}  # fmt: skip
        h = round(max(q.min_height_m, q.standing_height_m - abs(float(e.magnitude))), 3)
        return {"kind": "posture", "posture": "squat", "mode": q.mode, "height_m": h, "transition_s": q.transition_s,
                "hold_max_s": q.hold_max_s, "heartbeat_hz": 20.0, "duration_s": q.transition_s}  # fmt: skip
    return None


def explore_step_walk(spec: DCMotionSpec) -> WalkSpec | None:
    """The planner walk of an explore STEP (back / forward / sidestep), else None (turns, postures, other motions).

    Example:
        >>> from agentic_humanoids.taskloop.interfaces import ExploreMove
        >>> explore_step_walk(DCMotionSpec(text="x", kind="explore", explore=ExploreMove(kind="back", magnitude=0.2)))
        WalkSpec(dx_m=-0.2, dy_m=0.0, dyaw_deg=0.0)
        >>> explore_step_walk(DCMotionSpec(text="x", kind="explore", explore=ExploreMove(kind="turn", magnitude=20))) is None
        True
    """
    e = spec.explore
    if spec.kind != "explore" or e is None:
        return None
    m = float(e.magnitude)
    return {"back": WalkSpec(dx_m=-abs(m)), "forward": WalkSpec(dx_m=abs(m)), "sidestep": WalkSpec(dy_m=m)}.get(e.kind)


class DreamControlGenerator:
    """Live DreamControl + own IK + export checks (module docstring).

    Args:
        cfg / mc: ``configs/taskloop.yaml`` / ``configs/taskloop_motion.yaml`` (loaded when None).
        backend: an :class:`~.backends.Api1Backend` (default :func:`~.backends.make_backend` of ``generation.host``).
        tracker: the :class:`~.export.PoseTracker` shared with the executor (default: the controller's standing pose).
        hosts: ``configs/real/hosts.env`` values (ssh generation keys, ``AH_SONIC_DEPLOY_DIR``); default ``load_hosts()``.
        out_dir: where motions are written (default ``export.out_dir``); run_tag: motion id prefix (default the time).

    Example: see the module docstring.
    """

    def __init__(self, cfg: TaskloopConfig | None = None, mc: MotionTrackConfig | None = None, *, backend: Any = None,
                 tracker: PoseTracker | None = None, hosts: dict[str, str] | None = None, out_dir: str | Path | None = None,
                 run_tag: str | None = None) -> None:  # fmt: skip
        from agentic_humanoids.real.config import load_hosts, load_real_config

        self.cfg = cfg or load_taskloop_config()
        self.mc = mc or load_motion_config()
        self.hosts = load_hosts() if hosts is None else hosts
        if backend is None:
            from agentic_humanoids.taskloop.motion.backends import make_backend

            backend = make_backend(self.cfg, self.mc, self.hosts)
        self.backend = backend
        self.tracker = tracker or PoseTracker.controller_default()
        self.out_dir = Path(out_dir) if out_dir is not None else repo_root() / self.mc.export.out_dir
        self.run_tag = run_tag or time.strftime("tl%H%M%S")
        self.wrist_mass_kg = float(load_real_config().safety.whole_body.wrist_extra_mass_kg)
        self.n = 0
        self.calls: list[dict[str, Any]] = []

    def _next_id(self, kind: str) -> str:
        mid = f"{self.run_tag}{self.n:03d}_{kind}"
        self.n += 1
        return mid

    # ------------------------------------------------------------------------------------------------ R7
    async def feasibility(self, spec: DCMotionSpec, state: RobotStateObs | None = None) -> FeasibilityReport:
        """R7 checks from the held pose (``state``: the measured joints and IMU as well).

        Example:
            >>> import asyncio
            >>> from agentic_humanoids.taskloop.motion.backends import InprocBackend
            >>> g = DreamControlGenerator(backend=InprocBackend())
            >>> asyncio.run(g.feasibility(DCMotionSpec(text="reach", kind="reach"))).reasons
            ['reach needs target_rb']
        """
        self.calls.append({"tool": "feasibility", "spec": spec.model_dump()})
        return await asyncio.to_thread(check_feasibility, spec, self.tracker.held, self.cfg, self.mc, state)

    # ------------------------------------------------------------------------------------------------ generate
    async def generate(self, spec: DCMotionSpec) -> GeneratedMotion:
        """Generate ``spec`` live (module docstring); never raises.

        Example: see the module docstring.
        """
        mid = self._next_id(spec.kind)
        self.calls.append({"tool": "generate", "motion_id": mid, "spec": spec.model_dump()})
        if spec.kind == "ground_reach":
            return await self._ground_reach(mid, spec)
        if spec.kind == "rise":
            return await self._rise(mid, spec)
        fallback = ""
        if spec.kind == "walk" and self.mc.walk.backend == "planner":
            w = spec.walk or WalkSpec()
            if abs(w.dyaw_deg) > 0 and abs(w.dx_m) == 0 and abs(w.dy_m) == 0:  # a turn only: planner turn in place
                turn = spec.model_copy(update={"kind": "explore", "explore": ExploreMove(kind="turn", magnitude=w.dyaw_deg)})
                plan = explore_planner_plan(turn, self.mc.model_copy(update={"walk": self.mc.walk.model_copy(update={"explore_turn": "planner"})}))
                if plan is not None:
                    return self._planner_move(mid, spec, plan)
            r = self._planner_walk(mid, spec)
            if r.ok or not self.mc.walk.fallback_dreamcontrol:
                return r
            fallback = f"SONIC planner refused ({'; '.join(r.checks.messages)[:160]}): DreamControl fallback"
        step = explore_step_walk(spec)
        if step is not None and self.mc.walk.explore_translate == "planner":
            return self._planner_walk(mid, spec.model_copy(update={"walk": step}))
        move = explore_planner_plan(spec, self.mc)
        if move is not None:
            return self._planner_move(mid, spec, move)
        want = expected_displacement(spec)
        tries = self.mc.whole_body.max_seed_tries if want is not None else 1
        msgs: list[str] = [fallback] if fallback else []
        base_seed = spec.seed if spec.seed is not None else 0
        for k in range(tries):
            seed = base_seed + k
            try:
                plan = plan_request(spec, self.mc, seed=seed, request_id=f"{mid}_s{seed}", hand_model=self.cfg.generation.ik.hand_model,
                                    timeout_s=self.cfg.generation.timeout_s)  # fmt: skip
            except Exception as e:  # noqa: BLE001
                return _refused(mid, spec, [f"request: {type(e).__name__}: {e}"[:300]], self.backend.host)
            t0 = time.monotonic()
            res = await self.backend.generate(plan.request, timeout_s=self.cfg.generation.timeout_s)
            gen_s = time.monotonic() - t0
            if res.state.value != "SUCCEEDED":
                e = res.error
                msgs.append(f"API-1 {res.state.value}: {e.code.value if e else '?'}: {(e.message if e else '')[:200]}")
                retry = e is not None and e.code.value in ("NO_FEASIBLE_CANDIDATE", "GENERATION_FAILED") and k + 1 < tries
                if retry:
                    continue
                return _refused(mid, spec, msgs, self.backend.host)
            from agentic_humanoids.motiongen.service.client import local_motion_path
            from agentic_humanoids.schemas import load_npz

            p = local_motion_path(res) if res.motion_path else None
            if p is None or not Path(p).exists():
                return _refused(mid, spec, msgs + [f"API-1 motion file missing: {res.motion_path}"], self.backend.host)
            m = load_npz(p)
            if spec.kind in self.mc.reach.cut_at_contact:
                m, cut = cut_at_contact(m, self.mc.reach.contact_hold_s)
                msgs.append(cut)
            trim: dict[str, Any] | None = None
            if want is not None:
                got = clip_displacement(m.q, m.root_pos, m.root_quat)
                miss = _off_request(got, want, self.mc)
                trim_note = ""
                if miss and self._trimmable(spec):  # overshooting walk: cut at double support, end standing (.trim)
                    tr = await asyncio.to_thread(trim_walk, m, want, self.mc.walk.trim, self.tracker.default_q,
                                                 self.mc.export.slow_down_factor)  # fmt: skip
                    if tr.ok and tr.motion is not None:
                        got2 = clip_displacement(tr.motion.q, tr.motion.root_pos, tr.motion.root_quat)
                        if not _off_request(got2, want, self.mc):  # the SAME what-was-asked check on the trimmed clip
                            m, miss, trim = tr.motion, False, tr.summary()
                        else:
                            trim_note = f"; trimmed clip still off: ({got2[0]:+.2f}, {got2[1]:+.2f}) m, {got2[2]:+.0f} deg"
                    else:
                        trim_note = f"; not trimmed: {tr.reason}"
                if miss:
                    msgs.append((f"seed {seed}: clip moves ({got[0]:+.2f}, {got[1]:+.2f}) m, {got[2]:+.0f} deg, drop "
                                 f"{got[3]:.2f} m; asked ({want[0]:+.2f}, {want[1]:+.2f}) m, {want[2]:+.0f} deg, drop "
                                 f"{want[3]:.2f} m" + trim_note)[:400])  # fmt: skip
                    continue
            meta = {"request": plan.request.model_dump(mode="json"), "skill_id": plan.skill_id, "hand": plan.hand,
                    "palm_goal_rb": plan.palm_goal_rb, "aim_rb": plan.aim_rb, "approach": plan.approach, "seed": seed,
                    "notes": plan.notes + msgs, "api1": {"request_id": res.request_id, "motion_path": res.motion_path,
                    "selected_index": res.selected_index, "timings": res.timings.model_dump(mode="json")},
                    "host": self.backend.host, "gen_s": round(gen_s, 2), "spec": spec.model_dump(mode="json"),
                    "source": "dreamcontrol", "walk_trim": trim}  # fmt: skip
            ex = await asyncio.to_thread(export_motion, m, self.tracker.held, spec.kind, self.out_dir, mid, self.mc,
                                         hosts=self.hosts, extra_meta=meta)  # fmt: skip
            return GeneratedMotion(motion_id=mid, spec=spec, source="dreamcontrol", npz_path=str(ex.npz_path), meta_path=str(ex.meta_path),
                                   fps=50.0, n_frames=int(ex.info["num_frames"]), checks=ex.checks, host=self.backend.host,
                                   gen_s=round(gen_s, 2), trim=trim)  # fmt: skip
        return _refused(mid, spec, msgs + [f"no clip within whole_body tolerances after {tries} seed(s)"], self.backend.host)

    # ------------------------------------------------------------------------------------------------ ground reach / rise
    async def _ground_reach(self, mid: str, spec: DCMotionSpec) -> GeneratedMotion:
        """Live DreamControl ``pick_ground`` for the planned grasp, planted + balanced, the arm solved onto the grasp
        (hand point + wrist orientation, straight final approach of ``spec.standoff_m`` along the fingers), cut at the
        grasp hold, exported with the whole-body checks (:mod:`.ground`). The clip ENDS AT ``target_rb``. Seeds are
        tried (``whole_body.max_seed_tries``) until one clip passes everything; never raises."""
        from agentic_humanoids.motiongen.service.client import local_motion_path
        from agentic_humanoids.schemas import load_npz, save_npz
        from agentic_humanoids.schemas.api import MotionRequest
        from agentic_humanoids.taskloop.motion.ground import (dc_aim_rb, export_slowed, load_arm_collision, mirror_clip, plan_ground_clip,
                                                              reach_part, wrist_rotation_rb)  # fmt: skip

        g = self.mc.ground_reach
        hand = spec.hand or g.arm
        goal = spec.goal_rb()
        if goal is None:
            return _refused(mid, spec, ["ground_reach needs target_rb (the planned grasp point)"], self.backend.host)
        if spec.wrist_rot_rb is not None:
            R = np.asarray(spec.wrist_rot_rb, float)
        else:
            R = wrist_rotation_rb(spec.approach or "side", float(spec.palm_yaw_rad or 0.0), float(spec.approach_yaw_rad or 0.0))
        tip = spec.grasp_tip_m
        aim, msgs = dc_aim_rb(goal, hand, R, g, self.mc.reach.dc_tip_m, self.cfg.generation.ik.hand_model, tip=tip)
        if tip is None:
            msgs.append("no grasp_tip_m: the Inspire palm centre goes to target_rb (a planned pinch needs the plan's pinch "
                        "point and wrist orientation: taskloop.motion.ground.ground_spec_fields(plan))")  # fmt: skip
        if not hasattr(self, "_arm_collision"):
            self._arm_collision = await asyncio.to_thread(load_arm_collision, g)
        col = self._arm_collision
        if col is None:
            msgs.append(f"no collision model ({g.collision_scene}): the arms are not checked against the legs / torso")
        mirrored = hand != g.arm  # DreamControl's ground pick is right-handed: a left grasp plays the mirrored clip
        if mirrored:
            msgs.append(f"{hand} hand: DreamControl generates the {g.arm}-hand mirror (aim y {aim[1]:+.3f} -> {-aim[1]:+.3f}); "
                        "the clip is mirrored back")  # fmt: skip
        dc_aim = aim * np.array([1.0, -1.0, 1.0]) if mirrored else aim
        base_seed = spec.seed if spec.seed is not None else 0
        for k in range(self.mc.whole_body.max_seed_tries):
            seed = base_seed + k
            req = MotionRequest(skill_id=g.skill, end_effector=f"{g.arm}_rubber_hand", seed=seed, request_id=f"{mid}_s{seed}",
                                num_candidates=self.mc.api1.num_candidates, timeout_s=self.cfg.generation.timeout_s,
                                options={"mode": "live", "variant": g.variant},
                                target={"position": [float(v) for v in dc_aim], "frame": "robot_base",
                                        "frame_pose_world": {"pos": [0.0, 0.0, 0.0]}})  # fmt: skip
            t0 = time.monotonic()
            res = await self.backend.generate(req, timeout_s=self.cfg.generation.timeout_s)
            gen_s = time.monotonic() - t0
            if res.state.value != "SUCCEEDED":
                e = res.error
                msgs.append(f"seed {seed}: API-1 {res.state.value}: {e.code.value if e else '?'}: {(e.message if e else '')[:200]}")
                if e is not None and e.code.value in ("NO_FEASIBLE_CANDIDATE", "GENERATION_FAILED"):
                    continue
                return _refused(mid, spec, msgs, self.backend.host)
            p = local_motion_path(res) if res.motion_path else None
            if p is None or not Path(p).exists():
                return _refused(mid, spec, msgs + [f"API-1 motion file missing: {res.motion_path}"], self.backend.host)
            m = load_npz(p)
            if mirrored:
                m = mirror_clip(m)
            f0 = g.slow_down_factors[0]
            plan = await asyncio.to_thread(plan_ground_clip, m, goal, hand, R, g, time_scale=f0, collision=col,
                                           hand_model=self.cfg.generation.ik.hand_model, tip=tip, approach_m=spec.standoff_m)  # fmt: skip
            if not plan.ok:
                msgs.append(f"seed {seed}: " + "; ".join(plan.reasons))
                continue
            meta = {"request": req.model_dump(mode="json"), "skill_id": g.skill, "hand": hand, "palm_goal_rb": list(goal),
                    "aim_rb": [float(v) for v in aim], "dc_aim_rb": [float(v) for v in dc_aim], "mirrored": mirrored,
                    "wrist_rot_rb": np.round(R, 6).tolist(), "grasp_tip_m": list(tip) if tip is not None else None,
                    "seed": seed, "notes": list(msgs), "ground_plan": plan.report, "host": self.backend.host,
                    "gen_s": round(gen_s, 2), "spec": spec.model_dump(mode="json"), "source": "dreamcontrol",
                    "api1": {"request_id": res.request_id, "motion_path": res.motion_path}}  # fmt: skip
            ex, f, notes = await asyncio.to_thread(export_slowed, reach_part(plan), self.tracker.held, "ground_reach",
                                                   self.out_dir, mid, self.mc, hosts=self.hosts, extra_meta=meta)  # fmt: skip
            if not ex.checks.ok:
                msgs.append(f"seed {seed}: export refused: " + " | ".join(notes)[:400])
                continue
            save_npz(plan.motion, ex.motion_dir / "ground_full.npz")  # the rise continues this clip
            self._ground_last = {"plan": plan, "hand": hand, "motion_id": mid, "goal": list(goal)}
            return GeneratedMotion(motion_id=mid, spec=spec, source="dreamcontrol", npz_path=str(ex.npz_path), meta_path=str(ex.meta_path),
                                   fps=50.0, n_frames=int(ex.info["num_frames"]), checks=ex.checks, host=self.backend.host,
                                   gen_s=round(gen_s, 2))  # fmt: skip
        return _refused(mid, spec, msgs + [f"no ground_reach clip passed after {self.mc.whole_body.max_seed_tries} seed(s)"],
                        self.backend.host)  # fmt: skip

    async def _rise(self, mid: str, spec: DCMotionSpec) -> GeneratedMotion:
        """Stand up holding the object: the rest of the last ``ground_reach`` clip (DreamControl's own stand-up, arm
        correction carried through), started from the MEASURED crouched joints ``spec.start_q_mj`` (the pose tracker
        then holds them, so the executor's start check compares against the measured pose). Balance checked with
        ``ground_reach.payload_kg`` at the palm. Never raises."""
        from agentic_humanoids.taskloop.motion.ground import com_margin, export_slowed, palm_pose_rb, rise_part

        g = self.mc.ground_reach
        last = getattr(self, "_ground_last", None)
        if last is None:
            return _refused(mid, spec, ["rise: no ground_reach clip to stand up from (generate ground_reach first)"], "local")
        plan, hand = last["plan"], last["hand"]
        start = spec.start_q_mj
        if start is not None and len(start) != 29:
            return _refused(mid, spec, [f"rise: start_q_mj has {len(start)} joints, need 29"], "local")
        if start is not None:  # waist roll / pitch are 0 in every reference (adapter contract; locked on the robot)
            start = tuple(0.0 if i in (13, 14) else float(v) for i, v in enumerate(start))
        m, rep = await asyncio.to_thread(rise_part, plan, start)
        if start is not None and rep["start_palm_dev_m"] > g.rise_reuse_tol_m:
            return _refused(mid, spec, [f"rise: measured palm {rep['start_palm_dev_m']:.3f} m from the planned grasp "
                                        f"(> rise_reuse_tol_m {g.rise_reuse_tol_m:g}): re-plan the grasp"], "local")  # fmt: skip
        marg = com_margin(m, g.payload_kg, hand)
        rep["min_com_margin_with_payload_m"] = round(float(marg.min()), 4)
        if start is not None:  # the reference starts where the robot measurably is (no jump in what SONIC tracks)
            self.tracker.hold(list(map(float, start)), self.tracker.held.root_quat, f"measured crouch for {mid}")
        held = self.tracker.held
        meta = {"rise": rep, "base_motion": last["motion_id"], "hand": hand, "spec": spec.model_dump(mode="json"),
                "source": "dreamcontrol", "palm_start_rb": palm_pose_rb(m, 0, hand)[0].round(4).tolist()}  # fmt: skip
        ex, f, notes = await asyncio.to_thread(export_slowed, m, held, "rise", self.out_dir, mid, self.mc, hosts=self.hosts,
                                               extra_meta=meta)  # fmt: skip
        from agentic_humanoids.real.config import load_real_config

        checks = ex.checks
        w_min = load_real_config().safety.whole_body.min_com_support_margin_m
        if marg.min() < w_min:
            checks = checks.model_copy(update={"ok": False, "messages": [*checks.messages, f"balance with a {g.payload_kg:g} kg "
                                       f"object at the palm: CoM {marg.min():.3f} m inside the feet (< {w_min})"]})  # fmt: skip
        return GeneratedMotion(motion_id=mid, spec=spec, source="dreamcontrol", npz_path=str(ex.npz_path), meta_path=str(ex.meta_path),
                               fps=50.0, n_frames=int(ex.info["num_frames"]), checks=checks, host="local", gen_s=0.0)  # fmt: skip

    def _trimmable(self, spec: DCMotionSpec) -> bool:
        """A DreamControl walk (``walk`` tool) or explore step (back / forward / sidestep) that may be trimmed
        (``walk.trim.enabled``)."""
        return self.mc.walk.trim.enabled and (spec.kind == "walk" or explore_step_walk(spec) is not None)

    def _planner_walk(self, mid: str, spec: DCMotionSpec) -> GeneratedMotion:
        from agentic_humanoids.orchestrator.walk import load_walk_config, plan_walk

        w = spec.walk or WalkSpec()
        if abs(w.dyaw_deg) > 0:
            return _refused(mid, spec, ["walk.backend planner cannot turn"], "sonic_planner", "sonic_planner")
        wc = load_walk_config()
        gx, gy = wc.goal_xy_m
        plan = plan_walk([gx + w.dx_m, gy + w.dy_m, 0.0], wc)
        if plan.get("error") or not plan.get("needed"):
            return _refused(mid, spec, [f"walk plan: {plan.get('error') or 'not needed (below min_distance_m)'}"], "sonic_planner",
                            "sonic_planner")  # fmt: skip
        d = self.out_dir / mid
        d.mkdir(parents=True, exist_ok=True)
        wp = d / "walk.json"
        wp.write_text(json.dumps(plan, indent=1))
        meta = {"motion_id": mid, "kind": "walk", "transport": "planner", "walk_json": str(wp), "duration_s": plan["duration_s"],
                "odometry": self.mc.walk.odometry, "spec": spec.model_dump(mode="json"), "source": "sonic_planner"}  # fmt: skip
        mp = d / "meta.json"
        mp.write_text(json.dumps(meta, indent=1))
        n = max(1, int(round(plan["duration_s"] * 50.0)))
        return GeneratedMotion(motion_id=mid, spec=spec, source="sonic_planner", npz_path=str(wp), meta_path=str(mp), fps=50.0,
                               n_frames=n, checks=ExportChecks(ok=True), host="sonic_planner")  # fmt: skip

    def _planner_move(self, mid: str, spec: DCMotionSpec, plan: dict[str, Any]) -> GeneratedMotion:
        """A planner turn / posture as a ``sonic_planner.py walk`` plan file (``walk.json`` with ``kind``), run by the
        executor exactly like a planner walk."""
        d = self.out_dir / mid
        d.mkdir(parents=True, exist_ok=True)
        wp = d / "walk.json"
        wp.write_text(json.dumps(plan, indent=1))
        meta = {"motion_id": mid, "kind": plan["kind"], "transport": "planner", "walk_json": str(wp), "duration_s": plan["duration_s"],
                "odometry": self.mc.walk.odometry, "spec": spec.model_dump(mode="json"), "source": "sonic_planner",
                "planner_plan": plan}  # fmt: skip
        mp = d / "meta.json"
        mp.write_text(json.dumps(meta, indent=1))
        n = max(1, int(round(float(plan["duration_s"]) * 50.0)))
        return GeneratedMotion(motion_id=mid, spec=spec, source="sonic_planner", npz_path=str(wp), meta_path=str(mp), fps=50.0,
                               n_frames=n, checks=ExportChecks(ok=True), host="sonic_planner")  # fmt: skip

    # ------------------------------------------------------------------------------------------------ R4 HERO
    async def ik_correct(self, error_rb: Vec3, hand: Hand, base: GeneratedMotion | None = None,
                         state: RobotStateObs | None = None, palm_rb: Vec3 | None = None) -> GeneratedMotion:  # fmt: skip
        """IK goal-shifted correction inside the HERO window (module docstring); never raises.

        ``error_rb`` is the HERO error against the intended PALM GOAL (``palm - (target + shift - approach x standoff)``,
        what C2 measures), never against the object point: a palm parked correctly at the standoff has zero error.
        With ``palm_rb`` (measured palm by FK) and a ``base`` reach whose ``meta.json`` has ``palm_goal_rb``, the error
        is recomputed as ``palm_rb - palm_goal_rb`` (review fix: one reference point for the error and the standoff).

        Example: see the module docstring, and (a measured palm exactly at the reach's palm goal):
            >>> import asyncio, json, tempfile
            >>> from pathlib import Path
            >>> from agentic_humanoids.motiongen.api import LoadedModels
            >>> from agentic_humanoids.motiongen.generators.fake import FakeGenerator
            >>> from agentic_humanoids.taskloop.motion.backends import InprocBackend
            >>> d = tempfile.mkdtemp()
            >>> g = DreamControlGenerator(backend=InprocBackend(LoadedModels(engine=None, generators={"dreamcontrol": FakeGenerator()}),
            ...                           cfg={"generation": {"out_dir": d}}), out_dir=d, run_tag="t")
            >>> r = asyncio.run(g.generate(DCMotionSpec(text="reach the cup", kind="reach", target_rb=(0.45, -0.15, 0.85),
            ...                                         hand="right", standoff_m=0.06)))
            >>> goal = json.loads(Path(r.meta_path).read_text())["palm_goal_rb"]
            >>> c = asyncio.run(g.ik_correct((0.0, 0.0, 0.06), "right", base=r, palm_rb=tuple(goal))); c.checks.messages[0][:40]
            'error 0.000 m < hero.pass_m 0.02: nothin'
        """
        from agentic_humanoids.taskloop.motion.ik import ik_correction_motion

        if palm_rb is not None and base is not None and base.meta_path:
            try:
                goal = json.loads(Path(base.meta_path).read_text()).get("palm_goal_rb")
            except (OSError, ValueError):
                goal = None
            if goal is not None:
                error_rb = tuple(float(p) - float(q) for p, q in zip(palm_rb, goal))  # type: ignore[assignment]
        mid = self._next_id("ik")
        self.calls.append({"tool": "ik_correct", "motion_id": mid, "error_rb": tuple(error_rb), "hand": hand})
        norm = math.sqrt(sum(float(x) ** 2 for x in error_rb))
        h = self.cfg.hero
        shift = tuple(-h.shift_gain * float(e) + 0.0 for e in error_rb)
        if base is not None:
            s0 = base.spec.goal_shift_rb
            spec = base.spec.model_copy(update={"goal_shift_rb": (s0[0] + shift[0], s0[1] + shift[1], s0[2] + shift[2]),
                                                "attempt_of": base.spec.fingerprint(), "kind": "reach", "hand": hand})  # fmt: skip
        else:
            spec = DCMotionSpec(text=f"IK correction of the {hand} palm", kind="reach", hand=hand, goal_shift_rb=shift)
        if norm < h.pass_m:
            return _refused(mid, spec, [f"error {norm:.3f} m < hero.pass_m {h.pass_m:g}: nothing to correct"], "local", "ik_correction")
        if norm >= h.ik_max_m:
            return _refused(mid, spec, [f"error {norm:.3f} m >= hero.ik_max_m {h.ik_max_m:g}: regenerate DreamControl with the "
                                        f"shifted target instead"], "local", "ik_correction")  # fmt: skip
        held = self.tracker.held
        try:
            m, rep = await asyncio.to_thread(ik_correction_motion, held, error_rb, hand, self.cfg, self.mc,
                                             wrist_extra_mass_kg=self.wrist_mass_kg, hand_model=self.cfg.generation.ik.hand_model)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            return _refused(mid, spec, [f"IK: {type(e).__name__}: {e}"[:300]], "local", "ik_correction")
        meta = {"ik": rep, "error_rb": list(error_rb), "spec": spec.model_dump(mode="json"), "source": "ik_correction",
                "base_motion": base.motion_id if base else None,
                "measured_q_mj": None if state is None else list(state.q)}  # fmt: skip
        ex = await asyncio.to_thread(export_motion, m, held, "reach", self.out_dir, mid, self.mc, hosts=self.hosts,
                                     extra_meta=meta, lead_in=False)  # fmt: skip
        checks = ex.checks
        if not rep["ok"]:
            checks = checks.model_copy(update={"ok": False, "messages": [rep["reason"], *checks.messages]})
        return GeneratedMotion(motion_id=mid, spec=spec, source="ik_correction", npz_path=str(ex.npz_path), meta_path=str(ex.meta_path),
                               fps=50.0, n_frames=int(ex.info["num_frames"]), checks=checks, host="local", gen_s=None)  # fmt: skip

    async def close(self) -> None:
        """Close the API-1 backend (tunnel; a local server it started).

        Example:
            >>> import asyncio
            >>> from agentic_humanoids.taskloop.motion.backends import InprocBackend
            >>> asyncio.run(DreamControlGenerator(backend=InprocBackend()).close())
        """
        await self.backend.close()
