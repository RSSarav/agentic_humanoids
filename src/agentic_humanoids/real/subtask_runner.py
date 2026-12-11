"""Real G1 (Inspire hands) subtask chain: each subtask of a pick / place gets a fresh head-camera estimate, its own
motion generated from the robot's CURRENT measured joints (rt/lowstate), the robot executes it, then the checks of
``configs/orchestrator/subtask_checks.yaml`` run on REAL sensors before the next subtask.

* :class:`RealSensorSource` (the ``SensorSource`` protocol of ``orchestrator.subtasks.sensors``; swappable for the
  wave7 sensor registry): ``joint_encoders`` = rt/lowstate joints + forward kinematics (palm = Inspire grasp centre,
  ``gripper.grasp_center_offset_m``) at the pelvis from feet + IMU (``capture.pelvis_pose_from_state``), ``imu`` (tilt),
  ``odometry`` (that pelvis), ``hand_force`` = Inspire ``FORCE_ACT`` registers (raw units; ``held`` when at least
  ``real.held_min_fingers`` fingers read ``gripper.contact_force``), ``camera`` = a fresh capture through the injected
  ``locate(object_id)`` (e.g. ``RealTabletopPerceiver`` on a new D435 frame), ``container`` = the given footprints.
  Every read is logged (``log``) with the camera evidence the locate returned: on the robot there is no ground truth,
  so the verdicts and the evidence are what is kept.
* :class:`RealSubtaskBackend`: ``walk`` (only when the object is outside the reach box: injected ``walk(target_rb)``),
  ``dreamcontrol`` (injected ``generate(target_rb, side, motion_prompt)`` -> CanonicalMotion, e.g. API-1 ``live`` with
  the agent's prompt, as ``RealPressExecutor``), ``ik`` (arm IK from the measured joints, min-jerk move + hold),
  ``hand`` (close: IK stroke to the grasp point, then Inspire ``set_width(0)`` + ``wait``; release: ``set_width(1)``).
  Every motion goes to the injected ``execute(name, motion) -> dict`` (export + gantry checks + stream on the robot);
  this module never talks to the robot by itself.

Example (fake robot: lowstate at the bank stance, a fake Inspire hand, object 0.32 m ahead):
    >>> from agentic_humanoids.real.gripper import DEFAULTS, FakeModbus, InspireHand
    >>> from agentic_humanoids.real.capture import dc_stance_q29
    >>> s = RealSensorSource(lambda: {"q": dc_stance_q29(), "imu_quat_wxyz": [1, 0, 0, 0]},
    ...                      lambda oid: {"pos": [0.32, -0.15, 0.95], "evidence": "rgb_0001.png"},
    ...                      {"right": InspireHand(FakeModbus(), DEFAULTS)})
    >>> s.read("imu")["tilt_deg"], s.read("hand_force", side="right")["held"], s.read("camera", object_id="box")["pos"]
    (0.0, False, [0.32, -0.15, 0.95])
    >>> len(s.log), s.log[-1]["evidence"]
    (3, 'rgb_0001.png')
"""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np

from agentic_humanoids.common.errors import AHError, make_error
from agentic_humanoids.frames import Pose, quat_to_mat, quat_yaw

__all__ = ["RealSensorSource", "RealSubtaskBackend", "run_real_subtasks"]

#: Inspire FORCE_ACT register order (6 values)
FINGERS = ("little", "ring", "middle", "index", "thumb_bend", "thumb_rotate")


def _real_cfg() -> Any:
    from agentic_humanoids.real.config import load_real_config

    return load_real_config()


class RealSensorSource:
    """Real sensors under the subtask-check names (module docstring). ``lowstate() -> {"q", "imu_quat_wxyz"}``,
    ``locate(object_id) -> {"pos" | None, "evidence"}``, ``hands = {side: InspireHand}``, ``containers = {id:
    inner_aabb}``. ``held_object`` is set by the backend after a close (the id the force reading refers to).

    Example: see the module docstring.
    """

    privileged = False

    def __init__(self, lowstate: Callable[[], dict], locate: Callable[[str], dict], hands: dict[str, Any], *, cfg: Any = None,
                 containers: dict[str, Any] | None = None, contact_force: float | None = None, held_min_fingers: int = 2) -> None:  # fmt: skip
        self.lowstate, self.locate, self.hands, self.containers = lowstate, locate, dict(hands), dict(containers or {})
        self.cfg = cfg if cfg is not None else _real_cfg()
        self.contact_force = float(self.cfg.gripper.contact_force if contact_force is None else contact_force)
        self.held_min_fingers = int(held_min_fingers)
        self.held_object: str | None = None
        self.log: list[dict[str, Any]] = []

    def read(self, name: str, **args: Any) -> dict[str, Any]:
        """One read (logged with its wall time and any camera evidence).

        Example: see the module docstring.
        """
        fn = getattr(self, "_" + name, None)
        if fn is None:
            raise KeyError(f"unknown sensor {name!r}")
        r = fn(**args)
        self.log.append({"t": round(time.time(), 3), "sensor": name, "args": args, "evidence": r.get("evidence")})
        return r

    def pelvis(self) -> tuple[Pose, np.ndarray]:
        """(pelvis pose from feet + IMU, measured q29).

        Example:
            >>> from agentic_humanoids.real.capture import dc_stance_q29
            >>> s = RealSensorSource(lambda: {"q": dc_stance_q29(), "imu_quat_wxyz": [1, 0, 0, 0]}, None, {}, cfg=_real_cfg())
            >>> round(float(s.pelvis()[0].pos[2]), 3)
            0.778
        """
        from agentic_humanoids.real.capture import pelvis_pose_from_state

        ls = self.lowstate()
        q = np.asarray(ls["q"], float).reshape(29)
        return pelvis_pose_from_state(q, ls["imu_quat_wxyz"])[0], q

    def tip_local(self, side: str) -> np.ndarray:
        """Inspire grasp centre in the wrist frame (``gripper.grasp_center_offset_m``, y mirrored for the left hand).

        Example:
            >>> RealSensorSource(None, None, {}, cfg=_real_cfg()).tip_local("left").tolist()
            [0.216, -0.08, 0.029]
        """
        t = np.asarray(self.cfg.gripper.grasp_center_offset_m, float).copy()
        if side == "left":
            t[1] = -t[1]
        return t

    def _camera(self, object_id: str) -> dict[str, Any]:
        r = dict(self.locate(object_id) or {})
        return {"pos": None if r.get("pos") is None else [float(v) for v in r["pos"]], "source": "head camera", "evidence": r.get("evidence")}

    def _joint_encoders(self, side: str = "right") -> dict[str, Any]:
        from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

        pel, q = self.pelvis()
        p, R = ArmChain(side, tuple(self.tip_local(side))).tip_pos_rot(q[None])
        return {"q": q.tolist(), "palm_w": pel.apply(p[0]).tolist(), "palm_rot": (quat_to_mat(pel.quat) @ R[0]).tolist(),
                "source": "rt/lowstate + FK"}  # fmt: skip

    def _odometry(self) -> dict[str, Any]:
        pel, _ = self.pelvis()
        return {"pelvis_w": pel.pos.tolist(), "quat_wxyz": np.asarray(pel.quat, float).tolist(), "yaw_rad": float(quat_yaw(pel.quat))}

    def _imu(self) -> dict[str, Any]:
        R = quat_to_mat(np.asarray(self.lowstate()["imu_quat_wxyz"], float))
        return {"tilt_deg": round(float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))), 2)}

    def _hand_force(self, side: str = "right") -> dict[str, Any]:
        h = self.hands.get(side)
        if h is None:
            return {"finger_forces_n": None, "attached": None, "held": False, "source": f"no {side} hand"}
        f = {k: float(v) for k, v in zip(FINGERS, h.forces())}
        n = sum(1 for k, v in f.items() if k != "thumb_rotate" and v >= self.contact_force)
        held = n >= self.held_min_fingers
        return {"finger_forces_n": f, "unit": "raw", "fingers_in_contact": n, "held": held,
                "attached": self.held_object if held else None, "source": "Inspire FORCE_ACT"}  # fmt: skip

    def _container(self, container_id: str) -> dict[str, Any]:
        return {"inner_aabb": self.containers.get(container_id)}


class RealSubtaskBackend:
    """Motions for the real chain (module docstring). ``generate(target_rb, side, motion_prompt) -> CanonicalMotion``,
    ``execute(name, motion) -> dict``, ``walk(target_rb) -> dict`` (None: an out-of-reach object fails the stance check).

    Example:
        >>> RealSubtaskBackend.__name__
        'RealSubtaskBackend'
    """

    def __init__(self, sensors: RealSensorSource, scfg: Any, *, generate: Callable | None, execute: Callable[[str, Any], dict],
                 walk: Callable[[Any], dict] | None = None) -> None:  # fmt: skip
        self.s, self.scfg, self.generate, self.execute, self.walk = sensors, scfg, generate, execute, walk

    def reach(self, pelvis: Pose, pos: Any) -> dict[str, Any]:
        """Object inside the standing clips' reach box (``real`` block of the subtask config).

        Example:
            >>> from agentic_humanoids.orchestrator.subtasks.config import load_subtask_config
            >>> b = RealSubtaskBackend(None, load_subtask_config(), generate=None, execute=None)
            >>> b.reach(Pose([0, 0, 0.78]), [0.32, -0.15, 0.95])["reason"], b.reach(Pose([0, 0, 0.78]), [0.6, -0.15, 0.95])["reason"]
            ('ok', 'too_far')
        """
        from agentic_humanoids.orchestrator.geometry import robot_base_pose

        rc = self.scfg.real
        b = robot_base_pose(pelvis).inverse().apply(np.asarray(pos, float))
        ay = abs(float(b[1]))
        reason = ("too_far" if b[0] > rc.reach_box_x_m[1] else "too_close" if b[0] < rc.reach_box_x_m[0]
                  else "lateral" if not rc.reach_abs_y_m[0] <= ay <= rc.reach_abs_y_m[1] else "too_high" if pos[2] > rc.max_object_rb_z_m else "ok")  # fmt: skip
        return {"in_band": reason == "ok", "reason": reason, "object_rb": np.round(b, 4).tolist(), "side": "left" if b[1] > 0 else "right"}

    def prepare(self, skill_id: str, object_id: str, options: dict, sensors: Any) -> dict[str, Any]:
        """Plan facts from the current state (side grasp along the pelvis heading, pre-grasp ``pre_grasp_standoff_m``
        back along it). Place: the held object is perceived, the container is the target.

        Example:
            >>> RealSubtaskBackend.prepare.__name__
            'prepare'
        """
        pel, _ = self.s.pelvis()
        yaw = float(quat_yaw(pel.quat))
        a = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        off = np.array([float(options.get(k, 0.0)) / 100.0 for k in ("aim_dx_cm", "aim_dy_cm", "aim_dz_cm")])
        ctx: dict[str, Any] = {"approach_w": a.tolist(), "grasp_rel_w": off.tolist(),
                               "pre_grasp_rel_w": (off - self.scfg.motion.pre_grasp_standoff_m * a).tolist(), "reach_fn": self.reach}  # fmt: skip
        if skill_id == "place":
            held = self.s.held_object
            if held is None:
                raise AHError(make_error("INVALID_REQUEST", "place needs a held object (no close succeeded)", stage="request", detail={"reason": "not_holding"}))
            ctx |= {"perceive_id": held, "object_id": held, "container_id": object_id, "side": options.get("hand") or "right"}
            return ctx
        cam = self.s.read("camera", object_id=object_id)
        if cam["pos"] is None:
            raise AHError(make_error("PERCEPTION_FAILED", f"{object_id} not seen by the head camera", stage="perceive", detail={"reason": "not_perceived"}))
        ctx["side"] = options.get("hand") or self.reach(pel, cam["pos"])["side"]
        return ctx

    def _ik(self, name: str, palm_w: Any, side: str, move_s: float, hold_s: float) -> tuple[Any, dict]:
        from agentic_humanoids.orchestrator.pick.grasp import solve_hand_pose
        from agentic_humanoids.orchestrator.pick.place_correct import arm_move_reference

        pel, q0 = self.s.pelvis()
        tp = pel.inverse().apply(np.asarray(palm_w, float))
        q1, info = solve_hand_pose(side, q0, tp, None, tip=self.s.tip_local(side), q_nom=q0, w_reg=0.03, max_err_m=0.01, restarts=8)
        if info["pos_err_m"] > 0.02:
            raise AHError(make_error("TARGET_UNREACHABLE", f"{name}: no arm pose reaches the target (IK error {1000 * info['pos_err_m']:.0f} mm)",
                                     stage="plan", detail={"reason": "ik", "ik_err_mm": round(1000 * info["pos_err_m"], 1)}))  # fmt: skip
        return arm_move_reference(q0, q1, pel, side, 20.0, move_s, hold_s, f"ik:{name}"), {"ik_err_mm": round(1000 * info["pos_err_m"], 1)}

    def _run_motion(self, name: str, m: Any, info: dict) -> dict:
        r = self.execute(name, m) or {}
        if r.get("ok") is False:
            raise AHError(make_error("TRACKING_FAULT", f"{name}: execution failed: {r.get('message', '')}", stage="execute", detail={"reason": "execute"}))
        return info | {k: v for k, v in r.items() if np.isscalar(v)}

    def run(self, spec: Any, ctx: dict, options: dict) -> dict[str, Any]:
        """Generate the subtask's motion from the current state and execute it (module docstring).

        Example:
            >>> RealSubtaskBackend.run.__name__
            'run'
        """
        mc, side, obj = self.scfg.motion, ctx["side"], np.asarray(ctx["object_w"], float)
        a = np.asarray(ctx["approach_w"], float)
        pel, _ = self.s.pelvis()
        name = spec.name
        if spec.motion == "walk":
            r = self.reach(pel, obj)
            if r["in_band"]:
                return {"walked": False, "reason": "in reach"}
            if self.walk is None:
                return {"walked": False, "reason": f"{r['reason']} and no walk configured"}
            return {"walked": True} | {k: v for k, v in (self.walk(r["object_rb"]) or {}).items() if np.isscalar(v)}
        if spec.motion == "dreamcontrol":
            from agentic_humanoids.orchestrator.geometry import robot_base_pose

            pre = obj + np.asarray(ctx["pre_grasp_rel_w"], float)
            tgt_rb = robot_base_pose(pel).inverse().apply(pre)
            if self.generate is None:
                raise AHError(make_error("GENERATION_FAILED", "no DreamControl generator configured", stage="generate", detail={"reason": "no_generator"}))
            m = self.generate(tgt_rb, side, options.get("motion_prompt"))
            return self._run_motion(name, m, {"target_rb": np.round(tgt_rb, 4).tolist().__str__(), "motion_prompt": options.get("motion_prompt") or ""})
        if name == "pre_grasp":
            m, info = self._ik(name, obj + np.asarray(ctx["pre_grasp_rel_w"], float), side, mc.ik_move_s, mc.ik_hold_s)
            return self._run_motion(name, m, info)
        hand = self.s.hands.get(side)
        if name == "close":
            m, info = self._ik(name, obj + np.asarray(ctx["grasp_rel_w"], float), side, mc.close_stroke_s, 0.2)
            info = self._run_motion(name + "_stroke", m, info)
            if hand is not None:
                hand.set_width(0.0)
                w, dt = hand.wait(0.0)
                info |= {"jaw_width": round(float(w), 3), "close_s": round(float(dt), 2)}
            self.s.held_object = ctx["object_id"]
            return info
        if name == "release":
            if hand is not None:
                hand.set_width(1.0)
                w, dt = hand.wait(1.0)
                time.sleep(mc.release_hold_s)
                self.s.held_object = None
                return {"jaw_width": round(float(w), 3)}
            self.s.held_object = None
            return {}
        palm = np.asarray(self.s.read("joint_encoders", side=side)["palm_w"], float)
        if name == "lift":
            tgt = palm + [0.0, 0.0, mc.lift_m]
        elif name == "retreat":
            tgt = palm - mc.retreat_m * a + [0.0, 0.0, mc.retreat_m]
        elif name in ("transport", "lower"):
            box = self.s.containers.get(ctx["container_id"])
            if box is None:
                raise AHError(make_error("INVALID_REQUEST", f"unknown container {ctx['container_id']}", stage="plan", detail={"reason": "no_container"}))
            lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
            ctr = np.r_[0.5 * (lo[:2] + hi[:2]), hi[2] + (mc.transport_clearance_m if name == "transport" else mc.lower_clearance_m)]
            tgt = palm + (ctr - obj)  # move the held object's centre over the opening (palm keeps its offset to it)
        else:
            raise AHError(make_error("INVALID_REQUEST", f"no real motion for subtask {name}", stage="plan", detail={"reason": "subtask"}))
        m, info = self._ik(name, tgt, side, mc.ik_move_s, mc.ik_hold_s)
        return self._run_motion(name, m, info)


def run_real_subtasks(skill_id: str, object_id: str, backend: RealSubtaskBackend, *, guard: Any, options: dict | None = None,
                      emit: Callable[..., Any] | None = None, request_id: str | None = None) -> dict[str, Any]:  # fmt: skip
    """The chain on the real robot (no ground truth: verdicts + the sensor log with camera evidence). Never raises.

    Example:
        >>> run_real_subtasks.__name__
        'run_real_subtasks'
    """
    from agentic_humanoids.orchestrator.subtasks.chain import run_chain

    out = run_chain(skill_id, object_id, backend, backend.s, backend.scfg, guard=guard, options=options, emit=emit, request_id=request_id)
    out["sensor_log"] = list(backend.s.log)
    out["ground_truth"] = "none (real robot): verdicts and camera evidence are logged"
    return out


class RealChain:
    """What a live robot loop attaches to ``RealPressExecutor`` (:func:`attach_subtask_chain`): backend, guard, emitter.

    Example:
        >>> RealChain(None, None).emit is None
        True
    """

    def __init__(self, backend: RealSubtaskBackend, guard: Any, emit: Callable[..., Any] | None = None) -> None:
        self.backend, self.guard, self.emit = backend, guard, emit
        self.runs: list[dict[str, Any]] = []


def attach_subtask_chain(executor: Any, backend: Any, emit: Callable[..., Any] | None = None) -> RealChain:
    """Route the executor's pick (``pick.skill_id``) and ``place`` through the live subtask chain (retry guard from the
    subtask config's ``limits``). Without it the executor plans the one-shot reference folder as before.

    Example:
        >>> from types import SimpleNamespace
        >>> from agentic_humanoids.orchestrator.subtasks.config import load_subtask_config
        >>> ex = SimpleNamespace(); c = attach_subtask_chain(ex, SimpleNamespace(scfg=load_subtask_config()))
        >>> ex.subtask_chain is c, c.guard.limits.max_replans_per_object
        (True, 3)
    """
    from agentic_humanoids.orchestrator.subtasks.guard import RetryGuard

    chain = RealChain(backend, RetryGuard(backend.scfg.limits), emit)
    executor.subtask_chain = chain
    return chain


def execute_real_chain(chain: RealChain, req: Any, t0: float, *, pick_skill_id: str = "pick_stand") -> Any:
    """One pick / place through the chain -> ``ExecutionResult`` (``provenance.extra.subtask_chain`` = the full result;
    a failure's ``error.detail`` = failed subtask, check, message, measured numbers, escalate). Never raises.

    Example:
        >>> execute_real_chain.__name__
        'execute_real_chain'
    """
    from agentic_humanoids.orchestrator.subtasks.result import chain_execution_result

    skill = "pick_side_table" if req.skill_id == pick_skill_id else req.skill_id  # the chain of a side pick
    out = run_real_subtasks(skill, req.object_id or "", chain.backend, guard=chain.guard, options=dict(req.options or {}),
                            emit=chain.emit, request_id=req.request_id)  # fmt: skip
    chain.runs.append(out)
    return chain_execution_result(req, out, t0, extra={"executed_on_robot": True, "grasp_mode": "Inspire hand (real fingers)"})
