"""CPU test double of :class:`~agentic_humanoids.orchestrator.pick.runtime.IsaacPickRuntime` (pure numpy, no physics).

:class:`KinematicPickRuntime` follows every reference exactly (FK of the WS-ik arm chain), re-anchored on the current
robot_base like the tracker's ``align``; walks can be shortened (``walk_gain``, SONIC walks short) and the arm can carry
a constant joint bias (``q_bias``, SONIC's arm error) and joint caps (``q_cap``: executed joints clipped to a box, SONIC's
measured steady-state stops: right shoulder yaw near -48 deg, wrist pitch near +-23 deg; a tracking error that depends on
the commanded arm configuration). Objects stay where the layout put them unless attached; the
attachment grasp is the sim module's pure :class:`~agentic_humanoids.sim.grasp.AttachGrasp` (same 4 cm / 0.25 m/s
rule), and the 086 / 087 detectors run on the object poses. A dropped (released) object falls straight down to its
support (or the floor of the basket / sort bucket under it) in one step. ``drift_xy_mps`` adds a constant pelvis drift while a reference plays (SONIC does
not track the root position: the robot creeps while it reaches); a hot-swap re-aligns on the drifted pelvis, as the
tracker does. Before any reference has executed, :meth:`~KinematicPickRuntime.hold` holds the pre-pick posture
(``execution.settle_pose``, ``PickRuntimeBase.settle_motion``) like the Isaac runtime; when that pose is pick-bank
frame 0 (``settle_pose: bank_frame0`` with a bank), ``settle_lean_m`` (default ``execution.fake_settle_lean_m``, 0.024 in
``configs/orchestrator_pick.yaml``; 0 = off) moves the pelvis that far forward along its heading the first time it does
(SONIC's pelvis move onto the bank legs: Isaac first-pick planning pelvis +22.3 / +24.5 / +25.3 mm from the spawn). The
standing pose (``settle_pose: standing``, or no pick bank) gets no lean.
``drop_at_lift_m`` forces a drop: once the attached object is that far above where it was attached, the
grasp window closes (``release()``) and the object falls (a CPU stand-in for an object lost during the lift).

Example:
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
    >>> pcfg = load_pick_config()
    >>> rt = KinematicPickRuntime(pcfg, task_scene(pcfg, "t061", layout=0))
    >>> _ = rt.reset(0, (-0.5, 0.0, 0.0)); rt.pelvis_pose().pos.round(3).tolist()
    [-0.5, 0.0, 0.778]
    >>> sorted(rt.objects())[:2], rt.attached()
    (['ball_green', 'box_blue'], None)
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose, mat_to_quat, quat_from_yaw, quat_mul, quat_yaw
from agentic_humanoids.orchestrator.pick.runtime import SIDES, PickRuntimeBase, object_dicts
from agentic_humanoids.orchestrator.runtime import OnStep, SegmentResult
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["KinematicPickRuntime"]

STAND_Z = 0.778


class KinematicPickRuntime(PickRuntimeBase):
    """Pure-numpy pick runtime (see module docstring).

    Args:
        pcfg: pick config. spec: layout. walk_gain: fraction of a reference's root displacement followed.
        q_bias: (29,) joint bias added to every executed frame. fall_after_s: simulated fall after this much execution.
        lead_in_s: lead-in used when ``execute`` gets none (the tracker's default is 0.5 s).
        drift_xy_mps: (2,) world pelvis drift velocity while a reference plays (default none).
        q_cap: ``{joint index: (lo, hi)}`` radians: executed joint clipped to this box (after ``q_bias``).
        settle_lean_m: pelvis move (m, forward) when the pre-pick posture is first held after a reset, applied only when
            that posture is pick-bank frame 0; None (default) = ``pcfg.execution.fake_settle_lean_m`` (0 without one).
        drop_at_lift_m: release the attached object once it is this far (m) above its attach height (None = never).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
        >>> rt = KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t062", position=[0.6, -0.1]))
        >>> rt.hold(0.5).steps
        25
        >>> KinematicPickRuntime(load_pick_config(), rt.spec, drop_at_lift_m=0.12).drop_at_lift_m
        0.12
    """

    def __init__(self, pcfg: Any, spec: Any, *, walk_gain: float = 1.0, q_bias=None, fall_after_s: float | None = None,
                 lead_in_s: float = 0.5, drift_xy_mps=None, q_cap: dict | None = None, settle_lean_m: float | None = None,
                 drop_at_lift_m: float | None = None) -> None:  # fmt: skip
        from agentic_humanoids.orchestrator.pick.grasp import palm_offset

        self.pcfg, self.spec = pcfg, spec
        self.walk_gain, self.fall_after_s, self.lead_in_s = float(walk_gain), fall_after_s, float(lead_in_s)
        self.q_bias = np.zeros(29) if q_bias is None else np.asarray(q_bias, dtype=np.float64)
        self.q_cap = dict(q_cap or {})
        if settle_lean_m is None:  # the config's value (execution.fake_settle_lean_m) unless the caller overrides it
            settle_lean_m = getattr(getattr(pcfg, "execution", None), "fake_settle_lean_m", 0.0)
        self.settle_lean_m = float(settle_lean_m)
        self.drop_at_lift_m = None if drop_at_lift_m is None else float(drop_at_lift_m)
        self.drift_xy_mps = np.zeros(2) if drift_xy_mps is None else np.asarray(drift_xy_mps, dtype=np.float64).reshape(2)
        self._palm_local = {s: palm_offset(s) for s in SIDES}
        self.camera = None
        self.reset(0)

    # ------------------------------------------------------------------ scene / state
    def reset(self, seed: int = 0, spawn_xy_yaw=None) -> dict:
        """Stand at ``spawn_xy_yaw`` (default origin), re-place the layout, clear everything.

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t061")).reset(0)["q"].shape
            (29,)
        """
        self._base_init()
        x, y, yaw = spawn_xy_yaw if spawn_xy_yaw is not None else (0.0, 0.0, 0.0)
        self.pelvis = Pose([float(x), float(y), STAND_Z], quat_from_yaw(float(yaw)))
        self.q = np.asarray(CanonicalMotion.standing(2).q[0], dtype=np.float64)
        self._exec_s = 0.0
        self._attach_z = 0.0
        self._last: CanonicalMotion | None = None
        self._leaned = False
        self.set_layout(self.spec)
        return self.robot_state()

    def set_layout(self, spec: Any) -> None:
        """Place the layout's objects; clear grasp + detectors.

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> rt = KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t061")); rt.set_layout(rt.spec)
        """
        from agentic_humanoids.sim.grasp import AttachGrasp, GraspConfig

        self.spec = spec
        self._objs = object_dicts(spec)
        self._pose = {k: Pose(np.asarray(v["pos"], dtype=np.float64), quat_from_yaw(v["yaw"])) for k, v in self._objs.items()}
        self._grasp = AttachGrasp(GraspConfig.from_yaml(), {k: (v["shape"], v["size"]) for k, v in self._objs.items()}, side=self.side)
        self._pick_det = self._basket_det = self._cont_det = None

    def set_grasp_side(self, side: str, attach_rule: str | None = None, snap: bool | None = None) -> None:
        """Grasping hand and attach rule / snap (as :meth:`IsaacPickRuntime.set_grasp_side`).

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> rt = KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t061")); rt.set_grasp_side("left"); rt.side
            'left'
        """
        from agentic_humanoids.orchestrator.pick.runtime import grasp_config_for
        from agentic_humanoids.sim.grasp import AttachGrasp

        self.side = side
        g = getattr(self, "_grasp", None)
        if g is not None and g.attached is None:
            self._grasp = AttachGrasp(grasp_config_for(attach_rule, snap), g.objects, side=side)

    def attached(self) -> str | None:
        """Attached object id.

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t061")).attached() is None
            True
        """
        return getattr(self, "_grasp", None) and self._grasp.attached

    def grasp_refusals(self) -> dict[str, int]:
        """Refused attach steps by reason (``AttachGrasp.refusals``).

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t061")).grasp_refusals()
            {'region': 0, 'speed': 0, 'snap': 0}
        """
        return dict(self._grasp.refusals)

    def attach_rel(self) -> Pose | None:
        """Attached object pose relative to the palm.

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t061")).attach_rel() is None
            True
        """
        return self._grasp.rel

    def objects(self) -> dict[str, dict[str, Any]]:
        """Objects with their current pose.

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> o = KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t061")).objects(); o["mug_red"]["shape"]
            'cylinder'
        """
        return {k: dict(v) | {"pos": tuple(float(x) for x in self._pose[k].pos), "yaw": float(quat_yaw(self._pose[k].quat)),
                              "quat": self._pose[k].quat.tolist()} for k, v in self._objs.items()}  # fmt: skip

    def pelvis_pose(self) -> Pose:
        """Current pelvis pose.

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t061")).pelvis_pose().pos[2]
            0.778
        """
        return Pose(self.pelvis.pos.copy(), self.pelvis.quat.copy())

    def robot_state(self) -> dict:
        """``q``, ``root_pos``, ``root_quat``.

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> sorted(KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t061")).robot_state())
            ['q', 'root_pos', 'root_quat']
        """
        return {"q": self.q.copy(), "root_pos": self.pelvis.pos.copy(), "root_quat": self.pelvis.quat.copy()}

    def palm_pose(self, side: str | None = None) -> Pose:
        """World palm pose.

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t061")).palm_pose("right").pos.shape
            (3,)
        """
        from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

        sd = side or self.side
        wp, wr = ArmChain(sd, (0.0, 0.0, 0.0)).tip_pos_rot(self.q[None])
        wrist = self.pelvis @ Pose(wp[0], mat_to_quat(wr[0]))
        return wrist @ Pose(self._palm_local[sd])

    def ground_truth_scene_graph(self, exclude=("table", "stand")) -> Any:
        """``gt`` SceneGraph of the current layout (robot_base of the current pelvis).

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t083")).ground_truth_scene_graph().ids()
            ['ball_red', 'mug_green', 'basket']
        """
        from agentic_humanoids.sim.ground_truth import compute_ground_truth

        poses = {o.object_id: (self._pose[o.object_id] if o.object_id in self._pose else o.pose()) for o in self.spec.objects}
        return compute_ground_truth(self.spec, poses, self.pelvis, sim_step=self._step).to_scene_graph(exclude_classes=tuple(exclude))

    # ------------------------------------------------------------------ stepping
    def hold(self, seconds: float, name: str = "hold") -> SegmentResult:
        """Hold the last pose; before any reference has executed, the pre-pick posture (:meth:`settle_motion`, plus the
        one-off ``settle_lean_m`` pelvis move when that posture is pick-bank frame 0).

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.posture import static_motion
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> pc = load_pick_config(["execution.settle_pose=standing"])
            >>> rt = KinematicPickRuntime(pc, task_scene(pc, "t061"), settle_lean_m=0.03); rt.hold(0.2).steps
            10
            >>> round(float(rt.pelvis_pose().pos[0]), 3)                       # standing pose: no lean
            0.0
            >>> rt = KinematicPickRuntime(pc, task_scene(pc, "t061"), settle_lean_m=0.03)
            >>> rt._settle = static_motion(np.zeros(29), [0.0, 0.0, 0.778], [1, 0, 0, 0], 50.0, provenance={"settle_pose": "bank_frame0"})
            >>> _ = rt.hold(0.2); round(float(rt.pelvis_pose().pos[0]), 3), rt.hold(0.2).steps, round(float(rt.pelvis_pose().pos[0]), 3)   # once
            (0.03, 10, 0.03)
        """
        n = max(0, int(round(seconds / self.step_s)))
        res = SegmentResult(name, start_step=self._step)
        self._seg += 1
        if self._last is None and n > 0:  # nothing executed since the reset: hold the pre-pick posture (execution.settle_pose)
            settle = self.settle_motion()
            self.q = np.asarray(settle.q[-1], dtype=np.float64).copy()
            on_bank_legs = (settle.provenance or {}).get("settle_pose") == "bank_frame0"  # standing / no bank: no lean
            if not self._leaned and on_bank_legs and self.settle_lean_m != 0.0:
                yaw = float(quat_yaw(self.pelvis.quat))
                d = self.settle_lean_m * np.array([np.cos(yaw), np.sin(yaw), 0.0])
                self.pelvis = Pose(self.pelvis.pos + d, self.pelvis.quat)
            self._leaned = True
        for _ in range(n):
            self._advance(self.q, self.pelvis)
            res.steps += 1
            if self._fell():
                res.terminated = True
                break
        return res

    def _fell(self) -> bool:
        return self.fall_after_s is not None and self._exec_s >= self.fall_after_s

    def _aligned_roots(self, m: CanonicalMotion, align: bool) -> tuple[np.ndarray, np.ndarray]:
        rp, rq = np.asarray(m.root_pos, dtype=np.float64), np.asarray(m.root_quat, dtype=np.float64)
        if not align:
            return rp, rq
        y0 = float(quat_yaw(rq[0]))
        src = Pose([rp[0, 0], rp[0, 1], 0.0], quat_from_yaw(y0))
        dst = Pose([self.pelvis.pos[0], self.pelvis.pos[1], 0.0], quat_from_yaw(float(quat_yaw(self.pelvis.quat))))
        rel = src.inverse()
        loc = rel.apply(rp)
        loc[:, :2] *= self.walk_gain
        out_p = dst.apply(loc)
        tq = quat_mul(dst.quat, rel.quat)
        out_q = np.stack([quat_mul(tq, q) for q in rq])
        return out_p, out_q

    def execute(self, motion: CanonicalMotion, *, name: str, align: bool = True, time_scale: float = 1.0, lead_in_s: float | None = None,
                on_step: OnStep | None = None, max_s: float | None = None, extra_hold_s: float | None = 1.0) -> SegmentResult:  # fmt: skip
        """Follow ``motion`` exactly (+ walk gain / joint bias), with the window and detectors running.

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> rt = KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t061"))
            >>> r = rt.execute(CanonicalMotion.standing(20), name="x"); r.ref_done, r.steps > 50
            (True, True)
        """
        t0 = time.time()
        lead = self.lead_in_s if lead_in_s is None else lead_in_s
        self._seg += 1
        self._last = motion
        res = SegmentResult(name, start_step=self._step, n_lead_in=int(round(lead * 50)))
        if motion.contact_frame is not None:
            res.contact_step = self._step + res.n_lead_in + int(round(motion.contact_frame * 50.0 / (motion.fps * time_scale)))
        if (motion.provenance or {}).get("grasp_window"):
            self._schedule_window(motion, self._step, res.n_lead_in, time_scale)
        cur, rp, rq, k0, n_lead = motion, *self._aligned_roots(motion, align), 0, res.n_lead_in
        n_max = int((max_s or 40.0) / self.step_s)
        extra_n, done_at = int(round((extra_hold_s or 0.0) / self.step_s)), None
        dd = np.zeros(3)
        for k in range(n_max):
            kk = k - k0 - n_lead
            dd[:2] += self.drift_xy_mps * self.step_s
            if kk < 0:
                q, pel = self.q, Pose(self.pelvis.pos + np.r_[self.drift_xy_mps * self.step_s, 0.0], self.pelvis.quat)
            else:
                f = min(int(np.floor(kk * cur.fps * time_scale / 50.0)), cur.num_frames - 1)
                q = np.asarray(cur.q[f], dtype=np.float64) + self.q_bias
                for j, (a, b) in self.q_cap.items():
                    q[j] = min(max(q[j], a), b)
                pel = Pose(rp[f] + dd, rq[f])
                if f >= cur.num_frames - 1 and done_at is None:
                    done_at, res.ref_done = k, True
            self._advance(q, pel)
            self._exec_s += self.step_s
            res.steps += 1
            if self._fell():
                res.terminated = True
                res.info["guard"] = {"status": "fell", "code": None, "guard": "fake"}
                break
            if on_step is not None:
                new = on_step(self, k, self.robot_state())
                if new is not None:
                    lead_sw = float((new.provenance or {}).get("swap_lead_s", self.pcfg.servo.swap_lead_s))
                    cur, (rp, rq), k0, n_lead = new, self._aligned_roots(new, True), k + 1, int(round(lead_sw * 50))
                    dd[:] = 0.0  # the new reference is aligned on the drifted pelvis
                    if (new.provenance or {}).get("grasp_window"):
                        self._schedule_window(new, self._step, n_lead, time_scale)
                    res.swaps += 1
                    done_at, res.ref_done = None, False
            if done_at is not None and k - done_at >= extra_n:
                break
        res.wall_s = time.time() - t0
        return res

    def _advance(self, q: np.ndarray, pelvis: Pose) -> None:
        self._step += 1
        self.q, self.pelvis = np.asarray(q, dtype=np.float64), pelvis
        self._tick_window()
        palms = {sd: self.palm_pose(sd) for sd in SIDES}
        pp = np.stack([palms["left"].pos, palms["right"].pos])
        vel = np.zeros((2, 3)) if self._prev_palm is None else (pp - self._prev_palm) / self.step_s
        self._prev_palm = pp
        i = 0 if self.side == "left" else 1
        was = self._grasp.attached
        ev = self._grasp.update(self._step, bool(self.window_open), palms[self.side], vel[i], dict(self._pose),
                                {k: np.zeros(3) for k in self._pose})  # fmt: skip
        for e in ev:
            self.events.append(dataclasses.asdict(e) | {"side": self.side})
        if self._grasp.attached is not None:
            self._pose[self._grasp.attached] = self._grasp.object_target(palms[self.side])
            if was is None:
                self._attach_z = float(self._pose[self._grasp.attached].pos[2])
            if self.drop_at_lift_m is not None and self._pose[self._grasp.attached].pos[2] - self._attach_z >= self.drop_at_lift_m:
                self.release()  # forced drop: the window closes, the object is detached (and falls) on the next step
        elif was is not None:  # released: falls onto its support (basket floor if above the basket)
            self._drop(was)
        self._feed_detectors(self._pose, {k: np.zeros(3) for k in self._pose}, self._objs)
        ids = list(self._objs)
        att = self.attached()
        self.recorder.append(step=self._step, time_s=self._step * self.step_s, segment=self._seg, root_pos=self.pelvis.pos.copy(),
                             root_quat=self.pelvis.quat.copy(), q=self.q.copy(), palm=pp, window=bool(self.window_open),
                             attached=-1 if att is None else ids.index(att), obj_pos=np.stack([self._pose[o].pos for o in ids]),
                             obj_quat=np.stack([self._pose[o].quat for o in ids]), terminated=False)  # fmt: skip
        self._sample_state(self.pelvis.pos, self.pelvis.quat, self.q, self._pose)

    def _drop(self, oid: str) -> None:
        o = self._objs[oid]
        p = self._pose[oid].pos.copy()
        h = o["size"][0] if o["shape"] == "sphere" else (o["size"][1] / 2 if o["shape"] == "cylinder" else o["size"][2] / 2)
        floor = 0.0
        ex = self.spec.extras or {}
        boxes = [c["inner_aabb"] for c in (ex.get("containers") or {}).values()]  # sort scene (M5): every bucket
        if ex.get("basket_inner_aabb") is not None:
            boxes.append(ex["basket_inner_aabb"])
        for bb in boxes:
            if bb[0][0] <= p[0] <= bb[1][0] and bb[0][1] <= p[1] <= bb[1][1]:
                floor = float(bb[0][2])
                break
        p[2] = floor + h
        self._pose[oid] = Pose(p, quat_from_yaw(float(quat_yaw(self._pose[oid].quat))))  # lands upright on a face

    def save_telemetry(self, path: str) -> str | None:
        """Write the recorder arrays (npz).

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t061")).save_telemetry("/nonexistent/t.npz") is None
            True
        """
        a = self.recorder.arrays()
        if not a:
            return None
        np.savez_compressed(path, **a, object_ids=np.asarray(list(self._objs)))
        return path

    def close(self) -> None:
        """No-op.

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
            >>> KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t061")).close()
        """
        return None


