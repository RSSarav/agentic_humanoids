"""Reference-space drift compensation (issue 152): warp the *remaining* reference by the measured pelvis offset.

SONIC mode 0 ignores the reference root position, so shifting the root does nothing; a useful warp must change joints
or heading. Two operators (pure numpy) + an ``on_step`` callback for the runtime:

* ``arm_reik``: re-express the world target in the pelvis measured *now* and re-solve the arm (issue 130 IK) on the
  remaining frames, starting from the currently executed (already corrected) clip, so the warp is continuous.
* ``heading``: rotate the remaining reference root yaw by the horizontal bearing error of the predicted contact.

Both are the identity for zero offset (unit-tested).

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
    >>> m = CanonicalMotion.standing(40).copy(contact_frame=20, phases=[Phase("reach", 5, 20), Phase("contact", 20, 21)])
    >>> r = remaining_motion(m, 8)
    >>> r.num_frames, r.contact_frame, [(p.name, p.start, p.end) for p in r.phases]
    (32, 12, [('reach', 0, 12), ('contact', 12, 13)])
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose, quat_from_yaw, quat_mul, quat_to_mat, quat_yaw
from agentic_humanoids.orchestrator.config import OrchestratorConfig
from agentic_humanoids.orchestrator.geometry import pelvis_pose, to_pelvis
from agentic_humanoids.schemas import CanonicalMotion, Phase

__all__ = ["remaining_motion", "warp_arm_reik", "warp_heading", "DriftWarper", "ArmServo"]


def remaining_motion(m: CanonicalMotion, f_from: int) -> CanonicalMotion:
    """Frames ``[f_from, T)`` with phases and contact frame shifted (phases ending before ``f_from`` are dropped).

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> remaining_motion(CanonicalMotion.standing(10).copy(contact_frame=3), 5).contact_frame is None
        True
    """
    f = int(np.clip(f_from, 0, m.num_frames - 2))
    phases = [Phase(p.name, max(p.start - f, 0), p.end - f) for p in m.phases if p.end - f > 0 and p.end - f > max(p.start - f, 0)]
    c = None if m.contact_frame is None or m.contact_frame < f else int(m.contact_frame - f)
    return CanonicalMotion(q=m.q[f:], root_pos=m.root_pos[f:], root_quat=m.root_quat[f:], fps=m.fps, joint_names=m.joint_names,
                           phases=phases, contact_frame=c, end_effector=m.end_effector, ee_tip_offset_m=m.ee_tip_offset_m,
                           target=dict(m.target), frame_id=m.frame_id, provenance=dict(m.provenance))  # fmt: skip


def warp_arm_reik(m: CanonicalMotion, f_cur: int, tip_local, side: str, target_world, pelvis_now: Pose,
                  max_correction_m: float = 0.25) -> tuple[CanonicalMotion | None, dict[str, Any]]:  # fmt: skip
    """Re-solve the arm of the remaining frames so the tip hits ``target_world`` from the pelvis measured now.

    Returns ``(None, report)`` when the contact frame has passed or the IK refused.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(30).copy(contact_frame=20, end_effector="right_rubber_hand")
        >>> from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
        >>> P = Pose([0.0, 0.0, float(m.root_pos[0, 2])])
        >>> tw = P.apply(ArmChain("right", (0.2, 0, 0)).tip_pos(m.q[20:21].astype(float))[0])
        >>> w, rep = warp_arm_reik(m, 5, (0.2, 0, 0), "right", tw, P)
        >>> rep["status"], bool(np.allclose(w.q, m.q[5:], atol=1e-6))           # zero offset -> identity
        ('unchanged', True)
    """
    from agentic_humanoids.orchestrator.regrounding import _ik_cfg
    from agentic_humanoids.motiongen.ik.correct import correct_motion

    if m.contact_frame is None or f_cur >= m.contact_frame:
        return None, {"status": "contact_passed"}
    sub = remaining_motion(m, f_cur)
    tp = to_pelvis(pelvis_now, target_world)
    res = correct_motion(sub, tp, cfg=_ik_cfg(max_correction_m), arm=side, tip=tuple(np.asarray(tip_local, dtype=float).tolist()),
                         check_workspace=False)  # fmt: skip
    rep = {k: res.report.get(k) for k in ("status", "delta_m", "residual_m")}
    reason = (res.error.detail or {}).get("reason") if res.error is not None else None
    if res.error is not None and reason != "ik_residual_above_tol":
        return None, rep | {"error": res.error.code.value}
    return res.motion, rep


def warp_heading(m: CanonicalMotion, f_cur: int, predicted_contact_pelvis, target_world, pelvis_now: Pose,
                 ramp_frames: int = 10, max_dyaw_rad: float = 0.3) -> tuple[CanonicalMotion, dict]:  # fmt: skip
    """Turn the remaining reference so the hand's pelvis-relative contact bearing points at the target.

    ``predicted_contact_pelvis`` = the plan's contact point in the plan's pelvis frame (it moves with the robot);
    the yaw error ``dyaw`` is the bearing of the target (measured pelvis frame) minus that bearing. The remaining
    root yaw ramps from 0 to ``dyaw`` over ``ramp_frames`` (positions rotated about the first remaining frame): the
    runtime re-anchors a swapped reference at the robot's current pose, so a constant yaw offset would cancel out.
    One warp turns at most ``max_dyaw_rad`` (the legs of a stand-in-place reference do not step).

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(10)
        >>> w, rep = warp_heading(m, 2, [0.5, 0, 0.22], [0.5, 0, 1.0], Pose([0, 0, 0.78]))
        >>> rep["dyaw_rad"], bool(np.allclose(w.root_quat, m.root_quat[2:]))
        (0.0, True)
        >>> w, rep = warp_heading(m, 2, [0.5, 0, 0.22], [0.5, 0.05, 1.0], Pose([0, 0, 0.78]), ramp_frames=4)
        >>> round(rep["dyaw_rad"], 4), round(float(quat_yaw(w.root_quat[0])), 4), round(float(quat_yaw(w.root_quat[-1])), 4)
        (0.0997, 0.0, 0.0997)
    """
    sub = remaining_motion(m, f_cur)
    a = np.asarray(predicted_contact_pelvis, dtype=np.float64)
    b = to_pelvis(pelvis_now, target_world)
    dyaw = float(np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0]))
    dyaw = float((dyaw + np.pi) % (2 * np.pi) - np.pi)
    if abs(dyaw) < 1e-12:
        return sub, {"status": "unchanged", "dyaw_rad": 0.0}
    wanted = dyaw
    dyaw = float(np.clip(dyaw, -max_dyaw_rad, max_dyaw_rad))
    n = sub.num_frames
    u = np.clip(np.arange(n) / max(int(ramp_frames), 1), 0.0, 1.0)
    rp = sub.root_pos.astype(np.float64)
    p0 = rp[0].copy()
    q, pos = [], []
    for i in range(n):
        rq = quat_from_yaw(dyaw * float(u[i]))
        q.append(quat_mul(rq, sub.root_quat[i].astype(np.float64)))
        R = quat_to_mat(rq)
        pos.append(p0 + R @ (rp[i] - p0))
    rep = {"status": "rotated", "dyaw_rad": dyaw} | ({"dyaw_wanted_rad": wanted} if wanted != dyaw else {})
    return sub.copy(root_quat=np.stack(q).astype(np.float32), root_pos=np.stack(pos).astype(np.float32)), rep


@dataclass
class DriftWarper:
    """``on_step`` callback (issue 152): every ``period_s`` compare the measured pelvis with the plan pelvis; when it
    moved more than ``min_offset_m``, return a warped remaining reference for the runtime to hot-swap.

    Attributes:
        motion: currently executing clip (with dwell); plan_pelvis: pelvis the plan assumed.
        tip_local / side / target_world / predicted_contact_world: from the :class:`ReachPlan`.
        n_lead: tracker lead-in steps of the current segment; time_scale: playback scale.

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> w = DriftWarper(load_orchestrator_config(["drift_warp.enabled=true"]), CanonicalMotion.standing(50).copy(contact_frame=30),
        ...                 Pose([0, 0, 0.78]), np.zeros(3), "right", np.array([0.5, -0.2, 1.0]), np.array([0.5, -0.2, 1.0]), n_lead=25)
        >>> w(None, 3, {"root_pos": np.array([0, 0, 0.78]), "root_quat": np.array([1.0, 0, 0, 0])}) is None
        True
    """

    cfg: OrchestratorConfig
    motion: CanonicalMotion
    plan_pelvis: Pose
    tip_local: np.ndarray
    side: str
    target_world: np.ndarray
    predicted_contact_world: np.ndarray
    n_lead: int = 25
    time_scale: float = 1.0
    log: list[dict[str, Any]] = field(default_factory=list)
    _k0: int = 0
    _next_check: int = 0
    _pred_pelvis: np.ndarray | None = None

    def source_frame(self, k: int) -> int:
        """Clip frame being tracked at segment step ``k``.

        Example:
            >>> callable(DriftWarper.source_frame)
            True
        """
        return int(np.floor((k - self._k0 - self.n_lead) * self.motion.fps * self.time_scale / 50.0))

    def __call__(self, runtime: Any, k: int, state: dict) -> CanonicalMotion | None:
        dw = self.cfg.drift_warp
        period = max(1, int(round(dw.period_s / 0.02)))
        if k < self._next_check:
            return None
        self._next_check = k + period
        f = self.source_frame(k)
        if f < 0 or self.motion.contact_frame is None or f >= self.motion.contact_frame:
            return None
        now = pelvis_pose(state["root_pos"], state["root_quat"])
        off = float(np.linalg.norm(now.pos - self.plan_pelvis.pos))
        if off < dw.min_offset_m:
            return None
        if dw.mode == "arm_reik":
            new, rep = warp_arm_reik(self.motion, f, self.tip_local, self.side, self.target_world, now,
                                     self.cfg.regrounding.ik_max_correction_m)  # fmt: skip
        else:
            if self._pred_pelvis is None:  # contact point relative to the pelvis the plan assumed (moves with the robot)
                self._pred_pelvis = to_pelvis(self.plan_pelvis, self.predicted_contact_world)
            new, rep = warp_heading(self.motion, f, self._pred_pelvis, self.target_world, now,
                                    ramp_frames=max(1, int(round(dw.heading_ramp_s * self.motion.fps))), max_dyaw_rad=dw.max_dyaw_rad)  # fmt: skip
        self.log.append({"step": int(k), "frame": f, "offset_m": round(off, 4), **rep})
        if new is None:
            return None
        self.motion, self.plan_pelvis, self._k0 = new, now, k + 1
        self.n_lead = int(round(dw.lead_in_s * 50))
        return new


@dataclass
class ArmServo:
    """Closed-loop arm correction during the pre-press hold (``on_step`` callback; S2-light of issue 139).

    SONIC tracks arm joints with a pose-dependent steady-state error (measured: the hand 8-10 cm *above* the reference
    for raised-arm presses). During the settle hold before the stroke, every ``period_s`` the servo compares the hand
    tip from the *measured* joints (proprioception, pelvis frame) with the reference tip, re-measures the pelvis (drift),
    and re-solves the press block so that ``commanded + bias`` lands on the target:
    ``cmd <- cmd + gain * ((T_now - e) - cmd)`` (``e`` = measured - reference tip; |cmd - T_now| <= ``max_offset_m``).

    **Executed clearance guard** (``guard=True``, with ``face_world`` / ``press_dir_world``; reach lead-in fix). From
    the reach start until the stroke, every ``servo.guard_period_s`` it measures the hand's front-most point (measured
    joints on the measured pelvis, full orientation) against the face plane and evaluates the remaining pre-stroke
    reference on the *measured* pelvis. If the reference would come closer than
    ``press.clearance_m + max(guard_margin_m, overshoot) + min(pelvis speed x guard_lookahead_s, guard_lookahead_max_m)``
    (overshoot = how far the measured hand is ahead of its reference, used once the reference holds the pre-press pose
    and the last swap is ``servo.period_s`` old), the pre-press point is retreated by the deficit
    (:func:`~.press_clip.retreat_press_block`; total <= ``guard_max_retreat_m``). The stroke still ends at the commanded
    contact point. Off (``guard=False``, the default) the servo is unchanged.

    **Stroke follow** (``servo.stroke_follow``, the default since the pre-freeze round; fix 3). The settle-hold updates
    end ~0.15 s before the stroke and the pelvis keeps moving (median 6.4 mm back while the hand pushes), so the
    commanded depth on the *measured* pelvis was 4.5-28 mm instead of 17.5 (bp_11 s1 / bp_15 s1 pressed 4.8 / 4.3 mm).
    Two more update kinds, each a hot-swap of the remaining reference (:func:`~.press_clip.restroke`):

    * **stroke start** (``servo.stroke_lead_frames`` before the first stroke frame, once): full-gain servo update from the
      pelvis and hand measured now (the arm holds the pre-press pose, so the hand bias is clean): the pre-press point
      and the stroke end follow the measured pelvis;
    * **dwell** (``servo.stroke_dwell: depth``; every ``servo.stroke_period_s`` while the reference holds the press
      pose): while the *measured* hand front is less than ``servo.stroke_hand_depth_m`` past the face, deepen along the
      press direction by the larger of the pelvis' backward move (same bias) and that shortfall (the shortfall at most
      every ``servo.period_s``, SONIC's response time; lateral unchanged);
      once it is that deep, no further push (a first variant followed the pelvis without this gate: pushing on the
      bottomed cap moved the robot back, the command followed and pushed further, up to the bound, in 15 of 15 runs).
      Never mid-stroke, where a swap's lead-in from the lagging measured arm would slow the stroke. ``follow`` = the
      first variant (pelvis only, no gate), ``off`` = stroke-start update only.

    The depth change is bounded by ``servo.stroke_max_extra_m`` around the stroke-start command; updates below
    ``servo.stroke_min_update_m`` are skipped; at most ``servo.stroke_max_updates``. ``stroke_log`` records them.

    Attributes:
        full: the full press clip (with ``press_stroke`` provenance); tip_local/side/target_world: from the plan.
        face_world / press_dir_world: planned button face point and press direction (world), for the guard.
        guard_log: one entry per guard check (measured / reference clearance, requirement, retreat).

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> from agentic_humanoids.orchestrator.press_clip import insert_press_stroke
        >>> from agentic_humanoids.orchestrator.fakes import synthetic_press_clip, TIP_LOCAL
        >>> m, rep = insert_press_stroke(synthetic_press_clip((0.40, -0.18, 0.15)), "right", TIP_LOCAL, [0.46, -0.18, 0.15], [1, 0, 0])
        >>> sv = ArmServo(load_orchestrator_config(), m, np.array(TIP_LOCAL), "right", np.array([0.46, -0.18, 0.93]), n_lead=0)
        >>> st = {"q": m.q[rep["pre_press_frame"] + 1].astype(float), "root_pos": np.array([0, 0, 0.78]), "root_quat": np.array([1.0, 0, 0, 0])}
        >>> k = int(np.ceil((rep["pre_press_frame"] + 1) * 50 / 20))          # a step inside the settle hold
        >>> sv(None, k, st) is None                                            # no tracking error -> no swap
        True
        >>> g = ArmServo(load_orchestrator_config(), m, np.array(TIP_LOCAL), "right", np.array([0.46, -0.18, 0.93]), n_lead=0,
        ...              face_world=np.array([0.4425, -0.18, 0.93]), press_dir_world=np.array([1.0, 0, 0]), guard=True)
        >>> st_fwd = dict(st, root_pos=np.array([0.03, 0, 0.78]))             # the pelvis leaned 3 cm toward the wall
        >>> new = g(None, k, st_fwd); new is not None, g.guard_log[-1]["retreat_mm"] > 25
        (True, True)
    """

    cfg: OrchestratorConfig
    full: CanonicalMotion
    tip_local: np.ndarray
    side: str
    target_world: np.ndarray
    n_lead: int = 25
    time_scale: float = 1.0
    log: list[dict[str, Any]] = field(default_factory=list)
    _base: int = 0
    _k0: int = 0
    _next: int = 0
    _cmd: np.ndarray | None = None
    _updates: int = 0
    face_world: np.ndarray | None = None
    press_dir_world: np.ndarray | None = None
    guard: bool = False
    guard_log: list[dict[str, Any]] = field(default_factory=list)
    _retreat: float = 0.0
    _guard_next: int = 0
    _guard_updates: int = 0
    _guard_prev: tuple[int, np.ndarray] | None = None
    _q_pre0: np.ndarray | None = None
    _standoff0: float | None = None
    _last_swap: int = -(10**9)
    stroke_log: list[dict[str, Any]] = field(default_factory=list)
    press_dir_world_sf: np.ndarray | None = None  # press direction for the stroke follow (defaults to press_dir_world / +x)
    _sf_started: bool = False
    _sf_updates: int = 0
    _sf_next: int = 0
    _sf_cmd0: np.ndarray | None = None
    _sf_e: np.ndarray | None = None
    contact_k: int | None = None  # segment step at which the reference reached the contact frame (``on_step``'s k)
    _sf_push_next: int = 0

    def __call__(self, runtime: Any, k: int, state: dict) -> CanonicalMotion | None:
        sc = self.cfg.servo
        if not sc.enabled:
            return None
        if self.contact_k is None:  # first step whose reference frame reached the contact frame (hot-swaps included)
            c = (self.full.provenance.get("press_stroke") or {}).get("contact_frame", self.full.contact_frame)
            if c is not None and self._frame(k) >= int(c):
                self.contact_k = int(k)
        new = self._servo_and_guard(k, state)
        if new is None and sc.stroke_follow:
            new = self._stroke_follow(k, state)
        return new

    def _servo_and_guard(self, k: int, state: dict) -> CanonicalMotion | None:
        sc = self.cfg.servo
        if not self.guard:
            return self._servo(k, state)
        rep = self.full.provenance.get("press_stroke") or {}
        if not rep:
            return None
        if self._q_pre0 is None:  # the original pre-press pose and standoff (the guard overwrites that frame)
            self._q_pre0 = np.asarray(self.full.q[int(rep["pre_press_frame"])], dtype=np.float64).copy()
            self._standoff0 = float(rep["standoff_m"])
        f = self._frame(k)
        s0 = int(rep["contact_frame"]) - int(rep["stroke_frames"])
        servo_due = self._updates < sc.max_updates and k >= self._next and int(rep["pre_press_frame"]) + sc.wait_frames <= f
        due = 0 <= f < s0 - 1 and (k >= self._guard_next or servo_due) and self.cfg.press.clearance_m > 0
        meas = self._measure(state, f) if due else None  # before the servo swaps the reference at frame f
        new = self._servo(k, state)
        if meas is not None and self._guard_step(k, f, s0, meas, servo_swapped=new is not None):
            new = self._swap(k, f)
        return new

    # ------------------------------------------------------------------ S2 (unchanged when the guard is off)
    def _frame(self, k: int) -> int:
        return self._base + int(np.floor((k - self._k0 - self.n_lead) * self.full.fps * self.time_scale / 50.0))

    def _swap(self, k: int, f: int) -> CanonicalMotion:
        self._base, self._k0, self._last_swap = f, k + 1, k
        self.n_lead = int(round(self.cfg.drift_warp.lead_in_s * 50))
        return remaining_motion(self.full, f)

    def _servo(self, runtime_k: int, state: dict) -> CanonicalMotion | None:
        from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
        from agentic_humanoids.orchestrator.press_clip import restroke

        k, sc = runtime_k, self.cfg.servo
        if self._updates >= sc.max_updates or k < self._next:
            return None
        rep = self.full.provenance.get("press_stroke") or {}
        if not rep:
            return None
        f = self._frame(k)
        c, contact, n_stroke = int(rep["pre_press_frame"]), int(rep["contact_frame"]), int(rep["stroke_frames"])
        settle_end = contact - n_stroke
        if not (c + sc.wait_frames <= f < settle_end - 1):
            return None
        self._next = k + max(1, int(round(sc.period_s / 0.02)))
        ch = ArmChain(self.side, tuple(np.asarray(self.tip_local, dtype=float).tolist()))
        q_meas = np.asarray(state["q"], dtype=np.float64)[None]
        e = ch.tip_pos(q_meas)[0] - ch.tip_pos(np.asarray(self.full.q[f], dtype=np.float64)[None])[0]
        now = pelvis_pose(state["root_pos"], state["root_quat"])
        now = Pose(now.pos, quat_from_yaw(float(_yaw(now.quat))))
        t_now = to_pelvis(now, self.target_world)
        if self._cmd is None:
            cc = int(rep["contact_frame"])
            self._cmd = ch.tip_pos(np.asarray(self.full.q[cc], dtype=np.float64)[None])[0]
        want = t_now - e
        cmd = self._cmd + sc.gain * (want - self._cmd)
        off = cmd - t_now
        if np.linalg.norm(off) > sc.max_offset_m:
            cmd = t_now + off / np.linalg.norm(off) * sc.max_offset_m
        entry = {"step": int(k), "frame": f, "err_mm": np.round(1000 * e, 1).tolist(), "cmd_shift_mm": round(1000 * float(np.linalg.norm(cmd - self._cmd)), 1)}
        self.log.append(entry)
        if np.linalg.norm(cmd - self._cmd) < sc.min_update_m:
            entry["swap"] = False
            return None
        entry["swap"] = True
        if self.guard:  # keep the guard's retreat and the original retract pose
            self.full = restroke(self.full, f, self.side, self.tip_local, cmd, standoff_m=self._standoff0 + self._retreat, q_back=self._q_pre0)
        else:
            self.full = restroke(self.full, f, self.side, self.tip_local, cmd)
        self._cmd, self._updates = cmd, self._updates + 1
        return self._swap(k, f)

    # ------------------------------------------------------------------ stroke follow (pre-freeze round, fix 3)
    def _stroke_follow(self, k: int, state: dict) -> CanonicalMotion | None:
        from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
        from agentic_humanoids.orchestrator.press_clip import restroke

        sc = self.cfg.servo
        rep = self.full.provenance.get("press_stroke") or {}
        if not rep or self._sf_updates >= sc.stroke_max_updates or k < self._sf_next:
            return None
        f = self._frame(k)
        contact, n_stroke, n_dwell = int(rep["contact_frame"]), int(rep["stroke_frames"]), int(rep["dwell_frames"])
        s0 = contact - n_stroke
        start = (not self._sf_started) and s0 - int(sc.stroke_lead_frames) <= f < s0
        dwell = self._sf_started and contact <= f < contact + n_dwell - 1
        if not (start or dwell):
            return None
        self._sf_next = k + max(1, int(round(sc.stroke_period_s / 0.02)))
        ch = ArmChain(self.side, tuple(np.asarray(self.tip_local, dtype=float).tolist()))
        now = pelvis_pose(state["root_pos"], state["root_quat"])
        now = Pose(now.pos, quat_from_yaw(float(_yaw(now.quat))))
        t_now = to_pelvis(now, self.target_world)
        if self._cmd is None:
            self._cmd = ch.tip_pos(np.asarray(self.full.q[contact], dtype=np.float64)[None])[0]
        dw = self.press_dir_world_sf if self.press_dir_world_sf is not None else self.press_dir_world
        dw = np.array([1.0, 0.0, 0.0]) if dw is None else np.asarray(dw, dtype=np.float64)
        dp = quat_to_mat(now.quat).T @ (dw / max(float(np.linalg.norm(dw)), 1e-12))
        hand = None
        if start:  # the arm holds the pre-press pose: clean bias, full-gain update of the whole contact command
            self._sf_started = True
            e = ch.tip_pos(np.asarray(state["q"], dtype=np.float64)[None])[0] - ch.tip_pos(np.asarray(self.full.q[f], dtype=np.float64)[None])[0]
            self._sf_e, self._sf_cmd0 = e, self._cmd.copy()
            cmd = t_now - e
            off = cmd - t_now
            if np.linalg.norm(off) > sc.max_offset_m:
                cmd = t_now + off / np.linalg.norm(off) * sc.max_offset_m
        else:  # dwell: deepen only while the measured hand front is short of the needed depth past the face
            if sc.stroke_dwell == "off":
                return None
            want = t_now - (self._sf_e if self._sf_e is not None else np.zeros(3))
            follow = float((want - self._cmd) @ dp)  # the pelvis moved back by this (same bias)
            hand = self._hand_depth(state, now, dp) if sc.stroke_dwell == "depth" else None
            need = float(sc.stroke_hand_depth_m)
            if hand is not None and hand >= need:  # pressed far enough: no deeper push (pushing on the bottomed cap
                # moves the robot back and a pelvis-following command then pushes further: runaway, first variant)
                self.stroke_log.append({"step": int(k), "frame": int(f), "kind": "dwell", "hand_depth_mm": round(1000 * hand, 1),
                                        "swap": False, "reached": True})  # fmt: skip
                return None
            if sc.stroke_dwell == "follow":  # first variant: the pelvis move, both ways, no gate
                cmd = self._cmd + follow * dp
            else:  # the shortfall term at most every servo.period_s (SONIC needs ~0.2-0.3 s to follow a swap: no wind-up)
                push = 0.0
                if hand is not None and k >= self._sf_push_next:
                    push = need - hand
                    self._sf_push_next = k + max(1, int(round(sc.period_s / 0.02)))
                cmd = self._cmd + max(0.0, follow, push) * dp
        dd = float((cmd - self._sf_cmd0) @ dp)  # bound the depth change around the stroke-start command
        lim = float(sc.stroke_max_extra_m)
        if abs(dd) > lim:
            cmd = cmd - (dd - np.sign(dd) * lim) * dp
        shift = float(np.linalg.norm(cmd - self._cmd))
        entry = {"step": int(k), "frame": int(f), "kind": "stroke_start" if start else "dwell", "t_now_depth_mm": round(1000 * float(t_now @ dp), 1),
                 "cmd_depth_mm": round(1000 * float(cmd @ dp), 1), "depth_vs_start_mm": round(1000 * float((cmd - self._sf_cmd0) @ dp), 1),
                 "cmd_shift_mm": round(1000 * shift, 1)}  # fmt: skip
        if dwell and hand is not None:
            entry["hand_depth_mm"] = round(1000 * hand, 1)
        if shift < float(sc.stroke_min_update_m):
            self.stroke_log.append(entry | {"swap": False})
            return None
        if self.guard and self._standoff0 is not None:
            self.full = restroke(self.full, f, self.side, self.tip_local, cmd, standoff_m=self._standoff0 + self._retreat, q_back=self._q_pre0)
        else:
            self.full = restroke(self.full, f, self.side, self.tip_local, cmd)
        self._cmd, self._sf_updates = cmd, self._sf_updates + 1
        self.stroke_log.append(entry | {"swap": True})
        return self._swap(k, f)

    def _hand_depth(self, state: dict, now_yaw: Pose, dp: np.ndarray) -> float | None:
        """Measured hand front (front-most collision vertex, measured joints on the measured pelvis, full orientation)
        past the planned face plane along the press direction (m; > 0 = past the face). None without ``face_world``."""
        if self.face_world is None:
            return None
        from agentic_humanoids.orchestrator.press_clip import front_depths_q

        full = pelvis_pose(state["root_pos"], state["root_quat"])
        dw = quat_to_mat(now_yaw.quat) @ dp
        dpf = quat_to_mat(full.quat).T @ dw
        face_d = float(to_pelvis(full, self.face_world) @ dpf)
        return float(front_depths_q(np.asarray(state["q"], dtype=np.float64), self.side, dpf)[0]) - face_d

    def stroke_summary(self) -> dict[str, Any]:
        """Compact stroke-follow record for ``provenance.extra`` (updates, swaps, depth change vs the stroke start).

        Example:
            >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
            >>> from agentic_humanoids.schemas import CanonicalMotion
            >>> ArmServo(load_orchestrator_config(), CanonicalMotion.standing(3), np.zeros(3), "right", np.zeros(3)).stroke_summary()["swaps"]
            0
        """
        sw = [e for e in self.stroke_log if e.get("swap")]
        return {"enabled": bool(self.cfg.servo.stroke_follow), "checks": len(self.stroke_log), "swaps": len(sw),
                "depth_vs_start_mm": sw[-1]["depth_vs_start_mm"] if sw else 0.0,
                "started": bool(self._sf_started)}  # fmt: skip

    # ------------------------------------------------------------------ executed clearance guard
    def _measure(self, state: dict, f: int) -> dict[str, Any]:
        from agentic_humanoids.frames import quat_to_mat
        from agentic_humanoids.orchestrator.press_clip import front_depths_q

        now = pelvis_pose(state["root_pos"], state["root_quat"])
        dw = np.asarray(self.press_dir_world, dtype=np.float64)
        dw = dw / np.linalg.norm(dw)
        dp = quat_to_mat(now.quat).T @ dw
        face_d = float(to_pelvis(now, self.face_world) @ dp)
        c_meas = face_d - float(front_depths_q(np.asarray(state["q"], dtype=np.float64), self.side, dp)[0])
        c_ref = face_d - float(front_depths_q(np.asarray(self.full.q[f], dtype=np.float64), self.side, dp)[0])
        return {"face_d": face_d, "dp": dp, "c_meas": c_meas, "c_ref": c_ref, "pos": now.pos.copy()}

    def _guard_step(self, k: int, f: int, s0: int, meas: dict[str, Any], servo_swapped: bool) -> bool:
        from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
        from agentic_humanoids.orchestrator.press_clip import front_depths, retreat_press_block

        sc, req = self.cfg.servo, float(self.cfg.press.clearance_m)
        self._guard_next = k + max(1, int(round(sc.guard_period_s / 0.02)))
        dw = np.asarray(self.press_dir_world, dtype=np.float64)
        dw = dw / np.linalg.norm(dw)
        speed = 0.0
        if self._guard_prev is not None and k > self._guard_prev[0]:
            speed = max(0.0, float((meas["pos"] - self._guard_prev[1]) @ dw) / ((k - self._guard_prev[0]) * 0.02))
        self._guard_prev = (k, meas["pos"])
        rep = self.full.provenance["press_stroke"]
        frames = np.arange(max(f, int(rep["pre_press_frame"])), s0)  # the frames a retreat moves in full (settle hold)
        c_path = meas["face_d"] - front_depths(self.full, self.side, meas["dp"], frames)  # (possibly servo-updated) reference
        # > 0: the measured hand is ahead of (closer than) its reference; only meaningful once the reference holds the
        # pre-press pose and the last swap is servo.period_s old (during the rise the hand lags, and right after a swap it
        # has not followed the new reference yet)
        settled = f >= int(rep["pre_press_frame"]) + int(sc.wait_frames) and k - self._last_swap >= int(round(sc.period_s / 0.02))
        over = meas["c_ref"] - meas["c_meas"] if settled else 0.0
        want = req + max(float(sc.guard_margin_m), over) + min(speed * float(sc.guard_lookahead_s), float(sc.guard_lookahead_max_m))
        need = want - float(c_path.min())
        entry = {"step": int(k), "frame": int(f), "meas_mm": round(1000 * meas["c_meas"], 1), "ref_mm": round(1000 * meas["c_ref"], 1),
                 "path_min_mm": round(1000 * float(c_path.min()), 1), "want_mm": round(1000 * want, 1),
                 "speed_mm_s": round(1000 * speed, 1), "retreat_mm": round(1000 * self._retreat, 1)}  # fmt: skip
        room = float(sc.guard_max_retreat_m) - self._retreat
        if need < float(sc.guard_min_update_m) or self._guard_updates >= sc.guard_max_updates or room <= 1e-6:
            self.guard_log.append(entry | {"swap": False})
            return False
        if self._cmd is None:
            ch = ArmChain(self.side, tuple(np.asarray(self.tip_local, dtype=float).tolist()))
            self._cmd = ch.tip_pos(np.asarray(self.full.q[int(rep["contact_frame"])], dtype=np.float64)[None])[0]
        self._retreat += min(need, room)
        self.full = retreat_press_block(self.full, f, self.side, self.tip_local, self._cmd, self._standoff0 + self._retreat,
                                        q_back=self._q_pre0, speed_mps=float(self.cfg.press.stroke_speed_mps))  # fmt: skip
        self._guard_updates += 1
        self.guard_log.append(entry | {"swap": True, "retreat_mm": round(1000 * self._retreat, 1), "after_servo": servo_swapped})
        return True

    def guard_summary(self) -> dict[str, Any]:
        """Compact guard record for ``provenance.extra`` (checks, swaps, total retreat, smallest measured clearance).

        Example:
            >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
            >>> from agentic_humanoids.schemas import CanonicalMotion
            >>> ArmServo(load_orchestrator_config(), CanonicalMotion.standing(3), np.zeros(3), "right", np.zeros(3)).guard_summary()["enabled"]
            False
        """
        ms = [g["meas_mm"] for g in self.guard_log]
        ps = self.full.provenance.get("press_stroke") or {}
        return {"enabled": bool(self.guard), "required_mm": round(1000 * float(self.cfg.press.clearance_m), 1), "checks": len(self.guard_log),
                "swaps": self._guard_updates, "retreat_mm": round(1000 * self._retreat, 1),
                "min_measured_mm": min(ms) if ms else None, "stroke_frames": ps.get("stroke_frames"),
                "stroke_frames_planned": ps.get("stroke_frames_planned", ps.get("stroke_frames"))}  # fmt: skip

    def frame_step(self, frame: int) -> int:
        """Segment step at which the reference reaches clip ``frame`` with the hot-swaps made so far (each restarts the
        reference at the current frame after ``drift_warp.lead_in_s``).

        Example:
            >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
            >>> from agentic_humanoids.schemas import CanonicalMotion
            >>> ArmServo(load_orchestrator_config(), CanonicalMotion.standing(3), np.zeros(3), "right", np.zeros(3), n_lead=25).frame_step(40)
            125
        """
        return int(self._k0 + self.n_lead + max(0, int(np.ceil((frame - self._base) * 50.0 / (self.full.fps * self.time_scale) - 1e-9))))


def _yaw(q) -> float:
    from agentic_humanoids.frames import quat_yaw

    return float(quat_yaw(np.asarray(q, dtype=np.float64)))
