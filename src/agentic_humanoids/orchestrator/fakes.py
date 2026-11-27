"""Kinematic test double of the simulator (no GPU, pure numpy) + a synthetic press clip, for unit tests and doctests.

``KinematicRuntime`` "tracks" a reference perfectly pelvis-relatively (hand = pelvis pose x arm FK of the reference
joints) while the pelvis follows the reference root scaled by ``walk_gain`` (SONIC walks short: ~0.5 of a walk-up
clip in the 060.1 runs) plus a constant ``drift_per_s`` (m/s). The button travel is the hand's front point depth
past the cap face along the press direction when it is within the cap radius (clipped to the travel). Optional
``pitch_shift_m_per_rad`` models the reach-start lurch measured on SONIC (reach lead-in fix): a change of the
*reference* pelvis pitch moves the pelvis that far along its heading per radian (feet planted, the body rotates about
the ankles; ~0.6-1.1 m/rad measured). It is a *model* for testing control flow and frame math, not a physics claim.

Example:
    >>> rt = make_fake_runtime()
    >>> rt.sim.reset(0)["root_pos"].round(3).tolist()
    [0.0, 0.0, 0.778]
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose, quat_mul
from agentic_humanoids.orchestrator.config import OrchestratorConfig, load_orchestrator_config
from agentic_humanoids.orchestrator.geometry import hand_points_world, pelvis_pose, robot_base_pose
from agentic_humanoids.orchestrator.runtime import OnStep, SegmentResult, StepRecorder
from agentic_humanoids.schemas import CanonicalMotion, Phase

__all__ = ["KinematicRuntime", "StraightWalkBank", "synthetic_press_clip", "make_fake_runtime", "TIP_LOCAL"]

TIP_LOCAL = (0.213, -0.005, -0.003)
STAND_Z = 0.778


def synthetic_press_clip(target_pelvis=(0.47, -0.17, 0.19), side: str = "right", fps: float = 20.0) -> CanonicalMotion:
    """Stand-in-place press clip: hold 0.5 s, reach (1 s) so the fingertip patch hits ``target_pelvis``, retract (1 s).

    Example:
        >>> from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
        >>> m = synthetic_press_clip((0.45, -0.18, 0.15))
        >>> m.contact_frame, round(float(np.linalg.norm(ArmChain("right", TIP_LOCAL).tip_pos(m.q[30:31].astype(float))[0]
        ...                                                  - [0.45, -0.18, 0.15])) * 1000, 1)
        (30, 0.0)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    ch = ArmChain(side, TIP_LOCAL)
    q0 = np.zeros((1, 29))
    q0[0, ch.free_idx[3]] = 1.2  # elbow bent: a natural warm start in front of the body
    qc, _ = ch.ik_position(q0, np.asarray(target_pelvis, dtype=np.float64)[None], iters=200)
    n_hold, n_reach, n_ret = 10, 20, 20
    u = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n_reach + 1))
    q = np.vstack([np.zeros((n_hold, 29)), (u[:, None] * qc), ((1 - u[1:])[:, None] * qc)])
    T = len(q)
    root = np.tile([0.0, 0.0, STAND_Z], (T, 1))
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (T, 1))
    c = n_hold + n_reach
    return CanonicalMotion(q=q, root_pos=root, root_quat=quat, fps=fps, contact_frame=c, end_effector=f"{side}_rubber_hand",
                           phases=[Phase("hold", 0, n_hold), Phase("reach", n_hold, c), Phase("contact", c, c + 1),
                                   Phase("retract", c + 1, T)], provenance={"source": "synthetic_press_clip"})  # fmt: skip


class KinematicRuntime:
    """Pure-numpy SimRuntime (see module docstring).

    Args:
        drift_per_s: (3,) pelvis drift velocity added while executing (world, m/s).
        walk_gain: fraction of a reference's root displacement the pelvis actually follows.
        fall_after_s: simulate a fall (termination) after this many seconds of execution (None = never).
        button_radius_m / travel_m / threshold_m: button model.
        q_bias: (29,) constant joint tracking error added to every executed reference frame (SONIC's arm bias model).
        pitch_shift_m_per_rad: pelvis displacement along the heading per radian of reference pelvis pitch change (0 = off).
        chain_swaps: keep calling ``on_step`` after a reference swap (several online corrections per segment, as in the
            simulator); off by default (one swap per segment, the historical behaviour of this fake).
        lead_in_from: ``measured`` (this fake's historical lead-in: hold, then the clip) or ``reference``
            (``execution.lead_in_from``: :func:`~.motion_ops.handoff_reference` from :meth:`reference_frame`, as the
            simulator runtime does; the pelvis does not walk the lead-in's xy blend of an ``align=False`` segment, as
            SONIC does not track root position).

    Example:
        >>> rt = KinematicRuntime(drift_per_s=(0.01, 0.0, 0.0)); _ = rt.hold(1.0)
        >>> round(float(rt.pelvis_pose().pos[0]), 3), sorted(rt.recorder.arrays())[:3]
        (0.01, ['button_force', 'button_travel', 'hand_tip'])
    """

    step_s = 0.02

    def __init__(self, drift_per_s=(0.0, 0.0, 0.0), walk_gain: float = 1.0, fall_after_s: float | None = None,
                 button_radius_m: float = 0.04, travel_m: float = 0.01, threshold_m: float = 0.005, q_bias=None,
                 pitch_shift_m_per_rad: float = 0.0, chain_swaps: bool = False, lead_in_from: str = "measured") -> None:  # fmt: skip
        from agentic_humanoids.sim.config import DetectorConfig
        from agentic_humanoids.sim.detector import ButtonDetector

        self.drift = np.asarray(drift_per_s, dtype=np.float64)
        self.q_bias = np.zeros(29) if q_bias is None else np.asarray(q_bias, dtype=np.float64)  # steady-state joint tracking error
        self.walk_gain, self.fall_after_s = float(walk_gain), fall_after_s
        self.pitch_shift = float(pitch_shift_m_per_rad)
        self.chain_swaps = bool(chain_swaps)
        self.lead_in_from = str(lead_in_from)
        self.radius, self.travel, self.detector = button_radius_m, travel_m, ButtonDetector(DetectorConfig(press_threshold_m=threshold_m))
        self.reset(0)

    # ------------------------------------------------------------------ state
    def reset(self, seed: int = 0, spawn_xy_yaw: tuple[float, float, float] | None = None) -> dict:
        """Stand at the origin facing +x (or at ``spawn_xy_yaw`` = ``(x, y, yaw)``); clear everything.

        Example:
            >>> KinematicRuntime().reset(0)["q"].shape
            (29,)
            >>> KinematicRuntime().reset(1, spawn_xy_yaw=(0.1, 0.0, 0.0))["root_pos"].round(3).tolist()
            [0.1, 0.0, 0.778]
        """
        from agentic_humanoids.frames import quat_from_yaw

        x, y, yaw = spawn_xy_yaw if spawn_xy_yaw is not None else (0.0, 0.0, 0.0)
        self.pelvis = Pose([float(x), float(y), STAND_Z], quat_from_yaw(float(yaw)))
        self.q = np.zeros(29)
        self.recorder = StepRecorder()
        self.button: dict[str, Any] | None = None
        self._step, self._seg, self._exec_s = 0, -1, 0.0
        self._ref_frame: dict[str, np.ndarray] | None = None
        self.detector.reset()
        return self.robot_state()

    def reference_frame(self) -> dict | None:
        """Reference frame tracked at the last step (``q``, ``root_pos``, ``root_quat``); None before the first step.

        Example:
            >>> rt = KinematicRuntime(); rt.reference_frame() is None, rt.hold(0.1).steps, rt.reference_frame()["q"].shape
            (True, 5, (29,))
        """
        return None if self._ref_frame is None else {k: np.array(v, dtype=np.float64) for k, v in self._ref_frame.items()}

    def robot_state(self) -> dict:
        """State dict like the tracker's (q, root_pos, root_quat).

        Example:
            >>> sorted(KinematicRuntime().robot_state())[:2]
            ['q', 'root_pos']
        """
        return {"q": self.q.copy(), "root_pos": self.pelvis.pos.copy(), "root_quat": self.pelvis.quat.copy()}

    def pelvis_pose(self) -> Pose:
        """Current pelvis pose.

        Example:
            >>> KinematicRuntime().pelvis_pose().pos.tolist()
            [0.0, 0.0, 0.778]
        """
        return Pose(self.pelvis.pos, self.pelvis.quat)

    def place_button(self, face_world, yaw: float) -> None:
        """Place the button (resets the detector).

        Example:
            >>> rt = KinematicRuntime(); rt.place_button([0.5, 0, 1.0], 0.0); rt.button["yaw"]
            0.0
        """
        self.button = {"face_world": np.asarray(face_world, dtype=np.float64), "yaw": float(yaw)}
        self.detector.reset()

    def detector_result(self) -> dict:
        """Detector summary.

        Example:
            >>> KinematicRuntime().detector_result()["success"]
            False
        """
        return self.detector.result()

    def save_telemetry(self, path: str) -> str | None:
        """Write the recorder arrays.

        Example:
            >>> KinematicRuntime().save_telemetry("/nonexistent/x.npz") is None
            True
        """
        a = self.recorder.arrays()
        if not a:
            return None
        np.savez_compressed(path, **a)
        return path

    # ------------------------------------------------------------------ stepping
    def _tips(self, q: np.ndarray, pelvis: Pose) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from agentic_humanoids.frames import mat_to_quat
        from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

        tips, wps, wqs = [], [], []
        for side in ("left", "right"):
            wp, wr = ArmChain(side, (0.0, 0.0, 0.0)).tip_pos_rot(q[None])
            pw = pelvis.apply(wp[0])
            qw = quat_mul(pelvis.quat, mat_to_quat(wr[0]))
            wps.append(pw)
            wqs.append(qw)
            loc = (TIP_LOCAL[0], TIP_LOCAL[1] if side == "right" else -TIP_LOCAL[1], TIP_LOCAL[2])
            tips.append(hand_points_world(pw, qw, [loc])[0])
        return np.asarray(tips), np.asarray(wps), np.asarray(wqs)

    def _travel(self, tip: np.ndarray) -> float:
        if self.button is None:
            return 0.0
        f, y = self.button["face_world"], self.button["yaw"]
        d = np.array([np.cos(y), np.sin(y), 0.0])
        e = tip - f
        depth = float(e @ d)
        lateral = float(np.linalg.norm(e - depth * d))
        return float(np.clip(depth, 0.0, self.travel)) if lateral <= self.radius else 0.0

    def hold(self, seconds: float, name: str = "hold") -> SegmentResult:
        """Stand still for ``seconds`` (pelvis drifts by ``drift_per_s``).

        Example:
            >>> KinematicRuntime().hold(0.1).steps
            5
        """
        n = int(round(seconds / self.step_s))
        m = CanonicalMotion(q=np.repeat((self.q - self.q_bias)[None], 2, 0), root_pos=np.repeat(self.pelvis.pos[None], 2, 0),
                            root_quat=np.repeat(self.pelvis.quat[None], 2, 0), fps=50.0)  # fmt: skip
        return self.execute(m, name=name, align=True, lead_in_s=0.0, max_s=seconds, extra_hold_s=0.0, _n=n)

    def execute(self, motion: CanonicalMotion, *, name: str, align: bool = True, time_scale: float = 1.0,
                lead_in_s: float | None = None, on_step: OnStep | None = None, max_s: float | None = 40.0,
                extra_hold_s: float | None = 1.0, _n: int | None = None) -> SegmentResult:  # fmt: skip
        """Kinematically follow ``motion`` (see class docstring).

        Example:
            >>> rt = KinematicRuntime(); rt.execute(synthetic_press_clip(), name="reach").ref_done
            True
        """
        from agentic_humanoids.orchestrator.motion_ops import handoff_reference
        from agentic_humanoids.sim.detector import SimState

        self._seg += 1
        n_src = motion.num_frames
        motion, lead_s, n_head = handoff_reference(motion, 0.5 if lead_in_s is None else lead_in_s, time_scale=time_scale,
                                                   ref_frame=self._ref_frame, lead_from=self.lead_in_from, align=align)  # fmt: skip
        n_pre = motion.num_frames - n_src  # reference lead-in frames prepended above (0 = measured lead-in)
        lead = int(round(lead_s / self.step_s))
        T = motion.num_frames
        n_motion = int(np.ceil((T - 1) / (motion.fps * time_scale) / self.step_s)) + 1
        n_total = _n if _n is not None else min(lead + n_motion + int(round((extra_hold_s or 0.0) / self.step_s)), int((max_s or 40) / self.step_s))
        res = SegmentResult(name, start_step=self._step, n_lead_in=lead + n_head)
        if motion.contact_frame is not None:
            res.contact_step = self._step + lead + int(round(motion.contact_frame / (motion.fps * time_scale) / self.step_s))
        src0 = robot_base_pose(Pose(motion.root_pos[0], motion.root_quat[0]))
        start = robot_base_pose(self.pelvis) if align else src0
        # walking is measured from the clip's own frame 0: the xy of a prepended reference lead-in is not walked
        walk0 = start.pos if n_pre == 0 else (start @ (src0.inverse() @ Pose(motion.root_pos[n_pre], motion.root_quat[n_pre]))).pos
        base_xy = self.pelvis.pos[:2].copy()
        for k in range(n_total):
            f = int(np.clip(round((k - lead) * self.step_s * motion.fps * time_scale), 0, T - 1)) if k >= lead else 0
            ref = start @ (src0.inverse() @ Pose(motion.root_pos[f], motion.root_quat[f]))
            # the pelvis moves from where it is by walk_gain x the reference displacement (+ drift); height and
            # orientation follow the reference (in the reference's world frame when align=False: open loop)
            base_xy = base_xy + self.drift[:2] * self.step_s
            if self.pitch_shift:
                from agentic_humanoids.frames import quat_yaw
                from agentic_humanoids.orchestrator.motion_ops import pelvis_pitch_deg

                dth = np.radians(pelvis_pitch_deg(ref.quat) - pelvis_pitch_deg(self.pelvis.quat))
                h = float(quat_yaw(ref.quat))
                base_xy = base_xy + self.pitch_shift * dth * np.array([np.cos(h), np.sin(h)])
            xy = base_xy + ((ref.pos[:2] if f >= n_pre else walk0[:2]) - walk0[:2]) * self.walk_gain
            self.pelvis = Pose([xy[0], xy[1], ref.pos[2]], ref.quat)
            q_ref = np.asarray(motion.q[f], dtype=np.float64) if k >= lead else self.q - self.q_bias
            self.q = q_ref + self.q_bias if k >= lead else self.q
            self._ref_frame = {"q": q_ref.copy(), "root_pos": np.array(ref.pos, dtype=np.float64), "root_quat": np.array(ref.quat, dtype=np.float64)}
            tips, wp, wq = self._tips(self.q, self.pelvis)
            travel = max(self._travel(tips[0]), self._travel(tips[1]))
            self._step += 1
            self._exec_s += self.step_s
            res.steps += 1
            fell = self.fall_after_s is not None and self._exec_s > self.fall_after_s
            pressed = False
            if self.button is not None:
                st = self.detector.update(SimState(self._step, travel, self.button["face_world"], ["left_wrist_yaw_link", "right_wrist_yaw_link", "pelvis"],
                                                   np.vstack([wp, self.pelvis.pos[None]]), {"l": tips[0], "r": tips[1]},
                                                   {"l": "left_wrist_yaw_link", "r": "right_wrist_yaw_link"}))  # fmt: skip
                pressed = st.pressed
            self.recorder.append(step=self._step, time_s=self._step * self.step_s, segment=self._seg, root_pos=self.pelvis.pos.copy(),
                                 root_quat=self.pelvis.quat.copy(), q=self.q.copy(), q_ref=q_ref.copy(), button_travel=travel, button_force=0.0,
                                 hand_tip=tips, wrist_pos=wp, wrist_quat=wq, pressed=pressed, terminated=fell)  # fmt: skip
            if fell:
                res.terminated = True
                break
            if on_step is not None:
                new = on_step(self, k, self.robot_state())
                if new is not None:
                    res.swaps += 1
                    nxt = None
                    if self.chain_swaps:  # the callback keeps counting steps of the original segment
                        k1 = k + 1
                        nxt = lambda rt, kk, st, _k1=k1: on_step(rt, kk + _k1, st)  # noqa: E731
                    rest = self.execute(new, name=f"{name}_warp", align=True, lead_in_s=0.0, max_s=max_s, extra_hold_s=extra_hold_s,
                                        on_step=nxt)  # fmt: skip
                    res.steps += rest.steps
                    res.swaps += rest.swaps
                    res.terminated = rest.terminated
                    res.ref_done = rest.ref_done
                    break
        else:
            res.ref_done = True
        return res


class StraightWalkBank:
    """Walk bank test double: every "clip" walks straight to the commanded displacement at ``speed_mps`` (arms at zero).

    Same interface as :class:`~agentic_humanoids.orchestrator.approach.WalkBank` (``best`` / ``motion``).

    Example:
        >>> b = StraightWalkBank(); f, sf, cost = b.best([1.0, 0.0, 0.0]); m = b.motion(f, sf)
        >>> f, round(float(m.root_pos[-1, 0] - m.root_pos[0, 0]), 3)
        ('straight', 1.0)
    """

    def __init__(self, speed_mps: float = 0.5, fps: float = 20.0, end_pitch_rad: float = 0.0) -> None:
        self.speed, self.fps, self.end_pitch = float(speed_mps), float(fps), float(end_pitch_rad)
        self._cmd = np.zeros(3)

    def best(self, displacement, w_yaw: float = 0.3, min_frac: float = 0.5) -> tuple[str, int, float]:
        """Always the straight clip with the commanded displacement (cost 0).

        Example:
            >>> StraightWalkBank().best([0.4, 0.1, 0.0])
            ('straight', 0, 0.0)
        """
        self._cmd = np.asarray(displacement, dtype=np.float64).copy()
        return "straight", 0, 0.0

    def motion(self, file: str, stop_frame: int, hold_s: float = 1.0) -> CanonicalMotion:
        """Straight walk of the last commanded displacement + ``hold_s`` standing.

        Example:
            >>> StraightWalkBank().motion("straight", 0).fps
            20.0
        """
        d = self._cmd
        n_walk = max(2, int(np.ceil(np.linalg.norm(d[:2]) / self.speed * self.fps)))
        n = n_walk + int(round(hold_s * self.fps))
        u = np.clip(np.arange(n) / (n_walk - 1), 0.0, 1.0)
        root = np.stack([u * d[0], u * d[1], np.full(n, STAND_Z)], axis=1)
        from agentic_humanoids.frames import quat_from_yaw

        quat = np.stack([quat_from_yaw(float(x * d[2])) for x in u])
        if self.end_pitch:  # the walk stops with the pelvis pitched (a DreamControl stop frame, e.g. 86_n@36 -3.2 deg)
            from agentic_humanoids.frames import quat_mul

            py = np.array([np.cos(self.end_pitch / 2), 0.0, np.sin(self.end_pitch / 2), 0.0])
            quat = np.stack([quat_mul(q, py) if x >= 1.0 else q for q, x in zip(quat, u)])
        return CanonicalMotion(q=np.zeros((n, 29)), root_pos=root, root_quat=quat, fps=self.fps,
                               phases=[Phase("approach", 0, n_walk)], provenance={"source": "StraightWalkBank"})  # fmt: skip


def make_fake_runtime(cfg: OrchestratorConfig | None = None, clips: list[CanonicalMotion] | None = None, **kw: Any):
    """An ``OrchestratorRuntime`` over :class:`KinematicRuntime` with a synthetic press bank (no walk bank).

    Example:
        >>> make_fake_runtime().sim.__class__.__name__
        'KinematicRuntime'
    """
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime
    from agentic_humanoids.orchestrator.regrounding import ListSource

    cfg = cfg or load_orchestrator_config()
    clips = clips if clips is not None else [synthetic_press_clip()]
    kw.setdefault("lead_in_from", cfg.execution.lead_in_from)
    return OrchestratorRuntime(sim=KinematicRuntime(**kw), cfg=cfg, press_source=ListSource(clips), walk_bank=None, runs_dir=None)


_ = pelvis_pose
