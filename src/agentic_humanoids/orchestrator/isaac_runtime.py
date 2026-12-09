"""``IsaacButtonRuntime``: SONIC (``tracking.SonicTracker``) + the button wall (``sim``) + the in-loop button detector.

Runs only in ``.envs/sonic`` on one GPU, headless. The button articulation is injected into SONIC's scene through the tracker's
``scene`` config when it has one (``tracking.launch.install_app_hooks``), else by wrapping
``isaaclab.app.AppLauncher.__init__`` (same pattern as ``sim.sonic_runner``) before the tracker launches Isaac. Every control step records the pelvis pose, the 30 robot bodies, both hands'
press tips, the cap travel and spring force, and feeds the ``sim.ButtonDetector``.

Example (GPU, ~1-3 min start-up)::

    rt = IsaacButtonRuntime(load_orchestrator_config(), tracker_overrides={"gpu": 6})
    rt.reset(seed=0); rt.hold(1.0)
    rt.place_button([0.45, -0.2, 0.95], yaw=0.0)
    seg = rt.execute(motion, name="reach")          # CanonicalMotion (sole-grounded, from the adapter/bank)
    rt.detector_result()["success"]                  # True / False
    rt.save_telemetry("runs/orchestrator/x/telemetry.npz"); rt.close()

Run video (``orchestrator.video``; opt-in with ``video="auto"``, default None records nothing):
``rt.start_video("<run>/video", skill="press_button")`` ... ``rt.stop_video()`` records the Isaac RTX world camera (``configs/ui.yaml`` preset ``button``) where RTX renders, else the MuJoCo replica
labelled ``KINEMATIC REPLAY - no physics``.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.common.errors import AHError, sim_error
from agentic_humanoids.frames import Pose
from agentic_humanoids.orchestrator.config import OrchestratorConfig
from agentic_humanoids.orchestrator.geometry import hand_points_world, pelvis_pose
from agentic_humanoids.orchestrator.motion_ops import handoff_reference, tracker_args
from agentic_humanoids.orchestrator.runtime import OnStep, SegmentResult, StepRecorder
from agentic_humanoids.orchestrator.video import RunVideoMixin, runtime_video
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["IsaacButtonRuntime", "PRESS_TIP_LOCAL"]

#: mean hand contact-patch centroid in the wrist_yaw frame (press bank, pressing along the fingers); detector marker
PRESS_TIP_LOCAL = {"right": (0.213, -0.005, -0.003), "left": (0.213, 0.005, -0.003)}
_PARK = np.array([0.0, 0.0, -40.0])


def _np(x: Any) -> np.ndarray:
    """Torch tensor or array -> float64 numpy (GPU tensors are copied to the host)."""
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


class IsaacButtonRuntime(RunVideoMixin):
    """SimRuntime over SONIC + button wall (see module docstring).

    Args:
        cfg: orchestrator config (execution + tracker overrides).
        scene_cfg: ``sim.ButtonSceneConfig`` (default ``configs/scenes/button.yaml``).
        tracker_overrides: merged over ``cfg.tracker_overrides`` into ``TrackerConfig.load(overrides=...)``.
        stand_motion: pose used by :meth:`hold` before any motion ran (default: the canonical standing pose).
        inject_scene: add the button wall (False when another hook, e.g. the perception camera patch, adds it).
        video: None (default: no video cameras, Kit render settings untouched), ``"auto"``
            (``make_video_session("button")``) or a ``sim.cameras.VideoSession``. With ``inject_scene=False`` (the
            live-perception torso camera) it is dropped unless ``video.record.with_perception`` is true
            (``orchestrator.video.runtime_video``).

    Example (GPU, ~1 min start-up)::

        rt = IsaacButtonRuntime(load_orchestrator_config()); rt.step_s, len(rt.body_names)    # (0.02, 30)
    """

    step_s = 0.02

    def __init__(self, cfg: OrchestratorConfig, scene_cfg=None, tracker_overrides: dict | None = None,
                 stand_motion: CanonicalMotion | None = None, inject_scene: bool = True, video: Any = None) -> None:  # fmt: skip
        from agentic_humanoids.sim.config import ButtonSceneConfig

        self.cfg = cfg
        self.scene_cfg = scene_cfg or ButtonSceneConfig.from_yaml()
        from agentic_humanoids.tracking.config import TrackerConfig
        from agentic_humanoids.tracking.sonic_tracker import SonicTracker

        ov = dict(cfg.tracker_overrides) | dict(tracker_overrides or {})
        native_scene = "scene" in getattr(TrackerConfig, "__dataclass_fields__", {}) and scene_cfg is None
        if not inject_scene:
            pass  # someone else (e.g. perception.capture.install_capture_patches) adds the button wall
        elif native_scene:  # tracking's own scene hook (configs/scenes/button.yaml)
            ov.setdefault("scene", "configs/scenes/button.yaml")
        else:
            self._install_scene_patch()
        self.video = runtime_video(video, "button", perception_camera=not inject_scene)
        hooks = []
        if self.video is not None:
            ov |= self.video.tracker_overrides()
            hooks = self.video.app_hooks()
        t0 = time.time()
        self.tr = SonicTracker(TrackerConfig.load(overrides=ov), app_hooks=hooks)
        self.launch_s = time.time() - t0
        if self.video is not None:
            self.video.attach(self.tr)
        from agentic_humanoids.sim.detector import ButtonDetector
        from agentic_humanoids.sim.scene_builder import ButtonSceneHandle

        handle = getattr(self.tr, "scene", None)  # tracking's ButtonSceneHandle when it built the wall (public API)
        self.button_handle = handle if handle is not None else ButtonSceneHandle(self.tr.isaac_scene)
        self.detector = ButtonDetector(self.scene_cfg.detector)
        names = list(self.tr.body_poses()["names"])
        self.body_names = names
        self._wrist_idx = [names.index("left_wrist_yaw_link"), names.index("right_wrist_yaw_link")]
        self.stand_motion = stand_motion
        self.recorder = StepRecorder()
        self.button: dict[str, Any] | None = None
        self._last_motion: CanonicalMotion | None = None
        self._step = 0
        self._seg = -1
        self._tip_local = np.array([PRESS_TIP_LOCAL["left"], PRESS_TIP_LOCAL["right"]])
        self._ref_frame: dict[str, np.ndarray] | None = None  # reference SONIC tracked at the last control step
        self.tr.add_step_callback(self._track_reference)

    # ------------------------------------------------------------------ setup
    def _install_scene_patch(self) -> None:
        """Wrap AppLauncher.__init__ so the button articulation is added when SONIC builds its scene."""
        from isaaclab.app import AppLauncher

        from agentic_humanoids.sim.scene_builder import install_scene_patch

        scfg = self.scene_cfg
        orig = AppLauncher.__init__
        if getattr(orig, "_ah_button_patch", False):
            return

        def patched(self_, *a, **k):
            orig(self_, *a, **k)
            install_scene_patch(scfg)

        patched._ah_button_patch = True  # type: ignore[attr-defined]
        AppLauncher.__init__ = patched

    # ------------------------------------------------------------------ state
    def _gather(self) -> dict[str, np.ndarray]:
        bp = self.tr.body_poses()  # env-local (origin subtracted), wxyz
        b = self.button_handle
        travel = float(np.asarray(_np(b.button_depression())).reshape(-1)[0])
        force = float(np.asarray(_np(b.button_contact_force())).reshape(-1)[0])
        return {"body_pos": np.asarray(bp["pos"], dtype=np.float64), "body_quat": np.asarray(bp["quat"], dtype=np.float64),
                "travel": max(travel, 0.0), "force": force}  # fmt: skip

    def hand_tips(self, g: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """(2,3) world press-tip markers (left, right) from the live wrist poses.

        Example (GPU)::

            rt.hand_tips().shape      # (2, 3)
        """
        g = g or self._gather()
        out = [hand_points_world(g["body_pos"][i], g["body_quat"][i], self._tip_local[k])[0] for k, i in enumerate(self._wrist_idx)]
        return np.asarray(out)

    def pelvis_pose(self) -> Pose:
        """Ground-truth pelvis pose (env-local world).

        Example (GPU)::

            rt.pelvis_pose().pos     # array([0., 0., 0.76])
        """
        s = self.tr.robot_state()
        return pelvis_pose(s["root_pos"], s["root_quat"])

    def robot_state(self) -> dict:
        """Tracker state (q, qd, root_pos, root_quat, body_pos (14), ...).

        Example (GPU)::

            rt.robot_state()["q"].shape   # (29,)
        """
        return self.tr.robot_state()

    def _track_reference(self, _tracker: Any, row: dict) -> None:
        """Tracker step callback: keep the reference frame of the step's telemetry row (``ref_q``, pelvis pose)."""
        self._ref_frame = {"q": np.array(row["ref_q"], dtype=np.float64), "root_pos": np.array(row["ref_root_pos"], dtype=np.float64),
                           "root_quat": np.array(row["ref_root_quat"], dtype=np.float64)}  # fmt: skip

    def reference_frame(self) -> dict | None:
        """Reference frame SONIC tracked at the last control step: ``q`` (29), ``root_pos`` (3, env-local), ``root_quat``
        (wxyz); None before the first step after a reset. ``execution.lead_in_from: reference`` starts lead-ins there.

        Example (GPU)::

            rt.reset(seed=0); rt.hold(1.0); rt.reference_frame()["q"].shape      # (29,)
        """
        return None if self._ref_frame is None else {k: v.copy() for k, v in self._ref_frame.items()}

    # ------------------------------------------------------------------ scene
    def reset(self, seed: int = 0, spawn_xy_yaw: tuple[float, float, float] | None = None) -> dict:
        """Reset the robot to SONIC's standing pose (at ``spawn_xy_yaw`` = env-local ``(x, y, yaw)`` when given),
        park the button, clear recorder + detector.

        Example (GPU)::

            rt.reset(seed=0)["root_pos"]                                   # array([0., 0., 0.76])
            rt.reset(seed=1, spawn_xy_yaw=(0.03, -0.02, 0.05))["root_pos"]  # array([ 0.03, -0.02,  0.76])
        """
        self._ref_frame = None  # steps the tracker takes inside reset (settle) set it again
        s = self.tr.reset(seed=seed) if spawn_xy_yaw is None else self.tr.reset(seed=seed, spawn_xy_yaw=tuple(map(float, spawn_xy_yaw)))
        self.recorder = StepRecorder()
        self._step, self._seg, self._last_motion = 0, -1, None
        self.park_button()
        return s

    def park_button(self) -> None:
        """Move the button far below the floor (control runs / between episodes).

        Example (GPU)::

            rt.park_button()            # -> None; rt.button is None afterwards
        """
        self.button_handle.set_button([0], [_PARK.tolist()], [0.0])
        self.button = None
        self.detector.reset()

    def place_button(self, face_world, yaw: float) -> None:
        """Place the cap rest-face centre at ``face_world`` (env-local), press direction yaw ``yaw``; resets the detector.

        Example (GPU)::

            rt.place_button([0.45, -0.2, 0.95], 0.0); rt.button["yaw"]      # 0.0
        """
        f = np.asarray(face_world, dtype=np.float64).reshape(3)
        self.button_handle.set_button([0], [f.tolist()], [float(yaw)])
        self.button = {"face_world": f, "yaw": float(yaw)}
        self.detector.reset()

    def detector_result(self) -> dict:
        """``ButtonDetector.result()`` since the button was placed.

        Example (GPU)::

            rt.detector_result()["success"]       # False until a hand link held the cap >= 5 mm for 3 steps
        """
        return self.detector.result()

    # ------------------------------------------------------------------ stepping
    def _after_step(self, s: dict, seg: int) -> dict:
        from agentic_humanoids.sim.detector import SimState

        g = self._gather()
        tips = self.hand_tips(g)
        pressed = False
        if self.button is not None:
            st = self.detector.update(SimState(
                step=self._step, button_travel=g["travel"], button_pos=self.button["face_world"], body_names=self.body_names,
                body_pos=g["body_pos"], extra_points={"left_tip": tips[0], "right_tip": tips[1]},
                extra_owner={"left_tip": "left_wrist_yaw_link", "right_tip": "right_wrist_yaw_link"}))  # fmt: skip
            pressed = bool(st.pressed)
        self.recorder.append(
            step=self._step, time_s=self._step * self.step_s, segment=seg, root_pos=np.asarray(s["root_pos"], dtype=np.float64),
            root_quat=np.asarray(s["root_quat"], dtype=np.float64), q=np.asarray(s["q"], dtype=np.float64),
            button_travel=g["travel"], button_force=g["force"], hand_tip=tips,
            wrist_pos=g["body_pos"][self._wrist_idx], wrist_quat=g["body_quat"][self._wrist_idx],
            pressed=pressed, terminated=bool(s.get("terminated", False)))  # fmt: skip
        self._video_step(self._step * self.step_s)
        return g

    # ------------------------------------------------------------------ video hooks (orchestrator.video)
    def _video_state(self) -> dict:
        s = self.tr.robot_state()
        objs = {} if self.button is None else {"button": (self.button["face_world"].copy(), None)}
        return {"root_pos": np.asarray(s["root_pos"], dtype=np.float64), "root_quat": np.asarray(s["root_quat"], dtype=np.float64),
                "q": np.asarray(s["q"], dtype=np.float64), "objects": objs}

    def _video_replica_objects(self) -> list[dict]:
        pos = _PARK.tolist() if self.button is None else self.button["face_world"].tolist()
        b = self.scene_cfg.button  # cap size from configs/scenes/button.yaml, colour from configs/ui.yaml video.record
        return [{"name": "button", "type": "cylinder", "pos": pos, "size": [b.radius_m, b.cap_length_m / 2.0],
                 "rgba": list(self.video.vc.record.replica_button_rgba), "quat": [0.7071068, 0.0, 0.7071068, 0.0]}]

    def _static(self, seconds: float) -> CanonicalMotion:
        src = self._last_motion or self.stand_motion or CanonicalMotion.standing(2)
        n = max(2, int(round(seconds * src.fps)) + 1)
        return CanonicalMotion(q=np.repeat(src.q[-1:], n, 0), root_pos=np.repeat(src.root_pos[-1:], n, 0),
                               root_quat=np.repeat(src.root_quat[-1:], n, 0), fps=src.fps)  # fmt: skip

    def hold(self, seconds: float, name: str = "hold") -> SegmentResult:
        """Track a static pose (last executed frame, else the stand pose) for ``seconds``.

        Example (GPU)::

            rt.hold(2.0).terminated     # False
        """
        if seconds <= 0:
            return SegmentResult(name, start_step=self._step)
        last = self._last_motion
        r = self.execute(self._static(seconds), name=name, align=True, lead_in_s=0.3, max_s=seconds + 0.5, extra_hold_s=0.0)
        self._last_motion = last
        return r

    def execute(self, motion: CanonicalMotion, *, name: str, align: bool = True, time_scale: float = 1.0,
                lead_in_s: float | None = None, on_step: OnStep | None = None, max_s: float | None = None,
                extra_hold_s: float | None = None) -> SegmentResult:  # fmt: skip
        """Hot-swap ``motion`` into SONIC and step until done (see :class:`SimRuntime`).

        ``on_step(runtime, k, state)`` may return a replacement motion (drift warp): it is installed with
        ``align=True`` and ``cfg.drift_warp.lead_in_s``.

        The lead-in (``lead_in_s``) starts at the robot's measured state (tracker lead-in), or with
        ``execution.lead_in_from: reference`` at :meth:`reference_frame` (:func:`~.motion_ops.handoff_reference`: the
        lead-in frames are prepended to the installed reference and counted in ``n_lead_in``; with ``align=False`` they
        also blend the pelvis xy and yaw from that frame, which is env-local like the open-loop motion; ``motion``'s own
        frame numbers, ``contact_step`` and the end-of-segment pose are unchanged).

        Example (GPU)::

            seg = rt.execute(plan.motion, name="reach"); seg.terminated, seg.contact_step     # (False, 612)
        """
        ec = self.cfg.execution
        max_s = ec.max_segment_s if max_s is None else max_s
        extra = ec.extra_hold_s if extra_hold_s is None else extra_hold_s
        lead = ec.lead_in_s if lead_in_s is None else lead_in_s
        inst, lead_tr, n_head = handoff_reference(motion, lead, time_scale=time_scale, ref_frame=self._ref_frame,
                                                  lead_from=ec.lead_in_from, ground_fix_m=ec.ground_fix_m, align=align)  # fmt: skip
        t0 = time.time()
        try:
            seg = self.tr.set_reference(**tracker_args(inst), align=align, lead_in_s=lead_tr, ground_fix_m=ec.ground_fix_m,
                                        time_scale=time_scale, name=name)  # fmt: skip
        except AHError:
            raise
        except Exception as e:  # noqa: BLE001
            raise AHError(sim_error(f"set_reference failed: {type(e).__name__}: {e}", stage="tracking")) from e
        self._seg += 1
        self._last_motion = motion
        self._video_set_phase(name)
        res = SegmentResult(name, start_step=self._step, n_lead_in=int(seg.get("n_lead_in", 0)) + n_head)
        if motion.contact_frame is not None:
            res.contact_step = self._step + res.n_lead_in + int(round(motion.contact_frame * 50.0 / (motion.fps * time_scale)))
        n_max, extra_n, done_at = int(max_s / self.step_s), int(round(extra / self.step_s)), None
        for k in range(n_max):
            s = self.tr.step(1)
            self._step += 1
            res.steps += 1
            self._after_step(s, self._seg)
            st_ = s.get("status", "running")
            if s.get("terminated") or st_ not in ("running", None):
                res.terminated = True
                g = s.get("guard") or {}
                res.info["guard"] = {"status": st_, "code": g.get("code") if isinstance(g, dict) else None,
                                     "guard": g.get("guard") if isinstance(g, dict) else None}  # fmt: skip
                break
            if on_step is not None:
                new = on_step(self, k, s)
                if new is not None:
                    self.tr.set_reference(**tracker_args(new), align=True, lead_in_s=self.cfg.drift_warp.lead_in_s,
                                          ground_fix_m=ec.ground_fix_m, time_scale=time_scale, name=f"{name}_warp{res.swaps}")  # fmt: skip
                    res.swaps += 1
            if s.get("ref_done") and done_at is None:
                done_at = k
                res.ref_done = True
            if done_at is not None and k - done_at >= extra_n:
                break
        res.wall_s = time.time() - t0
        return res

    # ------------------------------------------------------------------ outputs
    def tracker_telemetry(self) -> dict:
        """Tracker telemetry arrays since the last reset (``robot_q``, ``ref_q``, bodies, ...).

        Example (GPU)::

            rt.tracker_telemetry()["robot_q"].shape       # (n_steps, 29)
        """
        return self.tr.telemetry_arrays()

    def save_telemetry(self, path: str) -> str | None:
        """Write the orchestrator recorder (+ tracker ``ref_q``/``robot_q`` when lengths match) to a compressed npz.

        Example (GPU)::

            rt.save_telemetry("runs/orchestrator/x/telemetry.npz")   # 'runs/orchestrator/x/telemetry.npz'
        """
        a = self.recorder.arrays()
        if not a:
            return None
        try:
            tt = self.tracker_telemetry()
            n = len(a["step"])
            for k_src, k_dst in (("ref_q", "q_ref"), ("robot_q", "q_tracker")):
                if k_src in tt and len(tt[k_src]) == n:
                    a[k_dst] = np.asarray(tt[k_src])
        except Exception:  # noqa: BLE001 - tracker telemetry is optional here
            pass
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        extra = {"body_names": np.asarray(self.body_names)}
        if self.button is not None:
            extra |= {"button_pos": self.button["face_world"], "button_yaw": np.asarray(self.button["yaw"])}
        np.savez_compressed(out, **a, **extra)
        return str(out)

    def close(self) -> None:
        """Release the env (the CUDA context lives until the process exits).

        Example (GPU)::

            rt.close()                  # -> None; the GPU is freed when the process exits
        """
        self.stop_video()
        self.tr.close()
