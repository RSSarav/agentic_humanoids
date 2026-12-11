"""Pick runtimes: SONIC + Isaac Lab task props + the 141 attachment grasp + the 086 / 087 detectors in the loop.

:class:`IsaacPickRuntime` (sonic env, one GPU, headless) launches SONIC (``tracking.SonicTracker``) with the props of a
pick scene (``sim.scenes`` primitives; table, objects, stand, basket), optionally with perception's torso RTX camera
(``camera=`` perception config: ``perception.capture.isaac_scene.install_capture_patches`` adds props + camera; run
with ``AH_ISOLATE=bwrap``). Every control step it reads the wrist poses, forms the palm point (``grasp.palm_offset``),
advances :class:`agentic_humanoids.sim.grasp_isaac.IsaacAttachDriver` (kinematic follow + object weight on the wrist)
with the current grasp-window state, feeds the PickDetector / BasketDetector and records telemetry.

**Grasp mode** (``grasp_mode``, fixed at launch: argument, else ``pcfg.grasp.mode``, else ``configs/sim/grasp.yaml``):

* ``attach`` (ATTACHMENT GRASP): SONIC's G1 has fixed Dex3 fingers; the object is welded to the palm point inside the
  window (``sim.grasp_isaac.IsaacAttachDriver``);
* ``physics`` (real finger grasp): the robot is launched with articulated Dex3 fingers (tracking ``hand_model: dex3``);
  when the window opens the grasping hand's fingers close (PD ramp, ``configs/sim/dex3_hand.yaml``), when it closes
  (place release, :meth:`release`) they open (``sim.grasp_isaac.IsaacFingerGraspDriver``). Nothing is attached:
  :meth:`attached` reports the object HELD by finger contact (``sim.finger_grasp``); the recorder adds
  ``finger_closure``, ``finger_q`` and ``finger_contact_n``.

Grasp window: a reference may carry ``provenance["grasp_window"] = {open_frame, release_frame}``; the runtime maps the
frames to control steps (lead-in + time scale, also after a servo hot-swap). The window is sticky: once open it stays
open across holds and later segments until a reference's ``release_frame`` (place) or :meth:`release`.

**Run video** (opt-in: ``video="auto"`` or a ``sim.cameras.VideoSession``; default None records nothing):
on hosts where Isaac RTX renders, the world camera and the workspace close-up are added to SONIC's scene at launch and
``start_video(<run>/video)`` / ``stop_video()`` record them (banner: sim time, skill, segment name as ``phase``, and
``ATTACHED: <obj> (sim weld, not a physical grasp)`` while the attachment grasp holds an object); elsewhere the frames
come from the MuJoCo replica labelled ``KINEMATIC REPLAY - no physics`` (see ``orchestrator.video``).

The CPU stand-in with the same interface is :class:`agentic_humanoids.orchestrator.pick.fakes.KinematicPickRuntime`.

Example (GPU, ~1 min start-up)::

    rt = IsaacPickRuntime(load_orchestrator_config(), load_pick_config(), task_scene(cfg, "t061", layout=0),
                          tracker_overrides={"gpu": 0})
    rt.reset(seed=0, spawn_xy_yaw=(-0.5, 0, 0)); rt.hold(0.6)
    rt.start_pick_detector("mug_red", 0.86); rt.set_grasp_side("right")
    seg = rt.execute(pick_reference, name="pick")      # window opens at the stroke start
    rt.pick_result()["success"], rt.attached()          # (True, 'mug_red')
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.common.errors import AHError, sim_error
from agentic_humanoids.frames import Pose, quat_yaw
from agentic_humanoids.orchestrator.geometry import pelvis_pose
from agentic_humanoids.orchestrator.motion_ops import tracker_args
from agentic_humanoids.orchestrator.runtime import OnStep, SegmentResult, StepRecorder
from agentic_humanoids.orchestrator.video import RunVideoMixin, runtime_video
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["PickRuntimeBase", "IsaacPickRuntime", "object_dicts", "bottom_z", "grasp_config_for", "resolve_grasp_mode"]

SIDES = ("left", "right")


def object_dicts(spec: Any, graspable_only: bool = True) -> dict[str, dict[str, Any]]:
    """``{object_id: {object_id, class_name, color_name, shape, size, pos, yaw, mass_kg}}`` of a SceneSpec.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
        >>> sorted(object_dicts(task_scene(load_pick_config(), "t061", layout=0)))
        ['ball_green', 'box_blue', 'mug_red']
    """
    out = {}
    for o in spec.objects:
        if graspable_only and not o.graspable:
            continue
        out[o.object_id] = {"object_id": o.object_id, "class_name": o.class_name, "color_name": o.color_name, "shape": o.shape,
                            "size": tuple(float(x) for x in o.size), "pos": tuple(float(x) for x in o.pos), "yaw": float(o.yaw),
                            "mass_kg": float(o.mass_kg)}  # fmt: skip
    return out


def grasp_config_for(attach_rule: str | None = None, snap: bool | None = None) -> Any:
    """``configs/sim/grasp.yaml`` with the caller's attach rule / snap (None = the yaml value).

    Example:
        >>> g = grasp_config_for("region", True); g.attach_rule, g.snap, grasp_config_for().attach_rule
        ('region', True, 'surface')
    """
    from agentic_humanoids.sim.grasp import GraspConfig

    g = GraspConfig.from_yaml()
    up = {k: v for k, v in (("attach_rule", attach_rule), ("snap", snap)) if v is not None}
    return g.model_copy(update=up) if up else g


def resolve_grasp_mode(explicit: str | None, pcfg: Any, gcfg: Any) -> str:
    """Grasp mode of a runtime: the explicit argument, else the pick config's ``grasp.mode``, else
    ``configs/sim/grasp.yaml`` ``grasp_mode``.

    Example:
        >>> from types import SimpleNamespace as N
        >>> resolve_grasp_mode(None, N(grasp=N(mode=None)), N(grasp_mode="attach")), resolve_grasp_mode("physics", None, None)
        ('attach', 'physics')
    """
    m = explicit or getattr(getattr(pcfg, "grasp", None), "mode", None) or getattr(gcfg, "grasp_mode", "attach")
    if m not in ("attach", "physics"):
        raise ValueError(f"grasp mode must be attach|physics, got {m!r}")
    return m


def bottom_z(obj: dict, pose: Pose) -> float:
    """Lowest point of an upright primitive at ``pose`` (tilt ignored: boxes/cylinders use half the height).

    Example:
        >>> bottom_z({"shape": "sphere", "size": (0.04, 0, 0)}, Pose([0, 0, 0.9]))
        0.86
    """
    s = obj["size"]
    h = s[0] if obj["shape"] == "sphere" else (s[1] / 2 if obj["shape"] == "cylinder" else s[2] / 2)
    return round(float(pose.pos[2]) - float(h), 9)


class PickRuntimeBase:
    """Window state, detectors, events and the recorder shared by the Isaac runtime and the CPU fake.

    Example:
        >>> b = PickRuntimeBase(); b._window_reset(); b.window_open, b.attached()
        (False, None)
    """

    step_s = 0.02
    #: UI state sampler (``common.events.StateSampler``; set by ``orchestrator.events.attach_events``), None = off
    state_sampler: Any = None
    #: UI event emitter (``common.events.EventEmitter``), None = no events
    ui_events: Any = None

    def _sample_state(self, root_pos: Any, root_quat: Any, q: Any, obj_poses: dict[str, Pose]) -> None:
        """Feed the UI :class:`~agentic_humanoids.common.events.StateSampler` (no-op without one; cheap when not due).

        Example:
            >>> import tempfile
            >>> from agentic_humanoids.common.events import StateSampler
            >>> b = PickRuntimeBase(); b._window_reset(); b.state_sampler = StateSampler(tempfile.mkdtemp(), hz=10.0)
            >>> b._sample_state([0, 0, 0.78], [1, 0, 0, 0], [0.0] * 29, {"cube": Pose([0.5, 0, 0.9])}); b.state_sampler.n
            1
        """
        ss = self.state_sampler
        if ss is None:
            return
        t = self._step * self.step_s
        if ss.due(t):
            ss.sample(t, root_pos=root_pos, root_quat=root_quat, q=q, objects=obj_poses, attached=self.attached(),
                      window=bool(self.window_open))  # fmt: skip

    def _base_init(self) -> None:
        self.recorder = StepRecorder()
        self.events: list[dict[str, Any]] = []
        self.window_open = False
        self._win_open_step: int | None = None
        self._win_release_step: int | None = None
        self.side = "right"
        self._pick_det: Any = None
        self._pick_obj: str | None = None
        self._basket_det: Any = None
        self._basket_obj: str | None = None
        self._cont_det: Any = None
        self._cont_obj: str | None = None
        #: extra detectors fed every step with ALL objects: ``name -> obj`` with ``update(step, poses, vels, held)``
        #: (``{id: (pos, quat)}``, ``{id: vel}``, held id); e.g. the M5 SortDetector (:meth:`start_sort_detector`)
        self.step_detectors: dict[str, Any] = {}
        self._step, self._seg = 0, -1
        self._prev_palm: np.ndarray | None = None

    def settle_motion(self) -> CanonicalMotion:
        """The pose held before any motion has executed (``execution.settle_pose`` of ``self.pcfg``, :mod:`.posture`;
        computed once per runtime; no ``pcfg`` -> standing). ``return_to_ready`` without a reference uses it too.

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> b = PickRuntimeBase(); b.pcfg = load_pick_config(["execution.settle_pose=standing"])
            >>> b.settle_motion().provenance["source"], float(abs(b.settle_motion().q).max())
            ('CanonicalMotion.standing', 0.0)
        """
        m = getattr(self, "_settle", None)
        if m is None:
            from agentic_humanoids.orchestrator.pick.posture import settle_reference

            m = self._settle = settle_reference(getattr(self, "pcfg", None))
        return m

    def _window_reset(self) -> None:
        self.window_open, self._win_open_step, self._win_release_step = False, None, None
        if not hasattr(self, "events"):
            self._base_init()

    def attached(self) -> str | None:  # overridden
        """Attached object id (None = free hand).

        Example:
            >>> PickRuntimeBase().attached() is None
            True
        """
        return None

    def grasp_refusals(self) -> dict[str, int]:  # overridden
        """Grasp-window steps on which an attach was refused so far, by reason (``sim.grasp.AttachGrasp.refusals``).

        Example:
            >>> PickRuntimeBase().grasp_refusals()
            {}
        """
        return {}

    def _schedule_window(self, motion: CanonicalMotion, start_step: int, n_lead: int, time_scale: float) -> None:
        w = (motion.provenance or {}).get("grasp_window") or {}
        to_step = lambda f: start_step + n_lead + int(round(float(f) * 50.0 / (float(motion.fps) * time_scale)))  # noqa: E731
        self._win_open_step = None if w.get("open_frame") is None else to_step(w["open_frame"])
        self._win_release_step = None if w.get("release_frame") is None else to_step(w["release_frame"])

    def _tick_window(self) -> None:
        if self._win_open_step is not None and self._step >= self._win_open_step:
            self.window_open, self._win_open_step = True, None
        if self._win_release_step is not None and self._step >= self._win_release_step:
            self.window_open, self._win_release_step = False, None

    def release(self) -> None:
        """Close the grasp window now (the attached object is detached on the next step).

        Example:
            >>> b = PickRuntimeBase(); b._window_reset(); b.window_open = True; b.release(); b.window_open
            False
        """
        self.window_open, self._win_open_step = False, None

    def start_pick_detector(self, object_id: str, support_top_z: float | None) -> None:
        """(Re)start the 086 PickDetector on ``object_id`` (rest height = its height at the next step).

        Example:
            >>> b = PickRuntimeBase(); b._window_reset(); b.start_pick_detector("mug", 0.86); b.pick_result()["success"]
            False
        """
        from agentic_humanoids.sim.detectors import DetectorsConfig, PickDetector

        self._pick_det = PickDetector(DetectorsConfig.from_yaml().pick, table_top_z=support_top_z)
        self._pick_obj = object_id

    def pick_result(self) -> dict:
        """PickDetector result (``success``, ``max_lift_m``, ``hold_time_s``, ``attached``, ``dropped``, ...).

        Example:
            >>> b = PickRuntimeBase(); b._window_reset(); b.pick_result()
            {}
        """
        return {} if self._pick_det is None else self._pick_det.result()

    def start_basket_detector(self, inner_aabb, ball_id: str, ball_radius_m: float) -> None:
        """(Re)start the 087 BasketDetector for ``ball_id``.

        Example:
            >>> b = PickRuntimeBase(); b._window_reset(); b.start_basket_detector([[0, 0, 0], [1, 1, 1]], "ball", 0.04)
            >>> b.basket_result()["success"]
            False
        """
        from agentic_humanoids.sim.detectors import BasketDetector, DetectorsConfig

        self._basket_det = BasketDetector(inner_aabb, ball_radius_m, DetectorsConfig.from_yaml().basket)
        self._basket_obj = ball_id

    def start_container_detector(self, inner_aabb, object_id: str, half_extents) -> None:
        """(Re)start the rest-inside container detector (``sim.detectors.container``) for ``object_id``.

        Example:
            >>> b = PickRuntimeBase(); b._window_reset(); b.start_container_detector([[0, 0, 0], [1, 1, 1]], "cube", (0.03, 0.03, 0.03))
            >>> b.container_result()["reason"]
            'not_released'
        """
        from agentic_humanoids.sim.detectors import ContainerRestDetector, DetectorsConfig

        dc = DetectorsConfig.from_yaml()
        self._cont_det = ContainerRestDetector(inner_aabb, half_extents, dc.container, dt_s=dc.dt_s)
        self._cont_obj = object_id

    def container_result(self) -> dict:
        """Container detector result (``success``, ``done``, ``reason``, ``settle_time_s``, ...).

        Example:
            >>> b = PickRuntimeBase(); b._window_reset(); b.container_result()
            {}
        """
        return {} if self._cont_det is None else self._cont_det.result()

    def start_sort_detector(self, containers: dict[str, dict], objects: dict[str, dict]) -> None:
        """(Re)start the M5 :class:`~agentic_humanoids.sim.detectors.SortDetector` over every listed object
        (``containers``: ``{id: {inner_aabb, color}}``; ``objects``: ``{id: {half_extents, color}}``).

        Example:
            >>> b = PickRuntimeBase(); b._window_reset()
            >>> b.start_sort_detector({}, {"cube_red": {"half_extents": (0.03, 0.03, 0.05), "color": "red"}}); b.sort_result()["n_correct"]
            0
        """
        from agentic_humanoids.sim.detectors import DetectorsConfig, SortDetector

        dc = DetectorsConfig.from_yaml()
        self.step_detectors["sort"] = SortDetector(containers, objects, dc.sort, dc.container, dt_s=dc.dt_s)

    def sort_result(self) -> dict:
        """SortDetector result (``{}`` when not started).

        Example:
            >>> b = PickRuntimeBase(); b._window_reset(); b.sort_result()
            {}
        """
        d = getattr(self, "step_detectors", {}).get("sort")
        return {} if d is None else d.result()

    def basket_result(self) -> dict:
        """BasketDetector result.

        Example:
            >>> b = PickRuntimeBase(); b._window_reset(); b.basket_result()
            {}
        """
        return {} if self._basket_det is None else self._basket_det.result()

    def _feed_detectors(self, obj_poses: dict[str, Pose], obj_vels: dict[str, np.ndarray], objs: dict[str, dict]) -> None:
        from agentic_humanoids.sim.detectors import BasketState, ContainerState, PickState

        att = self.attached()
        if self._pick_det is not None and self._pick_obj in obj_poses:
            p = obj_poses[self._pick_obj]
            self._pick_det.update(PickState(self._step, p.pos.copy(), bottom_z(objs[self._pick_obj], p), False, att == self._pick_obj))
        if self._basket_det is not None and self._basket_obj in obj_poses:
            self._basket_det.update(BasketState(self._step, obj_poses[self._basket_obj].pos.copy(),
                                                np.asarray(obj_vels.get(self._basket_obj, np.zeros(3))), att == self._basket_obj))
        if getattr(self, "_cont_det", None) is not None and self._cont_obj in obj_poses:
            p = obj_poses[self._cont_obj]
            self._cont_det.update(ContainerState(self._step, p.pos.copy(), np.asarray(p.quat, dtype=np.float64).copy(),
                                                 np.asarray(obj_vels.get(self._cont_obj, np.zeros(3))), att == self._cont_obj))
        dets = getattr(self, "step_detectors", None)
        if dets:
            poses = {k: (p.pos, p.quat) for k, p in obj_poses.items()}
            for d in dets.values():
                d.update(self._step, poses, obj_vels, att)


class IsaacPickRuntime(RunVideoMixin, PickRuntimeBase):
    """SONIC + pick-scene props + attachment grasp + detectors (see module docstring).

    Args:
        ocfg: orchestrator config (execution lead-in / ground fix, tracker overrides, warp lead-in for swaps).
        pcfg: pick config. spec: first layout (props are fixed for the process; later layouts move them).
        tracker_overrides: extra ``TrackerConfig`` overrides (e.g. ``{"gpu": 0}``).
        camera: perception config (with ``capture.seg_labels``) to add the torso RTX camera (bwrap), or None. With
            ``workspace_camera.enabled`` also the world-fixed workspace RGB-D camera (``self.workspace_camera``, a
            ``perception.capture.live.LiveWorkspaceCamera``; wave6 completion check).
        video: None (default: no video cameras, Kit render settings untouched), ``"auto"`` (default camera of
            ``configs/ui.yaml``) or a ``sim.cameras.VideoSession`` (``orchestrator.video.make_video_session``). With a
            perception ``camera`` it is dropped unless ``video.record.with_perception`` is true (``runtime_video``).
        app_hooks: extra ``SonicTracker`` app hooks run before SONIC builds the env (after the video's own hooks), e.g.
            ``[sim.cameras.world_camera_app_hook(wc)]`` for the third-person world camera (needs
            ``tracker_overrides={"enable_cameras": True}`` and bwrap on clifford).

    Example (GPU)::

        rt = IsaacPickRuntime(ocfg, pcfg, spec, tracker_overrides={"gpu": 0}); rt.launch_s     # ~60 s
    """

    def __init__(self, ocfg: Any, pcfg: Any, spec: Any, tracker_overrides: dict | None = None, camera: Any = None,
                 video: Any = None, app_hooks: list | None = None, grasp_mode: str | None = None) -> None:  # fmt: skip
        from agentic_humanoids.sim.grasp import GraspConfig
        from agentic_humanoids.tracking.config import TrackerConfig
        from agentic_humanoids.tracking.sonic_tracker import SonicTracker

        self._base_init()
        self.cfg, self.pcfg, self.spec = ocfg, pcfg, spec
        self.grasp_mode = resolve_grasp_mode(grasp_mode, pcfg, GraspConfig.from_yaml())
        props = spec.prop_specs()
        ov = dict(ocfg.tracker_overrides) | dict(tracker_overrides or {})
        if self.grasp_mode == "physics":
            if ov.get("hand_model") != "inspire":  # articulated fingers: Dex3 (sim.dex3_hand) unless Inspire asked for
                ov["hand_model"] = "dex3"
        self.video = runtime_video(video, None, perception_camera=camera is not None)
        hooks = []
        if self.video is not None:
            ov |= self.video.tracker_overrides()
            hooks = self.video.app_hooks()
        if camera is not None:
            from agentic_humanoids.perception.capture.isaac_scene import install_capture_patches

            cc = camera.capture
            ws = camera.workspace_camera if camera.workspace_camera.enabled else None  # wave6 completion-check camera
            install_capture_patches(camera.camera, None, (cc.key_light_intensity, cc.key_light_down_deg), props, workspace=ws)
        else:
            ov["props"] = [dataclasses.asdict(p) for p in props]
        t0 = time.time()
        self.tr = SonicTracker(TrackerConfig.load(overrides=ov), app_hooks=[*hooks, *(app_hooks or [])])
        self.launch_s = time.time() - t0
        if self.video is not None:
            self.video.attach(self.tr)
        from agentic_humanoids.sim.scene_handle import PropSceneHandle

        self.prop_names = [p.name for p in props]
        self.handle = PropSceneHandle(self.tr.isaac_scene, self.prop_names, robot=self.tr.robot)
        self.camera = None
        self.workspace_camera = None  # wave6: world-fixed RGB-D camera of the completion check (perception workspace_camera)
        if camera is not None:
            from agentic_humanoids.perception.capture.live import LiveTorsoCamera

            self.camera = LiveTorsoCamera(self.tr, camera)
            if camera.workspace_camera.enabled:
                from agentic_humanoids.perception.capture.live import LiveWorkspaceCamera

                self.workspace_camera = LiveWorkspaceCamera(self.tr, camera.workspace_camera)
        names = list(self.tr.body_poses()["names"])
        self.body_names = names
        self._wrist_idx = {s: names.index(f"{s}_wrist_yaw_link") for s in SIDES}
        # hand bodies recorded every step (table-penetration analysis): the wrist (fixed asset: palm + fingers merged
        # into it) and, with articulated Dex3 hands, the 7 finger links of each side
        fingers = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
        hb = [f"{s}_wrist_yaw_link" for s in SIDES] + [f"{s}_hand_{n}_link" for s in SIDES for n in fingers]
        self.hand_body_names = [n for n in hb if n in names]
        self._hand_body_idx = [names.index(n) for n in self.hand_body_names]
        from agentic_humanoids.orchestrator.pick.grasp import palm_offset

        self._palm_local = {s: palm_offset(s) for s in SIDES}
        self._driver: Any = None
        self._last_motion: CanonicalMotion | None = None
        self._objs = object_dicts(spec)
        self.set_grasp_side("right")

    # ------------------------------------------------------------------ scene / state
    def set_layout(self, spec: Any) -> None:
        """Write a layout of the same prop set (object poses, zero velocity) and clear grasp + detectors.

        Example (GPU)::

            rt.set_layout(task_scene(pcfg, "t061", layout=2))
        """
        self.spec = spec
        self._objs = object_dicts(spec)
        self.handle.apply_layouts([spec])
        self._driver = None
        if getattr(self.tr, "hands", None) is not None:
            self.tr.hands.reset()  # physics grasp: both hands open for the new layout
        self.set_grasp_side(self.side)
        self._pick_det = self._basket_det = self._cont_det = None

    def set_grasp_side(self, side: str, attach_rule: str | None = None, snap: bool | None = None) -> None:
        """Hand that grasps (weight goes on its wrist) and, optionally, the attach rule / snap of ``configs/sim/grasp.yaml``
        to use (``orchestrator.pick`` passes ``grasp.attach_rule`` / ``grasp.snap``). Keeps no attachment (call before a pick).

        Example (GPU)::

            rt.set_grasp_side("left", attach_rule="region", snap=True)
        """
        from agentic_humanoids.sim.grasp_isaac import IsaacAttachDriver, IsaacFingerGraspDriver

        if self._driver is not None and self.attached() is not None and side != self.side:
            raise AHError(sim_error("cannot switch the grasp hand while holding an object", stage="grasp"))
        gcfg = grasp_config_for(attach_rule, snap).model_copy(update={"grasp_mode": self.grasp_mode})
        key = (side, gcfg.attach_rule, gcfg.snap)
        if self._driver is not None and key == getattr(self, "_grasp_key", None):
            return
        if self._driver is not None and self.attached() is not None:
            return  # holding: keep the running attachment (its rule no longer matters)
        objs = {k: (v["shape"], v["size"]) for k, v in self._objs.items()}
        if self.grasp_mode == "physics":  # fingers close / open; no weld, no gravity change, no weight force
            if self._driver is not None and getattr(self._driver, "fsm", None) is not None and self._driver.fsm.closing:
                self.tr.hands.set(self._driver.side, 0.0)  # switching hands: the previous hand opens
            try:
                contact = self.tr.isaac_scene["contact_forces"]
            except Exception:  # noqa: BLE001 - no sensor: held = never (reported), the grasp itself still works
                contact = None
            self._driver = IsaacFingerGraspDriver(self.handle, objs, gcfg, self.tr.hands, contact, side=side)
        else:
            self._driver = IsaacAttachDriver(self.handle, [objs], gcfg, {k: v["mass_kg"] for k, v in self._objs.items()},
                                             robot=self.tr.robot, weight_body=f"{side}_wrist_yaw_link", side=side)  # fmt: skip
        self.side, self._grasp_key = side, key

    def attached(self) -> str | None:
        """Attached object id or None.

        Example (GPU)::

            rt.attached()         # 'mug_red'
        """
        if self._driver is None:
            return None
        a = self._driver.attached()
        return a if self.grasp_mode == "physics" else a[0]

    def grasp_refusals(self) -> dict[str, int]:
        """Refused attach steps by reason of the current grasp driver (a new driver starts from zero).

        Example (GPU)::

            rt.grasp_refusals()   # {'region': 12, 'speed': 0, 'snap': 3}
        """
        if self._driver is None or self.grasp_mode == "physics":
            return {}
        return dict(self._driver.grasps[0].refusals)

    def attach_rel(self) -> Pose | None:
        """Attached object pose relative to the palm frame (None when free); physics mode: the held object's measured
        pose in the palm frame.

        Example (GPU)::

            rt.attach_rel().pos   # array([0.003, -0.021, -0.02])
        """
        if self._driver is None:
            return None
        if self.grasp_mode == "physics":  # measured: the held object's live pose in the palm frame
            held = self.attached()
            if held is None:
                return None
            p, q, _ = self.handle.poses(held)
            return self.palm_pose(self.side).inverse() @ Pose(p[0], q[0])
        return self._driver.grasps[0].rel

    def objects(self) -> dict[str, dict[str, Any]]:
        """Graspable objects with their LIVE pose (``pos``, ``yaw``, ``quat``).

        Example (GPU)::

            rt.objects()["mug_red"]["pos"]
        """
        out = {}
        for oid, o in self._objs.items():
            p, q, _ = self.handle.poses(oid)
            out[oid] = dict(o) | {"pos": tuple(float(x) for x in p[0]), "yaw": float(quat_yaw(q[0])), "quat": q[0].tolist()}
        return out

    def pelvis_pose(self) -> Pose:
        """Ground-truth pelvis pose (env-local world).

        Example (GPU)::

            rt.pelvis_pose().pos
        """
        s = self.tr.robot_state()
        return pelvis_pose(s["root_pos"], s["root_quat"])

    def robot_state(self) -> dict:
        """Tracker state (q MuJoCo order, root pose).

        Example (GPU)::

            rt.robot_state()["q"].shape          # (29,)
        """
        return self.tr.robot_state()

    def palm_pose(self, side: str | None = None) -> Pose:
        """World palm pose of ``side`` (origin = palm point).

        Example (GPU)::

            rt.palm_pose("right").pos
        """
        bp = self.tr.body_poses()
        return self._palm_from(bp, side or self.side)

    def _palm_from(self, bp: dict, side: str) -> Pose:
        i = self._wrist_idx[side]
        return Pose(np.asarray(bp["pos"][i], dtype=np.float64), np.asarray(bp["quat"][i], dtype=np.float64)) @ Pose(self._palm_local[side])

    def ground_truth_scene_graph(self, exclude=("table", "stand")) -> Any:
        """``gt`` SceneGraph of the live layout (privileged simulator state; robot_base of the live pelvis).

        Example (GPU)::

            rt.ground_truth_scene_graph().ids()      # ['ball_red', 'mug_green', 'basket']
        """
        return self.handle.ground_truth(0, self.spec, step=self._step, stamp_s=self._step * self.step_s).to_scene_graph(exclude_classes=tuple(exclude))

    # ------------------------------------------------------------------ episode
    def reset(self, seed: int = 0, spawn_xy_yaw: tuple[float, float, float] | None = None) -> dict:
        """Reset SONIC (spawn pose), write the current layout again, clear grasp / window / detectors / recorder.

        Example (GPU)::

            rt.reset(0, (-0.5, 0.0, 0.0))["root_pos"]
        """
        s = self.tr.reset(seed=seed) if spawn_xy_yaw is None else self.tr.reset(seed=seed, spawn_xy_yaw=tuple(map(float, spawn_xy_yaw)))
        self._base_init()
        self._driver = None
        self._last_motion = None
        self.handle.apply_layouts([self.spec])
        self.set_grasp_side("right")
        return s

    def _static(self, seconds: float) -> CanonicalMotion:
        src = self._last_motion or self.settle_motion()  # nothing executed yet: the pre-pick posture (execution.settle_pose)
        n = max(2, int(round(seconds * src.fps)) + 1)
        return CanonicalMotion(q=np.repeat(src.q[-1:], n, 0), root_pos=np.repeat(src.root_pos[-1:], n, 0),
                               root_quat=np.repeat(src.root_quat[-1:], n, 0), fps=src.fps)  # fmt: skip

    def hold(self, seconds: float, name: str = "hold") -> SegmentResult:
        """Track a static pose (last executed frame, else :meth:`settle_motion` = the pre-pick posture of
        ``execution.settle_pose``) for ``seconds``; the window state is kept.

        Example (GPU)::

            rt.hold(1.0).terminated        # False
        """
        if seconds <= 0:
            return SegmentResult(name, start_step=self._step)
        last = self._last_motion
        r = self.execute(self._static(seconds), name=name, align=True, lead_in_s=0.3, max_s=seconds + 0.5, extra_hold_s=0.0)
        self._last_motion = last
        return r

    def execute(self, motion: CanonicalMotion, *, name: str, align: bool = True, time_scale: float = 1.0, lead_in_s: float | None = None,
                on_step: OnStep | None = None, max_s: float | None = None, extra_hold_s: float | None = None) -> SegmentResult:  # fmt: skip
        """Hot-swap ``motion`` into SONIC and step until done (+hold), a fall or ``max_s``; ``on_step`` may return a
        replacement (installed with ``align=True`` and its ``provenance["swap_lead_s"]``, default ``servo.swap_lead_s``;
        its grasp window is re-mapped).

        Example (GPU)::

            seg = rt.execute(ref, name="pick"); seg.terminated, seg.contact_step
        """
        ec = self.cfg.execution
        max_s = ec.max_segment_s if max_s is None else max_s
        extra = ec.extra_hold_s if extra_hold_s is None else extra_hold_s
        lead = ec.lead_in_s if lead_in_s is None else lead_in_s
        t0 = time.time()
        try:
            seg = self.tr.set_reference(**tracker_args(motion), align=align, lead_in_s=lead, ground_fix_m=ec.ground_fix_m,
                                        time_scale=time_scale, name=name)  # fmt: skip
        except AHError:
            raise
        except Exception as e:  # noqa: BLE001
            raise AHError(sim_error(f"set_reference failed: {type(e).__name__}: {e}", stage="tracking")) from e
        self._seg += 1
        self._last_motion = motion
        self._video_set_phase(name)
        res = SegmentResult(name, start_step=self._step, n_lead_in=int(seg.get("n_lead_in", 0)))
        if motion.contact_frame is not None:
            res.contact_step = self._step + res.n_lead_in + int(round(motion.contact_frame * 50.0 / (motion.fps * time_scale)))
        if (motion.provenance or {}).get("grasp_window"):
            self._schedule_window(motion, self._step, res.n_lead_in, time_scale)
        n_max, extra_n, done_at = int(max_s / self.step_s), int(round(extra / self.step_s)), None
        for k in range(n_max):
            s = self.tr.step(1)
            self._step += 1
            res.steps += 1
            self._after_step(s)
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
                    lead_sw = float((new.provenance or {}).get("swap_lead_s", self.pcfg.servo.swap_lead_s))
                    sw = self.tr.set_reference(**tracker_args(new), align=True, lead_in_s=lead_sw,
                                               ground_fix_m=ec.ground_fix_m, time_scale=time_scale, name=f"{name}_swap{res.swaps}")  # fmt: skip
                    if (new.provenance or {}).get("grasp_window"):
                        self._schedule_window(new, self._step, int(sw.get("n_lead_in", 0)), time_scale)
                    self._last_motion = new
                    res.swaps += 1
            if s.get("ref_done") and done_at is None:
                done_at = k
                res.ref_done = True
            if done_at is not None and k - done_at >= extra_n:
                break
        res.wall_s = time.time() - t0
        return res

    def _object_states(self) -> tuple[dict[str, Pose], dict[str, np.ndarray]]:
        """All graspable props of env 0 in ONE GPU->CPU transfer (pose + linear velocity)."""
        import torch

        ids = list(self._objs)
        if not ids:
            return {}, {}
        rows = []
        for oid in ids:
            d = self.handle.props[oid].data
            rows.append(torch.cat([d.root_pos_w[0] - self.handle.origins[0], d.root_quat_w[0], d.root_lin_vel_w[0]]))
        a = torch.stack(rows).detach().cpu().numpy().astype(np.float64)
        return ({oid: Pose(a[k, :3], a[k, 3:7]) for k, oid in enumerate(ids)}, {oid: a[k, 7:10] for k, oid in enumerate(ids)})

    def _after_step(self, s: dict) -> None:
        self._tick_window()
        bp = self.tr.body_poses()
        palms = {sd: self._palm_from(bp, sd) for sd in SIDES}
        pp = np.stack([palms["left"].pos, palms["right"].pos])
        vel = np.zeros((2, 3)) if self._prev_palm is None else (pp - self._prev_palm) / self.step_s
        self._prev_palm = pp
        i = 0 if self.side == "left" else 1
        self._follow_pt = pp[i].copy()
        obj_poses, obj_vels = self._object_states()
        if self.grasp_mode == "physics":
            if self.window_open or self._driver.fsm.closing:
                for e in self._driver.step(self._step, self.window_open, palms[self.side], obj_poses):
                    self.events.append(dataclasses.asdict(e) | {"side": self.side})
        elif self.window_open or self.attached() is not None:  # nothing can attach / follow otherwise (saves GPU syncs)
            ev = self._driver.step(self._step, np.array([self.window_open]), [palms[self.side]], vel[i : i + 1])[0]
            for e in ev:
                self.events.append(dataclasses.asdict(e) | {"side": self.side})
            obj_poses, obj_vels = self._object_states()  # the attached object was just moved
        self._feed_detectors(obj_poses, obj_vels, self._objs)
        att = self.attached()
        ids = list(self._objs)
        self.recorder.append(
            step=self._step, time_s=self._step * self.step_s, segment=self._seg, root_pos=np.asarray(s["root_pos"], dtype=np.float64),
            root_quat=np.asarray(s["root_quat"], dtype=np.float64), q=np.asarray(s["q"], dtype=np.float64), palm=pp,
            wrist_pos=np.asarray(bp["pos"])[[self._wrist_idx["left"], self._wrist_idx["right"]]],
            wrist_quat=np.asarray(bp["quat"])[[self._wrist_idx["left"], self._wrist_idx["right"]]],
            hand_body_pos=np.asarray(bp["pos"])[self._hand_body_idx], hand_body_quat=np.asarray(bp["quat"])[self._hand_body_idx],
            window=bool(self.window_open), attached=-1 if att is None else ids.index(att), **self._finger_row(),
            obj_pos=np.stack([obj_poses[o].pos for o in ids]), obj_quat=np.stack([obj_poses[o].quat for o in ids]),
            terminated=bool(s.get("terminated", False)))  # fmt: skip
        self._last_obj_poses = obj_poses
        self._sample_state(s["root_pos"], s["root_quat"], s["q"], obj_poses)
        self._video_step(self._step * self.step_s)

    def _finger_row(self) -> dict:
        """Recorder columns of the articulated hands (physics mode): closure, finger angles, finger contact force."""
        h = getattr(self.tr, "hands", None)
        if h is None:
            return {}
        return {"finger_closure": np.array([h.closure("left"), h.closure("right")]),
                "finger_q": np.stack([h.q("left"), h.q("right")]),
                "finger_contact_n": float(getattr(self._driver, "last_contact_n", 0.0))}  # fmt: skip

    # ------------------------------------------------------------------ video hooks (orchestrator.video)
    def _video_attached(self) -> str | None:
        return None if self.grasp_mode == "physics" else self.attached()  # the weld banner is for the attachment only

    def _video_state(self) -> dict:
        s = self.tr.robot_state()
        poses = getattr(self, "_last_obj_poses", None) or {}
        return {"root_pos": np.asarray(s["root_pos"], dtype=np.float64), "root_quat": np.asarray(s["root_quat"], dtype=np.float64),
                "q": np.asarray(s["q"], dtype=np.float64), "objects": {k: (p.pos.copy(), p.quat.copy()) for k, p in poses.items()}}

    def _video_replica_objects(self) -> list[dict]:
        return self.spec.render_objects()

    def _video_follow_point(self):
        return getattr(self, "_follow_pt", None)  # palm point of the grasping hand (hand camera)

    # ------------------------------------------------------------------ outputs
    def tracker_telemetry(self) -> dict:
        """Tracker telemetry arrays since the last reset.

        Example (GPU)::

            rt.tracker_telemetry()["ref_q"].shape
        """
        return self.tr.telemetry_arrays()

    def save_telemetry(self, path: str) -> str | None:
        """Write the recorder (+ tracker ``ref_q`` when lengths match) and the object ids to a compressed npz.

        Example (GPU)::

            rt.save_telemetry("runs/orchestrator/pick/x/telemetry.npz")
        """
        a = self.recorder.arrays()
        if not a:
            return None
        try:
            tt = self.tracker_telemetry()
            if "ref_q" in tt and len(tt["ref_q"]) == len(a["step"]):
                a["q_ref"] = np.asarray(tt["ref_q"])
        except Exception:  # noqa: BLE001 - optional
            pass
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **a, object_ids=np.asarray(list(self._objs)), body_names=np.asarray(self.body_names),
                            hand_body_names=np.asarray(self.hand_body_names), grasp_mode=np.asarray(self.grasp_mode))
        return str(out)

    def close(self) -> None:
        """Finish a running video, then release the env.

        Example (GPU)::

            rt.close()
        """
        self.stop_video()
        self.tr.close()
