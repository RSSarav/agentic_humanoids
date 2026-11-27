"""Live torso-camera perceiver for API-3: the perception module's backends (``oracle`` / ``hybrid`` / ``learned``) on
Isaac RTX frames captured inside the same SONIC process (sonic env, one GPU, rendering kit -> run with ``AH_ISOLATE=bwrap``).

Use: call :func:`install_live_camera` **before** constructing ``IsaacButtonRuntime(cfg, inject_scene=False)`` (the
perception patch adds the button wall + the torso camera and turns cameras on), then wrap the runtime in
:class:`LivePerceiver` and pass it as ``InstructionRuntime.perceiver``. The scene graph's ``tier`` names the backend.

C3p (``regrounding.pose_source=perception``): :func:`make_c3p_runtime` builds the whole API-2 runtime with perception's
pelvis estimator wired exactly as perception documented it (marker fiducial prop + live torso camera +
``make_pelvis_pose_provider``); the fiducial follows every ``place_button``. With ``target_perception=True`` the runtime
also gets a :class:`LivePerceiver` as ``target_perceiver`` (``options["target_source"]="perception"``).

Example (GPU, bwrap)::

    pcfg = install_live_camera("oracle")
    sim = IsaacButtonRuntime(load_orchestrator_config(), inject_scene=False, tracker_overrides={"gpu": 0})
    perceiver = LivePerceiver(sim, pcfg)
    sim.place_button([1.6, 0.1, 1.0], 0.0); perceiver.perceive().get("button_1").centroid   # robot_base, m
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["install_live_camera", "LivePerceiver", "make_c3p_runtime"]


def install_live_camera(backend: str = "oracle", overrides: list[str] | None = None) -> Any:
    """Load the perception config (``backend=...``) and install its camera + button-wall launch patch; returns the config.

    Example (sonic env, before the runtime is constructed)::

        pcfg = install_live_camera("oracle"); pcfg.backend      # 'oracle'
    """
    from agentic_humanoids.perception.capture.isaac_scene import install_capture_patches
    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.sim.config import ButtonSceneConfig

    pcfg = load_perception_config([f"backend={backend}", *(overrides or [])])
    cc = pcfg.capture
    install_capture_patches(pcfg.camera, ButtonSceneConfig.from_yaml(), (cc.key_light_intensity, cc.key_light_down_deg))
    return pcfg


class LivePerceiver:
    """``perceive() -> SceneGraph`` from a fresh torso-camera frame of a live :class:`IsaacButtonRuntime`.

    Args:
        runtime: the runtime (its tracker scene must contain the perception camera).
        pcfg: perception config from :func:`install_live_camera`. refresh_s: hold this long before grabbing (render).

    Example (GPU)::

        LivePerceiver(sim, pcfg).tier          # 'oracle segmentation + sensor depth' (perception's label)
    """

    def __init__(self, runtime: Any, pcfg: Any, refresh_s: float = 0.1) -> None:
        from agentic_humanoids.perception.capture.isaac_scene import style_button_scene
        from agentic_humanoids.perception.capture.live import LiveTorsoCamera
        from agentic_humanoids.perception.perceiver import BackendPerceiver

        self.rt, self.pcfg, self.refresh_s = runtime, pcfg, refresh_s
        self.live = LiveTorsoCamera(runtime.tr, pcfg)
        style_button_scene(pcfg.capture.cap_rgb, pcfg.capture.wall_rgb)
        self.inner = BackendPerceiver.from_config(pcfg, self._frame, query="button")
        self.tier = f"{self.inner.tier} (live Isaac RTX torso camera)"
        self._n = 0
        self.last_frame: Any = None

    def _frame(self):
        from agentic_humanoids.perception.types import GTObject

        if self.refresh_s > 0:
            self.rt.hold(self.refresh_s, name="perception_capture")
        gt = []
        if self.rt.button is not None:
            f, yaw = np.asarray(self.rt.button["face_world"], dtype=float), float(self.rt.button["yaw"])
            gt = [GTObject(object_id="button_1", class_name="button", color_name="red", position_w=f.tolist(),
                           normal_w=[-float(np.cos(yaw)), -float(np.sin(yaw)), 0.0])]  # fmt: skip
        self._n += 1
        self.last_frame = self.live.grab(f"live{self._n:03d}", gt)  # kept for observation.npz (rgb / depth)
        return self.last_frame

    def perceive(self):
        """Grab + run the backend -> SceneGraph (``robot_base``); ``last_result`` keeps the detailed result and
        ``last_frame`` the camera frame (written to ``observation.npz`` by API-3).

        Example (GPU, bwrap)::

            g = perceiver.perceive(); g.get("button_1").centroid       # e.g. [0.47, -0.2, 1.0] (robot_base, m)
        """
        g = self.inner.perceive()
        self.last_result = self.inner.last_result
        return g


def make_c3p_runtime(cfg: Any = None, *, backend: str = "oracle", tracker_overrides: dict | None = None, runs_dir: Any = None,
                     target_perception: bool = False, refresh_s: float = 0.1) -> tuple[Any, Any]:  # fmt: skip
    """API-2 runtime for C3p: Isaac + SONIC + button wall + perception's marker fiducial and live torso camera, with
    ``perception_pose`` = perception's pelvis estimator (``perception.pelvis_pose.make_pelvis_pose_provider``).

    Must be called before any other Isaac runtime exists in the process (the capture patch changes the scene); run it
    under ``AH_ISOLATE=bwrap`` (RTX rendering kit, one GPU visible as ordinal 0). Returns ``(orch, pcfg)``; select C3p
    per request (``condition="C3p"`` / ``"C3p+S2"``); other conditions still use the simulator pelvis. Before every
    estimate the fiducial is re-placed and the scene rendered for ``refresh_s`` (a smoke run after a reset once saw
    neither landmark in the frame; with a fresh placement + render every frame had the marker in view).

    Fiducial placement (``c3p.marker_placement``): ``view`` (default) puts it, before every estimate, at the wall offset
    closest to the camera's view centre from the robot's current pose (:func:`_marker_offset`); ``fixed`` keeps
    perception's configured offset (0.20 m to the robot's left of the button: out of view for left-hand buttons). When no
    landmark is usable the frame is re-rendered and grabbed again up to ``c3p.capture_retries`` times
    (``c3p.capture_retry_s`` each). ``orch.extra["c3p"]`` keeps the camera, the marker handle, the placement log and the
    retry counts (diagnostics).

    Example (GPU, bwrap)::

        orch, pcfg = make_c3p_runtime(load_orchestrator_config(), backend="oracle")
        execute_skill(req, orch, condition="C3p").provenance.extra["perception_pose"]["landmark"]   # 'marker_1'
    """
    from agentic_humanoids.common.errors import AHError
    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime
    from agentic_humanoids.orchestrator.isaac_runtime import IsaacButtonRuntime
    from agentic_humanoids.perception.capture.isaac_scene import install_capture_patches, perception_props, place_marker
    from agentic_humanoids.perception.capture.live import LiveTorsoCamera
    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.perception.pelvis_pose import button_landmarks, make_pelvis_pose_provider
    from agentic_humanoids.sim.config import ButtonSceneConfig
    from agentic_humanoids.sim.scene_handle import PropSceneHandle

    cfg = cfg or load_orchestrator_config()
    pcfg = load_perception_config([f"backend={backend}"])
    cc = pcfg.capture
    install_capture_patches(pcfg.camera, ButtonSceneConfig.from_yaml(), (cc.key_light_intensity, cc.key_light_down_deg),
                            props=perception_props(pcfg))  # fmt: skip
    sim = IsaacButtonRuntime(cfg, inject_scene=False, tracker_overrides={"gpu": 0} | dict(tracker_overrides or {}))
    cam = LiveTorsoCamera(sim.tr, pcfg)
    marker = PropSceneHandle(sim.tr.isaac_scene, [pcfg.pelvis_estimator.marker.object_id])
    place = sim.place_button
    state: dict[str, Any] = {"kw": {}, "placements": [], "retries": 0, "estimates": 0}
    holder: dict[str, Any] = {"cfg": cfg}  # the runtime's current config (experiment scripts replace orch.cfg per run)

    def c3p_cfg() -> Any:
        return getattr(holder["orch"].cfg if "orch" in holder else holder["cfg"], "c3p", None)

    def put_marker() -> None:  # the fiducial follows the button (perception's wiring), in view of the current pose
        state["kw"] = _marker_offset(sim, pcfg, c3p_cfg())
        place_marker(marker, sim.button["face_world"], sim.button["yaw"], pcfg, **state["kw"])
        state["placements"] = (state["placements"] + [dict(state["kw"])])[-8:]

    def place_with_marker(face_world, yaw: float) -> None:
        place(face_world, yaw)
        put_marker()

    sim.place_button = place_with_marker  # type: ignore[method-assign]

    def frame():
        if sim.button is not None:
            put_marker()
        if refresh_s > 0:
            sim.hold(refresh_s, name="c3p_capture")
        return cam.grab("c3p", gt=[])

    inner = make_pelvis_pose_provider(
        frame_source=frame, cfg=pcfg, backend=backend,
        landmark_source=lambda: button_landmarks(sim.button["face_world"], sim.button["yaw"], pcfg, **state["kw"]))

    def provider():
        c3 = c3p_cfg()
        tries = 1 + (int(c3.capture_retries) if c3 is not None else 0)
        state["estimates"] += 1
        for i in range(tries):
            try:
                pose = inner()
                provider.last, provider.last_tries = inner.last, i + 1  # type: ignore[attr-defined]
                return pose
            except AHError as e:
                if e.code.value != "PERCEPTION_FAILED" or i + 1 >= tries:
                    raise
                state["retries"] += 1
                if c3 is not None and c3.capture_retry_s > 0:
                    sim.hold(float(c3.capture_retry_s), name="c3p_capture_retry")
        raise AssertionError("unreachable")  # pragma: no cover

    provider.last, provider.last_tries = None, None  # type: ignore[attr-defined]
    orch = OrchestratorRuntime.from_config(cfg, sim=sim, runs_dir=runs_dir)
    holder["orch"] = orch
    orch.perception_pose = provider
    orch.extra["c3p"] = {"camera": cam, "marker": marker, "state": state, "pcfg": pcfg, "landmark_kw": lambda: dict(state["kw"])}
    if target_perception:
        orch.target_perceiver = LivePerceiver(sim, pcfg)
    return orch, pcfg


def _marker_offset(sim: Any, pcfg: Any, c3: Any) -> dict[str, float]:
    """Wall offset of the C3p fiducial for the button of ``sim`` (``{}`` = perception's configured offset).

    ``c3.marker_placement == "view"``: :func:`agentic_humanoids.perception.pelvis_pose.marker_offset_for_view` from the
    simulator pelvis now (yaw-only; only the choice among the candidate wall positions uses it, the estimate itself
    uses the fiducial's known pose). ``fixed`` or no config: ``{}``.

    Example:
        >>> from types import SimpleNamespace as N
        >>> from agentic_humanoids.frames import Pose
        >>> from agentic_humanoids.orchestrator.config import C3pCfg
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> sim = N(button={"face_world": np.array([0.45, 0.2, 1.3]), "yaw": 0.0}, pelvis_pose=lambda: Pose([0.0, 0.0, 0.76]))
        >>> _marker_offset(sim, load_perception_config(), C3pCfg())                 # left-hand button: fiducial to its right
        {'lateral_m': -0.2, 'height_m': 1.2}
        >>> _marker_offset(sim, load_perception_config(), C3pCfg(marker_placement="fixed"))
        {}
    """
    if c3 is None or c3.marker_placement != "view" or sim.button is None:
        return {}
    from agentic_humanoids.perception.pelvis_pose import marker_offset_for_view

    o = marker_offset_for_view(sim.button["face_world"], float(sim.button["yaw"]), sim.pelvis_pose(), pcfg,
                               alt_dz_m=float(c3.marker_alt_dz_m), clearance_m=float(c3.marker_clearance_m))  # fmt: skip
    return {"lateral_m": float(o["lateral_m"]), "height_m": float(o["height_m"])}
