"""One Isaac process's run-video state: decide the source, add the cameras at launch, record one run at a time.

:class:`VideoSession` is what a runtime owns. Before launch it decides the source (:func:`settings.resolve_source`):

* ``isaac_rtx``: :meth:`VideoSession.tracker_overrides` turns on Kit's RTX cameras and :meth:`VideoSession.app_hooks`
  adds the cameras of :func:`world_camera.camera_set` (world + workspace close-up) to SONIC's scene. After launch
  :meth:`VideoSession.attach` applies ``video.rtx`` render settings, hides SONIC's debug markers and makes the render
  gate. :meth:`VideoSession.start` places the cameras (``eye + env origin``) and returns a
  :class:`~.run_video.RunVideoRecorder` writing ``<run>/video``;
* ``mujoco_egl`` (RTX unavailable on the host): :meth:`VideoSession.start` returns a :class:`ReplicaRecorder` with the
  same interface that stores the robot / object state and banner text at every capture step; :meth:`VideoSession.stop`
  renders them with the MuJoCo replica, every frame labelled ``KINEMATIC REPLAY - no physics``;
* ``off``: nothing is recorded.

:meth:`VideoSession.stop` encodes the mp4s and writes ``provenance.json`` (source, reason, cameras, encoder).

Example (CPU: no RTX here, so the session falls back to the replica):
    >>> from agentic_humanoids.sim.cameras import load_video_config
    >>> s = VideoSession(load_video_config(), preset="tabletop", env={}, driver=None)
    >>> s.source, s.reason, sorted(s.cams), s.tracker_overrides(), s.app_hooks()
    ('mujoco_egl', 'AH_ISOLATE is not bwrap (video.rtx.require_isolate)', ['closeup', 'hand', 'world'], {}, [])
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

from agentic_humanoids.sim.cameras.overlay import BannerLine
from agentic_humanoids.sim.cameras.run_video import RunVideoRecorder, finalize_run_video
from agentic_humanoids.sim.cameras.settings import REPLAY_LABEL, resolve_source
from agentic_humanoids.sim.cameras.world_camera import (
    CAMERA_KEYS,
    VideoConfig,
    camera_set,
    cameras_app_hook,
    capture_due,
    hide_debug_markers,
    place_world_camera,
)

__all__ = ["VideoSession", "ReplicaRecorder", "attachment_hook"]

StateFn = Callable[[], dict]


class ReplicaRecorder(RunVideoRecorder):
    """Recorder for hosts without RTX: at every capture step store ``state_fn()`` and the banner text (no image).

    ``state_fn()`` returns ``{root_pos, root_quat, q, objects: {name: [pos, quat]}}`` (see
    ``replica.render_replica_states``). The frames are rendered after the run by :meth:`VideoSession.stop`.

    Example:
        >>> import tempfile
        >>> st = {"root_pos": [0, 0, 0.8], "root_quat": [1, 0, 0, 0], "q": [0.0] * 29, "objects": {}}
        >>> r = ReplicaRecorder(lambda: dict(st), tempfile.mkdtemp(), every_n=2); r.labels["phase"] = "hold"
        >>> for i in range(4):
        ...     r(None, {"time_s": 0.02 * (i + 1)})
        >>> [(x["step"], [ln.text for ln in x["lines"]]) for x in r.states]
        [(2, ['t = 0.04 s   phase: hold']), (4, ['t = 0.08 s   phase: hold'])]
    """

    def __init__(self, state_fn: StateFn, out_dir: str | Path, every_n: int, record: Any = None) -> None:
        super().__init__({}, out_dir, every_n, record=record, source="mujoco_egl")
        self.state_fn = state_fn
        self.states: list[dict] = []

    def capture(self, t_sim: float | None) -> None:
        """Store the state and banner lines of this step."""
        st = dict(self.state_fn())
        st["step"] = self.steps
        st["t_sim"] = t_sim
        st["lines"] = self.banner(t_sim, "replica")
        self.states.append(st)
        self.rows.append({"step": self.steps, "t_sim": t_sim, "render_ms": 0.0, "read_ms": 0.0, "queue_ms": 0.0})


class VideoSession:
    """Run-video state of one Isaac process (see module docstring).

    Args:
        vc: ``VideoConfig`` (``configs/ui.yaml`` ``video``).
        preset: camera preset name (``video.presets``), e.g. ``tabletop``; None = the default world camera only.
        closeup: include the close-up camera (default ``vc.record.closeup``; needs a preset that defines one).
        record: override ``vc.record.enabled`` (False = the off switch).
        env, driver: passed to :func:`settings.rtx_available` (tests).
        gate_ok: False when another RTX sensor (perception's torso camera) needs Kit to render every step.
        apply_rtx: False leaves Kit's global render settings alone (``video.rtx.antialiasing`` / ``carb_settings`` are
            not applied), e.g. when perception's torso camera shares the renderer.

    Example: see the module docstring.
    """

    def __init__(self, vc: VideoConfig, preset: str | None = None, closeup: bool | None = None, record: bool | None = None,
                 env: Mapping[str, str] | None = None, driver: str | None = "auto", gate_ok: bool = True,
                 apply_rtx: bool = True) -> None:
        self.vc = vc
        self.preset = preset
        self.cams = camera_set(vc, preset, closeup)
        self.source, self.reason = resolve_source(vc, record, env, driver)
        self.gate_ok = gate_ok
        self.apply_rtx = apply_rtx
        self.sensors: dict[str, Any] = {}
        self.gate: Any = None
        self.tracker: Any = None
        self.rtx_applied: dict = {}
        self.markers_hidden: bool | None = None
        self._placed: dict | None = None
        self.rec: RunVideoRecorder | None = None
        self.out: Path | None = None
        self.replica_objects: list[dict] = []
        self.results: list[dict] = []
        self.follow_fn: Callable[[], Any] | None = None  # env-local palm point for follow cameras (set by the runtime)
        self.follow_log: list[list[float]] = []

    @property
    def every_n(self) -> int:
        """Capture period (control steps) of the world camera config."""
        return self.cams["world"].every_n_steps

    def tracker_overrides(self) -> dict:
        """``TrackerConfig`` overrides needed at launch (``enable_cameras`` for RTX)."""
        return {"enable_cameras": True} if self.source == "isaac_rtx" else {}

    def app_hooks(self) -> list:
        """``SonicTracker(app_hooks=...)`` entries that add the cameras (RTX only)."""
        return [cameras_app_hook(self.cams)] if self.source == "isaac_rtx" else []

    def attach(self, tracker: Any) -> None:
        """After launch: find the camera sensors, apply ``video.rtx`` settings, hide debug markers, make the gate.

        Example (GPU)::

            s.attach(rt.tr); sorted(s.sensors)        # ['closeup', 'hand', 'world']
        """
        self.tracker = tracker
        if self.source != "isaac_rtx":
            return
        from agentic_humanoids.sim.cameras.recorder import RenderGate
        from agentic_humanoids.sim.cameras.settings import apply_rtx_settings

        self.sensors = {n: tracker.isaac_scene[CAMERA_KEYS[n][0]] for n in self.cams}
        self.rtx_applied = apply_rtx_settings(self.vc.rtx) if self.apply_rtx else {"skipped": "apply_rtx=False"}
        if self.cams["world"].hide_debug_markers:
            self.markers_hidden = hide_debug_markers(tracker)
        if self.cams["world"].gate_rendering and self.gate_ok:
            self.gate = RenderGate(tracker.mc._env.sim)
            self.gate.enable()  # Kit renders only when a recorder captures (cuts, not removes, the cost: M0c v4)

    def _place(self) -> None:
        if self._placed is None:
            self._placed = {n: place_world_camera(self.sensors[n], self.cams[n], self.tracker.origin) for n in self.cams}

    def follow_now(self) -> None:
        """Move every ``follow`` camera to the current point of :attr:`follow_fn` (called before each capture).

        Example:
            >>> from agentic_humanoids.sim.cameras import load_video_config
            >>> VideoSession(load_video_config(), env={}, driver=None).follow_now()   # no follow cameras: nothing to do
        """
        names = [n for n, c in self.cams.items() if c.follow != "none" and n in self.sensors]
        if not names or self.follow_fn is None:
            return
        pt = self.follow_fn()
        if pt is None:
            return
        for n in names:
            place_world_camera(self.sensors[n], self.cams[n], self.tracker.origin, point=pt, spawned=False)
        if len(self.follow_log) < 100000:
            self.follow_log.append([round(float(v), 4) for v in pt])

    def start(self, out_dir: str | Path, state_fn: StateFn | None = None, replica_objects: list[dict] | None = None,
              labels: Mapping[str, Any] | None = None) -> RunVideoRecorder | None:
        """Start recording one run into ``out_dir`` (``<run>/video``); stops a recording still running.

        Args:
            state_fn: robot / object state for the replica fallback (``ReplicaRecorder``); required there.
            replica_objects: static ``render.scene.Scene`` objects of the replica (table, basket, cubes).
            labels: initial banner labels.

        Returns the recorder (call it every control step, or register it as a tracker step callback), or None when
        the source is ``off``.

        Example (CPU: replica fallback, so a state function is needed):
            >>> import tempfile
            >>> from agentic_humanoids.sim.cameras import load_video_config
            >>> s = VideoSession(load_video_config(), env={}, driver=None)
            >>> r = s.start(tempfile.mkdtemp(), state_fn=dict, labels={"skill": "place"}); type(r).__name__, r.labels
            ('ReplicaRecorder', {'skill': 'place'})
            >>> VideoSession(load_video_config(), record=False).start("unused") is None
            True
        """
        if self.rec is not None:
            self.stop()
        if self.source == "off":
            return None
        self.out = Path(out_dir)
        wc = self.cams["world"]
        if self.source == "isaac_rtx":
            self._place()
            self.rec = RunVideoRecorder(self.sensors, self.out, self.every_n, self.vc.record, wc.jpeg_quality,
                                        gate=self.gate, renders_per_capture=wc.renders_per_capture, source="isaac_rtx")
            self.rec.pre_capture.append(self.follow_now)
        else:
            if state_fn is None:
                raise ValueError("the replica fallback needs state_fn")
            self.rec = ReplicaRecorder(state_fn, self.out, self.every_n, self.vc.record)
            self.replica_objects = list(replica_objects or [])
        self.rec.labels.update(dict(labels or {}))
        return self.rec

    def due(self, step: int) -> bool:
        """True when the recorder's next step (``step``) captures (callers can skip work otherwise).

        Example:
            >>> import tempfile
            >>> from agentic_humanoids.sim.cameras import load_video_config
            >>> s = VideoSession(load_video_config(), env={}, driver=None); s.due(2)
            False
            >>> _ = s.start(tempfile.mkdtemp(), state_fn=dict); s.due(2), s.due(3)
            (True, False)
        """
        return self.rec is not None and capture_due(step, self.every_n)

    def stop(self, extra: Mapping[str, Any] | None = None) -> dict | None:
        """Finish the current recording: wait for the writers (or render the replica), encode, write provenance.

        Returns :func:`run_video.finalize_run_video`'s dict (None when nothing was recording).

        Example:
            >>> from agentic_humanoids.sim.cameras import load_video_config
            >>> VideoSession(load_video_config(), env={}, driver=None).stop() is None
            True

        With a recording (GPU, or the replica fallback on CPU): ``s.stop({"run": "c0"})`` ->
        ``{"mp4": {"world": ..., "closeup": ..., "composite": ...}, "fps": 25.0, "frames": {...}, "source": ...}``.
        """
        rec, self.rec = self.rec, None
        if rec is None:
            return None
        rec.close()
        ext = {"preset": self.preset, "rtx_settings": self.rtx_applied, "debug_markers_hidden": self.markers_hidden,
               "camera_pose": self._placed, **dict(extra or {})}
        if self.follow_log:
            ext["follow_points"] = len(self.follow_log)
            self.follow_log = []
        cams = self.cams
        if isinstance(rec, ReplicaRecorder):
            from agentic_humanoids.sim.cameras.replica import render_replica_states

            cams = fixed = {n: c for n, c in self.cams.items() if c.follow == "none"}  # the replica has no palm stream
            try:
                ext["replica"] = render_replica_states(rec.states, fixed, rec.out, self.vc.record,
                                                       self.replica_objects, alert=REPLAY_LABEL,
                                                       jpeg_quality=self.cams["world"].jpeg_quality)
            except Exception as e:  # noqa: BLE001  (no EGL: keep the run, report the missing video)
                ext["replica"] = {"error": repr(e)}
        res = finalize_run_video(rec.out, rec, source=self.source, reason=self.reason, cameras=cams,
                                 every_n=self.every_n, record=self.vc.record, extra=ext)
        self.results.append(res)
        return res

    def describe(self) -> dict:
        """Short provenance of the session (logged at launch).

        Example:
            >>> from agentic_humanoids.sim.cameras import load_video_config
            >>> VideoSession(load_video_config(), record=False).describe()["source"]
            'off'
        """
        return {"source": self.source, "reason": self.reason, "preset": self.preset, "cameras": sorted(self.cams),
                "every_n": self.every_n, "fps": 50.0 / self.every_n,
                "size": [self.cams["world"].width, self.cams["world"].height]}


def attachment_hook(attached_fn: Callable[[], str | None]) -> Callable[[Mapping[str, Any]], list]:
    """Overlay hook that discloses the attachment grasp whenever ``attached_fn()`` returns an object id.

    Example:
        >>> h = attachment_hook(lambda: "cube_red"); [ln.text for ln in h({})]
        ['ATTACHED: cube_red (sim weld, not a physical grasp)']
        >>> attachment_hook(lambda: None)({})
        []
    """
    from agentic_humanoids.sim.cameras.overlay import attached_text

    def hook(ctx: Mapping[str, Any]) -> list:
        a = attached_fn()
        return [BannerLine(attached_text(a), "attached")] if a else []

    return hook


