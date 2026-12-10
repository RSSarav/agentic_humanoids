"""Run videos for the Isaac runtimes (``IsaacPickRuntime``, ``IsaacButtonRuntime``): the shared start / stop API.

Both runtimes own a ``sim.cameras.VideoSession`` (made by :func:`make_video_session` before SONIC launches, so the RTX
cameras are in the scene) and mix in :class:`RunVideoMixin`:

* ``rt.start_video("<run>/video", skill="pick_side_table")`` starts recording (Isaac RTX world camera, plus the
  workspace close-up for pick scenes; on hosts without RTX the MuJoCo replica, labelled ``KINEMATIC REPLAY``);
* ``rt.set_video_label("skill", "place")`` changes a banner label; the current segment name is shown as ``phase``
  and an attached object as ``ATTACHED: <obj> (sim weld, not a physical grasp)``;
* ``rt.add_video_overlay(hook)`` adds lines (generic hook: ``hook(ctx) -> list[str]``);
* ``rt.stop_video()`` encodes ``world_camera.mp4`` / ``closeup_camera.mp4`` / ``composite.mp4`` and writes
  ``provenance.json`` (source and why). Off switch: ``configs/ui.yaml`` ``video.record.enabled: false`` or
  ``make_video_session(record=False)`` (scripts: ``--no-video``).

Runtimes record only when asked: their ``video=`` default is None (no cameras, Kit render settings untouched); the
recording scripts pass ``"auto"`` or a session. Runtimes with perception's torso camera get no session unless
``video.record.with_perception`` is true (see :func:`make_video_session`).

Example (CPU, a runtime without a session records nothing):
    >>> class Rt(RunVideoMixin):
    ...     pass
    >>> rt = Rt(); rt.start_video("runs/x/video") is None, rt.stop_video()
    (True, None)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

__all__ = ["RunVideoMixin", "make_video_session", "runtime_video"]


def make_video_session(scene_kind: str | None, record: bool | None = None, overrides: list[str] | None = None,
                       perception_camera: bool = False, closeup: bool | None = None,
                       env: Mapping[str, str] | None = None) -> Any:
    """``VideoSession`` for a runtime (preset from ``video.scene_presets[scene_kind]``), or None.

    A runtime that carries perception's RTX torso camera (``perception_camera=True``) gets **no** session unless
    ``video.record.with_perception`` is true. The session's ``video.rtx`` render settings are global Kit settings that
    would change the perception images, and its render gate would starve the torso camera. With
    ``with_perception: true`` the session records ungated and leaves Kit's render settings alone.

    Args:
        scene_kind: e.g. the pick task's ``scene`` (``table``, ``ball_basket``) or ``button``; None = default camera.
        record: None = ``video.record.enabled``; False = off. overrides: ``configs/ui.yaml`` overrides.
        perception_camera: True when the runtime also adds perception's torso camera (see above).
        closeup: include the close-up camera (None = ``video.record.closeup``).
        env: environment for the RTX check (default ``os.environ``).

    Example:
        >>> s = make_video_session("ball_basket", env={})
        >>> s.preset, sorted(s.cams), s.source, s.gate_ok, s.apply_rtx
        ('tabletop', ['closeup', 'hand', 'world'], 'mujoco_egl', True, True)
        >>> make_video_session("ball_basket", record=False).source
        'off'
        >>> make_video_session("button", perception_camera=True) is None
        True
        >>> s = make_video_session("button", perception_camera=True, overrides=["video.record.with_perception=true"])
        >>> s.gate_ok, s.apply_rtx
        (False, False)
    """
    from agentic_humanoids.sim.cameras import VideoSession, load_video_config

    vc = load_video_config(overrides=overrides or [])
    if perception_camera and not vc.record.with_perception:
        return None
    preset = vc.scene_presets.get(scene_kind) if scene_kind else None
    return VideoSession(vc, preset=preset, closeup=closeup, record=record, env=env, gate_ok=not perception_camera,
                        apply_rtx=not perception_camera)


def runtime_video(video: Any, scene_kind: str | None, perception_camera: bool) -> Any:
    """Resolve a runtime's ``video=`` argument: None (the default: no cameras, Kit render settings untouched),
    ``"auto"`` (:func:`make_video_session`) or a ``VideoSession``. With a perception camera, an explicit session is
    made perception-safe (ungated, Kit render settings untouched) when ``video.record.with_perception`` allows it,
    and dropped otherwise.

    Example:
        >>> runtime_video(None, "button", False) is None
        True
        >>> runtime_video("auto", "ball_basket", False).preset
        'tabletop'
        >>> runtime_video(make_video_session("button"), "button", True) is None
        True
    """
    if video is None:
        return None
    if isinstance(video, str):
        if video != "auto":
            raise ValueError(f"video must be None, 'auto' or a VideoSession, not {video!r}")
        return make_video_session(scene_kind, perception_camera=perception_camera)
    if perception_camera:
        if not video.vc.record.with_perception:
            return None
        video.gate_ok = video.apply_rtx = False
    return video


class RunVideoMixin:
    """Video API of the Isaac runtimes (see module docstring). The host class sets ``self.video`` (a
    ``VideoSession`` or None) and calls :meth:`_video_step` once per control step after its own bookkeeping.

    Hooks the host may override: :meth:`_video_attached` (attached object id), :meth:`_video_state` and
    :meth:`_video_replica_objects` (replica fallback).

    Example: see the module docstring.
    """

    video: Any = None
    _video_rec: Any = None
    _video_phase: str | None = None

    def start_video(self, out_dir: str | Path, **labels: Any) -> Any:
        """Start recording one run into ``out_dir`` (usually ``<run>/video``); returns the recorder or None (off).

        Example (CPU: the replica fallback records the host's ``_video_state``):
            >>> import tempfile
            >>> class Rt(RunVideoMixin):
            ...     def _video_state(self):
            ...         return {}
            >>> rt = Rt(); rt.video = make_video_session(None, env={})
            >>> type(rt.start_video(tempfile.mkdtemp(), run="c0")).__name__, rt._video_rec.labels["run"]
            ('ReplicaRecorder', 'c0')
        """
        if self.video is None:
            return None
        from agentic_humanoids.sim.cameras import attachment_hook

        self.video.follow_fn = self._video_follow_point
        rec = self.video.start(out_dir, state_fn=self._video_state, replica_objects=self._video_replica_objects(),
                               labels={"skill": None, "phase": self._video_phase, **labels})
        if rec is not None:
            rec.add_overlay_hook(attachment_hook(self._video_attached))
        self._video_rec = rec
        em = getattr(self, "ui_events", None)
        if rec is not None and em is not None:  # UI event (M7): events carry video_frame = frames captured so far
            em.emit("video", action="start", path=str(out_dir), source=getattr(self.video, "source", None),
                    fps=getattr(self.video.vc, "fps", None), every_n_steps=getattr(self.video, "every_n", None), frames=0)  # fmt: skip
        return rec

    def video_frame_index(self) -> int | None:
        """Frames the current recording has captured so far (= index of the next frame in its mp4), None when
        nothing is recording. The UI event stream stamps it on every event (``video_frame``) to sync chat and video.

        Example:
            >>> import tempfile
            >>> class Rt(RunVideoMixin):
            ...     def _video_state(self):
            ...         return {}
            >>> rt = Rt(); rt.video_frame_index() is None
            True
            >>> rt.video = make_video_session(None, env={}); _ = rt.start_video(tempfile.mkdtemp())
            >>> for k in range(4):
            ...     rt._video_step(0.02 * (k + 1))
            >>> rt.video_frame_index(), rt.video.every_n
            (2, 2)
        """
        rec = self._video_rec
        return None if rec is None else len(rec.rows)

    def set_video_label(self, key: str, value: Any) -> None:
        """Set a banner label (``skill``, ``phase``, ...); None hides it.

        Example:
            >>> import tempfile
            >>> class Rt(RunVideoMixin):
            ...     def _video_state(self):
            ...         return {}
            >>> rt = Rt(); rt.video = make_video_session(None, env={}); _ = rt.start_video(tempfile.mkdtemp())
            >>> rt.set_video_label("skill", "place(basket)"); [ln.text for ln in rt._video_rec.banner(1.0, "world")]
            ['t = 1.00 s   skill: place(basket)']
        """
        if self._video_rec is not None:
            self._video_rec.labels[key] = value

    def add_video_overlay(self, hook: Callable[[Mapping[str, Any]], list]) -> None:
        """Add an overlay hook to the current recording (``hook(ctx) -> list[str]``).

        Example:
            >>> import tempfile
            >>> class Rt(RunVideoMixin):
            ...     def _video_state(self):
            ...         return {}
            >>> rt = Rt(); rt.video = make_video_session(None, env={}); _ = rt.start_video(tempfile.mkdtemp())
            >>> rt.add_video_overlay(lambda ctx: ["lift 1.20 m"]); rt._video_rec.banner(1.0, "world")[-1].text
            'lift 1.20 m'
        """
        if self._video_rec is not None:
            self._video_rec.add_overlay_hook(hook)

    def stop_video(self, **extra: Any) -> dict | None:
        """Finish the current recording (encode mp4s, provenance); None when nothing was recording.

        Example:
            >>> class Rt(RunVideoMixin):
            ...     pass
            >>> Rt().stop_video() is None
            True

        After ``start_video`` (GPU): ``rt.stop_video(success=True)`` -> ``{"mp4": {"world": ..., "composite": ...},
        "fps": 25.0, "source": "isaac_rtx", "errors": [], ...}`` (``success`` lands in ``provenance.json``).
        """
        if self.video is None:
            return None
        n = self.video_frame_index()
        self._video_rec = None
        out = self.video.stop(extra=extra)
        em = getattr(self, "ui_events", None)
        if out is not None and em is not None:
            em.emit("video", action="stop", path=str(Path(out["provenance"]).parent) if out.get("provenance") else None, source=out.get("source"),
                    fps=out.get("fps"), frames=n, mp4=out.get("mp4"))  # fmt: skip
        return out

    def _video_set_phase(self, name: str | None) -> None:
        self._video_phase = name
        self.set_video_label("phase", name)

    def _video_step(self, time_s: float) -> None:
        if self._video_rec is not None:
            self._video_rec(None, {"time_s": time_s})

    # host hooks
    def _video_attached(self) -> str | None:
        return None

    def _video_state(self) -> dict:
        raise NotImplementedError

    def _video_follow_point(self):
        """Env-local point a ``follow`` camera tracks (the pick runtime: the grasping palm); None = do not move."""
        return None

    def _video_replica_objects(self) -> list[dict]:
        return []
