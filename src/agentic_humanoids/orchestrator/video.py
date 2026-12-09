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

Example (CPU, a runtime without a session records nothing):
    >>> class Rt(RunVideoMixin):
    ...     pass
    >>> rt = Rt(); rt.start_video("runs/x/video") is None, rt.stop_video()
    (True, None)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

__all__ = ["RunVideoMixin", "make_video_session"]


def make_video_session(scene_kind: str | None, record: bool | None = None, overrides: list[str] | None = None,
                       gate_ok: bool = True, closeup: bool | None = None, env: Mapping[str, str] | None = None) -> Any:
    """``VideoSession`` for a runtime: preset from ``video.scene_presets[scene_kind]``.

    Args:
        scene_kind: e.g. the pick task's ``scene`` (``table``, ``ball_basket``) or ``button``; None = default camera.
        record: None = ``video.record.enabled``; False = off. overrides: ``configs/ui.yaml`` overrides.
        gate_ok: False when another RTX sensor (perception's torso camera) needs every step rendered.
        closeup: include the close-up camera (None = ``video.record.closeup``).
        env: environment for the RTX check (default ``os.environ``).

    Example:
        >>> s = make_video_session("ball_basket", env={})
        >>> s.preset, sorted(s.cams), s.source
        ('tabletop', ['closeup', 'world'], 'mujoco_egl')
        >>> make_video_session("ball_basket", record=False).source
        'off'
    """
    from agentic_humanoids.sim.cameras import VideoSession, load_video_config

    vc = load_video_config(overrides=overrides or [])
    preset = vc.scene_presets.get(scene_kind) if scene_kind else None
    return VideoSession(vc, preset=preset, closeup=closeup, record=record, env=env, gate_ok=gate_ok)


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
        """Start recording one run into ``out_dir`` (usually ``<run>/video``); returns the recorder or None (off)."""
        if self.video is None:
            return None
        from agentic_humanoids.sim.cameras import attachment_hook

        rec = self.video.start(out_dir, state_fn=self._video_state, replica_objects=self._video_replica_objects(),
                               labels={"skill": None, "phase": self._video_phase, **labels})
        if rec is not None:
            rec.add_overlay_hook(attachment_hook(self._video_attached))
        self._video_rec = rec
        return rec

    def set_video_label(self, key: str, value: Any) -> None:
        """Set a banner label (``skill``, ``phase``, ...); None hides it."""
        if self._video_rec is not None:
            self._video_rec.labels[key] = value

    def add_video_overlay(self, hook: Callable[[Mapping[str, Any]], list]) -> None:
        """Add an overlay hook to the current recording (``hook(ctx) -> list[str]``)."""
        if self._video_rec is not None:
            self._video_rec.add_overlay_hook(hook)

    def stop_video(self, **extra: Any) -> dict | None:
        """Finish the current recording (encode mp4s, provenance); None when nothing was recording."""
        if self.video is None:
            return None
        self._video_rec = None
        return self.video.stop(extra=extra)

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

    def _video_replica_objects(self) -> list[dict]:
        return []
