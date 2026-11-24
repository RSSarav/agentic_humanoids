"""Playback clock (issue 053): map 50 Hz control steps to reference time, with slow-down and end hold.

The tracker implements slow-down by *resampling* the reference (``set_reference(time_scale=...)``
-> :func:`~agentic_humanoids.tracking.reference.resample_reference` at ``fps * time_scale``), because
SONIC's motion command advances its own cursor one frame per step.  This class is the single
definition of the step -> reference-time mapping that the tracker's bookkeeping (``ref_time_s`` in
telemetry, ``ref_done``) and the tests use; a unit test asserts that clock re-timing and resampling
agree (``slow_down = 1 / time_scale``).  Pure python/numpy.

Example:
    >>> c = PlaybackClock(slow_down=2.0)
    >>> c.t_ref(50), c.frame_index(50, fps=20), c.steps_for(215, fps=20)
    (0.5, 10.0, 1070)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STEP_DT = 0.02  # 200 Hz physics x decimation 4


@dataclass
class PlaybackClock:
    """Reference-time clock.

    Attributes:
        step_dt: control period (s), 0.02 for SONIC.
        slow_down: >= 1 slows the reference (2.0 = half speed); must be > 0.
        seg_start: control step at which the current segment started.

    Example:
        >>> PlaybackClock(seg_start=100).t_ref(150)
        1.0
    """

    step_dt: float = STEP_DT
    slow_down: float = 1.0
    seg_start: int = 0

    def __post_init__(self):
        if not self.slow_down > 0:
            raise ValueError("slow_down must be > 0")

    def t_ref(self, step: int) -> float:
        """Reference time (s) at control ``step``: ``(step - seg_start) * step_dt / slow_down`` (>= 0).

        Example:
            >>> PlaybackClock(slow_down=1.5).t_ref(75)
            1.0
        """
        return max(0.0, (step - self.seg_start) * self.step_dt / self.slow_down)

    def frame_index(self, step: int, fps: float, n_frames: int | None = None) -> float:
        """Fractional source-frame index at ``step`` (clamped to the last frame = hold).

        Example:
            >>> PlaybackClock().frame_index(1000, fps=20, n_frames=215)
            214.0
        """
        f = self.t_ref(step) * fps
        if n_frames is not None:
            f = min(f, n_frames - 1)
        return float(f)

    def future_indices(self, step: int, fps: float, n_frames: int, n_future: int = 10,
                       dt_future: float = 0.1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Indices/weights of the encoder's future frames ``t, t+0.1, ...`` (clamped at the end).

        Returns ``(lo, hi, w)`` with ``frame = (1 - w) * lo + w * hi`` (linear interpolation).

        Example:
            >>> lo, hi, w = PlaybackClock().future_indices(0, fps=50, n_frames=30, n_future=4)
            >>> lo.tolist(), hi.tolist()
            ([0, 5, 10, 15], [1, 6, 11, 16])
        """
        t = self.t_ref(step) + np.arange(n_future) * dt_future
        f = np.minimum(t * fps, n_frames - 1)
        lo = np.floor(f).astype(int)
        hi = np.minimum(lo + 1, n_frames - 1)
        return lo, hi, f - lo

    def steps_for(self, n_frames: int, fps: float) -> int:
        """Control steps needed to play ``n_frames`` source frames once (last frame reached).

        Example:
            >>> PlaybackClock(slow_down=1.5).steps_for(215, fps=20)      # 214/20*1.5 s = 16.05 s
            802
        """
        return int(round((n_frames - 1) / fps * self.slow_down / self.step_dt))

    def is_finished(self, step: int, n_frames: int, fps: float) -> bool:
        """True once the last source frame has been reached.

        Example:
            >>> c = PlaybackClock(); c.is_finished(9, 11, fps=50), c.is_finished(10, 11, fps=50)
            (False, True)
        """
        return self.frame_index(step, fps) >= n_frames - 1 - 1e-9


#: the tracker re-installs the end hold this many library frames before the padded library would run out
EXTEND_MARGIN = 50
#: minimum end-hold pad (s) the tracker appends, so that the extension always fires after the real motion ended
MIN_HOLD_S = 2.0 * EXTEND_MARGIN * STEP_DT


def hold_extension_due(ref_idx: int, n_motion: int, n_frames: int, margin: int = EXTEND_MARGIN) -> bool:
    """Whether the tracker must re-install the end hold now (long waits, issue 137).

    True once the cursor is within ``margin`` frames of the end of the padded library **and** past the real motion
    (``ref_idx >= n_motion``): the end of a motion is never cut off, whatever the end-hold length.

    Example:
        >>> # 215-frame 20 Hz clip -> 536 frames at 50 Hz; a 0.5 s pad -> 561 frames: wait for the motion to end
        >>> hold_extension_due(511, 536, 561), hold_extension_due(535, 536, 561), hold_extension_due(536, 536, 561)
        (False, False, True)
        >>> hold_extension_due(1500, 536, 1536), hold_extension_due(1486, 536, 1536)    # 20 s pad: 50 frames early
        (True, True)
    """
    return ref_idx >= max(int(n_motion), int(n_frames) - int(margin))
