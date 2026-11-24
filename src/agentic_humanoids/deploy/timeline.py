"""The reference a robot should track, as frames on one running index (numpy only).

SONIC's deployment binary identifies streamed frames by a global ``frame_index`` and plays them at 50 Hz on its
own clock. :class:`ReferenceTimeline` keeps the frames for those indices: a motion is spliced in at an index,
everything after its last frame holds that last pose, and :meth:`ReferenceTimeline.window` cuts the stream
protocol v1 fields for any range.

Joint order here is MuJoCo/SDK (as everywhere in this project); the window is in Isaac Lab order because the
protocol asks for it.

Example:
    >>> import numpy as np
    >>> tl = ReferenceTimeline(np.zeros(29), [1.0, 0, 0, 0])      # hold one pose from index 0
    >>> ramp = np.zeros((3, 29)); ramp[:, 3] = [0.1, 0.2, 0.3]    # left knee
    >>> tl.splice(5, ramp, np.tile([1.0, 0, 0, 0], (3, 1)))
    >>> tl.first, tl.last
    (0, 7)
    >>> w = tl.window(4, 6)
    >>> w["frame_index"].tolist()
    [4, 5, 6, 7, 8, 9]
    >>> w["joint_pos"][:, 9].astype(float).round(2).tolist()      # left knee is index 9 in Isaac Lab order
    [0.0, 0.1, 0.2, 0.3, 0.3, 0.3]
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.schemas.g1 import mj_to_il

__all__ = ["STREAM_FPS", "ReferenceTimeline"]

#: Rate at which the deployment binary plays streamed frames (its control loop, ``control_dt_ = 0.02``).
STREAM_FPS = 50.0

_QUAT_NORM_TOL = 1e-3


def _frames(q, root_quat) -> tuple[np.ndarray, np.ndarray]:
    q = np.atleast_2d(np.asarray(q, dtype=np.float64))
    quat = np.atleast_2d(np.asarray(root_quat, dtype=np.float64))
    if q.ndim != 2 or q.shape[1] != 29 or len(q) == 0:
        raise ValueError(f"q must be (N, 29) with N >= 1, got {q.shape}")
    if quat.shape != (len(q), 4):
        raise ValueError(f"root_quat must be ({len(q)}, 4), got {quat.shape}")
    if not (np.isfinite(q).all() and np.isfinite(quat).all()):
        raise ValueError("q and root_quat must be finite")
    if np.abs(np.linalg.norm(quat, axis=1) - 1.0).max() > _QUAT_NORM_TOL:
        raise ValueError("root_quat rows must be unit quaternions (wxyz)")
    return q, quat


class ReferenceTimeline:
    """Reference frames indexed by SONIC's global frame index; the last pose holds for every later index.

    Not thread-safe: :class:`~agentic_humanoids.deploy.publisher.ReferencePublisher` serialises access.

    Args:
        q: (29,) or (N, 29) joint angles, MuJoCo order, rad.
        root_quat: (4,) or (N, 4) pelvis orientation, wxyz.
        start: frame index of the first frame.

    Example:
        >>> import numpy as np
        >>> tl = ReferenceTimeline(np.zeros((4, 29)), np.tile([1.0, 0, 0, 0], (4, 1)), start=100)
        >>> tl.first, tl.last
        (100, 103)
    """

    def __init__(self, q, root_quat, start: int = 0):
        self._q, self._quat = _frames(q, root_quat)
        self._first = int(start)

    @property
    def first(self) -> int:
        """Oldest frame index still stored.

        Example:
            >>> import numpy as np
            >>> ReferenceTimeline(np.zeros(29), [1.0, 0, 0, 0], start=7).first
            7
        """
        return self._first

    @property
    def last(self) -> int:
        """Index of the last stored frame; later indices hold its pose.

        Example:
            >>> import numpy as np
            >>> ReferenceTimeline(np.zeros((3, 29)), np.tile([1.0, 0, 0, 0], (3, 1))).last
            2
        """
        return self._first + len(self._q) - 1

    def splice(self, at: int, q, root_quat) -> None:
        """Put a motion at frame ``at``. Frames from ``at`` on are replaced; a gap before ``at`` holds.

        Raises:
            ValueError: bad shapes, or ``at`` is at or before :attr:`first` (that frame has been dropped or is the
                only anchor left).

        Example:
            >>> import numpy as np
            >>> tl = ReferenceTimeline(np.zeros((10, 29)), np.tile([1.0, 0, 0, 0], (10, 1)))
            >>> tl.splice(4, np.ones((2, 29)), np.tile([1.0, 0, 0, 0], (2, 1)))   # replaces 4..9 with two frames
            >>> tl.last, float(tl.window(3, 3)["joint_pos"][:, 0] @ [1, 10, 100])
            (5, 110.0)
        """
        q, quat = _frames(q, root_quat)
        at = int(at)
        if at <= self._first:
            raise ValueError(f"cannot splice at {at}: frames up to {self._first} are fixed")
        keep = min(at - self._first, len(self._q))
        pad = at - self._first - keep
        self._q = np.concatenate([self._q[:keep], np.repeat(self._q[keep - 1 : keep], pad, 0), q])
        self._quat = np.concatenate(
            [self._quat[:keep], np.repeat(self._quat[keep - 1 : keep], pad, 0), quat]
        )

    def drop_before(self, index: int) -> None:
        """Forget frames older than ``index`` (at least one frame is always kept).

        Example:
            >>> import numpy as np
            >>> tl = ReferenceTimeline(np.zeros((10, 29)), np.tile([1.0, 0, 0, 0], (10, 1)))
            >>> tl.drop_before(6); (tl.first, tl.last)
            (6, 9)
            >>> tl.drop_before(50); (tl.first, tl.last)
            (9, 9)
        """
        n = min(max(int(index) - self._first, 0), len(self._q) - 1)
        self._q, self._quat, self._first = self._q[n:], self._quat[n:], self._first + n

    def window(self, start: int, count: int) -> dict[str, np.ndarray]:
        """Stream protocol v1 fields for frames ``start .. start + count - 1``.

        ``joint_vel`` is the forward difference of the positions in this timeline, ``(q[i+1] - q[i]) * 50``: the
        scheme SONIC's own motion loader uses, taken across splices and zero while holding.

        Returns:
            ``joint_pos`` and ``joint_vel`` (count, 29) float32 in Isaac Lab order, ``body_quat`` (count, 4)
            float32 wxyz, ``frame_index`` (count,) int64, in that order.

        Raises:
            ValueError: ``start`` is older than :attr:`first`, or ``count < 1``.

        Example:
            >>> import numpy as np
            >>> q = np.zeros((3, 29)); q[:, 0] = [0.0, 0.01, 0.03]                # left hip pitch
            >>> w = ReferenceTimeline(q, np.tile([1.0, 0, 0, 0], (3, 1))).window(0, 4)
            >>> list(w), w["joint_pos"].dtype, w["frame_index"].dtype
            (['joint_pos', 'joint_vel', 'body_quat', 'frame_index'], dtype('float32'), dtype('int64'))
            >>> w["joint_vel"][:, 0].round(3).tolist()
            [0.5, 1.0, 0.0, 0.0]
        """
        start, count = int(start), int(count)
        if count < 1:
            raise ValueError("count must be >= 1")
        if start < self._first:
            raise ValueError(f"frame {start} was dropped (oldest is {self._first})")
        idx = np.arange(start, start + count + 1) - self._first
        q = self._q[np.minimum(idx, len(self._q) - 1)]
        return {
            "joint_pos": mj_to_il(q[:-1]).astype(np.float32),
            "joint_vel": mj_to_il(np.diff(q, axis=0) * STREAM_FPS).astype(np.float32),
            "body_quat": self._quat[np.minimum(idx[:-1], len(self._quat) - 1)].astype(np.float32),
            "frame_index": np.arange(start, start + count, dtype=np.int64),
        }
