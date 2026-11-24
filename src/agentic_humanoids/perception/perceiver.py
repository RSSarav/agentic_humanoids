"""Adapter to the orchestrator's ``Perceiver`` protocol (``tier: str`` + ``perceive() -> SceneGraph``, API-3).

``BackendPerceiver`` wraps any backend and a frame source: a live torso camera (``capture.live.LiveTorsoCamera``) or saved
captures (``frames_from_dir``, replay). ``last_result`` keeps the full ``PerceptionResult`` (world-frame targets for
re-grounding, typed errors).

Example:
    >>> import os, tempfile
    >>> from agentic_humanoids.perception.config import load_perception_config
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> d = tempfile.mkdtemp(); PerceptionFrame.synthetic_example().save(os.path.join(d, "f000.npz"))
    >>> p = BackendPerceiver.from_config(load_perception_config(["localize.min_pixels=10"]), frames_from_dir(d))
    >>> p.tier, p.perceive().ids()
    ('oracle (renderer segmentation ids mask + simulator depth)', ['button_1'])
"""

from __future__ import annotations

import glob
import os
from collections.abc import Callable

from agentic_humanoids.perception.backends import BackendBase, PerceptionResult, make_backend
from agentic_humanoids.perception.config import PerceptionConfig
from agentic_humanoids.perception.types import PerceptionFrame
from agentic_humanoids.schemas.scene import SceneGraph


def frames_from_dir(path: str) -> Callable[[], PerceptionFrame]:
    """Frame source replaying ``*.npz`` captures in name order (cycles at the end).

    Example:
        >>> import tempfile
        >>> d = tempfile.mkdtemp(); PerceptionFrame.synthetic_example().save(os.path.join(d, "a.npz"))
        >>> frames_from_dir(d)().frame_id
        'syn000'
    """
    paths = sorted(glob.glob(os.path.join(path, "*.npz")))
    if not paths:
        raise FileNotFoundError(f"no frames in {path}")
    state = {"i": 0}

    def nxt() -> PerceptionFrame:
        p = paths[state["i"] % len(paths)]
        state["i"] += 1
        return PerceptionFrame.load(p)

    return nxt


class BackendPerceiver:
    """Orchestrator perceiver over a backend + frame source.

    Args:
        backend: any registered backend.
        frame_source: ``() -> PerceptionFrame`` (live camera grab or replay).
        query: optional class filter (``"button"``).

    ``tier`` is ``backend.describe()``: built from the actual mask/depth sources, so a reconfigured ``hybrid`` is
    labelled by what it really uses.

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> cfg = load_perception_config(["backend=hybrid", "hybrid.mask_source=oracle", "hybrid.depth_source=mono"])
        >>> BackendPerceiver(make_backend(cfg), lambda: PerceptionFrame.synthetic_example()).tier
        'hybrid (renderer segmentation ids mask + monocular metric depth)'
    """

    def __init__(self, backend: BackendBase, frame_source: Callable[[], PerceptionFrame], query: str | None = None):
        self.backend, self.frame_source, self.query = backend, frame_source, query
        self.tier = backend.describe()
        self.last_result: PerceptionResult | None = None

    @classmethod
    def from_config(cls, cfg: PerceptionConfig, frame_source: Callable[[], PerceptionFrame],
                    query: str | None = None) -> BackendPerceiver:
        """Backend from ``cfg.backend`` (raises ``INVALID_REQUEST`` for ``pelvis_source=perceived``).

        Example:
            >>> from agentic_humanoids.perception.config import load_perception_config
            >>> BackendPerceiver.from_config(load_perception_config(["backend=gt"]), PerceptionFrame.synthetic_example).tier
            'gt (privileged simulator state)'
        """
        return cls(make_backend(cfg), frame_source, query)

    def perceive(self) -> SceneGraph:
        """Grab a frame, run the backend, return the scene graph (``robot_base``); keeps ``last_result``.

        Example:
            >>> from agentic_humanoids.perception.config import load_perception_config
            >>> p = BackendPerceiver.from_config(load_perception_config(["backend=gt"]), PerceptionFrame.synthetic_example)
            >>> p.perceive().get("button_1").centroid, p.last_result.objects["button_1"]["position_w"]
            ([1.07, 0.0, 1.0], [0.99, 0.0, 1.0])
        """
        self.last_result = self.backend.observe_detailed(self.frame_source(), self.query)
        return self.last_result.scene_graph
