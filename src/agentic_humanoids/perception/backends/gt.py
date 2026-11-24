"""``gt`` backend: simulator object poses, no sensing (reference for errors and for debugging).

Example:
    >>> from agentic_humanoids.perception.config import PerceptionConfig
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> g = GTBackend(PerceptionConfig(config_version=1)).observe(PerceptionFrame.synthetic_example())
    >>> g.objects[0].centroid, g.objects[0].normal, g.objects[0].extents
    ([1.07, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.01, 0.1, 0.1])
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.common.errors import ErrorInfo
from agentic_humanoids.perception.backends.base import BackendBase, register_backend
from agentic_humanoids.perception.localize import TargetEstimate, object_aabb
from agentic_humanoids.perception.types import PerceptionFrame


@register_backend("gt")
class GTBackend(BackendBase):
    """Ground-truth scene graph from ``PerceptionFrame.gt_objects`` (filtered by ``query`` class).

    Extents: the object-frame box rotated into ``robot_base`` (axis-aligned size), see ``localize.object_aabb``.

    Example:
        >>> from agentic_humanoids.perception.config import PerceptionConfig
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> r = GTBackend(PerceptionConfig(config_version=1)).observe_detailed(PerceptionFrame.synthetic_example())
        >>> r.objects["button_1"]["position_w"], r.objects["button_1"]["sources"], r.errors
        ([0.99, 0.0, 1.0], {'mask': 'gt', 'depth': 'gt'}, [])
    """

    name = "gt"
    uses_camera = False

    def describe(self) -> str:
        """Tier label recorded in results.

        Example:
            >>> from agentic_humanoids.perception.config import PerceptionConfig
            >>> GTBackend(PerceptionConfig(config_version=1)).describe()
            'gt (privileged simulator state)'
        """
        return "gt (privileged simulator state)"

    def _estimate(self, frame: PerceptionFrame, query: str | None, errors: list[ErrorInfo],
                  timings: dict[str, float]) -> list[TargetEstimate]:
        R_bw = frame.robot.robot_base_w().inverse().matrix()[:3, :3]
        out = []
        for o in frame.gt_objects:
            if query and o.class_name != query:
                continue
            out.append(TargetEstimate(o.object_id, o.class_name, np.asarray(o.position_w, float),
                                      np.asarray(o.normal_w, float), o.color_name,
                                      extents=object_aabb(o.extents, o.normal_w, R_bw),
                                      sources={"mask": "gt", "depth": "gt"}))
        return out
