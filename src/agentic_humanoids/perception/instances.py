"""Multi-instance object ids for mask-based backends (P1). Pure numpy.

A learned / grounder / HSV mask source finds *instances* of a class, not scene ids. For the classes in
``learned.multi_instance_classes`` every detection (after box NMS) becomes its own object with the id
``<class>_<colour>`` (``cube_red``): the colour is read from the mask's own pixels (``perception.color.color_name``),
so the id is a perception result, not looked up in the scene. A second object of the same class and colour gets
``_2``, a third ``_3``; an instance without a readable colour gets ``<class>_<k>``. Other classes keep the single
instance id ``<class>_1`` that the button / marker pipelines use.

Example:
    >>> taken: set[str] = set()
    >>> [instance_id("cube", c, taken) for c in ("red", "blue", "red", None)]
    ['cube_red', 'cube_blue', 'cube_red_2', 'cube_1']
    >>> nms([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], [0.9, 0.8, 0.7], 0.5, 6)
    [0, 2]
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = ["instance_id", "box_iou", "nms", "is_multi_instance"]


def instance_id(class_name: str, color: str | None, taken: set[str]) -> str:
    """Next free id ``<class>_<colour>`` (``_2``, ``_3`` for repeats) or ``<class>_<k>`` without a colour; adds it to
    ``taken``.

    Example:
        >>> t = {"cube_red"}; instance_id("cube", "red", t), sorted(t)
        ('cube_red_2', ['cube_red', 'cube_red_2'])
    """
    base = f"{class_name}_{color}" if color else None
    if base is not None and base not in taken:
        taken.add(base)
        return base
    k = 2 if base is not None else 1
    while True:
        cand = f"{base}_{k}" if base is not None else f"{class_name}_{k}"
        if cand not in taken:
            taken.add(cand)
            return cand
        k += 1


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two ``[x0, y0, x1, y1]`` boxes.

    Example:
        >>> box_iou([0, 0, 10, 10], [5, 0, 15, 10])
        0.3333333333333333
    """
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def nms(boxes: Sequence[Sequence[float]], scores: Sequence[float], iou: float, max_n: int) -> list[int]:
    """Indices kept by greedy non-maximum suppression (highest score first, at most ``max_n``).

    Example:
        >>> nms([[0, 0, 4, 4], [0, 0, 4, 4]], [0.2, 0.6], 0.5, 3)
        [1]
    """
    order = [int(i) for i in np.argsort(-np.asarray(scores, float), kind="stable")]
    keep: list[int] = []
    for i in order:
        if all(box_iou(boxes[i], boxes[j]) <= iou for j in keep):
            keep.append(i)
        if len(keep) >= max_n:
            break
    return keep


def is_multi_instance(cfg, class_name: str) -> bool:
    """True when ``class_name`` is in ``learned.multi_instance_classes`` of a perception config.

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> is_multi_instance(load_perception_config(), "cube"), is_multi_instance(load_perception_config(), "button")
        (True, False)
    """
    return class_name in cfg.learned.multi_instance_classes
