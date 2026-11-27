"""Pure per-run pick numbers computed from recorder / telemetry arrays (also usable on saved ``telemetry.npz`` files).

:func:`grasp_point_errors` is the palm-to-grasp-point distance at the grasp moment: at the attach step when the object
was attached, else the closest the palm came to the planned grasp point while the grasp window was open (before any
attach); plus the same distance at the step the window opened (the stroke end, i.e. the actual contact step after any
servo hot-swaps). **Attachment grasp**: the simulator attaches when the palm point is within 4 cm of the object's
SURFACE; the grasp point sits ~2 cm from it, so a palm within ~2 cm of the grasp point attaches in every direction.

Example:
    >>> import numpy as np
    >>> palm = np.array([[0.0, 0, 0], [0.05, 0, 0], [0.02, 0, 0], [0.01, 0, 0]])
    >>> grasp_point_errors(palm, np.array([0, 1, 1, 1]), np.array([-1, -1, -1, 0]), 0, np.zeros(3))
    {'palm_grasp_mm_at_window_open': 50.0, 'palm_grasp_mm_at_grasp': 10.0, 'grasp_moment': 'attach', 'grasp_index': 3}
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["grasp_point_errors", "wilson_row"]


def grasp_point_errors(palm, window, attached, obj_index: int, grasp_w) -> dict[str, Any]:
    """Palm-to-grasp-point distances (mm) for one pick segment.

    Args:
        palm: (N, 3) world palm point of the grasping hand per step. window: (N,) grasp window open flags.
        attached: (N,) index of the attached object per step (-1 = none). obj_index: index of the pick target.
        grasp_w: (3,) planned grasp point (world).

    Example:
        >>> import numpy as np
        >>> grasp_point_errors(np.zeros((3, 3)) + [0.03, 0, 0], np.array([0, 1, 1]), np.full(3, -1), 0, np.zeros(3))["grasp_moment"]
        'closest'
    """
    p = np.asarray(palm, dtype=np.float64).reshape(-1, 3)
    win = np.asarray(window).astype(bool)
    att = np.asarray(attached)
    g = np.asarray(grasp_w, dtype=np.float64)
    out: dict[str, Any] = {"palm_grasp_mm_at_window_open": None, "palm_grasp_mm_at_grasp": None, "grasp_moment": None, "grasp_index": None}
    if not win.any():
        return out
    d = np.linalg.norm(p - g, axis=1)
    i_open = int(np.argmax(win))
    out["palm_grasp_mm_at_window_open"] = round(1000 * float(d[i_open]), 1)
    hit = np.where(att == int(obj_index))[0]
    if len(hit):
        i = int(hit[0])
        out |= {"palm_grasp_mm_at_grasp": round(1000 * float(d[i]), 1), "grasp_moment": "attach", "grasp_index": i}
        return out
    idx = np.where(win)[0]
    i = int(idx[np.argmin(d[idx])])
    out |= {"palm_grasp_mm_at_grasp": round(1000 * float(d[i]), 1), "grasp_moment": "closest", "grasp_index": i}
    return out


def wilson_row(k: int, n: int) -> str:
    """``k/n (rate, Wilson 95% [lo, hi])`` text for result tables.

    Example:
        >>> wilson_row(3, 9)
        '3/9 (0.33, Wilson 95% [0.12, 0.65])'
    """
    from agentic_humanoids.orchestrator.metrics import wilson_ci

    lo, hi = wilson_ci(k, n)
    return f"{k}/{n} ({k / max(n, 1):.2f}, Wilson 95% [{lo:.2f}, {hi:.2f}])"
