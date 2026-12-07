"""Score one complete trial from an independently measured digital contact patch."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal


@dataclass(frozen=True)
class SurfacePressResult:
    """Outcome and event times in seconds on the fixture clock."""

    outcome: Literal["passed", "failed", "unscored"]
    reason: str
    contact_s: float | None = None
    release_s: float | None = None


def score_surface_press(
    samples: list[tuple[float, bool]], *, dwell_s: float, release_dwell_s: float, max_gap_s: float
) -> SurfacePressResult:
    """Score one target patch from pre-action baseline through end of trial.

    Callers supply calibrated digital samples and positive protocol durations.
    Each dwell is measured between observations in an uninterrupted state.

    >>> trace = [(0, False), (1, True), (2, True), (3, False), (4, False)]
    >>> score_surface_press(trace, dwell_s=1, release_dwell_s=1, max_gap_s=1).outcome
    'passed'
    """
    if any(not isfinite(t) or t <= 0 for t in (dwell_s, release_dwell_s, max_gap_s)):
        raise ValueError("protocol durations must be finite and positive")
    if len(samples) < 2:
        return SurfacePressResult("unscored", "insufficient samples")
    previous = None
    for t, active in samples:
        if type(active) is not bool or not isfinite(t):
            return SurfacePressResult("unscored", "invalid sample")
        if previous is not None and not 0 < t - previous <= max_gap_s:
            return SurfacePressResult("unscored", "invalid sampling interval")
        previous = t
    if samples[0][1]:
        return SurfacePressResult("unscored", "missing inactive baseline")

    start = samples[0][0]
    state = False
    contact = None
    for t, active in samples:
        if active != state:
            state, start = active, t
        if active and contact is None and t - start >= dwell_s:
            contact = start
    if contact is None:
        return SurfacePressResult("failed", "no sustained contact")
    if state or samples[-1][0] - start < release_dwell_s:
        return SurfacePressResult("failed", "no sustained final release", contact)
    return SurfacePressResult("passed", "contact and release", contact, start)
