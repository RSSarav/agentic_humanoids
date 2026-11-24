"""SONIC closed-loop tracking runtime (milestone M2D).  See ``README.md`` in this directory.

Importing the package is cheap (numpy/scipy only); Isaac is launched only when a
:class:`~agentic_humanoids.tracking.sonic_tracker.SonicTracker` is constructed (sonic env + GPU).

Example:
    >>> from agentic_humanoids.tracking import TrackerConfig, GuardConfig, PlaybackClock
    >>> TrackerConfig.load().lead_in_s, GuardConfig().fall_z_m, PlaybackClock().t_ref(50)
    (0.5, 0.45, 1.0)
"""

from agentic_humanoids.tracking.clock import PlaybackClock
from agentic_humanoids.tracking.config import TrackerConfig
from agentic_humanoids.tracking.guards import GuardConfig, GuardEvent, GuardSet
from agentic_humanoids.tracking.segments import SegmentQueue
from agentic_humanoids.tracking.sonic_tracker import SonicTracker
from agentic_humanoids.tracking.telemetry import (
    Telemetry,
    compare_runs,
    load_telemetry,
    mpjpe_g,
    mpjpe_l,
    validate_file,
)

__all__ = [
    "SonicTracker", "TrackerConfig", "SegmentQueue", "GuardConfig", "GuardEvent", "GuardSet", "PlaybackClock",
    "Telemetry", "load_telemetry", "mpjpe_l", "mpjpe_g", "compare_runs", "validate_file",
]
