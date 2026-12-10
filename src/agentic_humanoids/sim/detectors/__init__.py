"""Task success detectors from simulator state (ADR-12): pick (086), basket (087), container rest (place-fix), sort (M5), kick (067.1), seated (067.2), squat (161), punch (160).

Every detector has ``reset()``, ``update(...)`` (one call per 50 Hz control step) and ``result() -> dict`` with
its thresholds echoed, mirroring the button detector (085, ``agentic_humanoids.sim.detector``).
Thresholds: ``configs/sim/detectors.yaml`` (:class:`DetectorsConfig`). Pure numpy; any env.

Example:
    >>> from agentic_humanoids.sim.detectors import DetectorsConfig, PickDetector, BasketDetector
    >>> cfg = DetectorsConfig.from_yaml()
    >>> PickDetector(cfg.pick, dt_s=cfg.dt_s).result()["success"]
    False
"""

from .basket import BasketDetector, BasketState
from .config import (
    BasketDetectorConfig,
    ContainerDetectorConfig,
    DetectorsConfig,
    KickDetectorConfig,
    PickDetectorConfig,
    PunchDetectorConfig,
    SitDetectorConfig,
    SortDetectorConfig,
    SquatDetectorConfig,
)
from .container import ContainerRestDetector, ContainerState
from .kick_sit import KickDetector, SeatedDetector
from .pick import PickDetector, PickState
from .punch import PunchDetector
from .sort import SORT_STATUSES, SortDetector
from .squat import SquatDetector

__all__ = ["BasketDetector", "BasketState", "BasketDetectorConfig", "ContainerRestDetector", "ContainerState",
           "ContainerDetectorConfig", "DetectorsConfig", "KickDetector",
           "KickDetectorConfig", "PickDetector", "PickDetectorConfig", "PickState", "SeatedDetector",
           "SitDetectorConfig", "SortDetector", "SortDetectorConfig", "SORT_STATUSES", "SquatDetector", "SquatDetectorConfig", "PunchDetector", "PunchDetectorConfig"]
