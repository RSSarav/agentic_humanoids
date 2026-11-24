"""Foot/contact consistency (issue 044): sole height, penetration, skate, double support, stand drift.

DC pickles carry no contact labels, so contacts are **inferred kinematically** on flat ground (z = 0):
a foot is in contact at frame t if its lowest sole point is below ``height_contact_m`` (0.02 m) and its
centre moves slower than ``speed_contact_m_s`` (0.2 m/s). Sole points come from the numpy FK
(:func:`agentic_humanoids.adapter.fk.foot_sole_points`: four spheres per foot, radius 0.005 m).

Metrics (:class:`ContactStats`): per-foot min sole z; ``penetration_m = max(0, -min z)``; ``skate_m`` =
horizontal path length of the foot centre during each contiguous contact segment; ``double_support_ratio``;
``stand_drift_m`` = max horizontal displacement of each foot over the clip (only an error when the clip is
a stand variant, i.e. ``provenance["variant"] == "stand"``).

Codes: PENETRATION (warn > 5 mm, error > 20 mm), SKATE (warn > 50 mm, error > 150 mm per segment),
STAND_DRIFT (error > 30 mm). Thresholds: ``configs/adapter/adapter.yaml`` ``contact:``.

Example:
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> m = CanonicalMotion.standing(40, pelvis_height_m=0.7919)       # grounded standing
    >>> stats, issues = check_contact(m)
    >>> round(stats["penetration_m"], 4), stats["double_support_ratio"], issues
    (0.0, 1.0, [])
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from agentic_humanoids.adapter import g1_kinematics as K
from agentic_humanoids.adapter.config import AdapterConfig, load_adapter_config
from agentic_humanoids.adapter.fk import foot_sole_points
from agentic_humanoids.adapter.report import Issue
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["ContactStats", "contact_stats", "check_contact", "contact_labels"]


@dataclass
class ContactStats:
    """Contact statistics of one motion (all lengths in metres).

    Example:
        >>> ContactStats(0.0, {"left": 0.0, "right": 0.0}, 0.0, [], 0.0, 1.0, {"left": 0.0, "right": 0.0}, 1.0
        ...              ).to_dict()["double_support_ratio"]
        1.0
    """

    penetration_m: float
    per_foot_min_z: dict[str, float]
    max_skate_m: float
    skate_m: list[float]
    stand_drift_max_m: float
    double_support_ratio: float
    stand_drift_m: dict[str, float]
    contact_ratio: float

    def to_dict(self) -> dict:
        """JSON-friendly dict.

        Example:
            >>> contact_stats(CanonicalMotion.standing(10, pelvis_height_m=0.7919)).to_dict()["contact_ratio"]
            1.0
        """
        return asdict(self)


def _segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True runs of a bool array as ``[(start, end))``."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist(), strict=True))


def contact_labels(
    motion: CanonicalMotion, cfg: AdapterConfig | None = None
) -> dict[str, np.ndarray]:
    """Per-foot boolean contact labels ``{'left': (T,), 'right': (T,)}`` (height and speed thresholds).

    Example:
        >>> lab = contact_labels(CanonicalMotion.standing(10, pelvis_height_m=0.7919))
        >>> bool(lab["left"].all() and lab["right"].all())
        True
    """
    cfg = cfg or load_adapter_config()
    c = cfg.contact
    pts = foot_sole_points(motion.q, motion.root_pos, motion.root_quat)
    out = {}
    for s in ("left", "right"):
        rad = K.FOOT_SPHERES[f"{s}_ankle_roll_link"][1]
        z = pts[s][..., 2].min(axis=1) - rad
        cen = pts[s].mean(axis=1)
        sp = np.zeros(len(z))
        if len(z) > 1:
            sp[1:] = np.linalg.norm(np.diff(cen, axis=0), axis=1) * motion.fps
            sp[0] = sp[1]
        out[s] = (z < c.height_contact_m) & (sp < c.speed_contact_m_s)
    return out


def contact_stats(motion: CanonicalMotion, cfg: AdapterConfig | None = None) -> ContactStats:
    """Compute :class:`ContactStats` for a (grounded) motion.

    Example:
        >>> s = contact_stats(CanonicalMotion.standing(30, pelvis_height_m=0.7919))
        >>> s.max_skate_m, s.stand_drift_max_m
        (0.0, 0.0)
    """
    cfg = cfg or load_adapter_config()
    pts = foot_sole_points(motion.q, motion.root_pos, motion.root_quat)
    lab = contact_labels(motion, cfg)
    min_z, skate, drift = {}, [], {}
    for s in ("left", "right"):
        rad = K.FOOT_SPHERES[f"{s}_ankle_roll_link"][1]
        min_z[s] = float((pts[s][..., 2].min(axis=1) - rad).min())
        cen = pts[s].mean(axis=1)[:, :2]
        for a, b in _segments(lab[s]):
            seg = cen[a:b]
            skate.append(
                float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()) if len(seg) > 1 else 0.0
            )
        drift[s] = float(np.linalg.norm(cen - cen[0], axis=1).max())
    both = lab["left"] & lab["right"]
    return ContactStats(
        penetration_m=float(max(0.0, -min(min_z.values()))),
        per_foot_min_z=min_z,
        max_skate_m=float(max(skate, default=0.0)),
        skate_m=skate,
        stand_drift_max_m=float(max(drift.values())),
        double_support_ratio=float(both.mean()),
        stand_drift_m=drift,
        contact_ratio=float(np.mean([lab["left"].mean(), lab["right"].mean()])),
    )


def check_contact(
    motion: CanonicalMotion, cfg: AdapterConfig | None = None
) -> tuple[dict, list[Issue]]:
    """Stats + issues (PENETRATION, SKATE, STAND_DRIFT) merged into the 043 report by ``validate(contact=True)``.

    Example:
        >>> m = CanonicalMotion.standing(30, pelvis_height_m=0.7919 - 0.035)       # un-regrounded
        >>> stats, issues = check_contact(m)
        >>> [i.code for i in issues], round(stats["penetration_m"], 3)
        (['PENETRATION'], 0.035)
    """
    cfg = cfg or load_adapter_config()
    c = cfg.contact
    st = contact_stats(motion, cfg)
    issues: list[Issue] = []
    if st.penetration_m > c.penetration_err_m:
        issues.append(Issue("PENETRATION", "error", "foot below the floor", max_value=st.penetration_m, limit=c.penetration_err_m))  # fmt: skip
    elif st.penetration_m > c.penetration_warn_m:
        issues.append(Issue("PENETRATION", "warning", "foot slightly below the floor", max_value=st.penetration_m, limit=c.penetration_warn_m))  # fmt: skip
    if st.max_skate_m > c.skate_err_m:
        issues.append(Issue("SKATE", "error", "foot slides during contact", max_value=st.max_skate_m, limit=c.skate_err_m))  # fmt: skip
    elif st.max_skate_m > c.skate_warn_m:
        issues.append(Issue("SKATE", "warning", "foot slides during contact", max_value=st.max_skate_m, limit=c.skate_warn_m))  # fmt: skip
    if motion.provenance.get("variant") == "stand" and st.stand_drift_max_m > c.stand_drift_err_m:
        issues.append(Issue("STAND_DRIFT", "error", "foot drifts in a stand variant", max_value=st.stand_drift_max_m, limit=c.stand_drift_err_m))  # fmt: skip
    return st.to_dict(), issues
