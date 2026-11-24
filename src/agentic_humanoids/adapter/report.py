"""Structured validation report shared by the kinematic (043) and contact (044) validators.

Example:
    >>> r = ValidationReport()
    >>> r.add(Issue("JOINT_LIMIT", "error", "elbow over limit", joints=["right_elbow_joint"], count=3, max_value=0.2))
    >>> r.passed, [i.code for i in r.errors], r.to_dict()["passed"]
    (False, ['JOINT_LIMIT'], False)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = ["Issue", "ValidationReport", "CODES"]

#: Every code emitted by the adapter validators (043 + 044) with its meaning.
CODES = {
    "NAN_INF": "NaN or Inf in q / root_pos / root_quat",
    "SHAPE": "array shapes inconsistent (T mismatch, wrong joint count)",
    "JOINT_LIMIT": "joint angle outside the MJCF (or URDF) limits",
    "JOINT_VEL": "joint speed above the per-joint velocity limit (error) / 0.8x limit (warning)",
    "JOINT_ACC": "joint acceleration above the advisory level (warning only)",
    "ROOT_SPEED": "root linear or angular speed above the limit",
    "JUMP": "single-frame discontinuity: |dq|*fps above jump_speed_factor x velocity limit",
    "QUAT_FLIP": "root quaternion sign flip between consecutive frames (q and -q)",
    "DURATION": "motion shorter / longer than the allowed duration",
    "PENETRATION": "foot sole below the floor",
    "SKATE": "foot slides horizontally during a contact segment",
    "STAND_DRIFT": "a foot drifts horizontally over a clip that should keep it planted",
    "TARGET_MISMATCH": "importer: FK-recomputed target differs from the pickle's tag by more than the task tolerance",
    "WAIST_NONZERO": "strict 27+zeros contract: waist roll/pitch (MuJoCo idx 13, 14) above strict.waist_tol_rad "
    "(error; warning on measured-state blend frames)",
}


@dataclass
class Issue:
    """One finding: ``code``, ``severity`` ('error'|'warning'), message and where/how bad.

    Example:
        >>> Issue("DURATION", "warning", "short", value=1.0).to_dict()["code"]
        'DURATION'
    """

    code: str
    severity: str
    message: str
    joints: list[str] = field(default_factory=list)
    frames: list[int] = field(default_factory=list)  # first few offending frames
    count: int = 0  # number of offending (frame, joint) samples
    max_value: float | None = None  # worst magnitude (units depend on the code)
    value: float | None = None
    limit: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dict.

        Example:
            >>> Issue("SKATE", "warning", "slide", max_value=0.07).to_dict()["max_value"]
            0.07
        """
        return asdict(self)


@dataclass
class ValidationReport:
    """``passed`` is True iff there are no errors. ``stats`` holds measurements; ``repairs`` logged fixes;
    ``mapping`` the strict 27+zeros mapping report (:func:`agentic_humanoids.adapter.strict.mapping_report`).

    Example:
        >>> r = ValidationReport(); r.stats["duration_s"] = 10.7; r.passed
        True
    """

    errors: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)
    repairs: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    mapping: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """True iff no error-severity issue was recorded.

        Example:
            >>> ValidationReport().passed
            True
        """
        return not self.errors

    def add(self, issue: Issue) -> None:
        """Append an issue to ``errors`` or ``warnings`` by severity.

        Example:
            >>> r = ValidationReport(); r.add(Issue("DURATION", "warning", "short")); (len(r.errors), len(r.warnings))
            (0, 1)
        """
        (self.errors if issue.severity == "error" else self.warnings).append(issue)

    def extend(self, issues) -> None:
        """Add many issues.

        Example:
            >>> r = ValidationReport(); r.extend([Issue("SHAPE", "error", "x")]); r.passed
            False
        """
        for i in issues:
            self.add(i)

    def codes(self, severity: str | None = None) -> set[str]:
        """Set of distinct codes (optionally only 'error' or 'warning').

        Example:
            >>> r = ValidationReport(); r.add(Issue("SHAPE", "error", "x")); r.codes("error"), r.codes("warning")
            ({'SHAPE'}, set())
        """
        pool = {"error": self.errors, "warning": self.warnings, None: self.errors + self.warnings}
        return {i.code for i in pool[severity]}

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form (stored in ``CanonicalMotion.validation``).

        Example:
            >>> sorted(ValidationReport().to_dict())
            ['errors', 'mapping', 'passed', 'repairs', 'stats', 'warnings']
        """
        return {
            "passed": self.passed,
            "errors": [i.to_dict() for i in self.errors],
            "warnings": [i.to_dict() for i in self.warnings],
            "repairs": self.repairs,
            "stats": self.stats,
            "mapping": self.mapping,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ValidationReport:
        """Inverse of :meth:`to_dict`.

        Example:
            >>> r = ValidationReport(); r.add(Issue("SHAPE", "error", "x"))
            >>> ValidationReport.from_dict(r.to_dict()).codes()
            {'SHAPE'}
        """
        return cls(
            errors=[Issue(**i) for i in d.get("errors", [])],
            warnings=[Issue(**i) for i in d.get("warnings", [])],
            repairs=list(d.get("repairs", [])),
            stats=dict(d.get("stats", {})),
            mapping=dict(d.get("mapping", {})),
        )
