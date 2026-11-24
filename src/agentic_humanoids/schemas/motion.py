"""CanonicalMotion v1 (``cm/1``) and its ``.npz`` I/O (issue 008, ADR-05).

The single trajectory format exchanged between generation, adapter, tracking, eval and render. Data crosses
Python environments **only** as this ``.npz`` (+ embedded JSON metadata); never pickle jax/torch objects.

Conventions (all enforced/documented here):

* ``joint_names``: the 29 G1 joints in MuJoCo/SDK order (:data:`agentic_humanoids.schemas.g1.G1_JOINT_NAMES`).
* ``q`` (T, 29) float32, radians, **absolute** (not relative to a default pose).
* ``root_pos`` (T, 3) float32, metres, ``world`` frame (z-up, x-forward), **foot-sole-at-z=0**: with the robot
  standing on flat ground the lowest foot-sole point is at ``z = 0`` (so ``root_pos[:, 2]`` is the pelvis
  height above the ground, about 0.79 m standing). SONIC's +0.035 m ``fix_height`` is applied once, at the
  SONIC exporter (issue 132), not here.
* ``root_quat`` (T, 4) float32, **wxyz**, world frame, unit norm.
* ``fps``: native frame rate (20 for DreamControl). Resampling is an explicit adapter step.
* ``phases``: ``[Phase(name, start, end)]`` with frame indices ``[start, end)``; names in :data:`PHASE_NAMES`;
  sorted and non-overlapping (gaps allowed).
* ``target``: dict with optional keys ``world`` (xyz), ``pelvis`` (xyz in the pelvis frame at request time),
  ``frame_pose_world`` ({"pos": xyz, "quat_wxyz": wxyz} of the request frame in world).

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.schemas.motion import CanonicalMotion, Phase
    >>> m = CanonicalMotion.standing(num_frames=10, fps=20.0)
    >>> m.num_frames, m.q.shape, m.root_quat[0].tolist()
    (10, (10, 29), [1.0, 0.0, 0.0, 0.0])
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.common.errors import AHError, ErrorCode, make_error
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES, NUM_JOINTS

__all__ = [
    "SCHEMA_VERSION",
    "PHASE_NAMES",
    "Phase",
    "CanonicalMotion",
    "MotionValidationError",
    "save_npz",
    "load_npz",
]

SCHEMA_VERSION = "cm/1"
PHASE_NAMES = ("hold", "blend", "approach", "reach", "contact", "retract", "idle")
_QUAT_RENORM_TOL = 1e-3
_META_KEY = "meta_json"


class MotionValidationError(AHError):
    """A CanonicalMotion invariant was violated (``ErrorCode.INVALID_REQUEST``).

    Example:
        >>> try:
        ...     CanonicalMotion(q=np.zeros((3, 28)), root_pos=np.zeros((3, 3)),
        ...                     root_quat=np.tile([1.0, 0, 0, 0], (3, 1)), fps=20.0)
        ... except MotionValidationError as e:
        ...     e.code.value
        'INVALID_REQUEST'
    """

    def __init__(self, message: str, **detail: Any):
        super().__init__(
            make_error(ErrorCode.INVALID_REQUEST, message, stage="adapter", detail=detail)
        )


@dataclass(frozen=True)
class Phase:
    """A labelled frame interval ``[start, end)`` of a motion.

    Example:
        >>> Phase("reach", 20, 60).to_json()
        ['reach', 20, 60]
    """

    name: str
    start: int
    end: int

    def to_json(self) -> list:
        """``[name, start, end]`` JSON form."""
        return [self.name, int(self.start), int(self.end)]


@dataclass
class CanonicalMotion:
    """Canonical whole-body motion (see module docstring for every convention).

    Validates on construction: shapes, finiteness, joint order, unit quaternions (renormalised if within
    1e-3, else error), phase labels/monotonicity, ``contact_frame`` range, ``fps > 0``.

    Example:
        >>> m = CanonicalMotion.standing(num_frames=5, fps=20.0)
        >>> m.duration_s
        0.25
        >>> m.phases = [Phase("hold", 0, 3)]; m.validate(); "ok"
        'ok'
    """

    q: np.ndarray
    root_pos: np.ndarray
    root_quat: np.ndarray
    fps: float
    joint_names: tuple[str, ...] = G1_JOINT_NAMES
    phases: list[Phase] = field(default_factory=list)
    contact_frame: int | None = None
    end_effector: str | None = None
    ee_tip_offset_m: tuple[float, float, float] | None = None
    target: dict[str, Any] = field(default_factory=dict)
    frame_id: str = "world"
    provenance: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.q = np.ascontiguousarray(self.q, dtype=np.float32)
        self.root_pos = np.ascontiguousarray(self.root_pos, dtype=np.float32)
        self.root_quat = np.ascontiguousarray(self.root_quat, dtype=np.float32)
        self.joint_names = tuple(str(n) for n in self.joint_names)
        self.fps = float(self.fps)
        self.phases = [p if isinstance(p, Phase) else Phase(*p) for p in self.phases]
        self.validate()

    # -- properties -----------------------------------------------------------------------------
    @property
    def num_frames(self) -> int:
        """Number of frames T."""
        return int(self.q.shape[0])

    @property
    def duration_s(self) -> float:
        """Duration in seconds, ``T / fps``."""
        return self.num_frames / self.fps

    @property
    def target_world(self) -> np.ndarray | None:
        """``target['world']`` as an array, or None."""
        t = self.target.get("world")
        return None if t is None else np.asarray(t, dtype=np.float64)

    @property
    def target_pelvis(self) -> np.ndarray | None:
        """``target['pelvis']`` as an array, or None."""
        t = self.target.get("pelvis")
        return None if t is None else np.asarray(t, dtype=np.float64)

    # -- validation -----------------------------------------------------------------------------
    def validate(self) -> None:
        """Check every invariant; renormalise near-unit quaternions in place.

        Raises:
            MotionValidationError: on any violation (shape, NaN/Inf, joint order, quaternion norm,
                phase labels/order/range, contact_frame range, fps, schema version).
        """
        if self.schema_version != SCHEMA_VERSION:
            raise MotionValidationError(
                f"unsupported schema_version {self.schema_version!r}", expected=SCHEMA_VERSION
            )
        if not (np.isfinite(self.fps) and self.fps > 0):
            raise MotionValidationError("fps must be a positive finite number", fps=self.fps)
        if self.q.ndim != 2 or self.q.shape[1] != NUM_JOINTS:
            raise MotionValidationError(
                f"q must have shape (T, {NUM_JOINTS})", got=list(self.q.shape)
            )
        t = self.q.shape[0]
        if t < 1:
            raise MotionValidationError("motion must have at least 1 frame")
        if self.root_pos.shape != (t, 3):
            raise MotionValidationError(
                "root_pos must have shape (T, 3)", got=list(self.root_pos.shape)
            )
        if self.root_quat.shape != (t, 4):
            raise MotionValidationError(
                "root_quat must have shape (T, 4) wxyz", got=list(self.root_quat.shape)
            )
        for nm in ("q", "root_pos", "root_quat"):
            if not np.isfinite(getattr(self, nm)).all():
                raise MotionValidationError(f"{nm} contains NaN/Inf")
        if self.joint_names != G1_JOINT_NAMES:
            bad = [
                i
                for i, (a, b) in enumerate(zip(self.joint_names, G1_JOINT_NAMES, strict=False))
                if a != b
            ]
            raise MotionValidationError(
                "joint_names must equal the 29 MuJoCo/SDK-order G1 names", first_mismatch=bad[:3]
            )
        norms = np.linalg.norm(self.root_quat.astype(np.float64), axis=1)
        if np.abs(norms - 1.0).max() > _QUAT_RENORM_TOL:
            raise MotionValidationError(
                "root_quat not unit norm (> 1e-3 off)", max_dev=float(np.abs(norms - 1.0).max())
            )
        self.root_quat = (self.root_quat / norms[:, None]).astype(np.float32)
        if self.frame_id != "world":
            raise MotionValidationError("frame_id must be 'world'", got=self.frame_id)
        prev_end = 0
        for p in self.phases:
            if p.name not in PHASE_NAMES:
                raise MotionValidationError(f"unknown phase {p.name!r}", allowed=list(PHASE_NAMES))
            if not (0 <= p.start < p.end <= t):
                raise MotionValidationError("phase out of range", phase=p.to_json(), num_frames=t)
            if p.start < prev_end:
                raise MotionValidationError(
                    "phases must be sorted and non-overlapping", phase=p.to_json()
                )
            prev_end = p.end
        if self.contact_frame is not None and not (0 <= int(self.contact_frame) < t):
            raise MotionValidationError(
                "contact_frame out of range", contact_frame=self.contact_frame
            )

    # -- helpers --------------------------------------------------------------------------------
    @classmethod
    def standing(
        cls, num_frames: int = 20, fps: float = 20.0, pelvis_height_m: float = 0.793, **kw: Any
    ):
        """A motionless standing motion (zeros joint angles, identity yaw) for tests and fixtures.

        Example:
            >>> m = CanonicalMotion.standing(4); float(m.root_pos[0, 2])
            0.7929999828338623
        """
        q = np.zeros((num_frames, NUM_JOINTS), np.float32)
        pos = np.zeros((num_frames, 3), np.float32)
        pos[:, 2] = pelvis_height_m
        quat = np.tile(np.array([1.0, 0, 0, 0], np.float32), (num_frames, 1))
        return cls(q=q, root_pos=pos, root_quat=quat, fps=fps, **kw)

    def meta_dict(self) -> dict[str, Any]:
        """JSON-serialisable metadata (everything except the three big arrays)."""
        return {
            "schema_version": self.schema_version,
            "fps": self.fps,
            "phases": [p.to_json() for p in self.phases],
            "contact_frame": None if self.contact_frame is None else int(self.contact_frame),
            "end_effector": self.end_effector,
            "ee_tip_offset_m": None if self.ee_tip_offset_m is None else list(self.ee_tip_offset_m),
            "target": self.target,
            "frame_id": self.frame_id,
            "provenance": self.provenance,
            "validation": self.validation,
        }

    def copy(self, **updates: Any) -> CanonicalMotion:
        """Deep copy, optionally replacing fields (re-validated).

        Example:
            >>> m = CanonicalMotion.standing(6); m.copy(fps=10.0).fps
            10.0
        """
        d = {
            "q": self.q.copy(),
            "root_pos": self.root_pos.copy(),
            "root_quat": self.root_quat.copy(),
            "fps": self.fps,
            "joint_names": self.joint_names,
            "phases": list(self.phases),
            "contact_frame": self.contact_frame,
            "end_effector": self.end_effector,
            "ee_tip_offset_m": self.ee_tip_offset_m,
            "target": json.loads(json.dumps(self.target)),
            "frame_id": self.frame_id,
            "provenance": json.loads(json.dumps(self.provenance)),
            "validation": json.loads(json.dumps(self.validation)),
            "schema_version": self.schema_version,
        }
        d.update(updates)
        return CanonicalMotion(**d)

    def allclose(self, other: CanonicalMotion) -> bool:
        """True if arrays are equal and metadata equal (used in round-trip tests)."""
        return (
            np.array_equal(self.q, other.q)
            and np.array_equal(self.root_pos, other.root_pos)
            and np.array_equal(self.root_quat, other.root_quat)
            and self.meta_dict() == other.meta_dict()
            and self.joint_names == other.joint_names
        )


def save_npz(motion: CanonicalMotion, path: str | os.PathLike) -> Path:
    """Write ``motion`` to ``path`` (``.npz``) atomically (temp file + rename). No pickle is used.

    Arrays: ``joint_names`` (unicode), ``q``, ``root_pos``, ``root_quat`` (float32), ``fps``;
    ``meta_json`` holds the rest as a JSON string.

    Example:
        >>> import tempfile, os
        >>> m = CanonicalMotion.standing(8)
        >>> p = save_npz(m, os.path.join(tempfile.mkdtemp(), "m.npz"))
        >>> load_npz(p).allclose(m)
        True
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    motion.validate()
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(
                f,
                joint_names=np.array(motion.joint_names, dtype="U"),
                q=motion.q,
                root_pos=motion.root_pos,
                root_quat=motion.root_quat,
                fps=np.float64(motion.fps),
                **{_META_KEY: np.array(json.dumps(motion.meta_dict(), sort_keys=True))},
            )
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def load_npz(path: str | os.PathLike) -> CanonicalMotion:
    """Load and fully validate a CanonicalMotion ``.npz`` (``allow_pickle=False``).

    Raises:
        MotionValidationError: missing keys, wrong ``schema_version``, or any invariant violation.

    Example:
        >>> import tempfile, os
        >>> p = save_npz(CanonicalMotion.standing(3), os.path.join(tempfile.mkdtemp(), "a.npz"))
        >>> load_npz(p).num_frames
        3
    """
    try:
        z = np.load(str(path), allow_pickle=False)
    except Exception as e:  # unreadable / not an npz
        raise MotionValidationError(f"cannot read npz: {e}", path=str(path)) from e
    with z:
        missing = [
            k for k in ("joint_names", "q", "root_pos", "root_quat", "fps", _META_KEY) if k not in z
        ]
        if missing:
            raise MotionValidationError("npz missing keys", missing=missing)
        meta = json.loads(str(z[_META_KEY]))
        if meta.get("schema_version") != SCHEMA_VERSION:
            raise MotionValidationError(
                "unsupported schema_version",
                got=meta.get("schema_version"),
                expected=SCHEMA_VERSION,
            )
        off = meta.get("ee_tip_offset_m")
        return CanonicalMotion(
            q=z["q"],
            root_pos=z["root_pos"],
            root_quat=z["root_quat"],
            fps=float(z["fps"]),
            joint_names=tuple(z["joint_names"].tolist()),
            phases=[Phase(*p) for p in meta.get("phases", [])],
            contact_frame=meta.get("contact_frame"),
            end_effector=meta.get("end_effector"),
            ee_tip_offset_m=None if off is None else tuple(off),
            target=meta.get("target", {}),
            frame_id=meta.get("frame_id", "world"),
            provenance=meta.get("provenance", {}),
            validation=meta.get("validation", {}),
            schema_version=meta["schema_version"],
        )
