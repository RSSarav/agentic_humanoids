"""Telemetry key specification (issue 056 consumer contract; owned here so tracking/eval/render agree).

A telemetry file is an ``.npz`` of per-policy-step arrays (50 Hz) with a leading time axis ``T`` and these keys.
Joint arrays are MuJoCo/SDK order (29), quaternions wxyz, positions in metres in the ``world`` frame, float32.
``required`` keys must be present; the rest are optional. :func:`validate_telemetry` checks keys and shapes.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.schemas.telemetry import validate_telemetry, TELEMETRY_KEYS
    >>> T = 3
    >>> d = {k: np.zeros((T,) + v[0]) for k, v in TELEMETRY_KEYS.items() if v[3]}
    >>> validate_telemetry(d)
    3
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from agentic_humanoids.common.errors import AHError, invalid_request

__all__ = [
    "TELEMETRY_VERSION",
    "TELEMETRY_KEYS",
    "validate_telemetry",
    "TELEMETRY_HZ",
    "NUM_TRACKED_BODIES",
]

TELEMETRY_VERSION = "telemetry/1"
TELEMETRY_HZ = 50.0
NUM_TRACKED_BODIES = 14

#: key -> (trailing shape, dtype, unit/frame, required)
TELEMETRY_KEYS: dict[str, tuple[tuple[int, ...], str, str, bool]] = {
    "time_s": ((), "float64", "sim time, s", True),
    "ref_time_s": ((), "float64", "reference-motion time, s", True),
    "segment_id": ((), "int32", "motion segment index", False),
    "robot_root_pos": ((3,), "float32", "m, world", True),
    "robot_root_quat": ((4,), "float32", "wxyz, world", True),
    "robot_root_linvel": ((3,), "float32", "m/s, world", False),
    "robot_root_angvel": ((3,), "float32", "rad/s, world", False),
    "robot_q": ((29,), "float32", "rad, MuJoCo order", True),
    "robot_qd": ((29,), "float32", "rad/s, MuJoCo order", False),
    "ref_q": ((29,), "float32", "rad, MuJoCo order", True),
    "ref_root_pos": ((3,), "float32", "m, world", True),
    "ref_root_quat": ((4,), "float32", "wxyz, world", True),
    "actions": ((29,), "float32", "policy action, MuJoCo order", False),
    "robot_body_pos": ((NUM_TRACKED_BODIES, 3), "float32", "m, world, 14 tracked bodies", False),
    "robot_body_quat": ((NUM_TRACKED_BODIES, 4), "float32", "wxyz, world", False),
    "ref_body_pos": ((NUM_TRACKED_BODIES, 3), "float32", "m, world", False),
    "ref_body_quat": ((NUM_TRACKED_BODIES, 4), "float32", "wxyz, world", False),
    "right_hand_pos": ((3,), "float32", "m, world, right_rubber_hand", False),
    "left_hand_pos": ((3,), "float32", "m, world, left_rubber_hand", False),
    "foot_contact": ((2,), "bool", "[left, right]", False),
    "hand_contact": ((2,), "bool", "[left, right] vs props", False),
    "phase_id": ((), "int32", "index into CanonicalMotion.phases names", False),
    "terminated": ((), "bool", "tracker termination flag", False),
}


def validate_telemetry(arrays: Mapping[str, np.ndarray]) -> int:
    """Check required keys, trailing shapes and equal lengths; return ``T``.

    Raises:
        AHError: ``INVALID_REQUEST`` naming the offending key.

    Example:
        >>> validate_telemetry({"time_s": np.zeros(2)})
        Traceback (most recent call last):
        ...
        agentic_humanoids.common.errors.AHError: INVALID_REQUEST: telemetry missing required keys: ['ref_q', 'ref_root_pos', 'ref_root_quat', 'ref_time_s', 'robot_q', 'robot_root_pos', 'robot_root_quat']
    """
    missing = sorted(k for k, v in TELEMETRY_KEYS.items() if v[3] and k not in arrays)
    if missing:
        raise AHError(
            invalid_request(f"telemetry missing required keys: {missing}", stage="tracking")
        )
    lengths = set()
    for k, a in arrays.items():
        if k not in TELEMETRY_KEYS:
            continue
        a = np.asarray(a)
        shape = TELEMETRY_KEYS[k][0]
        if a.ndim != 1 + len(shape) or tuple(a.shape[1:]) != shape:
            raise AHError(
                invalid_request(
                    f"telemetry key {k!r} has shape {a.shape}, expected (T,{shape})",
                    stage="tracking",
                )
            )
        lengths.add(a.shape[0])
    if len(lengths) != 1:
        raise AHError(
            invalid_request(
                f"telemetry arrays have unequal lengths {sorted(lengths)}", stage="tracking"
            )
        )
    return lengths.pop()
