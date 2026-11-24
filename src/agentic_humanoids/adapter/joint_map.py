"""27 -> 29 joint mapping by name (issue 041).

DreamControl (DC) drives a 27-DoF G1: the 29-DoF G1 with ``waist_roll_joint`` and ``waist_pitch_joint``
fixed (``g1_27dof.urdf:482,511``). SONIC and :class:`~agentic_humanoids.schemas.CanonicalMotion` use the
29-joint MuJoCo/SDK order, which equals the DC order with those two joints inserted after ``waist_yaw``
(MuJoCo indices 13 and 14). Mapping is **by name** (never by hard-coded index insertion) so a reordered
input still maps correctly. The MuJoCo->IsaacLab map is NOT applied here (Guide 03 §7).

Pure numpy; runs in every env.

Example:
    >>> import numpy as np
    >>> q27 = np.arange(27, dtype=float)[None]
    >>> q29 = map_27_to_29(q27)
    >>> q29.shape, q29[0, 12], q29[0, 13], q29[0, 14], q29[0, 15]
    ((1, 29), 12.0, 0.0, 0.0, 13.0)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from agentic_humanoids.common.errors import AHError, ErrorCode, make_error
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

__all__ = [
    "DC_JOINT_NAMES",
    "WAIST_FIXED_JOINTS",
    "JointMapError",
    "map_27_to_29",
    "map_29_to_27",
]

#: The 29-DoF joints that DreamControl holds fixed (zero) -- MuJoCo indices 13 and 14.
WAIST_FIXED_JOINTS: tuple[str, ...] = ("waist_roll_joint", "waist_pitch_joint")

#: DreamControl 27-DoF joint order (== pyroki actuated-joint order of ``g1_27dof.urdf``;
#: ``TrajGen/sample/Pick_sim/retarget.py:196``): the 29 MuJoCo names minus the two fixed waist joints.
DC_JOINT_NAMES: tuple[str, ...] = tuple(n for n in G1_JOINT_NAMES if n not in WAIST_FIXED_JOINTS)


class JointMapError(AHError):
    """Joint-name set mismatch or bad shape in 27<->29 mapping (``INVALID_REQUEST``).

    Example:
        >>> try:
        ...     map_27_to_29(np.zeros((1, 27)), names27=["x"] * 27)
        ... except JointMapError as e:
        ...     e.code.value
        'INVALID_REQUEST'
    """

    def __init__(self, message: str, **detail):
        super().__init__(
            make_error(ErrorCode.INVALID_REQUEST, message, stage="adapter", detail=detail)
        )


def _check_names(names: Sequence[str], expected: Sequence[str], what: str) -> list[int]:
    names = list(names)
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        raise JointMapError(f"duplicate joint names in {what}", duplicates=dup)
    missing = [n for n in expected if n not in names]
    extra = [n for n in names if n not in expected]
    if missing or extra or len(names) != len(expected):
        raise JointMapError(
            f"{what} joint names do not match the expected set", missing=missing, unexpected=extra
        )
    return [names.index(n) for n in expected]  # gather indices: expected[i] <- names[idx[i]]


def map_27_to_29(
    q27: np.ndarray, names27: Sequence[str] = DC_JOINT_NAMES, waist_fill: float = 0.0
) -> np.ndarray:
    """Map ``(..., 27)`` DreamControl joint angles to ``(..., 29)`` MuJoCo-order angles by name.

    ``waist_roll_joint`` / ``waist_pitch_joint`` (absent in DC) are filled with ``waist_fill`` (rad).

    Args:
        q27: array ``(..., 27)`` in the order given by ``names27``.
        names27: the 27 joint names of ``q27``'s last axis (default: DC order).
        waist_fill: value for the two waist joints DC does not control (default 0).

    Raises:
        JointMapError: wrong last-axis size, duplicate / missing / unknown names.

    Example:
        >>> q27 = np.tile(np.arange(27.0), (2, 1))
        >>> q29 = map_27_to_29(q27)
        >>> q29[0, [12, 13, 14, 15]].tolist()
        [12.0, 0.0, 0.0, 13.0]
        >>> map_27_to_29(q27[:, ::-1], names27=DC_JOINT_NAMES[::-1])[0, 15]   # reordered input, same result
        13.0
    """
    q27 = np.asarray(q27)
    if q27.shape[-1] != 27:
        raise JointMapError("q27 last axis must be 27", got=list(q27.shape))
    idx = _check_names(names27, DC_JOINT_NAMES, "27-DoF")
    q_dc = q27[..., idx]  # now in canonical DC order
    out = np.full(q27.shape[:-1] + (29,), waist_fill, dtype=q27.dtype)
    for i, n in enumerate(DC_JOINT_NAMES):
        out[..., G1_JOINT_NAMES.index(n)] = q_dc[..., i]
    return out


def map_29_to_27(
    q29: np.ndarray,
    names29: Sequence[str] = G1_JOINT_NAMES,
    policy: str | None = None,
    cfg=None,
    return_report: bool = False,
):
    """Inverse of :func:`map_27_to_29`: drop waist roll/pitch, return DC-order ``(..., 27)``. **Strict.**

    The binding "adapter strict" decision: dropping a *used* waist while keeping the arms moves a hand by 83-322 mm (R1),
    so any frame with ``|waist roll/pitch| > strict.waist_tol_rad`` is refused (``policy="reject"``, the default from
    ``configs/adapter/adapter.yaml``) with :class:`~agentic_humanoids.adapter.strict.WaistNonZeroError`, unless
    ``policy="arm_reik"``: then the waist is zeroed and both arms are re-solved so the hands keep their pelvis-frame
    pose before the drop (see :mod:`agentic_humanoids.adapter.strict`).

    Args:
        q29: ``(..., 29)`` in the order given by ``names29`` (mapped by name).
        policy: ``reject`` | ``arm_reik`` (default: ``strict.waist_policy`` of ``cfg``).
        cfg: :class:`~agentic_humanoids.adapter.config.AdapterConfig` (default: loaded from YAML).
        return_report: also return the :func:`~agentic_humanoids.adapter.strict.mapping_report` dict.

    Raises:
        JointMapError: wrong last-axis size, duplicate / missing / unknown names.
        WaistNonZeroError: (a ``JointMapError``) non-zero waist with ``policy="reject"``, or a failed re-IK.

    Example:
        >>> q27 = np.tile(np.arange(27.0), (2, 1))
        >>> bool(np.array_equal(map_29_to_27(map_27_to_29(q27)), q27))
        True
        >>> q29 = np.zeros((40, 29)); q29[:, 13], q29[:, 14] = 0.3, -0.2     # approval_adapter.md reproduction
        >>> try: map_29_to_27(q29)
        ... except JointMapError as e: type(e).__name__, e.code.value, e.info.detail["reason"]
        ('WaistNonZeroError', 'INVALID_REQUEST', 'waist_nonzero')
        >>> q27, rep = map_29_to_27(np.zeros((3, 29)), return_report=True); q27.shape, rep["waist_policy"]
        ((3, 27), 'zero')
    """
    from agentic_humanoids.adapter.strict import apply_waist_policy, mapping_report

    q29 = np.asarray(q29)
    if q29.shape[-1] != 29:
        raise JointMapError("q29 last axis must be 29", got=list(q29.shape))
    idx = _check_names(names29, G1_JOINT_NAMES, "29-DoF")
    q_mj = q29[..., idx]
    flat = q_mj.reshape(-1, 29)
    flat2, proj = apply_waist_policy(flat, cfg, policy)
    if proj is not None:
        q_mj = np.asarray(flat2, dtype=q29.dtype).reshape(q_mj.shape)
    keep = [G1_JOINT_NAMES.index(n) for n in DC_JOINT_NAMES]
    out = q_mj[..., keep]
    if return_report:
        return out, mapping_report(flat2, names29, cfg, projection=proj)
    return out
