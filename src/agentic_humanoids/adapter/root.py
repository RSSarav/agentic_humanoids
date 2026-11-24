"""Root pose conversion and the ground-height convention (issue 042).

Convention (CanonicalMotion): ``root_quat`` is wxyz; the **foot sole is at z = 0** when standing on flat
ground. DreamControl's retarget puts the *ankle_roll link origin* on the floor, i.e. the sole is 0.035 m
under it (four foot spheres at z = -0.03 with radius 0.005 in the ankle_roll frame). Un-corrected, 0/14
motions survive in SONIC (feet 36.1 mm below the floor); +0.035 m gives 14/14 (INV experiment.md TL;DR 2).
DC itself adds the same constant (``motion_lib_base.py:285``).

**Single height fix rule:** the adapter grounds once, here (default ``constant`` +0.035 m). The SONIC
exporter (132) never shifts heights and SONIC must load with ``fix_height=no_fix``. ``reground`` records
``provenance["grounded"] = {method, offset_m}`` and is idempotent: repeating the same method is a no-op,
a different method is refused unless ``force=True``.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> m = CanonicalMotion.standing(4, pelvis_height_m=0.7569)   # ankle-origin-on-floor pelvis height
    >>> g = reground(m)                                          # +0.035 m
    >>> round(float(g.root_pos[0, 2]), 4), g.provenance["grounded"]["method"]
    (0.7919, 'constant')
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.adapter.config import AdapterConfig, load_adapter_config
from agentic_humanoids.adapter.fk import foot_sole_height
from agentic_humanoids.common.errors import AHError, ErrorCode, make_error
from agentic_humanoids.frames import quat_normalize
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["convert_root", "min_sole_z", "reground", "GroundingError"]


class GroundingError(AHError):
    """Conflicting second grounding without ``force=True`` (``INVALID_REQUEST``).

    Example:
        >>> try:
        ...     reground(reground(CanonicalMotion.standing(3)), method="sole")
        ... except GroundingError as e:
        ...     e.code.value
        'INVALID_REQUEST'
    """

    def __init__(self, message: str, **detail):
        super().__init__(
            make_error(ErrorCode.INVALID_REQUEST, message, stage="adapter", detail=detail)
        )


def convert_root(global_pose_wxyz_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a ``(T,7)`` ``[qw qx qy qz x y z]`` array (jaxlie ``SE3.wxyz_xyz``) into position and quaternion.

    The quaternion stays **wxyz** (CanonicalMotion) and is normalised; no jax import is needed here (the
    importer already converted the SE3 to numpy). xyzw only appears at the SONIC boundary (132).

    Returns:
        ``(root_pos (T,3) float64, root_quat_wxyz (T,4) float64)``.

    Example:
        >>> gp = np.array([[2.0, 0, 0, 0, 1.0, 2.0, 0.75]])         # unnormalised identity, at (1, 2, 0.75)
        >>> pos, quat = convert_root(gp)
        >>> pos.tolist(), quat.tolist()
        ([[1.0, 2.0, 0.75]], [[1.0, 0.0, 0.0, 0.0]])
    """
    gp = np.asarray(global_pose_wxyz_xyz, dtype=np.float64)
    if gp.ndim != 2 or gp.shape[1] != 7:
        raise GroundingError("global_pose must have shape (T, 7) wxyz_xyz", got=list(gp.shape))
    return gp[:, 4:7].copy(), quat_normalize(gp[:, 0:4])


def min_sole_z(motion: CanonicalMotion, frames: np.ndarray | slice | None = None) -> float:
    """Lowest foot-sole surface height (m) of either foot over ``frames`` (default all).

    Example:
        >>> round(min_sole_z(CanonicalMotion.standing(3, pelvis_height_m=0.793)), 4)
        0.0011
    """
    h = foot_sole_height(motion.q, motion.root_pos, motion.root_quat)
    lo = np.minimum(h["left"], h["right"])
    return float(lo[frames if frames is not None else slice(None)].min())


def reground(
    motion: CanonicalMotion,
    method: str | None = None,
    offset_m: float | None = None,
    frames: np.ndarray | slice | None = None,
    force: bool = False,
    cfg: AdapterConfig | None = None,
) -> CanonicalMotion:
    """Shift ``root_pos[:, 2]`` so the foot sole is at z = 0 (copy; input untouched).

    Args:
        motion: DC-convention motion (ankle origin on the floor) or already-grounded one.
        method: ``"constant"`` (add ``offset_m``, default 0.035 from config) or ``"sole"`` (offset =
            ``-min`` FK sole height over ``frames``, so the lowest sole point lands on z = 0).
        offset_m: override of the constant offset.
        frames: frames used by the ``sole`` method (default all).
        force: allow re-grounding with a different method (the offsets then stack on purpose).

    Returns:
        New CanonicalMotion with ``provenance["grounded"] = {"method", "offset_m", "min_sole_z_before_m",
        "min_sole_z_after_m"}``. A second call with the same method returns the input unchanged.

    Raises:
        GroundingError: already grounded with a different method and ``force`` is False.

    Example:
        >>> m = CanonicalMotion.standing(4, pelvis_height_m=0.7569)
        >>> g = reground(m, "constant")
        >>> round(g.provenance["grounded"]["offset_m"], 3), reground(g, "constant") is g
        (0.035, True)
        >>> s = reground(m, "sole")        # FK-based: lowest sole -> exactly 0
        >>> abs(min_sole_z(s)) < 1e-5     # float32 storage
        True
    """
    cfg = cfg or load_adapter_config()
    method = method or cfg.ground.method
    if method not in ("constant", "sole"):
        raise GroundingError("method must be 'constant' or 'sole'", got=method)
    prev = motion.provenance.get("grounded")
    if prev is not None and not force:
        if prev.get("method") == method:
            return motion
        raise GroundingError(
            "motion already grounded with a different method (single height fix rule)",
            existing=prev,
            requested=method,
        )
    before = min_sole_z(motion)
    if method == "constant":
        off = float(cfg.ground.offset_m if offset_m is None else offset_m)
    else:
        off = -min_sole_z(motion, frames)
    pos = motion.root_pos.astype(np.float64).copy()
    pos[:, 2] += off
    out = motion.copy(root_pos=pos)
    out.provenance["grounded"] = {
        "method": method,
        "offset_m": off,
        "min_sole_z_before_m": before,
        "min_sole_z_after_m": min_sole_z(out),
    }
    return out
