"""Seeded, vectorized RANSAC plane estimator with a tilt gate, a band gate and our least-squares refine. Pure numpy.

Adapted from humanoid_skill_execution@c14f5de (``perception/skills/plane_fitting.py``:
``fit_plane_ransac`` + ``RansacPlaneEstimator``: 3-point hypotheses, a tilt gate so a wall cannot beat a table, a
random subset of at most ``max_points`` for the hypothesis scoring, a least-squares refit on the full cloud). Changes:

* all hypotheses are drawn and scored at once (matrix product in chunks) instead of a Python loop;
* ``axis_mode="perpendicular"`` gates for **vertical** planes (walls) as well as near-horizontal ones;
* a ``band`` along ``axis`` (e.g. heights 0.3-1.5 m) restricts the points first: without it a gravity tilt gate cannot
  tell a table from the floor, and the floor usually has more pixels (``docs/modules/perception.md``);
* the refine is our iterative MAD-adaptive refit (``localize.fit_plane``) with a tight tolerance (``refine_tol_m``),
  so object bottoms and table edges that fall inside the RANSAC threshold do not bias the plane.

It is an option (``configs/perception/interop.yaml: ransac``), not a default: with a segmentation mask our table fit
(``localize_tabletop.fit_table_plane``) is as accurate and faster; RANSAC is the fallback when no mask is available.

Example (table at 0.86 m over a larger floor; the band keeps the table):
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> table = np.c_[rng.uniform(0.5, 1.0, (2000, 2)), np.full(2000, 0.86)]
    >>> floor = np.c_[rng.uniform(-1.0, 2.0, (5000, 2)), np.zeros(5000)]
    >>> P = np.r_[table, floor]
    >>> round(ransac_plane(P, band=(0.3, 1.5)).height_at(0.7, 0.0), 4), round(ransac_plane(P).height_at(0.7, 0.0), 4) + 0.0
    (0.86, 0.0)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agentic_humanoids.perception.localize import fit_plane


@dataclass(frozen=True, eq=False)
class RansacPlane:
    """Result of :func:`ransac_plane`: plane ``normal . p + offset = 0`` in the input frame.

    ``inliers`` is a boolean mask over the **input rows** (non-finite or out-of-band rows are False);
    ``inlier_ratio`` = inliers / points considered (after the band gate).

    Example:
        >>> p = RansacPlane(np.array([0.0, 0.0, 1.0]), -0.86, np.array([0.8, 0.0, 0.86]), np.ones(4, bool), 4, 1.0,
        ...                 0.0, 300)
        >>> p.height_at(0.5, 0.2), p.signed_distance([[0.0, 0.0, 0.9]]).round(3).tolist()
        (0.86, [0.04])
    """

    normal: np.ndarray
    offset: float
    centroid: np.ndarray
    inliers: np.ndarray
    n_inliers: int
    inlier_ratio: float
    rms_m: float
    n_hypotheses: int

    def signed_distance(self, points) -> np.ndarray:
        """Signed distance(s) of points to the plane (positive on the normal side).

        Example:
            >>> RansacPlane(np.array([1.0, 0, 0]), -1.0, np.zeros(3), np.zeros(0, bool), 0, 0.0, 0.0, 0).signed_distance(
            ...     [[1.5, 0.0, 0.0]]).tolist()
            [0.5]
        """
        return np.asarray(points, np.float64).reshape(-1, 3) @ self.normal + self.offset

    def height_at(self, x: float, y: float) -> float:
        """z of the plane at (x, y); raises ``ValueError`` for a vertical plane.

        Example:
            >>> n = np.array([0.0, -0.1, 1.0]); n /= np.linalg.norm(n)
            >>> round(RansacPlane(n, -n @ [0, 0, 0.86], np.zeros(3), np.zeros(0, bool), 0, 0, 0, 0).height_at(0, 0.1), 4)
            0.87
        """
        nx, ny, nz = self.normal
        if abs(nz) < 1e-6:
            raise ValueError("plane is vertical; height is undefined")
        return float(-(nx * x + ny * y + self.offset) / nz)

    def to_dict(self) -> dict:
        """JSON-friendly summary (no arrays of points).

        Example:
            >>> RansacPlane(np.array([0.0, 0, 1]), -0.86, np.array([0.8, 0, 0.86]), np.ones(3, bool), 3, 1.0, 0.0,
            ...             10).to_dict()["offset"]
            -0.86
        """
        r = lambda a: [round(float(v), 6) for v in np.asarray(a).reshape(-1)]  # noqa: E731
        return {"normal": r(self.normal), "offset": round(float(self.offset), 6), "centroid": r(self.centroid),
                "n_inliers": int(self.n_inliers), "inlier_ratio": round(float(self.inlier_ratio), 4),
                "rms_m": round(float(self.rms_m), 6), "n_hypotheses": int(self.n_hypotheses)}


def _unit(v) -> np.ndarray:
    a = np.asarray(v, np.float64).reshape(3)
    n = float(np.linalg.norm(a))
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError(f"axis must be a non-zero 3-vector, got {v!r}")
    return a / n


def ransac_plane(points, threshold_m: float = 0.004, iterations: int = 300, axis=(0.0, 0.0, 1.0),
                 max_tilt_deg: float | None = 15.0, axis_mode: str = "parallel", band: tuple[float, float] | None = None,
                 max_points: int = 20000, min_inliers: int = 3, seed: int = 0, refine_tol_m: float = 0.002,
                 refine_iters: int = 3, viewpoint=None, chunk: int = 64) -> RansacPlane:
    """Dominant plane of ``points`` (N, 3) by RANSAC + iterative least-squares refine (module doc).

    Args:
        threshold_m: RANSAC inlier distance (their default was 0.010; 0.004 keeps object bottoms out).
        iterations: number of 3-point hypotheses (all drawn up front from ``default_rng(seed)``).
        axis: gate / band direction (gravity up for tables and floors); None disables both gates.
        max_tilt_deg: ``parallel``: normal within this angle of +-axis (tables, floors); ``perpendicular``: normal
            within this angle of the plane orthogonal to the axis (walls). None = no tilt gate.
        band: (lo, hi) of ``points . axis`` kept before sampling (e.g. table heights 0.3-1.5 m in a ground frame).
        max_points: hypotheses are scored on a random subset of at most this many points; the refine uses all.
        min_inliers: fewer consensus points (on the full cloud) raises ``ValueError``.
        refine_tol_m: absolute tolerance of the MAD-adaptive refit (``localize.fit_plane``).
        viewpoint: orient the normal toward this point (e.g. the camera centre); else toward +axis (``parallel``)
            or left as fitted.

    Raises:
        ValueError: bad arguments, too few points after the band gate, no hypothesis passes the tilt gate, or fewer
            than ``min_inliers`` inliers.

    Example (a 15 deg tilt gate keeps the table, not the larger wall; a perpendicular gate finds the wall):
        >>> rng = np.random.default_rng(1)
        >>> table = np.c_[rng.uniform(0.0, 0.5, (1500, 2)), np.full(1500, 0.8)]
        >>> wall = np.c_[np.full(4000, 1.0), rng.uniform(-1, 1, 4000), rng.uniform(0.0, 2.0, 4000)]
        >>> P = np.r_[table, wall]
        >>> t = ransac_plane(P)
        >>> (np.round(t.normal, 3) + 0.0).tolist(), round(t.offset, 4), t.n_inliers   # + 8 wall points at z = 0.8
        ([0.0, 0.0, 1.0], -0.8, 1508)
        >>> w = ransac_plane(P, axis_mode="perpendicular", viewpoint=[0.0, 0.0, 1.0])
        >>> (np.round(w.normal, 3) + 0.0).tolist(), round(w.offset, 4)
        ([-1.0, 0.0, 0.0], 1.0)
    """
    if not np.isfinite(threshold_m) or threshold_m <= 0 or int(iterations) < 1 or int(max_points) < 3:
        raise ValueError("use a positive threshold, iteration count and max_points >= 3")
    if axis_mode not in ("parallel", "perpendicular"):
        raise ValueError(f"axis_mode must be 'parallel' or 'perpendicular', got {axis_mode!r}")
    P = np.asarray(points, np.float64).reshape(-1, 3)
    cand = np.flatnonzero(np.isfinite(P).all(axis=1))
    a = None if axis is None else _unit(axis)
    if band is not None:
        if a is None:
            raise ValueError("band needs an axis")
        s = P[cand] @ a
        cand = cand[(s >= float(band[0])) & (s <= float(band[1]))]
    if len(cand) < max(3, int(min_inliers)):
        raise ValueError(f"{len(cand)} points after the band gate < {max(3, int(min_inliers))}")
    rng = np.random.default_rng(seed)
    sub = cand if len(cand) <= max_points else rng.choice(cand, int(max_points), replace=False)
    S = P[sub]
    tri = rng.integers(0, len(S), size=(int(iterations), 3))
    A, B, C = S[tri[:, 0]], S[tri[:, 1]], S[tri[:, 2]]
    N = np.cross(B - A, C - A)
    L = np.linalg.norm(N, axis=1)
    ok = (L > 1e-12) & (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    N[ok] /= L[ok, None]
    if a is not None and max_tilt_deg is not None:
        c = np.abs(N @ a)
        t = np.radians(float(max_tilt_deg))
        ok &= (c >= np.cos(t)) if axis_mode == "parallel" else (c <= np.sin(t))
    if not ok.any():
        raise ValueError("no RANSAC hypothesis passed the tilt gate")
    N, A = N[ok], A[ok]
    D = -np.einsum("ij,ij->i", N, A)
    counts = np.empty(len(N), np.int64)
    for i in range(0, len(N), int(chunk)):
        counts[i:i + chunk] = (np.abs(S @ N[i:i + chunk].T + D[i:i + chunk]) <= threshold_m).sum(axis=0)
    k = int(np.argmax(counts))
    Pc = P[cand]
    inl = np.abs(Pc @ N[k] + D[k]) <= threshold_m
    if inl.sum() < max(3, int(min_inliers)):
        raise ValueError(f"RANSAC found {int(inl.sum())} inliers < {max(3, int(min_inliers))}")
    c0, n, _, thr = fit_plane(Pc[inl], refine_tol_m, refine_iters)
    res = np.abs((Pc - c0) @ n)
    final = res <= thr
    if final.sum() < max(3, int(min_inliers)):
        final = inl
    c = Pc[final].mean(axis=0)
    if viewpoint is not None:
        if np.dot(n, np.asarray(viewpoint, np.float64) - c) < 0:
            n = -n
    elif a is not None and axis_mode == "parallel" and np.dot(n, a) < 0:
        n = -n
    rms = float(np.sqrt(np.mean(((Pc[final] - c) @ n) ** 2)))
    mask = np.zeros(len(P), bool)
    mask[cand[final]] = True
    return RansacPlane(normal=n, offset=float(-n @ c), centroid=c, inliers=mask, n_inliers=int(final.sum()),
                       inlier_ratio=float(final.mean()), rms_m=rms, n_hypotheses=int(len(N)))
