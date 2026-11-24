"""Reachability / workspace model of the G1-29 arms (issue 037): voxel map + fast ``is_reachable`` query.

Kinematic only (no balance, no collisions). The map lives in the **pelvis frame** (pelvis upright, x forward, y left,
z up; legs/root irrelevant), at 2 cm voxels, per arm and waist mode:

* ``waist_yaw="fixed"``: arm 7 DOF only, waist at 0 -- what the target-correcting IK (issue 130) can use because it leaves the
  waist untouched. **Default; the one benchmark decisions are based on.**
* ``waist_yaw="free"``: arm 7 DOF + waist yaw -- an upper bound (waist roll/pitch are always 0).

Build: ``n_samples`` (default 2e6) uniform random in-limit configurations -> vectorised FK -> voxel statistics (count, best
margin to the joint limits, max sigma_min of the 3x7 position Jacobian, a seed configuration per voxel); then **BFS shells of
damped-least-squares IK** from the occupied set refine/close the boundary (targets = voxel centres, joints boxed to
``[lo+m, hi-m]`` with m = ``joint_margin_rad``). A voxel is *reachable at joint margin m* when some configuration reaches it
with every free joint at least m (rad) from its hard limit. Boundary uncertainty is about one voxel (2 cm).

Frames of a query: ``pelvis`` or ``robot_base`` (yaw-only at the pelvis xy, **z = 0 on the floor**, so ``z_rb = z_pelvis +
pelvis_height``; pelvis upright). ``arm="auto"`` mirrors the benchmark rule: right arm for ``y <= 0``, left arm for ``y > 0``.

Example:
    >>> ws = get_workspace("right")                                   # loads assets/workspace/*.npz (builds it if missing)
    >>> r = is_reachable([0.40, -0.10, 1.10], "robot_base", "right")   # a typical button target
    >>> r.reachable, r.reason
    (True, 'ok')
    >>> is_reachable([0.40, -0.10, 1.50], "robot_base", "right").reason   # 1.5 m is out of reach
    'out_of_reach'
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
from agentic_humanoids.motiongen.ik.config import IKConfig, default_config

__all__ = [
    "WorkspaceMap",
    "ReachResult",
    "build_workspace",
    "get_workspace",
    "load_workspace",
    "is_reachable",
    "reachable_box",
    "select_arm",
    "proposal_grid",
]

_REPO = Path(__file__).resolve().parents[4]
_CACHE: dict[tuple, "WorkspaceMap"] = {}
_LOCK = threading.Lock()


@dataclass(frozen=True)
class ReachResult:
    """Result of :func:`is_reachable`; unpacks as ``(reachable, margin_m, reason)``.

    ``margin_m`` is the signed distance (m) from the target to the boundary of the reachable set (positive inside,
    approximately; 2 cm voxel resolution). ``reason`` in ``ok | near_limit | out_of_reach | below_floor``.

    Example:
        >>> r = ReachResult(True, 0.07, "ok", "right"); ok, margin, why = r; (ok, margin, why, r.arm)
        (True, 0.07, 'ok', 'right')
    """

    reachable: bool
    margin_m: float
    reason: str
    arm: str = "right"

    def __iter__(self):
        return iter((self.reachable, self.margin_m, self.reason))


@dataclass
class WorkspaceMap:
    """Voxel reachability map of one arm in the pelvis frame.

    Attributes:
        arm, waist_yaw, tip, tip_offset: what the map describes. origin/voxel_m/shape: grid (voxel ``i`` covers
        ``origin + [i, i+1) * voxel_m``). count: samples per voxel (uint16). margin: best joint-limit margin (rad) per voxel,
        ``-1`` when unreachable. sigma_max: max sigma_min of the position Jacobian (m/rad) among samples. seed_idx/seed_q:
        occupied voxel (flat) indices and a configuration (free vars) reaching each. meta: build metadata.
    """

    arm: str
    waist_yaw: str
    tip: str
    tip_offset: np.ndarray
    origin: np.ndarray
    voxel_m: float
    shape: tuple[int, int, int]
    count: np.ndarray
    margin: np.ndarray
    sigma_max: np.ndarray
    seed_idx: np.ndarray
    seed_q: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)
    _sdf: dict[float, np.ndarray] = field(default_factory=dict, repr=False)

    # ---- occupancy / signed distance ---------------------------------------------------
    def occupancy(self, joint_margin_rad: float = 0.05) -> np.ndarray:
        """Boolean grid of voxels reachable with all free joints at least ``joint_margin_rad`` from their limits.

        Example:
            >>> ws = get_workspace("right"); bool(ws.occupancy(0.05).sum() < ws.occupancy(0.0).sum())
            True
        """
        return self.margin >= joint_margin_rad - 1e-9

    def sdf(self, joint_margin_rad: float = 0.05) -> np.ndarray:
        """Signed distance grid (m) to the reachable set's boundary (positive inside), cached per margin.

        Example:
            >>> s = get_workspace("right").sdf(0.05); float(s.max()) > 0.1
            True
        """
        key = round(float(joint_margin_rad), 6)
        if key not in self._sdf:
            occ = self.occupancy(key)
            v = self.voxel_m
            inside = ndimage.distance_transform_edt(occ) * v - v / 2
            outside = ndimage.distance_transform_edt(~occ) * v - v / 2
            self._sdf[key] = np.where(occ, inside, -outside).astype(np.float32)
        return self._sdf[key]

    def sdf_at(self, p_pelvis: np.ndarray, joint_margin_rad: float = 0.05) -> np.ndarray:
        """Trilinear signed distance (m) at pelvis-frame points ``(N,3)``; points outside the grid get ``-(distance to grid) - v``.

        Example:
            >>> ws = get_workspace("right"); ws.sdf_at(np.array([[3.0, 0.0, 0.0]]))[0] < -1.0
            True
        """
        p = np.atleast_2d(np.asarray(p_pelvis, dtype=np.float64))
        s = self.sdf(joint_margin_rad)
        g = (p - self.origin) / self.voxel_m - 0.5  # continuous voxel-centre index
        shp = np.array(self.shape)
        out_d = np.maximum(np.maximum(-g, g - (shp - 1)), 0.0).max(axis=1) * self.voxel_m
        gc = np.clip(g, 0, shp - 1 - 1e-9)
        i0 = np.floor(gc).astype(int)
        f = gc - i0
        val = np.zeros(len(p))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                    val += w * s[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
        return np.where(out_d > 0, -(out_d + self.voxel_m), val)

    # ---- persistence -------------------------------------------------------------------
    def save(self, path: str | Path) -> str:
        """Write the map as a compressed ``.npz`` (+ JSON metadata inside); returns the path.

        Example:
            >>> import tempfile, os; ws = get_workspace("right")
            >>> p = ws.save(os.path.join(tempfile.mkdtemp(), "m.npz")); load_workspace(p).arm
            'right'
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        info = dict(arm=self.arm, waist_yaw=self.waist_yaw, tip=self.tip, tip_offset=self.tip_offset.tolist(),
                    origin=self.origin.tolist(), voxel_m=self.voxel_m, shape=list(self.shape), meta=self.meta)  # fmt: skip
        np.savez_compressed(
            path, count=self.count, margin=self.margin.astype(np.float16), sigma_max=self.sigma_max.astype(np.float16),
            seed_idx=self.seed_idx.astype(np.int32), seed_q=self.seed_q.astype(np.float32), info=json.dumps(info),
        )  # fmt: skip
        return str(path)


def load_workspace(path: str | Path) -> WorkspaceMap:
    """Load a map written by :meth:`WorkspaceMap.save`.

    Example:
        >>> ws = get_workspace("left"); (ws.arm, ws.voxel_m, ws.shape[0] > 10)
        ('left', 0.02, True)
    """
    z = np.load(path, allow_pickle=False)
    info = json.loads(str(z["info"]))
    return WorkspaceMap(
        arm=info["arm"], waist_yaw=info["waist_yaw"], tip=info["tip"], tip_offset=np.asarray(info["tip_offset"]),
        origin=np.asarray(info["origin"]), voxel_m=float(info["voxel_m"]), shape=tuple(info["shape"]),
        count=z["count"], margin=z["margin"].astype(np.float32), sigma_max=z["sigma_max"].astype(np.float32),
        seed_idx=z["seed_idx"], seed_q=z["seed_q"], meta=info["meta"],
    )  # fmt: skip


def asset_path(arm: str, waist_yaw: str = "fixed", tip: str = "rubber_hand", cfg: IKConfig | None = None) -> Path:
    """Default on-disk location of a map: ``<asset_dir>/g1_29_<arm>_<tip>_waist-<mode>.npz``.

    Example:
        >>> asset_path("right").name
        'g1_29_right_rubber_hand_waist-fixed.npz'
    """
    cfg = cfg or default_config()
    d = Path(cfg.workspace.asset_dir)
    d = d if d.is_absolute() else _REPO / d
    return d / f"g1_29_{arm}_{tip}_waist-{waist_yaw}.npz"


def build_workspace(
    arm: str, waist_yaw: str = "fixed", cfg: IKConfig | None = None, n_samples: int | None = None,
    seed: int | None = None, tip: str | None = None, verbose: bool = False,
) -> WorkspaceMap:  # fmt: skip
    """Build the reachability map of one arm by Monte-Carlo FK + boundary IK refinement (deterministic for a fixed seed).

    Args:
        arm: ``right`` | ``left``. waist_yaw: ``fixed`` (waist 0) | ``free``. n_samples/seed/tip: override the config.

    Example:
        >>> ws = build_workspace("right", n_samples=20000, seed=1)       # tiny build, a few seconds
        >>> bool(ws.occupancy(0.0).sum() > 1000), ws.meta["n_samples"]
        (True, 20000)
    """
    cfg = cfg or default_config()
    w = cfg.workspace
    n_samples = int(n_samples or w.n_samples)
    seed = w.seed if seed is None else seed
    tip = tip or w.tip
    t0 = time.time()
    ch = ArmChain(arm, tip, free_waist_yaw=(waist_yaw == "free"))
    origin = np.asarray(w.grid_min, dtype=np.float64)
    v = w.voxel_m
    shape = tuple(int(np.ceil((mx - mn) / v - 1e-9)) for mn, mx in zip(w.grid_min, w.grid_max))
    nvox = int(np.prod(shape))
    count = np.zeros(nvox, np.int64)
    margin = np.full(nvox, -1.0, np.float32)
    sigma = np.zeros(nvox, np.float32)
    best_q = np.zeros((nvox, ch.nv), np.float32)
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_samples:
        n = min(w.chunk, n_samples - done)
        done += n
        x = rng.uniform(ch.lower, ch.upper, size=(n, ch.nv))
        q = np.zeros((n, 29))
        q[:, ch.free_idx] = x
        p, jac = ch.tip_pos_jac(q)
        sig = np.sqrt(np.maximum(np.linalg.eigvalsh(jac @ np.transpose(jac, (0, 2, 1)))[:, 0], 0.0))
        ijk = np.floor((p - origin) / v).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < np.array(shape)), axis=1)
        x, ijk, sig = x[ok], ijk[ok], sig[ok]
        flat = np.ravel_multi_index(ijk.T, shape)
        mar = np.minimum(x - ch.lower, ch.upper - x).min(axis=1)
        count += np.bincount(flat, minlength=nvox)
        np.maximum.at(sigma, flat, sig.astype(np.float32))
        order = np.lexsort((mar, flat))
        fs = flat[order]
        last = np.r_[fs[1:] != fs[:-1], True]
        sel = order[last]
        better = mar[sel] > margin[flat[sel]]
        sel, fsel = sel[better], flat[sel][better]
        margin[fsel] = mar[sel]
        best_q[fsel] = x[sel]
    if verbose:
        print(f"[ws {arm}/{waist_yaw}] sampled {n_samples} in {time.time() - t0:.1f}s; occupied {(count > 0).sum()}")
    # ---- boundary refinement: BFS shells of DLS IK from the occupied set ------------------
    margin3 = margin.reshape(shape)
    count3 = count.reshape(shape)
    best3 = best_q.reshape(*shape, ch.nv)
    m0 = w.joint_margin_rad
    lo_b, hi_b = ch.lower + m0, ch.upper - m0
    failed = np.zeros(shape, bool)
    n_refined = 0
    kernel = np.ones((3, 3, 3), bool)
    for shell in range(w.refine_shells):
        occ = margin3 >= 0
        frontier = ndimage.binary_dilation(occ, structure=kernel) & ~occ & ~failed
        idx = np.argwhere(frontier)
        if len(idx) == 0:
            break
        # seed from the best-margin occupied neighbour
        best_m = np.full(len(idx), -2.0)
        seed_q = np.zeros((len(idx), ch.nv))
        for d in np.ndindex(3, 3, 3):
            off = np.array(d) - 1
            if not off.any():
                continue
            nb = idx + off
            inb = np.all((nb >= 0) & (nb < np.array(shape)), axis=1)
            nbc = np.clip(nb, 0, np.array(shape) - 1)
            m_nb = np.where(inb, margin3[tuple(nbc.T)], -2.0)
            upd = m_nb > best_m
            best_m = np.where(upd, m_nb, best_m)
            seed_q[upd] = best3[tuple(nbc[upd].T)]
        q = np.zeros((len(idx), 29))
        q[:, ch.free_idx] = seed_q
        target = origin + (idx + 0.5) * v
        qn, err = ch.ik_position(q, target, lo_b, hi_b, iters=w.refine_iters)
        good = err < w.refine_tol_m
        xs = qn[:, ch.free_idx]
        gi = idx[good]
        margin3[tuple(gi.T)] = np.minimum(xs[good] - ch.lower, ch.upper - xs[good]).min(axis=1)
        best3[tuple(gi.T)] = xs[good]
        failed[tuple(idx[~good].T)] = True
        n_refined += int(good.sum())
        if verbose:
            print(f"  shell {shell}: frontier {len(idx)}, solved {int(good.sum())}")
        if not good.any():
            break
    occ_idx = np.flatnonzero(margin3.reshape(-1) >= 0)
    meta = dict(
        n_samples=n_samples, seed=seed, joint_margin_rad=m0, refine_shells=w.refine_shells, n_refined_voxels=n_refined,
        limits_source="SONIC MJCF g1_29dof_rev_1_0.xml (== DC g1_27dof.urdf == SONIC main.urdf, 0 differences > 1e-3 rad)",
        hand_tip=f"{tip}: {ch.tip_offset.tolist()} m in {arm}_wrist_yaw_link frame",
        pelvis_height_stand_m=w.pelvis_height_stand_m, frame="pelvis (upright; x fwd, y left, z up)",
        free_joints=[int(i) for i in ch.free_idx], git_sha=None, build_seconds=round(time.time() - t0, 1),
    )  # fmt: skip
    return WorkspaceMap(
        arm=arm, waist_yaw=waist_yaw, tip=tip, tip_offset=ch.tip_offset, origin=origin, voxel_m=v, shape=shape,
        count=np.minimum(count3, 65535).astype(np.uint16), margin=margin3.astype(np.float32),
        sigma_max=sigma.reshape(shape), seed_idx=occ_idx.astype(np.int32), seed_q=best3.reshape(-1, ch.nv)[occ_idx], meta=meta,
    )  # fmt: skip


def get_workspace(
    arm: str, waist_yaw: str = "fixed", tip: str | None = None, cfg: IKConfig | None = None, build_if_missing: bool = True
) -> WorkspaceMap:  # fmt: skip
    """Load (cached) the default map ``assets/workspace/g1_29_<arm>_<tip>_waist-<mode>.npz``; build + save it if absent.

    Example:
        >>> ws = get_workspace("right"); (ws.arm, ws.waist_yaw, ws.tip)
        ('right', 'fixed', 'rubber_hand')
    """
    cfg = cfg or default_config()
    tip = tip or cfg.workspace.tip
    key = (arm, waist_yaw, tip)
    with _LOCK:
        if key not in _CACHE:
            p = asset_path(arm, waist_yaw, tip, cfg)
            if p.exists():
                _CACHE[key] = load_workspace(p)
                for m in (0.0, cfg.ik.joint_margin_rad):  # warm the signed-distance caches (0.2 s each)
                    _CACHE[key].sdf(m)
            elif build_if_missing:
                ws = build_workspace(arm, waist_yaw, cfg, tip=tip)
                ws.save(p)
                _CACHE[key] = ws
                for m in (0.0, cfg.ik.joint_margin_rad):
                    ws.sdf(m)
            else:
                raise FileNotFoundError(p)
        return _CACHE[key]


def select_arm(y: float) -> str:
    """Benchmark arm rule: right arm for ``y <= 0``, left arm (mirrored workspace) for ``y > 0``.

    Example:
        >>> select_arm(-0.2), select_arm(0.0), select_arm(0.2)
        ('right', 'right', 'left')
    """
    return "left" if y > 1e-9 else "right"


def _to_pelvis(p, frame: str, pelvis_height_m: float) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
    if frame == "pelvis":
        return p
    if frame == "robot_base":
        return p - np.array([0.0, 0.0, pelvis_height_m])
    raise ValueError(f"frame must be 'pelvis' or 'robot_base' (use agentic_humanoids.frames to convert others), got {frame!r}")


def is_reachable(
    target_xyz, frame: str = "robot_base", arm: str = "auto", margin: float = 0.0, *,
    pelvis_height_m: float | None = None, joint_margin_rad: float | None = None, waist_yaw: str = "fixed",
    workspace: WorkspaceMap | None = None, cfg: IKConfig | None = None,
) -> ReachResult:  # fmt: skip
    """Is the hand tip able to reach ``target_xyz``? (voxel/trilinear lookup, well under 1 ms.)

    Args:
        target_xyz: ``(3,)`` m in ``frame`` (``pelvis`` | ``robot_base``; robot_base z = height above the floor).
        arm: ``right`` | ``left`` | ``auto`` (``select_arm(y)``: right for y <= 0, left mirrored for y > 0).
        margin: required spatial margin (m) inside the reachable set (0 = on the boundary counts as reachable).
        pelvis_height_m: pelvis height above the floor for ``robot_base`` queries (default: stand, 0.778 m).
        joint_margin_rad: required margin to every joint limit (default ``ik.joint_margin_rad`` = 0.05 rad).
        workspace: explicit map (else the default map of the chosen arm).

    Returns:
        :class:`ReachResult` ``(reachable, margin_m, reason)``; reason ``ok`` | ``near_limit`` (reachable only with a smaller
        joint margin) | ``out_of_reach`` | ``below_floor``.

    Example:
        >>> r = is_reachable([0.35, -0.15, 1.05], "robot_base", "auto"); (r.reachable, r.arm, r.reason)
        (True, 'right', 'ok')
        >>> ok, margin, why = is_reachable([0.35, 0.15, 1.05]); (ok, why)          # mirrored: left arm
        (True, 'ok')
        >>> is_reachable([1.5, 0.0, 1.0]).reason, is_reachable([0.4, 0.0, -0.1]).reason
        ('out_of_reach', 'below_floor')
    """
    cfg = cfg or default_config()
    h = cfg.workspace.pelvis_height_stand_m if pelvis_height_m is None else pelvis_height_m
    jm = cfg.ik.joint_margin_rad if joint_margin_rad is None else joint_margin_rad
    p = _to_pelvis(target_xyz, frame, h)
    if arm == "auto":
        arm = select_arm(float(p[0, 1]))
    ws = workspace or get_workspace(arm, waist_yaw, cfg=cfg)
    z_rb = float(p[0, 2] + h)
    sd = float(ws.sdf_at(p, jm)[0])
    if z_rb < cfg.workspace.floor_clearance_m:
        return ReachResult(False, sd, "below_floor", arm)
    if sd >= margin:
        return ReachResult(True, sd, "ok", arm)
    sd0 = float(ws.sdf_at(p, 0.0)[0])
    if sd0 >= margin:
        return ReachResult(False, sd, "near_limit", arm)
    return ReachResult(False, sd, "out_of_reach", arm)


def _max_rect(mask: np.ndarray) -> tuple[int, int, int, int, int]:
    """Largest all-True axis-aligned rectangle of a 2-D bool array: ``(area, r0, r1, c0, c1)`` (half-open).

    Example:
        >>> m = np.array([[1, 1, 0], [1, 1, 1]], bool); _max_rect(m)
        (4, 0, 2, 0, 2)
    """
    best = (0, 0, 0, 0, 0)
    ncols = mask.shape[1]
    h = np.zeros(ncols, int)
    for r in range(mask.shape[0]):
        h = np.where(mask[r], h + 1, 0)
        stack: list[int] = []
        for c in range(ncols + 1):
            cur = h[c] if c < ncols else 0
            while stack and h[stack[-1]] >= cur:
                top = stack.pop()
                left = stack[-1] + 1 if stack else 0
                area = int(h[top]) * (c - left)
                if area > best[0]:
                    best = (area, r - int(h[top]) + 1, r + 1, left, c)
            stack.append(c)
    return best


def reachable_box(
    arm: str = "right", frame: str = "robot_base", standoff_x: float | None = None, margin: float = 0.0, *,
    pelvis_height_m: float | None = None, joint_margin_rad: float | None = None, waist_yaw: str = "fixed",
    cfg: IKConfig | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Bounding box of the reachable set and, at a standoff depth ``x``, the largest fully-reachable (y, z) rectangle.

    Returns:
        ``{"bbox": {"lo": [x, y, z], "hi": [x, y, z]}, "rect": {"x", "y": [lo, hi], "z": [lo, hi], "area_m2"} | None, ...}`` in
        ``frame`` (``robot_base``: z above the floor).

    Example:
        >>> b = reachable_box("right", "robot_base", standoff_x=0.40)
        >>> sorted(b), b["rect"]["z"][1] > b["rect"]["z"][0]
        (['arm', 'bbox', 'frame', 'joint_margin_rad', 'margin_m', 'pelvis_height_m', 'rect'], True)
    """
    cfg = cfg or default_config()
    h = cfg.workspace.pelvis_height_stand_m if pelvis_height_m is None else pelvis_height_m
    jm = cfg.ik.joint_margin_rad if joint_margin_rad is None else joint_margin_rad
    ws = get_workspace(arm, waist_yaw, cfg=cfg)
    shift = np.array([0.0, 0.0, h if frame == "robot_base" else 0.0])
    ok = ws.sdf(jm) >= margin
    idx = np.argwhere(ok)
    lo = ws.origin + idx.min(axis=0) * ws.voxel_m + shift
    hi = ws.origin + (idx.max(axis=0) + 1) * ws.voxel_m + shift
    out: dict[str, Any] = dict(arm=arm, frame=frame, pelvis_height_m=h, joint_margin_rad=jm, margin_m=margin,
                               bbox={"lo": lo.round(3).tolist(), "hi": hi.round(3).tolist()}, rect=None)  # fmt: skip
    if standoff_x is not None:
        ys = ws.origin[1] + (np.arange(ws.shape[1]) + 0.5) * ws.voxel_m
        zs = ws.origin[2] + (np.arange(ws.shape[2]) + 0.5) * ws.voxel_m
        yy, zz = np.meshgrid(ys, zs, indexing="ij")
        pts = np.stack([np.full(yy.size, standoff_x), yy.ravel(), zz.ravel()], axis=1)
        m = (ws.sdf_at(pts, jm) >= margin).reshape(yy.shape)
        if frame == "robot_base":
            m &= (zz + h) >= cfg.workspace.floor_clearance_m
        area, r0, r1, c0, c1 = _max_rect(m)
        if area > 0:
            z_off = h if frame == "robot_base" else 0.0
            out["rect"] = dict(x=standoff_x, y=[round(float(ys[r0] - ws.voxel_m / 2), 3), round(float(ys[r1 - 1] + ws.voxel_m / 2), 3)],
                               z=[round(float(zs[c0] - ws.voxel_m / 2 + z_off), 3), round(float(zs[c1 - 1] + ws.voxel_m / 2 + z_off), 3)],
                               area_m2=round(area * ws.voxel_m**2, 4))  # fmt: skip
    return out


def proposal_grid(
    heights_z: tuple[float, ...] = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5), ys: tuple[float, ...] | None = None,
    standoffs: tuple[float, ...] = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55), pelvis_height_m: float | None = None,
    margin: float = 0.0, joint_margin_rad: float | None = None, arms: str = "auto", waist_yaw: str = "fixed",
    cfg: IKConfig | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Reachability of the proposal's button grid (z world, y lateral, standoff depth x), robot_base frame.

    ``arms``: ``auto`` (right for y <= 0, mirrored left for y > 0, the user's benchmark rule) or ``right`` (right arm only).

    Returns:
        ``{"z": [...], "y": [...], "x": [...], "reachable": bool array (nx, nz, ny), "n": int, "n_reachable": int, ...}``.

    Example:
        >>> g = proposal_grid(standoffs=(0.4,), heights_z=(1.1, 1.5))
        >>> g["reachable"].shape, bool(g["reachable"][0, 0].any()), bool(g["reachable"][0, 1].any())  # z=1.1 yes, z=1.5 no
        ((1, 2, 9), True, False)
    """
    cfg = cfg or default_config()
    ys = tuple(np.round(np.linspace(-0.4, 0.4, 9), 3)) if ys is None else ys
    h = cfg.workspace.pelvis_height_stand_m if pelvis_height_m is None else pelvis_height_m
    grid = np.zeros((len(standoffs), len(heights_z), len(ys)), bool)
    for i, x in enumerate(standoffs):
        for j, z in enumerate(heights_z):
            for k, y in enumerate(ys):
                arm = select_arm(y) if arms == "auto" else arms
                r = is_reachable([x, y, z], "robot_base", arm, margin, pelvis_height_m=h,
                                 joint_margin_rad=joint_margin_rad, waist_yaw=waist_yaw, cfg=cfg)  # fmt: skip
                grid[i, j, k] = r.reachable
    return dict(z=list(heights_z), y=[float(y) for y in ys], x=list(standoffs), reachable=grid, n=int(grid.size),
                n_reachable=int(grid.sum()), pelvis_height_m=h, margin_m=margin, arms=arms, waist_yaw=waist_yaw,
                joint_margin_rad=cfg.ik.joint_margin_rad if joint_margin_rad is None else joint_margin_rad)  # fmt: skip
