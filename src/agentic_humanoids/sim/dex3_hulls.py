"""Per-link Dex3 hand collision hulls of SONIC's G1 asset, in the ``<side>_wrist_yaw_link`` frame.

In Isaac Lab the URDF importer merges fixed joints, so the palm and the fixed Dex3 finger links all become collision
shapes of ONE PhysX body, ``<side>_wrist_yaw_link``; each link mesh becomes one convex hull (the importer's default
``collider_type="convex_hull"``, at most 64 vertices = PhysX's default hull vertex limit; in ``main.urdf`` the visual
and the collision of every hand link name the same STL). This module keeps those hulls per link so that

* a PhysX contact point on the merged hand body can be attributed to the finger link that made it
  (:func:`nearest_link`), and
* telemetry without contact data can be checked geometrically (``contact_offline.py``: the hulls, rigidly attached
  to the recorded wrist pose, must reach the moved cap face).

The hulls are rebuilt here with the same 64-vertex budget (greedy farthest-vertex simplification of the mesh hull,
seeded with the extreme points, so e.g. the fingertip front x = 0.217 m is exact). The cache
``configs/sim/dex3_link_hulls.npz`` is written once by ``scripts/sim/build_dex3_link_hulls.py`` (needs ``trimesh`` +
``scipy``); loading it needs only numpy (surface samples are generated at load time).

Example (reads the cache):
    >>> h = load_link_hulls()
    >>> len(h), round(float(h["right_hand_index_1_link"].vertices[:, 0].max()), 3)
    (18, 0.217)
    >>> nearest_link(np.array([[0.215, -0.005, 0.03], [0.215, -0.005, -0.03], [0.10, 0.0, 0.0]]), "right")
    ['right_hand_index_1_link', 'right_hand_middle_1_link', 'right_hand_palm_link']
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import REPO_ROOT

ASSET_DIR = REPO_ROOT / "submodules/GR00T-WholeBodyControl/gear_sonic/data/assets/robot_description"
URDF = ASSET_DIR / "urdf/g1/main.urdf"
MESHES = ASSET_DIR / "meshes/g1"
CACHE = REPO_ROOT / "configs/sim/dex3_link_hulls.npz"
#: links merged into each side's wrist_yaw_link body (Isaac), in a fixed order (telemetry column order)
LINK_SUFFIXES = ("wrist_yaw_link", "hand_palm_link", "hand_thumb_0_link", "hand_thumb_1_link", "hand_thumb_2_link",
                 "hand_index_0_link", "hand_index_1_link", "hand_middle_0_link", "hand_middle_1_link")
#: all 18 hand links, left then right (the per-link force columns of ``cap_link_force_n``)
HAND_LINKS = tuple(f"{s}_{x}" for s in ("left", "right") for x in LINK_SUFFIXES)
#: the PhysX bodies that carry those links (one per side)
HAND_BODIES = ("left_wrist_yaw_link", "right_wrist_yaw_link")
HULL_VERTEX_LIMIT = 64
SAMPLE_SPACING_M = 0.002


@dataclass(frozen=True)
class LinkHull:
    """Convex collision hull of one hand link in its side's wrist_yaw_link frame.

    Attributes:
        name: URDF link name, e.g. ``right_hand_index_1_link``.
        side: ``left`` or ``right``.
        vertices: (V <= 64, 3) hull vertices (m).
        equations: (F, 4) outward plane equations ``n.x + b`` (<= 0 inside).
        simplices: (F, 3) vertex indices of the hull triangles.
        samples: (S, 3) points on the hull surface (<= 2 mm apart) incl. the vertices.

    Example:
        >>> load_link_hulls()["left_hand_palm_link"].side
        'left'
    """

    name: str
    side: str
    vertices: np.ndarray
    equations: np.ndarray
    simplices: np.ndarray
    samples: np.ndarray


def hand_side(link: str) -> str:
    """``left``/``right`` of a hand link or body name.

    Example:
        >>> hand_side("right_hand_thumb_2_link"), hand_side("left_wrist_yaw_link")
        ('right', 'left')
    """
    return "left" if link.startswith("left_") else "right"


def _link_offsets(root: ET.Element, side: str) -> dict[str, np.ndarray]:
    parent = {j.find("child").get("link"): (j.find("parent").get("link"), j.find("origin"), j.get("type"))
              for j in root.findall("joint")}  # fmt: skip
    wrist, out = f"{side}_wrist_yaw_link", {}
    for suffix in LINK_SUFFIXES:
        name, off, cur = f"{side}_{suffix}", np.zeros(3), f"{side}_{suffix}"
        while cur != wrist:
            p, o, jt = parent[cur]
            if jt != "fixed" or o.get("rpy", "0 0 0").split() != ["0", "0", "0"]:
                raise ValueError(f"{cur}: hand joints must be fixed pure translations (got {jt}, rpy={o.get('rpy')})")
            off, cur = off + np.array([float(v) for v in o.get("xyz").split()]), p
        out[name] = off
    return out


def limited_hull(points: np.ndarray, limit: int = HULL_VERTEX_LIMIT) -> np.ndarray:
    """Greedy simplification of a point set's convex hull to ``limit`` vertices (needs scipy).

    Seeds with the 6 axis-extreme points, then repeatedly adds the point farthest outside the current hull.

    Example:
        >>> cube = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
        >>> len(limited_hull(np.vstack([cube, [[0.5, 0.5, 0.5]]]), 64))
        8
    """
    from scipy.spatial import ConvexHull

    p = np.asarray(points, float)
    keep = sorted({int(i) for a in range(3) for i in (p[:, a].argmin(), p[:, a].argmax())})
    while len(keep) < limit:
        try:
            eq = ConvexHull(p[keep]).equations
        except Exception:  # noqa: BLE001 - degenerate seed (coplanar): add the point farthest from the seed centroid
            keep.append(int(np.linalg.norm(p - p[keep].mean(0), axis=1).argmax()))
            continue
        d = (p @ eq[:, :3].T + eq[:, 3]).max(axis=1)
        i = int(d.argmax())
        if d[i] <= 1e-6:
            break
        keep.append(i)
    return p[keep]


def build_link_hulls() -> dict[str, LinkHull]:
    """Build every hand link's 64-vertex convex hull from ``main.urdf`` (needs trimesh + scipy; submodule read-only).

    Example:
        >>> sorted(build_link_hulls())[:1]          # doctest: +SKIP
        ['left_hand_index_0_link']
    """
    import trimesh
    from scipy.spatial import ConvexHull

    root = ET.parse(URDF).getroot()
    links = {lk.get("name"): lk for lk in root.findall("link")}
    out: dict[str, LinkHull] = {}
    for side in ("left", "right"):
        for name, off in _link_offsets(root, side).items():
            col = links[name].find("collision")
            org = col.find("origin")
            if org is not None and (org.get("rpy", "0 0 0").split() != ["0", "0", "0"] or org.get("xyz", "0 0 0").split() != ["0", "0", "0"]):
                raise ValueError(f"{name}: collision origin must be identity")
            mesh = trimesh.load(str(MESHES / col.find("geometry/mesh").get("filename").split("/")[-1]), force="mesh")
            v = limited_hull(np.asarray(trimesh.convex.convex_hull(np.asarray(mesh.vertices, float) + off).vertices))
            h = ConvexHull(v)
            v, remap = v[h.vertices], {int(o): k for k, o in enumerate(h.vertices)}
            simp = np.vectorize(remap.get)(h.simplices)
            out[name] = LinkHull(name, side, v, h.equations, simp, _surface_samples(v, simp))
    return out


def _surface_samples(v: np.ndarray, simplices: np.ndarray, spacing: float = SAMPLE_SPACING_M) -> np.ndarray:
    pts = [v]
    for a, b, c in v[simplices]:
        n = max(1, int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / spacing)))
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        m = (i + j) <= n
        pts.append(a + np.outer(i[m] / n, b - a) + np.outer(j[m] / n, c - a))
    return np.concatenate(pts)


def save_link_hulls(hulls: dict[str, LinkHull], path: str | Path = CACHE) -> Path:
    """Write the hull cache npz (vertices, plane equations, triangles per link).

    Example:
        >>> save_link_hulls(build_link_hulls())          # doctest: +SKIP
        PosixPath('.../configs/sim/dex3_link_hulls.npz')
    """
    arrs: dict[str, np.ndarray] = {"links": np.array(list(hulls))}
    for n, h in hulls.items():
        arrs |= {f"{n}/vertices": h.vertices, f"{n}/equations": h.equations, f"{n}/simplices": h.simplices.astype(np.int16)}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrs)
    return Path(path)


@lru_cache(maxsize=4)
def load_link_hulls(path: str | Path = CACHE) -> dict[str, LinkHull]:
    """Load the cached hulls (``{link name: LinkHull}``, 18 links, float64) and sample their surfaces.

    Example:
        >>> sorted(load_link_hulls())[-1]
        'right_wrist_yaw_link'
    """
    z = np.load(path)
    out = {}
    for n in [str(x) for x in z["links"]]:
        v, s = z[f"{n}/vertices"].astype(np.float64), z[f"{n}/simplices"].astype(np.int64)
        out[n] = LinkHull(n, hand_side(n), v, z[f"{n}/equations"].astype(np.float64), s, _surface_samples(v, s))
    return out


def signed_distance(hull: LinkHull, pts: np.ndarray) -> np.ndarray:
    """Approximate signed distance (m) of points (wrist frame) to a hull: max over its planes (exact inside, a lower
    bound outside; enough to rank links).

    Example:
        >>> h = load_link_hulls()["right_hand_index_1_link"]
        >>> bool(signed_distance(h, np.array([[0.30, 0.0, 0.0]]))[0] > 0.05)
        True
    """
    p = np.atleast_2d(np.asarray(pts, float))
    return (p @ hull.equations[:, :3].T + hull.equations[:, 3]).max(axis=1)


def nearest_link(pts: np.ndarray, side: str, hulls: dict[str, LinkHull] | None = None) -> list[str]:
    """Hand link of ``side`` whose hull is closest to each point (points in that side's wrist_yaw_link frame).

    Example:
        >>> nearest_link(np.array([[0.065, 0.11, 0.0]]), "right")
        ['right_hand_thumb_2_link']
    """
    hulls = hulls or load_link_hulls()
    names = [n for n, h in hulls.items() if h.side == side]
    d = np.stack([signed_distance(hulls[n], pts) for n in names], axis=1)
    return [names[i] for i in d.argmin(axis=1)]
