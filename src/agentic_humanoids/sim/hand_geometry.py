"""Hand collision geometry of the SONIC G1 (merged Dex3 hand), expressed in the wrist_yaw_link frame.

In Isaac Lab the URDF importer merges fixed joints, so the palm and the (fixed) Dex3 fingers become part
of ``*_wrist_yaw_link``; their collision meshes stay. We therefore describe the hand as a vertex cloud in
the wrist_yaw_link frame. ``build_hand_vertices`` needs ``yourdfpy`` + ``trimesh`` (trajgen env) and is
run once by ``scripts/sim/build_hand_geometry.py``; ``load_hand_vertices`` only needs numpy.

Source of the geometry: submodules/GR00T-WholeBodyControl/gear_sonic/data/assets/robot_description/
urdf/g1/main.urdf (read-only; nothing is modified).

Example (reads the committed cache ``configs/sim/hand_collision_vertices.npz``):
    >>> V = load_hand_vertices("right")
    >>> V.shape[1], V.dtype.kind
    (3, 'f')
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import REPO_ROOT

ASSET_DIR = REPO_ROOT / "submodules/GR00T-WholeBodyControl/gear_sonic/data/assets/robot_description"
URDF = ASSET_DIR / "urdf/g1/main.urdf"
CACHE = REPO_ROOT / "configs/sim/hand_collision_vertices.npz"
HAND_LINK_KEYS = ("hand_palm", "hand_thumb", "hand_middle", "hand_index")


def build_hand_vertices(side: str) -> np.ndarray:
    """Collision-mesh vertices of the merged hand in the ``<side>_wrist_yaw_link`` frame.

    Args:
        side: "left" or "right".

    Returns:
        (N, 3) float array in metres.

    Example:
        >>> build_hand_vertices("right").shape[1]        # doctest: +SKIP
        3
    """
    import trimesh
    import yourdfpy

    urdf = yourdfpy.URDF.load(str(URDF), build_scene_graph=True, load_meshes=False)
    wrist = f"{side}_wrist_yaw_link"
    links = [wrist] + [n for n in urdf.link_map if n.startswith(f"{side}_") and any(k in n for k in HAND_LINK_KEYS)]
    out = []
    for ln in links:
        link = urdf.link_map[ln]
        T_l = urdf.get_transform(ln, wrist)
        for col in link.collisions:
            m = col.geometry.mesh
            if m is None:
                continue
            path = ASSET_DIR / m.filename.split("robot_description/")[-1]
            mesh = trimesh.load(str(path), force="mesh")
            v = np.asarray(mesh.vertices, dtype=np.float64)
            if m.scale is not None:
                v = v * np.asarray(m.scale)
            T_c = col.origin if col.origin is not None else np.eye(4)
            T = T_l @ T_c
            out.append(v @ T[:3, :3].T + T[:3, 3])
    return np.concatenate(out, axis=0)


def load_hand_vertices(side: str, path: str | Path = CACHE) -> np.ndarray:
    """Load the cached hand vertex cloud (wrist_yaw_link frame).

    Example:
        >>> load_hand_vertices("right").shape[1]
        3
    """
    return np.load(path)[side]
