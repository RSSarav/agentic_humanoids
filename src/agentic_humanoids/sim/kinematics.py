"""MuJoCo forward kinematics of the SONIC G1 MJCF for scene placement (kick ball, sit chair).

Uses the same MJCF as the render module (``configs/render.yaml`` -> SONIC's ``g1_29dof_rev_1_0.xml``), so it needs
``mujoco`` (sonic env). No rendering, no GPU. Joint order = MuJoCo/SDK order (``CanonicalMotion.joint_names``),
root quaternion wxyz, metres.

Example:
    >>> import numpy as np
    >>> kin = G1Kinematics()
    >>> pts = kin.body_points(np.zeros(29), [0, 0, 0.793], [1, 0, 0, 0], "right_ankle_roll_link")
    >>> pts.shape[1], bool(pts[:, 2].min() < 0.05)
    (3, True)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class G1Kinematics:
    """Loaded G1 MJCF + helpers returning world-frame geometry of a body.

    Args:
        mjcf: MJCF path (default: the render module's configured G1 MJCF).

    Example:
        >>> G1Kinematics().body_pos(np.zeros(29), [0, 0, 0.793], [1, 0, 0, 0], "pelvis").round(3).tolist()
        [0.0, 0.0, 0.793]
    """

    def __init__(self, mjcf: str | None = None) -> None:
        import mujoco

        from agentic_humanoids.render.config import load_config, mjcf_path

        self._mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(mjcf or mjcf_path(load_config()))
        self.data = mujoco.MjData(self.model)

    def _set(self, q, root_pos, root_quat) -> None:
        self.data.qpos[:3] = np.asarray(root_pos, float)
        self.data.qpos[3:7] = np.asarray(root_quat, float)
        self.data.qpos[7:36] = np.asarray(q, float)
        self._mj.mj_kinematics(self.model, self.data)

    def body_pos(self, q, root_pos, root_quat, body: str) -> np.ndarray:
        """World position (3,) of a body frame.

        Example:
            >>> G1Kinematics().body_pos(np.zeros(29), [1, 0, 0.793], [1, 0, 0, 0], 'pelvis').round(3).tolist()
            [1.0, 0.0, 0.793]
        """
        self._set(q, root_pos, root_quat)
        return self.data.xpos[self.model.body(body).id].copy()

    def body_points(self, q, root_pos, root_quat, body: str) -> np.ndarray:
        """World-frame points of every geom of ``body``: mesh vertices, primitive-geom centres.

        Returns:
            (N, 3) array.

        Example:
            >>> G1Kinematics().body_points(np.zeros(29), [0, 0, 0.793], [1, 0, 0, 0], 'pelvis').shape[1]
            3
        """
        m, d = self.model, self.data
        self._set(q, root_pos, root_quat)
        bid = m.body(body).id
        out = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != bid:
                continue
            R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            if m.geom_type[g] == self._mj.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                out.append(m.mesh_vert[a:a + n] @ R.T + p)
            else:
                out.append(p[None])
        return np.concatenate(out, axis=0)


def load_canonical_npz(path: str | Path) -> dict:
    """Minimal reader of a CanonicalMotion ``.npz`` (``q, root_pos, root_quat, fps, meta``) without pydantic.

    Example (needs ``runs/import_dc``; run by ``tests/unit/test_sim_doctest_data.py``):
        >>> from agentic_humanoids.sim.paths import resolve                   # doctest: +SKIP
        >>> m = load_canonical_npz(resolve("runs/import_dc/Kick/11_n.npz"))  # doctest: +SKIP
        >>> m["q"].shape, m["meta"]["contact_frame"]                         # doctest: +SKIP
        ((215, 29), 37)
    """
    with np.load(str(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"])) if "meta_json" in z else {}
        return {"q": z["q"].astype(np.float64), "root_pos": z["root_pos"].astype(np.float64),
                "root_quat": z["root_quat"].astype(np.float64), "fps": float(z["fps"]), "meta": meta}
