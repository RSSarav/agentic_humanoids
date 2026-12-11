"""Data of the page's 3D simulation view (the "UI version of the simulation", next to the chat, in the role of
CaP-X's Viser panel): the G1 robot, its meshes, its body poses over the run, and the scene's table / buckets / cubes.

* **Robot** (``sim3d.hand_model``): ``inspire`` = the real robot's G1 with the Inspire RH56DFTP hands
  (``sim.inspire_mujoco``: SONIC's URDF with Unitree's Inspire subtree, 24 finger joints), ``dex3`` = the MuJoCo model
  the ``render`` module builds (``configs/render.yaml``: SONIC's G1 MJCF with the Dex3 hand STLs as fixed visual
  geoms). Visual mesh geoms are drawn; the meshes are sent from the *compiled* model (the vertices MuJoCo uses, in
  each mesh's own frame; large ones simplified by :func:`cluster_mesh`), so no file path is ever served.
* **Poses**: forward kinematics runs on the server (``mujoco.mj_kinematics``, about 6 us a row) for each
  ``state.jsonl`` row (``root_pos``, ``root_quat_wxyz``, ``q[29]`` in MuJoCo order set by joint name, optional
  ``hand_q``; sim runs write them at ``events.state_hz``, real runs the MEASURED robot via ``real.measured_state``).
  The browser only places each body; it has no kinematics of its own.
* **Scene**: ``<run>/scene.json`` (the ``SceneSpec`` the episode ran, written by ``scripts/ui/run_episode.py``); for a
  run recorded without it, the task layout is rebuilt from the run folder name ``<task>_L<layout>_s<seed>``
  (:func:`scene_for_run`). Objects that move take their pose from the state rows.

Mesh wire format (:func:`encode_mesh`, little endian): ``b"AHM1"``, uint32 ``nvert``, uint32 ``nface``, uint32
index size (2 or 4), float32 ``min[3]``, float32 ``extent[3]``, uint16 vertices (``nvert*3``, quantized in the mesh's
bounding box: error <= extent / 131070), zero padding to 4 bytes, then the triangle indices.

Example:
    >>> import numpy as np
    >>> b = encode_mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0]], float), np.array([[0, 1, 2]]))
    >>> v, f = decode_mesh(b); bool(np.abs(v - [[0, 0, 0], [1, 0, 0], [0, 2, 0]]).max() < 1e-4), f.tolist()
    (True, [[0, 1, 2]])
"""

from __future__ import annotations

import json
import re
import struct
import threading
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"AHM1"
RUN_NAME = re.compile(r"^(?P<task>[A-Za-z0-9_]+?)_L(?P<layout>\d+)_s(?P<seed>\d+)$")


def encode_mesh(vert: np.ndarray, face: np.ndarray) -> bytes:
    """Quantized binary mesh (module doc). ``vert`` (n, 3) float, ``face`` (m, 3) int.

    Example: see the module doc.
    """
    v = np.asarray(vert, np.float64).reshape(-1, 3)
    f = np.asarray(face, np.int64).reshape(-1, 3)
    lo = v.min(axis=0) if len(v) else np.zeros(3)
    ext = (v.max(axis=0) - lo) if len(v) else np.zeros(3)
    ext = np.where(ext > 0, ext, 1e-9)
    qv = np.round((v - lo) / ext * 65535.0).astype("<u2")
    isz = 2 if len(v) <= 65536 else 4
    head = MAGIC + struct.pack("<3I", len(v), len(f), isz) + np.asarray([*lo, *ext], "<f4").tobytes()
    body = qv.tobytes()
    pad = b"\0" * ((-len(head) - len(body)) % 4)
    return head + body + pad + f.astype("<u2" if isz == 2 else "<u4").tobytes()


def decode_mesh(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`encode_mesh` (what the page does in JS).

    Example: see the module doc.
    """
    if data[:4] != MAGIC:
        raise ValueError("not an AHM1 mesh")
    nv, nf, isz = struct.unpack("<3I", data[4:16])
    lo_ext = np.frombuffer(data[16:40], "<f4").astype(np.float64)
    o = 40
    qv = np.frombuffer(data[o:o + 6 * nv], "<u2").reshape(-1, 3)
    o += 6 * nv
    o += (-o) % 4
    f = np.frombuffer(data[o:o + 3 * isz * nf], "<u2" if isz == 2 else "<u4").reshape(-1, 3)
    return lo_ext[:3] + qv / 65535.0 * lo_ext[3:], f.astype(np.int64)


def cluster_mesh(vert: np.ndarray, face: np.ndarray, cell_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Simplify a triangle mesh by vertex clustering: vertices in the same ``cell_m`` grid cell merge (at their mean),
    triangles that collapse are dropped. Shape error is below one cell; ``cell_m <= 0`` returns the mesh unchanged.

    Example (two points 0.4 mm apart merge on a 1 cm grid: one triangle remains, the duplicate and the sliver go):
        >>> v = np.array([[0, 0, 0], [0.0004, 0, 0], [1, 0, 0], [0, 1, 0]], float); f = np.array([[0, 2, 3], [1, 2, 3], [0, 1, 2]])
        >>> v2, f2 = cluster_mesh(v, f, 0.01); len(v2), f2.tolist()
        (3, [[0, 2, 1]])
    """
    v, f = np.asarray(vert, np.float64).reshape(-1, 3), np.asarray(face, np.int64).reshape(-1, 3)
    if cell_m <= 0 or not len(v):
        return v, f
    key = np.floor((v - v.min(axis=0)) / cell_m).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    nv = np.stack([np.bincount(inv, weights=v[:, k], minlength=n) for k in range(3)], axis=1) / cnt[:, None]
    nf = inv[f]
    keep = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    nf = nf[keep]
    if len(nf):  # the same triangle from several source triangles: keep one
        _, first = np.unique(np.sort(nf, axis=1), axis=0, return_index=True)
        nf = nf[np.sort(first)]
    used = np.unique(nf)
    remap = np.full(n, -1, np.int64)
    remap[used] = np.arange(len(used))
    return nv[used], remap[nf]


class RobotModel:
    """The G1 drawn in the 3D view: compiled once (about 2 s), then shared by every request.

    ``hand_model``: ``dex3`` (SONIC's G1 MJCF + Dex3 STLs, ``configs/render.yaml``) or ``inspire`` (the real robot's
    Inspire hands, :func:`agentic_humanoids.sim.inspire_mujoco.inspire_robot_spec`; 24 finger joints). Without the
    fetched Inspire files the model falls back to ``dex3`` and :meth:`summary` says why (``note``). The 29 body joints
    are set BY NAME (``MJCF_JOINT_NAMES``, SDK order), so a state row's ``q[29]`` means the same in both models. Inspire
    fingers: a row's ``hand_q`` ``{"left" | "right": 6 actuated radians, register order}`` (mimic joints follow); a
    side without it is drawn open (``open_registers`` of ``configs/sim/inspire_hand.yaml``). ``mesh_cell_m`` /
    ``simplify_min_faces``: served meshes are simplified (:func:`cluster_mesh`).

    Example (needs ``mujoco`` and the SONIC submodule's MJCF):
        >>> m = RobotModel()                                            # doctest: +SKIP
        >>> s = m.summary(); len(s["bodies"]), s["nq"], s["hand_model"]  # doctest: +SKIP
        (30, 36, 'dex3')
        >>> len(m.body_poses({"root_pos": [0, 0, 0.79], "root_quat_wxyz": [1, 0, 0, 0], "q": [0.0] * 29}))  # doctest: +SKIP
        30
        >>> RobotModel(hand_model="inspire").summary()["nq"]            # doctest: +SKIP
        60
    """

    def __init__(self, render_overrides: dict | None = None, hand_model: str = "dex3", mesh_cell_m: float = 0.0,
                 simplify_min_faces: int = 0) -> None:  # fmt: skip
        if hand_model not in ("dex3", "inspire"):
            raise ValueError(f"hand_model={hand_model!r} not in ('dex3', 'inspire')")
        self.render_overrides = render_overrides
        self.hand_model_requested = hand_model
        self.hand_model = hand_model
        self.note = ""
        self.mesh_cell_m, self.simplify_min_faces = float(mesh_cell_m), int(simplify_min_faces)
        self._lock = threading.Lock()
        self._m: Any = None
        self._mesh_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _spec(self) -> Any:
        if self.hand_model_requested == "inspire":
            from agentic_humanoids.sim.inspire_mujoco import inspire_robot_spec

            try:
                spec = inspire_robot_spec()
                self.hand_model = "inspire"
                return spec
            except FileNotFoundError as e:
                self.note = (f"Inspire hand files not fetched ({e}); drawing SONIC's Dex3 hands instead. "
                             "Run scripts/setup/fetch_inspire_hand.sh and restart the UI.")[:400]  # fmt: skip
                self.hand_model = "dex3"
        from agentic_humanoids.render.config import load_config
        from agentic_humanoids.render.scene import build_robot_spec

        return build_robot_spec(load_config(self.render_overrides))

    def _model(self) -> Any:
        with self._lock:
            if self._m is None:
                import mujoco

                from agentic_humanoids.schemas.g1_limits import MJCF_JOINT_NAMES
                from agentic_humanoids.sim.inspire_mujoco import joint_qpos_index

                m = self._spec().compile()
                mesh = mujoco.mjtGeom.mjGEOM_MESH
                geoms = [g for g in range(m.ngeom) if m.geom_type[g] == mesh and m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0]
                if not geoms:  # a model without visual-only geoms: draw its mesh geoms
                    geoms = [g for g in range(m.ngeom) if m.geom_type[g] == mesh]
                self._geoms = geoms
                self._bodies = sorted({int(m.geom_bodyid[g]) for g in geoms})
                self._meshes = sorted({int(m.geom_dataid[g]) for g in geoms})
                self._qadr = np.asarray(joint_qpos_index(m, list(MJCF_JOINT_NAMES)), np.int64)
                self._hands: dict[str, tuple[np.ndarray, Any]] = {}
                if self.hand_model == "inspire":
                    from agentic_humanoids.sim.inspire_hand import InspireHandConfig, all_joint_names

                    hc = InspireHandConfig.from_yaml()
                    self._hcfg = hc
                    for side in ("left", "right"):
                        self._hands[side] = (np.asarray(joint_qpos_index(m, all_joint_names(side, hc)), np.int64), None)
                self._d = mujoco.MjData(m)
                self._mj = mujoco
                self._m = m
            return self._m

    def _mesh(self, j: int) -> tuple[np.ndarray, np.ndarray]:
        """Vertices / faces of drawn mesh ``j`` as served (simplified when it has more than ``simplify_min_faces``)."""
        got = self._mesh_cache.get(j)
        if got is None:
            m = self._m
            v0, nv = int(m.mesh_vertadr[j]), int(m.mesh_vertnum[j])
            f0, nf = int(m.mesh_faceadr[j]), int(m.mesh_facenum[j])
            v, f = m.mesh_vert[v0:v0 + nv].astype(np.float64), m.mesh_face[f0:f0 + nf].astype(np.int64)
            if self.mesh_cell_m > 0 and nf > self.simplify_min_faces:
                v2, f2 = cluster_mesh(v, f, self.mesh_cell_m)
                if len(f2):  # never simplify a small part away
                    v, f = v2, f2
            got = self._mesh_cache[j] = (v, f)
        return got

    def summary(self) -> dict[str, Any]:
        """Bodies (in the order :meth:`body_poses` returns them), visual geoms (body index into ``bodies``, mesh id,
        pose in the body frame, rgba), the meshes (id, vertex / face counts as served), ``hand_model`` (the one drawn),
        ``fingers`` (Inspire: True) and ``note`` (why the requested hands are not drawn; "" when they are).

        Example: see the class docstring.
        """
        m = self._model()
        import mujoco

        bi = {b: i for i, b in enumerate(self._bodies)}
        name = lambda t, i: mujoco.mj_id2name(m, t, i) or f"{i}"  # noqa: E731
        with self._lock:
            sizes = {j: (len(self._mesh(j)[0]), len(self._mesh(j)[1])) for j in self._meshes}
        return {"nq": int(m.nq), "hand_model": self.hand_model, "fingers": bool(self._hands), "note": self.note,
                "bodies": [name(mujoco.mjtObj.mjOBJ_BODY, b) for b in self._bodies],
                "geoms": [{"body": bi[int(m.geom_bodyid[g])], "mesh": int(m.geom_dataid[g]),
                           "pos": np.round(m.geom_pos[g], 6).tolist(), "quat": np.round(m.geom_quat[g], 6).tolist(),
                           "rgba": np.round(m.geom_rgba[g], 3).tolist()} for g in self._geoms],
                "meshes": [{"id": j, "name": name(mujoco.mjtObj.mjOBJ_MESH, j), "nvert": sizes[j][0],
                            "nface": sizes[j][1]} for j in self._meshes]}  # fmt: skip

    def mesh_bytes(self, mesh_id: int) -> bytes | None:
        """:func:`encode_mesh` of one drawn mesh (None for any other id: the allow-list is the drawn meshes).

        Example: see the class docstring.
        """
        self._model()
        if mesh_id not in self._meshes:
            return None
        with self._lock:
            v, f = self._mesh(mesh_id)
        return encode_mesh(v, f)

    def hand_qpos(self, side: str, q6: Any = None) -> np.ndarray:
        """The 12 finger joint angles of ``side`` (actuated + mimic, ``sim.inspire_hand.all_joint_names`` order) for 6
        actuated radians in register order (None = the open hand). Empty for a model without Inspire fingers.

        Example (needs the fetched Inspire files)::

            >>> RobotModel(hand_model="inspire").hand_qpos("right").round(4).tolist()[4:6]   # doctest: +SKIP
            [0.0, 1.1641]
        """
        self._model()
        if side not in self._hands:
            return np.zeros(0)
        from agentic_humanoids.sim.inspire_hand import full_targets, registers_to_radians

        if q6 is None or len(q6) != 6:
            q6 = registers_to_radians(self._hcfg.open_registers, self._hcfg)
        return full_targets(np.asarray(q6, float), self._hcfg)

    def body_poses(self, row: dict[str, Any], decimals: int = 4) -> list[list[float]] | None:
        """World pose ``[x, y, z, qw, qx, qy, qz]`` of each drawn body for one state row (None if the row has no
        joint vector). Inspire fingers from ``row["hand_q"]`` (see the class docstring).

        Example: see the class docstring.
        """
        m = self._model()
        qpos = self.qpos(row)
        if qpos is None:
            return None
        with self._lock:
            d = self._d
            d.qpos[:] = qpos
            self._mj.mj_kinematics(m, d)
            out = np.concatenate([d.xpos[self._bodies], d.xquat[self._bodies]], axis=1)
        return np.round(out, decimals).tolist()

    def qpos(self, row: dict[str, Any]) -> np.ndarray | None:
        """The model's full ``qpos`` for one state row (free joint, the 29 body joints by name, Inspire fingers); None
        if the row has no joint vector.

        Example (needs ``mujoco`` and the SONIC MJCF)::

            >>> RobotModel().qpos({"root_pos": [0, 0, 0.79], "root_quat_wxyz": [1, 0, 0, 0], "q": [0.1] * 29})[[2, 7, 35]]  # doctest: +SKIP
            array([0.79, 0.1 , 0.1 ])
        """
        m = self._model()
        q = row.get("q")
        if q is None or row.get("root_pos") is None or row.get("root_quat_wxyz") is None:
            return None
        hq = row.get("hand_q") or {}
        out = np.zeros(m.nq)
        out[0:3] = row["root_pos"]
        out[3:7] = row["root_quat_wxyz"]
        n = min(len(q), len(self._qadr))
        out[self._qadr[:n]] = np.asarray(q[:n], float)
        for s, (adr, _) in self._hands.items():
            out[adr] = self.hand_qpos(s, hq.get(s))
        return out


class StateRows:
    """``<run>/state.jsonl`` read incrementally (a live run keeps appending; a line cut off mid-write waits for the
    next read) with the 3D frame of each row computed once.

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); p = d / "state.jsonl"
        >>> _ = p.write_text(json.dumps({"t_sim": 0.1, "objects": {"cube": [1, 0, 0.9, 1, 0, 0, 0]}}) + "\\n{\\"t_sim\\": 0.2")
        >>> s = StateRows(d); [f["t"] for f in s.frames(None, 0)]           # the half line is not read yet
        [0.1]
        >>> _ = open(p, "a").write("}\\n"); [f["t"] for f in s.frames(None, 0)]
        [0.1, 0.2]
    """

    def __init__(self, run_dir: str | Path, state_file: str = "state.jsonl") -> None:
        self.path = Path(run_dir) / state_file
        self.rows: list[dict[str, Any]] = []
        self.bytes_read = 0
        self._pos = 0
        self._frames: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def refresh(self) -> int:
        """Read the complete new lines; returns how many rows were added.

        Example: see the class docstring.
        """
        with self._lock:
            if not self.path.exists():
                return 0
            size = self.path.stat().st_size
            if size < self._pos:  # rewritten (a rerun into the same folder): start over
                self.rows, self._frames, self._pos, self.bytes_read = [], [], 0, 0
            if size == self._pos:
                return 0
            with open(self.path, "rb") as f:
                f.seek(self._pos)
                chunk = f.read(size - self._pos)
            end = chunk.rfind(b"\n") + 1
            n0 = len(self.rows)
            for line in chunk[:end].splitlines():
                try:
                    self.rows.append(json.loads(line))
                except ValueError:
                    continue
            self._pos += end
            self.bytes_read += end
            return len(self.rows) - n0

    def frames(self, robot: RobotModel | None, start: int, n_max: int = 100000) -> list[dict[str, Any]]:
        """3D frames of rows ``start ..`` (at most ``n_max``): ``{"k", "t" (sim s), "tw" (wall s), "vf" (video frame),
        "b" (body poses or None), "o" (object poses), "a" (attached), "src" (the row's ``source``: e.g. ``rt/lowstate``
        for a measured real-robot row, None for a simulator row), "hs" (where the finger angles came from)}``.

        Example: see the class docstring.
        """
        self.refresh()
        with self._lock:
            while len(self._frames) < len(self.rows):
                k = len(self._frames)
                r = self.rows[k]
                self._frames.append({"k": k, "t": r.get("t_sim"), "tw": r.get("t_wall"), "vf": r.get("video_frame"),
                                     "b": None if robot is None else robot.body_poses(r), "o": r.get("objects") or {},
                                     "a": r.get("attached"), "src": r.get("source"), "hs": r.get("hand_src")})  # fmt: skip
            return self._frames[max(0, start):max(0, start) + n_max]

    def row_bytes(self) -> float | None:
        """Mean size of a row on disk (bytes), None before the first row.

        Example:
            >>> StateRows("/nonexistent").row_bytes() is None
            True
        """
        self.refresh()
        return None if not self.rows else self.bytes_read / len(self.rows)


def _rotate_wxyz(q: Any, v: Any) -> np.ndarray:
    """``v`` rotated by the unit quaternion ``q`` (wxyz).

    Example:
        >>> (np.round(_rotate_wxyz([0.7071068, 0, 0, 0.7071068], [1, 0, 0]), 6) + 0.0).tolist()   # +90 deg about z: x -> y
        [0.0, 1.0, 0.0]
    """
    w, x, y, z = (float(a) for a in q)
    u, vv = np.array([x, y, z]), np.asarray(v, float)
    return vv + 2.0 * np.cross(u, np.cross(u, vv) + w * vv)


def standing_view(robot: RobotModel | None, sv: Any) -> dict[str, Any]:
    """The robot the 3D view draws when the run has no state rows (real runs): the G1 standing at the ``robot_base``
    origin (pelvis at ``sv.standing_pelvis_height_m``, ``q = 0``), and the arrow anchors of the event scene
    (``sv`` = ``configs/ui.yaml`` ``sim3d.scene_view``). Returns ``{"b": body poses or None, "anchors": {"pelvis",
    "left", "right": [x, y, z] robot_base}, "idx": {"pelvis" / "left" / "right": body index}, "source"}``; without the
    robot model the anchors are ``sv.fallback_palm_rb`` and the pelvis point.

    Example:
        >>> from agentic_humanoids.ui.config import SceneViewConfig
        >>> v = standing_view(None, SceneViewConfig()); v["b"], v["anchors"]["right"], v["source"]
        (None, [0.36, -0.15, 0.89], 'fallback')
        >>> standing_view(RobotModel(), SceneViewConfig())["anchors"]["right"]       # doctest: +SKIP
        [0.3598, -0.1487, 0.8882]
    """
    h = float(sv.standing_pelvis_height_m)
    out: dict[str, Any] = {"b": None, "anchors": {"pelvis": [0.0, 0.0, h], **{k: list(v) for k, v in sv.fallback_palm_rb.items()}},
                           "idx": {}, "source": "fallback"}  # fmt: skip
    if robot is None:
        return out
    try:
        names = robot.summary()["bodies"]
        poses = robot.body_poses({"root_pos": [0.0, 0.0, h], "root_quat_wxyz": [1.0, 0.0, 0.0, 0.0], "q": [0.0] * 29}, decimals=5)
    except Exception:  # noqa: BLE001 - no mujoco / MJCF: the fallback anchors
        return out
    if poses is None:
        return out
    out.update(b=poses, source="standing G1 (q = 0)")
    if sv.pelvis_body in names:
        i = names.index(sv.pelvis_body)
        out["idx"]["pelvis"], out["anchors"]["pelvis"] = i, [round(float(x), 4) for x in poses[i][:3]]
    for hand, body in sv.palm_bodies.items():
        if body in names:
            i = names.index(body)
            p = np.asarray(poses[i][:3]) + _rotate_wxyz(poses[i][3:7], sv.palm_offset_m)
            out["idx"][hand], out["anchors"][hand] = i, [round(float(x), 4) for x in p]
    return out


def scene_spec_for_run(run_dir: str | Path) -> tuple[Any, str | None]:
    """``(SceneSpec, source)`` of a run: ``<run>/scene.json``, else the configured task's layout rebuilt from the
    folder name ``<task>_L<layout>_s<seed>``; ``(None, None)`` when neither works.

    Example:
        >>> scene_spec_for_run("/nonexistent/not_a_task_name")
        (None, None)
    """
    from agentic_humanoids.sim.scenes.base import SceneSpec

    rd = Path(run_dir)
    p = rd / "scene.json"
    if p.is_file():
        try:
            return SceneSpec(**json.loads(p.read_text())), "scene.json"
        except Exception:  # noqa: BLE001 - a bad file falls back to the layout
            pass
    mt = RUN_NAME.match(rd.name)
    if mt is None:
        return None, None
    try:
        from agentic_humanoids.orchestrator.pick.config import load_pick_config
        from agentic_humanoids.orchestrator.pick.scenes import task_scene

        pc = load_pick_config()
        if mt["task"] not in pc.tasks:
            return None, None
        return (task_scene(pc, mt["task"], layout=int(mt["layout"])),
                f"rebuilt from the run name (task {mt['task']}, layout {mt['layout']})")
    except Exception:  # noqa: BLE001 - no scene: the view draws the robot only
        return None, None


def scene_for_run(run_dir: str | Path) -> dict[str, Any] | None:
    """The scene of a run for the 3D view (:func:`scene_spec_for_run`), None when there is none. Returns
    ``{"name", "source", "prims": SceneSpec.render_objects(), "objects": [{id, class, color, static}]}`` (prims are
    MuJoCo-style: box half sizes, sphere radius, cylinder radius + half length; world pose).

    Example:
        >>> scene_for_run("/nonexistent/not_a_task_name") is None
        True
    """
    spec, source = scene_spec_for_run(run_dir)
    if spec is None:
        return None
    return {"name": spec.name, "source": source, "prims": spec.render_objects(),
            "objects": [{"id": o.object_id, "class": o.class_name, "color": o.color_name, "static": o.static} for o in spec.objects]}


def write_scene(run_dir: str | Path, spec: Any) -> Path:
    """Write ``<run>/scene.json`` (a ``SceneSpec``) for the 3D view.

    Example:
        >>> import tempfile
        >>> from agentic_humanoids.sim.scenes.base import SceneSpec, SceneObjectSpec
        >>> d = Path(tempfile.mkdtemp())
        >>> _ = write_scene(d, SceneSpec(name="x", objects=[SceneObjectSpec(object_id="a", class_name="box", shape="box",
        ...                                                                 size=(0.1, 0.1, 0.1), pos=(0.5, 0, 0.9))]))
        >>> [p["name"] for p in scene_for_run(d)["prims"]], scene_for_run(d)["source"]
        (['a'], 'scene.json')
    """
    p = Path(run_dir) / "scene.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(spec.model_dump(mode="json")))
    return p
