"""MuJoCo scene: robot (+ optional translucent ghost robot) + primitive scene objects, EGL offscreen.

Hand geometry (config key ``hand``): ``dex3`` (default) replaces the MJCF's ``<side>_rubber_hand`` geom by the 8 Dex3 link
STLs of SONIC's Isaac asset (``urdf/g1/main.urdf``: fixed joints, so they are FIXED visual geoms on
``<side>_wrist_yaw_link``; nq stays 36). ``rubber`` keeps the MJCF unchanged (the pre-Dex3 behaviour).
"""
from __future__ import annotations

import functools
import os
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import REPO, mjcf_path
from .quat import rotmat_to_quat_wxyz

os.environ.setdefault("MUJOCO_GL", "egl")  # headless EGL (OSMesa does not work on this host)
import mujoco  # noqa: E402

NQ_ROBOT = 36  # 7 free-joint + 29 joints
_GEOM = {"box": mujoco.mjtGeom.mjGEOM_BOX, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
         "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}
HAND_MODES = ("rubber", "dex3")
DEFAULT_HAND = "dex3"
DEX3_LINKS = ("palm", "thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
DEX3_URDF = "submodules/GR00T-WholeBodyControl/gear_sonic/data/assets/robot_description/urdf/g1/main.urdf"
_DEX3_RGBA = [0.05, 0.05, 0.05, 1.0]  # main.urdf material "black" (used when a link has no color)


def hand_mode(cfg: Optional[dict]) -> str:
    """Validated hand mode of a render config (``cfg["hand"]``, default ``DEFAULT_HAND``).

    Example:
        >>> hand_mode({"hand": "rubber"}), hand_mode({})
        ('rubber', 'dex3')
        >>> hand_mode({"hand": "claw"})
        Traceback (most recent call last):
        ...
        ValueError: render config hand='claw' not in ('rubber', 'dex3')
    """
    mode = str((cfg or {}).get("hand") or DEFAULT_HAND)
    if mode not in HAND_MODES:
        raise ValueError(f"render config hand={mode!r} not in {HAND_MODES}")
    return mode


def _rpy_mat(rpy: Sequence[float]) -> np.ndarray:
    """URDF roll-pitch-yaw -> rotation matrix ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _origin(el: Optional[ET.Element]) -> Tuple[np.ndarray, np.ndarray]:
    if el is None:
        return np.zeros(3), np.eye(3)
    return (np.array([float(v) for v in el.get("xyz", "0 0 0").split()]),
            _rpy_mat(el.get("rpy", "0 0 0").split()))


@functools.lru_cache(maxsize=8)
def _dex3_geoms_cached(urdf_path: str, side: str) -> Tuple[Tuple[str, str, Tuple[float, ...], Tuple[float, ...],
                                                                Tuple[float, ...]], ...]:
    root = ET.parse(urdf_path).getroot()
    joint_of = {j.find("child").get("link"): j for j in root.findall("joint")}
    links = {lk.get("name"): lk for lk in root.findall("link")}
    wrist, out = f"{side}_wrist_yaw_link", []
    for short in DEX3_LINKS:
        name = f"{side}_hand_{short}_link"
        chain, cur = [], name
        while cur != wrist:
            j = joint_of.get(cur)
            if j is None:
                raise ValueError(f"{urdf_path}: {name} is not below {wrist}")
            if j.get("type") != "fixed":
                raise ValueError(f"{urdf_path}: joint {j.get('name')} is {j.get('type')}, Dex3 replay needs fixed joints")
            chain.append(j)
            cur = j.find("parent").get("link")
        p, R = np.zeros(3), np.eye(3)
        for j in reversed(chain):  # compose wrist -> link
            dp, dR = _origin(j.find("origin"))
            p, R = p + R @ dp, R @ dR
        vis = links[name].find("visual")
        dp, dR = _origin(vis.find("origin"))
        p, R = p + R @ dp, R @ dR
        mesh = os.path.basename(vis.find("geometry/mesh").get("filename"))
        col = vis.find("material/color")
        rgba = [float(v) for v in col.get("rgba").split()] if col is not None else _DEX3_RGBA
        out.append((name, mesh, tuple(p.tolist()), tuple(rotmat_to_quat_wxyz(R).tolist()), tuple(rgba)))
    return tuple(out)


def dex3_hand_geoms(side: str = "right", urdf_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """The 8 Dex3 visual meshes of one hand as fixed offsets in the ``<side>_wrist_yaw_link`` frame (from ``main.urdf``).

    Composes the URDF fixed-joint chain wrist_yaw -> palm -> finger links and each link's ``<visual><origin>``.
    Returns ``[{"link", "mesh" (STL basename), "pos" [3] m, "quat" [4] wxyz, "rgba" [4]}]`` in ``DEX3_LINKS`` order.

    Example:
        >>> g = {d["link"]: d for d in dex3_hand_geoms("right")}             # doctest: +SKIP
        >>> [round(v, 4) for v in g["right_hand_index_1_link"]["pos"]]       # doctest: +SKIP
        [0.165, -0.0046, 0.0285]
        >>> g["right_hand_palm_link"]["mesh"], g["right_hand_palm_link"]["quat"]  # doctest: +SKIP
        ('right_hand_palm_link.STL', [1.0, 0.0, 0.0, 0.0])
    """
    if side not in ("left", "right"):
        raise ValueError(f"side={side!r} not in ('left', 'right')")
    path = urdf_path or os.path.join(REPO, DEX3_URDF)
    path = path if os.path.isabs(path) else os.path.join(REPO, path)
    return [{"link": n, "mesh": m, "pos": list(p), "quat": list(q), "rgba": list(c)}
            for n, m, p, q, c in _dex3_geoms_cached(path, side)]


def apply_hand(spec: "mujoco.MjSpec", cfg: dict) -> "mujoco.MjSpec":
    """Apply ``cfg["hand"]`` to a robot spec loaded from ``mjcf_path(cfg)`` (in place; returns ``spec``).

    ``dex3``: per side, delete the ``<side>_rubber_hand`` geom (and its mesh asset) on ``<side>_wrist_yaw_link`` and add
    the 8 Dex3 STLs (``cfg["dex3_urdf"]`` offsets, meshes from the MJCF meshdir) as fixed, visual-only geoms
    (group 1, contype/conaffinity 0, density 0: no new bodies or joints, inertia unchanged). Colour: ``cfg["dex3_rgba"]``
    if set, else the URDF material. ``rubber``: no change.

    Example:
        >>> cfg = {"mjcf": "submodules/GR00T-WholeBodyControl/gear_sonic/data/assets/robot_description/mjcf/"
        ...        "g1_29dof_rev_1_0.xml", "hand": "dex3"}                                       # doctest: +SKIP
        >>> m = apply_hand(mujoco.MjSpec.from_file(mjcf_path(cfg)), cfg).compile()             # doctest: +SKIP
        >>> m.nq, m.geom("right_hand_index_1_link").bodyid == m.body("right_wrist_yaw_link").id  # doctest: +SKIP
        (36, True)
    """
    if hand_mode(cfg) == "rubber":
        return spec
    meshdir = os.path.normpath(os.path.join(os.path.dirname(mjcf_path(cfg)), spec.meshdir or ""))
    rgba_over = cfg.get("dex3_rgba")
    for side in ("left", "right"):
        body = spec.body(f"{side}_wrist_yaw_link")
        if body is None:
            raise ValueError(f"{mjcf_path(cfg)} has no body {side}_wrist_yaw_link")
        for g in [g for g in body.geoms if g.meshname == f"{side}_rubber_hand"]:
            spec.delete(g)
        rubber = spec.mesh(f"{side}_rubber_hand")
        if rubber is not None:
            spec.delete(rubber)
        for d in dex3_hand_geoms(side, cfg.get("dex3_urdf")):
            f = os.path.join(meshdir, d["mesh"])
            if not os.path.exists(f):
                raise FileNotFoundError(f"Dex3 mesh {f} missing (submodules/ not checked out?)")
            spec.add_mesh(name=d["link"], file=f)
            body.add_geom(name=d["link"], type=mujoco.mjtGeom.mjGEOM_MESH, meshname=d["link"], pos=d["pos"],
                          quat=d["quat"], rgba=list(rgba_over or d["rgba"]), contype=0, conaffinity=0, group=1,
                          density=0)
    return spec


def build_robot_spec(cfg: Optional[dict] = None) -> "mujoco.MjSpec":
    """Robot ``MjSpec`` from ``cfg["mjcf"]`` with the configured hand applied (see :func:`apply_hand`).

    Example:
        >>> from agentic_humanoids.render.config import load_config                         # doctest: +SKIP
        >>> build_robot_spec(load_config({"hand": "dex3"})).compile().nq                    # doctest: +SKIP
        36
    """
    from .config import load_config
    cfg = cfg or load_config()
    return apply_hand(mujoco.MjSpec.from_file(mjcf_path(cfg)), cfg)


@functools.lru_cache(maxsize=4)
def _robot_model(mjcf: str, hand: str, urdf: Optional[str], rgba: Optional[Tuple[float, ...]]) -> "mujoco.MjModel":
    cfg = {"mjcf": mjcf, "hand": hand, "dex3_urdf": urdf, "dex3_rgba": list(rgba) if rgba else None}
    return build_robot_spec(cfg).compile()


def hand_points(model: "mujoco.MjModel", side: str = "right", prefix: str = "") -> np.ndarray:
    """(N,3) vertices of the hand mesh geoms on ``<prefix><side>_wrist_yaw_link``, in that body's frame (metres).

    Hand geoms = every mesh geom on the wrist body except the wrist link's own mesh. ``points[:, 0].max()`` is how far
    the hand reaches ahead of the wrist along its +x (fingers): about 0.217 m for ``dex3``, 0.1733 m for ``rubber``.

    Example:
        >>> from agentic_humanoids.render.config import load_config                         # doctest: +SKIP
        >>> m = build_robot_spec(load_config({"hand": "dex3"})).compile()                   # doctest: +SKIP
        >>> round(float(hand_points(m, "right")[:, 0].max()), 4)                            # doctest: +SKIP
        0.217
    """
    bid = model.body(f"{prefix}{side}_wrist_yaw_link").id
    own = model.mesh(f"{prefix}{side}_wrist_yaw_link").id
    pts = []
    for g in range(model.ngeom):
        mid = int(model.geom_dataid[g])
        if model.geom_bodyid[g] != bid or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or mid == own:
            continue
        a, n = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, model.geom_quat[g])
        pts.append(model.geom_pos[g] + model.mesh_vert[a:a + n].astype(np.float64) @ R.reshape(3, 3).T)
    return np.concatenate(pts) if pts else np.zeros((0, 3))


class Scene:
    """Kinematic replay scene. Holds the compiled model, data and an EGL ``mujoco.Renderer``.

    Args:
        cfg: render config (see :func:`agentic_humanoids.render.config.load_config`).
        scene_objects: list of dicts ``{name, type: box|sphere|cylinder|capsule, pos [3], size [..],
            rgba [4], quat [4] wxyz optional, travel_axis [3] optional}``. Each is a mocap body (no physics).
        ghost: add a second, translucent copy of the robot (used for the reference in compare renders).

    The robot (and ghost) hand follows ``cfg["hand"]`` (``dex3`` default, ``rubber`` = MJCF as shipped); nq is 36 per
    robot either way.

    Example:
        >>> sc = Scene(load_config({"size": [64, 48]}), [{"name": "wall", "type": "box", "pos": [1, 0, 1],
        ...            "size": [0.02, 1, 1]}])           # doctest: +SKIP
        >>> sc.model.nq                                    # doctest: +SKIP
        36
    """

    def __init__(self, cfg: dict, scene_objects: Optional[List[Dict[str, Any]]] = None, ghost: bool = False):
        self.cfg = cfg
        w, h = int(cfg["size"][0]), int(cfg["size"][1])
        spec = build_robot_spec(cfg)
        spec.visual.global_.offwidth = max(w, 640)
        spec.visual.global_.offheight = max(h, 480)
        self.has_ghost = ghost
        if ghost:
            child = build_robot_spec(cfg)
            spec.worldbody.add_frame().attach_body(child.body("pelvis"), "ghost_", "")
        self.objects: Dict[str, dict] = {}
        for i, o in enumerate(scene_objects or []):
            name = o.get("name", f"obj{i}")
            body = spec.worldbody.add_body(name=f"obj_{name}", mocap=True, pos=list(o["pos"]))
            if "quat" in o:
                body.quat = list(o["quat"])
            size = list(o["size"]) + [0.0] * (3 - len(o["size"]))
            body.add_geom(type=_GEOM[o.get("type", "box")], size=size, rgba=list(o.get("rgba", [0.8, 0.3, 0.2, 1])),
                          contype=0, conaffinity=0, group=2)
            self.objects[name] = o
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.mocap_id = {n: int(self.model.body_mocapid[self.model.body(f"obj_{n}").id]) for n in self.objects}
        if ghost:
            g = self.cfg["ghost"]
            root = self.model.body("ghost_pelvis").id
            for gid in range(self.model.ngeom):
                b = self.model.geom_bodyid[gid]
                while b != 0 and b != root:
                    b = self.model.body_parentid[b]
                if b == root:
                    rgba = self.model.geom_rgba[gid].copy()
                    rgba[:3] = 0.4 * rgba[:3] + 0.6 * np.asarray(g["rgb"])
                    rgba[3] = float(g["alpha"])
                    self.model.geom_rgba[gid] = rgba
        self.renderer = mujoco.Renderer(self.model, h, w)
        self.opt = mujoco.MjvOption()
        self.cam = mujoco.MjvCamera()

    def check_joint_order(self, robot: int = 0) -> bool:
        """True iff the model's actuated joint order equals ``MJ_JOINT_ORDER`` (guards the 29-dof contract)."""
        from .joints import MJ_JOINT_ORDER
        pre = "ghost_" if robot == 1 else ""
        names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
                 for j in range(self.model.njnt)]
        mine = [n[len(pre):] for n in names if n and n.startswith(pre) and "floating_base" not in n]
        if robot == 0:
            mine = [n for n in names if n and not n.startswith("ghost_") and "floating_base" not in n]
        return mine == MJ_JOINT_ORDER

    def set_robot(self, robot: int, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, q: np.ndarray) -> None:
        """Set one robot's free-joint pose and 29 joint angles (MuJoCo order) in ``data.qpos``."""
        o = robot * NQ_ROBOT
        self.data.qpos[o:o + 3] = root_pos
        self.data.qpos[o + 3:o + 7] = root_quat_wxyz
        self.data.qpos[o + 7:o + NQ_ROBOT] = q

    def set_object(self, name: str, pos: np.ndarray) -> None:
        """Move a mocap scene object to world position ``pos``."""
        self.data.mocap_pos[self.mocap_id[name]] = pos

    def render(self, lookat: Sequence[float]) -> np.ndarray:
        """Forward-kinematics + render one RGB frame (H,W,3 uint8) with the camera looking at ``lookat``."""
        c = self.cfg["camera"]
        self.cam.lookat[:] = lookat
        self.cam.distance, self.cam.azimuth, self.cam.elevation = c["distance"], c["azimuth"], c["elevation"]
        mujoco.mj_kinematics(self.model, self.data)
        self.renderer.update_scene(self.data, self.cam, self.opt)
        return self.renderer.render().copy()

    def close(self) -> None:
        """Free the EGL context."""
        try:
            self.renderer.close()
        except Exception:  # noqa: BLE001
            pass


def fk_body_positions(q: np.ndarray, root_pos: np.ndarray, root_quat_wxyz: np.ndarray,
                      body_names: Sequence[str], cfg: Optional[dict] = None) -> np.ndarray:
    """World positions (T,len(body_names),3) of MJCF bodies by MuJoCo forward kinematics (no rendering, no GPU).

    The model is the render robot (``cfg["hand"]`` applied, compiled once per config and cached). The hand mode only
    adds fixed geoms, so body positions are the same for ``dex3`` and ``rubber``.

    Example:
        >>> T = 2                                                         # doctest: +SKIP
        >>> p = fk_body_positions(np.zeros((T, 29)), np.tile([0, 0, .793], (T, 1)),
        ...                       np.tile([1., 0, 0, 0], (T, 1)), ["pelvis"])   # doctest: +SKIP
        >>> p.shape, round(float(p[0, 0, 2]), 3)                          # doctest: +SKIP
        ((2, 1, 3), 0.793)
    """
    from .config import load_config
    cfg = cfg or load_config()
    rgba = cfg.get("dex3_rgba")
    m = _robot_model(mjcf_path(cfg), hand_mode(cfg), cfg.get("dex3_urdf"), tuple(rgba) if rgba else None)
    d = mujoco.MjData(m)
    ids = [m.body(n).id for n in body_names]
    out = np.zeros((len(q), len(ids), 3))
    for t in range(len(q)):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:36] = root_pos[t], root_quat_wxyz[t], q[t]
        mujoco.mj_kinematics(m, d)
        out[t] = d.xpos[ids]
    return out
