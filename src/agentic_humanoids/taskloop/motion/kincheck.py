"""Kinematic MuJoCo check of a whole-body clip: floor penetration and self-collision, frame by frame.

The export checks (``safety.whole_body``) test body points against the floor and the CoM against the feet with the
repository's numpy FK; they do not test the robot's collision geometry. This replays a clip KINEMATICALLY (``qpos``
set per frame, ``mj_forward``, no dynamics) in a MuJoCo model of the robot -- the sim robot's scene
(:mod:`agentic_humanoids.sim.sim_robot_scene`: SONIC's G1 + the Inspire hands) -- and reports the contacts MuJoCo's
collision detection finds with a negative distance (penetration):

* ``floor``: a robot geom inside the floor plane (world body geoms), the feet (``*ankle_roll_link``) excluded;
* ``self``: two robot geoms overlapping. ``as_simulated`` uses the model's own contype / conaffinity / exclude pairs
  (what the physics will push apart); with ``all_pairs=True`` every robot geom pair is tested (MuJoCo still skips
  parent-child pairs) and only pairs that do NOT already overlap in the first frame (a standing pose) are reported;
* ``objects``: any other world body (box, table) -- moved out of the way with ``park``.

Example (a two-body model: a capsule 'leg' and a free 'pelvis' box lowered into the floor):
    >>> import mujoco, numpy as np
    >>> xml = '''<mujoco><worldbody><geom name="floor" type="plane" size="2 2 .1"/>
    ...   <body name="pelvis"><freejoint name="floating_base_joint"/><geom type="box" size=".1 .1 .05"/>
    ...   <body name="left_knee_link" pos="0 0 -.2"><joint name="left_knee_joint" axis="0 1 0"/>
    ...   <geom type="capsule" size=".03" fromto="0 0 0 0 0 -.2"/></body></body></worldbody></mujoco>'''
    >>> m = mujoco.MjModel.from_xml_string(xml)
    >>> rp = np.array([[0, 0, 0.6], [0, 0, 0.3]]); rq = np.tile([1.0, 0, 0, 0], (2, 1)); q = np.zeros((2, 1))
    >>> r = kinematic_contacts(m, q, rp, rq, joint_names=["left_knee_joint"])
    >>> r["floor"]["frames"], r["floor"]["max_penetration_m"], r["floor"]["first_frame"], r["floor"]["bodies"]
    (1, 0.13, 1, ['left_knee_link'])
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["kinematic_contacts", "check_motion_in_scene", "ArmCollision", "find_scene"]


def _root_body(m: Any, b: int) -> int:
    while m.body_parentid[b] != 0:
        b = int(m.body_parentid[b])
    return b


def kinematic_contacts(model: Any, q: np.ndarray, root_pos: np.ndarray, root_quat: np.ndarray, *, joint_names: list[str],
                       free_joint: str = "floating_base_joint", robot_root: str = "pelvis", all_pairs: bool = False,
                       park: dict[str | int, list[float]] | None = None, foot_suffix: str = "ankle_roll_link",
                       tol_m: float = 1e-4, extra_qpos: dict[str, float] | None = None) -> dict[str, Any]:  # fmt: skip
    """Replay ``q`` (T, J joints named ``joint_names``), ``root_pos`` (T, 3), ``root_quat`` (T, 4 wxyz) kinematically in
    ``model`` (a ``mujoco.MjModel``; changed in place when ``all_pairs``: use a fresh copy) and report the penetrating
    contacts per class (``floor`` / ``self`` / ``objects``): ``frames`` (count), ``first_frame``, ``max_penetration_m``
    (rounded to 1e-4), ``bodies`` / ``pairs`` and ``detail`` (per body or pair, deepest first: ``max_penetration_m``,
    ``first_frame``, ``last_frame``, ``frames``). ``park``: free-joint name or id -> qpos (7) for world objects to move away;
    ``extra_qpos``: joint name -> value (e.g. Inspire fingers open). Example: see the module docstring.
    """
    import mujoco

    d = mujoco.MjData(model)
    fj = model.joint(free_joint)
    adr = [int(model.joint(n).qposadr[0]) for n in joint_names]
    robot = _root_body(model, int(model.body(robot_root).id))
    is_robot = np.array([b != 0 and _root_body(model, b) == robot for b in range(model.nbody)])
    bname = [model.body(b).name for b in range(model.nbody)]
    if all_pairs:
        rg = np.flatnonzero(is_robot[model.geom_bodyid])
        model.geom_contype[rg] = 1
        model.geom_conaffinity[rg] = 1
        model.exclude_signature[:] = 0  # world-world: never a candidate pair
    out: dict[str, Any] = {k: {"frames": 0, "first_frame": None, "max_penetration_m": 0.0, "bodies": set(), "pairs": set()}
                           for k in ("floor", "self", "objects")}  # fmt: skip
    detail: dict[tuple[str, Any], list[Any]] = {}  # (class, key) -> [max depth, first frame, last frame, frames]
    baseline: set[tuple[str, str]] = set()
    for t in range(len(q)):
        mujoco.mj_resetData(model, d)
        for name, qp in (park or {}).items():
            a = int(model.joint(name).qposadr[0])
            d.qpos[a : a + 7] = qp
        for name, v in (extra_qpos or {}).items():
            d.qpos[int(model.joint(name).qposadr[0])] = v
        a0 = int(fj.qposadr[0])
        d.qpos[a0 : a0 + 3] = root_pos[t]
        d.qpos[a0 + 3 : a0 + 7] = root_quat[t]
        d.qpos[adr] = q[t]
        mujoco.mj_forward(model, d)
        hit: dict[str, float] = {}
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist >= -tol_m:
                continue
            b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
            r1, r2 = bool(is_robot[b1]), bool(is_robot[b2])
            if r1 and r2:
                pair = tuple(sorted((bname[b1], bname[b2])))
                if t == 0:
                    baseline.add(pair)
                    continue
                if all_pairs and pair in baseline:
                    continue
                cls, key = "self", pair
            elif r1 or r2:
                rb, ob = (b1, b2) if r1 else (b2, b1)
                if ob == 0:
                    if bname[rb].endswith(foot_suffix):
                        continue
                    cls, key = "floor", bname[rb]
                else:
                    cls, key = "objects", (bname[rb], bname[ob])
            else:
                continue
            o = out[cls]
            o["bodies" if cls == "floor" else "pairs"].add(key)
            o["max_penetration_m"] = max(o["max_penetration_m"], float(-c.dist))
            hit[cls] = 1.0
            e = detail.setdefault((cls, key), [0.0, t, t, 0])
            e[0] = max(e[0], float(-c.dist))
            e[3] += int(e[2] != t or e[3] == 0)
            e[2] = t
        for cls in hit:
            out[cls]["frames"] += 1
            if out[cls]["first_frame"] is None:
                out[cls]["first_frame"] = t
    for o in out.values():
        o["max_penetration_m"] = round(o["max_penetration_m"], 4)
        o["bodies"] = sorted(o["bodies"])
        o["pairs"] = sorted(list(p) for p in o["pairs"])
    for cls in ("floor", "self", "objects"):
        rows = [(k, e) for (c, k), e in detail.items() if c == cls]
        out[cls]["detail"] = [{"key": list(k) if isinstance(k, tuple) else k, "max_penetration_m": round(e[0], 4),
                               "first_frame": e[1], "last_frame": e[2], "frames": e[3]}
                              for k, e in sorted(rows, key=lambda r: -r[1][0])]  # fmt: skip
    out["frames"] = len(q)
    out["baseline_self_pairs"] = sorted(list(p) for p in baseline)
    return out


def check_motion_in_scene(scene_xml: str, motion: Any, *, park_box: bool = True) -> dict[str, Any]:
    """:func:`kinematic_contacts` of a ``CanonicalMotion`` (29 joints, MuJoCo order) in the sim robot's ``scene.xml``
    (``scene.json`` next to it names the joints), both as simulated and with every robot geom pair; the scene's box is
    parked 5 m away, every other joint (Inspire fingers) at its qpos 0 (open). Needs ``mujoco`` and a built scene
    (``python -m agentic_humanoids.sim.sim_robot_scene``); see ``scripts/taskloop/ground_reach_kincheck.py``.

    Example (skipped without a built scene)::

        check_motion_in_scene("assets/sim_robot/<hash>/scene.xml", load_npz("planted.npz"))["as_simulated"]["floor"]
    """
    import json
    from pathlib import Path

    import mujoco

    from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

    meta = json.loads((Path(scene_xml).parent / "scene.json").read_text())
    joints = list(G1_JOINT_NAMES)
    missing = [n for n in joints if n not in meta["joints"]]
    if missing:
        raise ValueError(f"scene has no joints {missing[:3]}...")
    q, rp, rq = (np.asarray(x, float) for x in (motion.q, motion.root_pos, motion.root_quat))
    res = {}
    for mode in ("as_simulated", "all_pairs"):
        model = mujoco.MjModel.from_xml_path(scene_xml)
        base = int(model.joint("floating_base_joint").id)  # the scene's objects have unnamed free joints: park by id
        free = [i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE and i != base]
        park = {i: [5.0 + 2.0 * k, 5.0, 0.5, 1.0, 0.0, 0.0, 0.0] for k, i in enumerate(free)} if park_box else None
        res[mode] = kinematic_contacts(model, q, rp, rq, joint_names=joints, all_pairs=mode == "all_pairs", park=park)
    return res


def find_scene(pattern: str | None) -> str | None:
    """Newest file matching ``pattern`` (a glob, relative to the repository root unless absolute), or None.

    Example:
        >>> find_scene(None) is None and find_scene("assets/no_such_dir/*/scene.xml") is None
        True
    """
    import glob
    import os
    from pathlib import Path

    from agentic_humanoids.common.runs import repo_root

    if not pattern:
        return None
    hits = glob.glob(pattern if os.path.isabs(pattern) else str(Path(repo_root()) / pattern))
    return max(hits, key=os.path.getmtime) if hits else None


class ArmCollision:
    """How deep one arm (``<hand>_shoulder_pitch_link`` and everything below it: forearm, wrist, hand, fingers) is
    inside the rest of the robot, pose by pose, with EVERY geom pair tested (the sim excludes hand-leg contacts, so the
    physics would let the fingers pass through a knee; a planned reach must not). Pairs that already overlap in the
    ``standing`` pose (model artefacts between neighbouring links) are ignored. World objects are parked away.

    ``model``: a ``mujoco.MjModel`` (changed in place: use a fresh one); ``joint_names``: the joints of ``q``'s columns.

    Example (a torso box, a 'leg' capsule in front of it and an arm that swings forward into the leg):
        >>> import mujoco, numpy as np
        >>> xml = '''<mujoco><worldbody><body name="pelvis" pos="0 0 1"><freejoint name="floating_base_joint"/>
        ...   <geom type="box" size=".1 .1 .2"/>
        ...   <body name="left_knee_link" pos=".3 0 -.1"><joint name="left_knee_joint" axis="0 1 0"/>
        ...   <geom type="capsule" size=".04" fromto="0 -.3 0 0 .3 0"/></body>
        ...   <body name="right_shoulder_pitch_link" pos="0 -.2 .15"><joint name="right_shoulder_pitch_joint" axis="0 1 0"/>
        ...   <geom type="capsule" size=".03" fromto="0 0 0 0 0 -.4"/></body></body></worldbody></mujoco>'''
        >>> col = ArmCollision(mujoco.MjModel.from_xml_string(xml), ["right_shoulder_pitch_joint"])
        >>> rp = np.tile([0.0, 0, 1], (2, 1)); rq = np.tile([1.0, 0, 0, 0], (2, 1))
        >>> d, worst = col.depth(np.array([[0.0], [-0.9]]), rp, rq, "right")
        >>> d.round(3).tolist(), worst[:2]
        ([0.0, 0.061], ('left_knee_link', 'right_shoulder_pitch_link'))
    """

    def __init__(self, model: Any, joint_names: list[str], *, standing: Any | None = None, free_joint: str = "floating_base_joint",
                 robot_root: str = "pelvis", tol_m: float = 1e-4) -> None:  # fmt: skip
        import mujoco

        self._mj, self.m, self.d, self.tol = mujoco, model, mujoco.MjData(model), float(tol_m)
        m = model
        robot = _root_body(m, int(m.body(robot_root).id))
        self.is_robot = np.array([b != 0 and _root_body(m, b) == robot for b in range(m.nbody)])
        rg = np.flatnonzero(self.is_robot[m.geom_bodyid])
        m.geom_contype[rg] = 1
        m.geom_conaffinity[rg] = 1
        m.exclude_signature[:] = 0
        self.bname = [m.body(b).name for b in range(m.nbody)]
        self.adr = [int(m.joint(n).qposadr[0]) for n in joint_names]
        base = m.joint(free_joint)
        self.a0 = int(base.qposadr[0])
        self.park = [int(m.jnt_qposadr[i]) for i in range(m.njnt)
                     if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE and i != int(base.id)]  # fmt: skip
        self._arm: dict[str, np.ndarray] = {}
        self.baseline: set[tuple[int, int]] = set()
        if standing is not None:
            q, rp, rq = standing
            self.baseline = {k for k, _ in self._pairs(np.asarray(q, float), np.asarray(rp, float), np.asarray(rq, float))}

    @classmethod
    def from_scene(cls, scene_xml: str, standing: Any | None = None) -> ArmCollision:
        """Of the sim robot's ``scene.xml`` (29 G1 joints in MuJoCo order); ``standing`` = (q, root_pos, root_quat)."""
        import mujoco

        from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

        return cls(mujoco.MjModel.from_xml_path(str(scene_xml)), list(G1_JOINT_NAMES), standing=standing)

    def _arm_bodies(self, hand: str) -> np.ndarray:
        if hand not in self._arm:
            top = int(self.m.body(f"{hand}_shoulder_pitch_link").id)
            inside = np.zeros(self.m.nbody, bool)
            for b in range(self.m.nbody):
                a = b
                while a != 0 and a != top:
                    a = int(self.m.body_parentid[a])
                inside[b] = a == top
            self._arm[hand] = inside
        return self._arm[hand]

    def _pairs(self, q: np.ndarray, rp: np.ndarray, rq: np.ndarray) -> list[tuple[tuple[int, int], float]]:
        mj, m, d = self._mj, self.m, self.d
        mj.mj_resetData(m, d)
        for k, a in enumerate(self.park):
            d.qpos[a : a + 7] = [5.0 + 2.0 * k, 5.0, 0.5, 1.0, 0.0, 0.0, 0.0]
        d.qpos[self.a0 : self.a0 + 3] = rp
        d.qpos[self.a0 + 3 : self.a0 + 7] = rq
        d.qpos[self.adr] = q
        mj.mj_forward(m, d)
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist >= -self.tol:
                continue
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if self.is_robot[b1] and self.is_robot[b2]:
                out.append(((min(b1, b2), max(b1, b2)), float(-c.dist)))
        return out

    def depth(self, q: Any, root_pos: Any, root_quat: Any, hand: str) -> tuple[np.ndarray, tuple[str, str, float, int] | None]:
        """Deepest penetration (m) of ``hand``'s arm into a robot body outside that arm for each pose of ``q`` (N, J),
        ``root_pos`` (N, 3), ``root_quat`` (N, 4 wxyz), and the worst pair ``(body, body, depth_m, pose index)`` (None
        when nothing overlaps). Example: see the class docstring."""
        q, rp, rq = (np.atleast_2d(np.asarray(x, float)) for x in (q, root_pos, root_quat))
        arm = self._arm_bodies(hand)
        dep = np.zeros(len(q))
        worst: tuple[str, str, float, int] | None = None
        for t in range(len(q)):
            for (b1, b2), pen in self._pairs(q[t], rp[t], rq[t]):
                if arm[b1] == arm[b2] or (b1, b2) in self.baseline:
                    continue
                dep[t] = max(dep[t], pen)
                if worst is None or pen > worst[2]:
                    worst = (*sorted((self.bname[b1], self.bname[b2])), round(pen, 4), t)
        return dep, worst
