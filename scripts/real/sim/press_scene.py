"""A solid press target for headless_sim.py (``--press-scene SPEC.json``): a spring-loaded button, a table and
box-shaped hands, so that a press in the sim is a contact with something, not a geometric test on the logged path.

numpy + mujoco only (the sim interpreter has no agentic_humanoids). SPEC.json is written by
``agentic_humanoids.real.press_sim.scene_spec``:

    {"button": {"size_m": [0.10, 0.10, 0.10], "cap_m": 0.02, "travel_m": 0.015, "stiffness_n_m": 300.0,
                "preload_n": 1.0, "damping_ns_m": 3.0, "cap_mass_kg": 0.05},
     "table": {"size_m": [0.6, 1.0], "thickness_m": 0.03},
     "hands": {"left_wrist_yaw_link": {"box_min_m": [...], "box_max_m": [...]}, "right_wrist_yaw_link": {...}},
     "contact_min_n": 0.5}

:func:`build` writes the scene: the upstream scene plus

* per wrist a box (``press_hand_left`` / ``press_hand_right``) of the mounted hand's size, massless (the hand's mass is
  ``--hand-mass``); the upstream model's own finger geoms stop colliding and are hidden;
* ``press_button`` (a mocap body; origin = the press point, x = into the face): a cap plate on a slide joint with a
  spring (``press_cap_slide``, 0 ... ``travel_m``) in front of a fixed housing;
* ``press_table`` (a mocap body; origin = middle of the near edge of the top, x = away from the robot).

Collision bits: the hand boxes touch the button and the table only (not the robot's own body); the robot's other
geoms touch them as they touch the floor.

:class:`Plugin` runs in the sim thread: when ``SPEC.place`` appears ({"button": {"pos", "yaw"}, "table": {"pos",
"yaw"} or null}, world frame) the two bodies are moved there (absent = parked far away), the cap is reset and the file
is renamed ``SPEC.place.done``; and it appends to ``SPEC.csv`` one row per ``every`` sim steps:

    wall_s,sim_s,travel_m,f_cap_n,cap_by,f_housing_n,housing_by,f_table_n,table_by,rx,ry,rz,lx,ly,lz

``f_*``: the largest contact force on that part within the row's steps and the robot part pressing hardest then (a
hand box's geom name, otherwise the body's name); ``r* / l*``: the centre of each hand box's front face (world).

Example (the model files are upstream's, so this is not a doctest)::

    xml = build("<GR00T-WholeBodyControl>/gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml", spec, "/tmp/p.xml")
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

FAR = (1000.0, 0.0, 0.0)  # where an unused button / table is parked
PARTS = ("cap", "housing", "table")


def _yaw_quat(yaw: float) -> list[float]:
    """wxyz quaternion of a rotation about z, e.g. ``_yaw_quat(0.0)`` -> ``[1.0, 0.0, 0.0, 0.0]``."""
    return [float(np.cos(0.5 * yaw)), 0.0, 0.0, float(np.sin(0.5 * yaw))]


def build(scene_path: str, spec: dict, out_xml: str) -> str:
    """Write ``out_xml`` = the scene at ``scene_path`` + hands, button and table of ``spec``; returns ``out_xml``."""
    import mujoco

    s = mujoco.MjSpec.from_file(scene_path)
    base = os.path.dirname(os.path.abspath(scene_path))
    for attr in ("meshdir", "texturedir"):  # the copy lives elsewhere: asset folders must not be relative to it
        d = getattr(s, attr, "") or ""
        setattr(s, attr, d if os.path.isabs(d) else os.path.normpath(os.path.join(base, d)))
    box = mujoco.mjtGeom.mjGEOM_BOX
    for g in s.geoms:  # the upstream model's hands: no contacts, not drawn
        if "_hand_" in (g.parent.name or ""):
            g.contype, g.conaffinity = 0, 0
            g.rgba = [0.0, 0.0, 0.0, 0.0]
    for body, h in spec["hands"].items():
        lo, hi = np.asarray(h["box_min_m"], float), np.asarray(h["box_max_m"], float)
        side = "left" if body.startswith("left") else "right"
        s.body(body).add_geom(name=f"press_hand_{side}", type=box, size=(0.5 * (hi - lo)).tolist(), pos=(0.5 * (lo + hi)).tolist(),
                              density=0.0, contype=4, conaffinity=0, rgba=[0.15, 0.15, 0.17, 1.0], friction=[0.8, 0.005, 0.0001])  # fmt: skip
    b = spec["button"]
    dx, wy, hz = (float(v) for v in b["size_m"])
    cap, travel = float(b["cap_m"]), float(b["travel_m"])
    k = float(b["stiffness_n_m"])
    button = s.worldbody.add_body(name="press_button", mocap=True, pos=list(FAR))
    button.add_geom(name="press_housing", type=box, size=[0.5 * (dx - cap - travel), 0.5 * wy, 0.5 * hz],
                    pos=[cap + travel + 0.5 * (dx - cap - travel), 0.0, 0.0], contype=0, conaffinity=5, rgba=[0.45, 0.45, 0.48, 1.0])  # fmt: skip
    button.add_geom(name="press_post", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.015, 0.25, 0.0], pos=[0.5 * dx, 0.0, -0.5 * hz - 0.25],
                    contype=0, conaffinity=0, rgba=[0.55, 0.55, 0.58, 1.0])  # fmt: skip
    cb = button.add_body(name="press_cap")
    cb.add_joint(name="press_cap_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1.0, 0.0, 0.0], range=[0.0, travel],
                 limited=mujoco.mjtLimited.mjLIMITED_TRUE, stiffness=k, springref=-float(b["preload_n"]) / k,
                 damping=float(b["damping_ns_m"]))  # fmt: skip
    cb.add_geom(name="press_cap", type=box, size=[0.5 * cap, 0.5 * wy, 0.5 * hz], pos=[0.5 * cap, 0.0, 0.0],
                mass=float(b["cap_mass_kg"]), contype=0, conaffinity=5, rgba=[0.85, 0.1, 0.1, 1.0], friction=[0.8, 0.005, 0.0001])  # fmt: skip
    cb.add_geom(name="press_mark", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.012, 0.001, 0.0], pos=[-0.001, 0.0, 0.0],
                quat=[0.7071068, 0.0, 0.7071068, 0.0], density=0.0, contype=0, conaffinity=0, rgba=[0.1, 0.9, 0.2, 1.0])  # fmt: skip
    t = spec["table"]
    td, tw, th = float(t["size_m"][0]), float(t["size_m"][1]), float(t["thickness_m"])
    table = s.worldbody.add_body(name="press_table", mocap=True, pos=list(FAR))
    table.add_geom(name="press_table", type=box, size=[0.5 * td, 0.5 * tw, 0.5 * th], pos=[0.5 * td, 0.0, -0.5 * th],
                   contype=0, conaffinity=5, rgba=[0.6, 0.5, 0.4, 1.0])  # fmt: skip
    s.compile()
    with open(out_xml, "w") as f:
        f.write(s.to_xml())
    return out_xml


class Plugin:
    """Placement and contact log of the press scene on a running sim (``env``: gear_sonic's sim env)."""

    def __init__(self, env, spec: dict, place_file: str, log_file: str):
        import mujoco

        self.mj, self.env, self.place_file = mujoco, env, place_file
        m = env.mj_model
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)  # noqa: E731
        self.part = {gid("press_cap"): "cap", gid("press_housing"): "housing", gid("press_table"): "table"}
        self.hand_geom = {gid(f"press_hand_{s}"): f"press_hand_{s}" for s in ("left", "right")}
        self.mocap = {n: int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"press_{n}")]) for n in ("button", "table")}
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "press_cap_slide")
        self.qadr, self.dadr = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        self.front = {}  # side -> (wrist body id, front-face centre in the wrist frame)
        for body, h in spec["hands"].items():
            lo, hi = np.asarray(h["box_min_m"], float), np.asarray(h["box_max_m"], float)
            self.front["left" if body.startswith("left") else "right"] = (
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body), np.array([hi[0], 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])]))
        self.min_n = float(spec.get("contact_min_n", 0.5))
        self.peak = {p: (0.0, "") for p in PARTS}
        new = not os.path.exists(log_file)
        self.log = open(log_file, "a", buffering=1)
        if new:
            self.log.write("wall_s,sim_s,travel_m,f_cap_n,cap_by,f_housing_n,housing_by,f_table_n,table_by,rx,ry,rz,lx,ly,lz\n")
        print(f"[sim] press scene: log {log_file}, placement {place_file}", flush=True)

    def _place(self) -> None:
        d = self.env.mj_data
        try:
            with open(self.place_file) as f:
                p = json.load(f)
            for n in ("button", "table"):
                q = p.get(n)
                d.mocap_pos[self.mocap[n]] = FAR if not q else [float(v) for v in q["pos"]]
                d.mocap_quat[self.mocap[n]] = _yaw_quat(0.0 if not q else float(q.get("yaw", 0.0)))
            d.qpos[self.qadr], d.qvel[self.dadr] = 0.0, 0.0
            print(f"[sim] press scene placed at sim t={float(d.time):.2f}: {json.dumps(p)}", flush=True)
        except (ValueError, KeyError, TypeError) as e:
            print(f"[sim] press scene: placement refused: {e}", flush=True)
        os.replace(self.place_file, self.place_file + ".done")

    def step(self, n: int, every: int) -> None:
        """Call after every sim step ``n``: contacts are folded into the current row, written every ``every`` steps."""
        mj, m, d = self.mj, self.env.mj_model, self.env.mj_data
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            part, other = (self.part.get(g1), g2) if g1 in self.part else (self.part.get(g2), g1)
            if part is None:
                continue
            mj.mj_contactForce(m, d, i, f6)
            fn = abs(float(f6[0]))
            if fn > self.peak[part][0]:
                by = self.hand_geom.get(other) or mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[other])) or "?"
                self.peak[part] = (fn, by)
        if n % every:
            return
        if os.path.exists(self.place_file):
            self._place()
        cells = [f"{time.time():.4f}", f"{float(d.time):.4f}", f"{float(d.qpos[self.qadr]):.5f}"]
        for p in PARTS:
            fn, by = self.peak[p]
            cells += [f"{fn:.2f}", by if fn >= self.min_n else ""]
            self.peak[p] = (0.0, "")
        for side in ("right", "left"):
            b, loc = self.front[side]
            cells += [f"{v:.5f}" for v in d.xpos[b] + d.xmat[b].reshape(3, 3) @ loc]
        self.log.write(",".join(cells) + "\n")
