"""MuJoCo scene of the sim robot: SONIC's G1 physics model with the Inspire RH56 hands, the head D435, and a box.

The sim robot (``scripts/real/sim/sim_robot.py``) stands in for the real G1 behind the unchanged real-robot UI. Its
physics model is built here, once, with the repository's own Python (MuJoCo's ``MjSpec``), and written as a standalone
MJCF that the sim process (gear_sonic's ``sonic_sim`` interpreter) loads:

* **Body**: SONIC's sim2sim scene (``gear_sonic/.../g1/scene_43dof.xml``: the 29-DoF G1 the deploy is validated on,
  torque motors, joint armature / damping as shipped) with each Dex3 hand (the bodies below ``*_wrist_yaw_link``)
  deleted, together with its 7 motors.
* **Hands**: the Inspire subtree of Unitree's G1 + Inspire URDF (:func:`agentic_humanoids.sim.inspire_mujoco.inspire_robot_spec`,
  the same file the UI's 3D view draws) attached under each wrist; every finger joint (6 actuated + 6 mimic per hand)
  gets a position actuator (``hand_kp`` N m/rad, force clamp ``hand_force_nm``); the sim drives the mimic joints to
  ``multiplier x parent target`` (``configs/sim/inspire_hand.yaml``). Finger collision = the URDF's meshes (convex hulls);
  contacts between two bodies of the same hand (wrist included), and between a hand and the robot's legs, pelvis and
  torso, are excluded: only the hand against the world (box, floor) counts.
* **Head camera** ``head_d435``: on ``torso_link`` at the real G1 D435 mount the task loop's perception assumes
  (``perception.interop.extrinsics.hse_mount_override``: 47.6 deg nose-down), vertical FOV from ``fy`` and the height.
* **Box** ``box`` (free body, :func:`add_box`) resting on the floor ``box_xy`` / ``box_yaw_deg`` away from the robot
  (default: a 5.5 cm, 0.15 kg cardboard cube ~2 m away outside the head camera's view), ``box_size`` (full extents, m),
  ``box_mass_kg``, friction ``box_friction`` with ``box_condim`` / ``box_priority``; optionally on a collidable table
  (``table``, :func:`add_table`).

Example (pure helpers; the build itself needs the SONIC checkout and ``scripts/setup/fetch_inspire_hand.sh``)::

    >>> import numpy as np
    >>> np.round(camera_xyaxes(47.6), 3).tolist()
    [0.0, -1.0, 0.0, 0.738, 0.0, 0.674]
    >>> round(fovy_deg(480, 615.0), 2)
    42.64
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["SceneConfig", "camera_xyaxes", "fovy_deg", "box_rest_z", "hand_body_names", "add_hand_physics", "add_box",
           "add_table", "apply_solver_options", "build_scene_spec", "build_scene", "SONIC_SCENE"]

#: SONIC's MuJoCo sim2sim scene, relative to the SONIC checkout
SONIC_SCENE = "gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml"


@dataclass
class SceneConfig:
    """What :func:`build_scene` builds (defaults: the small-box floor pick of the sim demo).

    The robot starts at the world origin facing +x; the box rests ``box_xy`` away (default ~2.0 m at ~70 deg to the
    left, outside the head camera's +-27.5 deg horizontal field of view: the agent has to search for it). Friction is
    one coefficient for every contact of the box (``box_priority`` > 0: MuJoCo then takes the box's friction / condim
    for the pair instead of the max of both geoms), chosen as cardboard on the Inspire pads' rubber
    (:mod:`agentic_humanoids.sim.grasp_rig` measures which coefficients hold). ``table`` puts a real table (a
    free body standing on four collidable legs) under the box for the fallback; the box then rests on its top.

    Example:
        >>> c = SceneConfig(); c.box_size, c.box_mass_kg, round(float(np.hypot(*c.box_xy)), 2)
        ([0.055, 0.055, 0.055], 0.15, 2.02)
        >>> box_rest_z(c), box_rest_z(SceneConfig(table=True))
        (0.0285, 0.4285)
    """

    box_xy: list[float] = field(default_factory=lambda: [0.70, 1.895])
    box_yaw_deg: float = 15.0
    box_size: list[float] = field(default_factory=lambda: [0.055, 0.055, 0.055])  # x (depth), y (width), z (height), m
    box_mass_kg: float = 0.15
    box_rgba: list[float] = field(default_factory=lambda: [0.72, 0.52, 0.30, 1.0])  # cardboard brown
    box_friction: float = 0.6       # cardboard on rubber pads / floor (sliding); see the grasp rig sweep
    box_torsional: float = 0.003    # m: ~5 mm pad contact radius x 0.6 (only with box_condim >= 4)
    box_rolling: float = 0.0
    box_condim: int = 4             # 4 = sliding + torsional friction (a soft pad resists twisting)
    box_priority: int = 1           # the box's friction / condim decide its contacts (not max with the floor / pads)
    box_solref: list[float] | None = None  # box contact (timeconst, dampratio); None = MuJoCo's default (0.02, 1)
    table: bool = False             # fallback: the box on a table instead of the floor
    table_height_m: float = 0.40    # top surface above the floor
    table_top_m: list[float] = field(default_factory=lambda: [0.40, 0.50, 0.03])  # x, y, thickness
    table_leg_m: float = 0.04       # square leg side
    table_mass_kg: float = 8.0
    table_rgba: list[float] = field(default_factory=lambda: [0.45, 0.33, 0.22, 1.0])
    cam_mount_pos: list[float] = field(default_factory=lambda: [0.0576235, 0.01753, 0.42987])
    cam_pitch_deg: float = 47.6
    cam_width: int = 640
    cam_height: int = 480
    cam_fy: float = 615.0
    hand_kp: float = 4.0            # N m / rad per finger joint
    hand_kd: float = 0.1
    hand_force_nm: float = 1.2       # actuator force clamp per finger joint (~20-25 N at a 5 cm fingertip)
    finger_friction: float = 0.6     # pads (contacts with the box use the box's coefficient, box_priority)
    # mass (kg) of each Inspire hand below the wrist (masses and inertias scaled together); None = the URDF's (0.878 kg,
    # real RH56 ~0.54 kg; SONIC's Dex3 fingers 0.324 kg). The policy's waist gains hold the torso with little margin.
    hand_mass_kg: float | None = None
    # contact solver (user decision 2026-12-18): MuJoCo's grasping setting, elliptic cone + impratio 10. Measured on the
    # Legion: planned grasps held 29/32 (stock pyramidal / impratio 1: 3/32, boxes creep 4-20 mm); walking, turning and
    # squatting unchanged within run-to-run noise; free standing creeps ~1 cm and ~-1.6 deg per minute (stock: < 1 mm)
    # (scripts/real/sim/README.md contact settings table). None keeps SONIC's scene options (pyramidal, impratio 1).
    cone: str | None = "elliptic"    # "pyramidal" | "elliptic" | None
    impratio: float | None = 10.0


def apply_solver_options(spec: Any, c: SceneConfig) -> None:
    """Set ``spec.option`` cone / impratio from the config (no-op for None)."""
    import mujoco

    if c.cone is not None:
        spec.option.cone = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL, "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}[c.cone]
    if c.impratio is not None:
        spec.option.impratio = c.impratio


def box_rest_z(cfg: SceneConfig) -> float:
    """Height of the box centre resting on the floor (or on the table top), + 1 mm drop (example: :class:`SceneConfig`)."""
    base = cfg.table_height_m if cfg.table else 0.0
    return round(base + cfg.box_size[2] / 2 + 0.001, 6)


def hand_body_names(spec: Any, side: str) -> list[str]:
    """Bodies of one hand in ``spec``: ``<side>_wrist_yaw_link`` first, then everything below it (depth first)."""
    names, todo = [], [spec.body(f"{side}_wrist_yaw_link")]
    while todo:
        b = todo.pop()
        names.append(b.name)
        todo.extend(b.bodies)
    return names


def add_hand_physics(spec: Any, side: str, c: SceneConfig, icfg: Any) -> list[str]:
    """Finger physics of one attached Inspire hand, shared by the sim robot scene and the grasp test rig
    (:mod:`agentic_humanoids.sim.grasp_rig`): a position actuator ``<joint>_pos`` per finger joint (``hand_kp``,
    clamped at ``hand_force_nm``; damping ``hand_kd``, the hand config's armature), no contacts inside the hand (the
    thumb base rests on the palm: phantom forces), pad friction ``finger_friction``. Returns :func:`hand_body_names`.

    Example (needs the fetched Inspire URDF)::

        >>> add_hand_physics(spec, "right", SceneConfig(), InspireHandConfig.from_yaml())[0]   # doctest: +SKIP
        'right_wrist_yaw_link'
    """
    import mujoco

    from agentic_humanoids.sim.inspire_hand import all_joint_names

    for j in all_joint_names(side, icfg):
        jt = spec.joint(j)
        jt.damping = [c.hand_kd, 0.0, 0.0]  # MuJoCo >= 4: polynomial damping coefficients
        jt.armature = icfg.armature
        act = spec.add_actuator()
        act.name = f"{j}_pos"
        act.target = j
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.set_to_position(kp=c.hand_kp)
        act.forcelimited = True
        act.forcerange = [-c.hand_force_nm, c.hand_force_nm]
        act.ctrllimited = False
    names = hand_body_names(spec, side)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ex = spec.add_exclude()
            ex.bodyname1, ex.bodyname2 = a, b
    for n in names[1:]:  # the hands' meshes keep the URDF importer's collision flags; give the pads their grip
        for g in spec.body(n).geoms:
            g.friction = [c.finger_friction, 0.01, 0.001]
    return names


def add_box(spec: Any, c: SceneConfig, xy: list[float] | None = None, yaw_deg: float | None = None) -> Any:
    """Free box body ``box`` (geom ``box_geom``) resting on the floor or the table top (example: test rig / scene)."""
    import mujoco

    xy = c.box_xy if xy is None else xy
    yaw = np.radians(c.box_yaw_deg if yaw_deg is None else yaw_deg)
    box = spec.worldbody.add_body()
    box.name = "box"
    box.pos = [xy[0], xy[1], box_rest_z(c)]
    box.quat = [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]
    box.add_freejoint()
    g = box.add_geom()
    g.name = "box_geom"
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = [s / 2 for s in c.box_size]
    g.mass = c.box_mass_kg
    g.rgba = list(c.box_rgba)
    g.friction = [c.box_friction, c.box_torsional, c.box_rolling]
    g.condim = c.box_condim
    g.priority = c.box_priority
    if c.box_solref is not None:
        g.solref = list(c.box_solref)
    if c.table:
        add_table(spec, c, xy)
    return box


def add_table(spec: Any, c: SceneConfig, xy: list[float]) -> Any:
    """Table ``table`` under ``xy``: a free body (``table_mass_kg``) whose four collidable legs stand on the floor."""
    import mujoco

    t = spec.worldbody.add_body()
    t.name = "table"
    t.pos = [xy[0], xy[1], 0.0005]
    t.add_freejoint()
    tx, ty, tt = c.table_top_m
    h, leg = c.table_height_m, c.table_leg_m
    top = t.add_geom()
    top.name = "table_top"
    top.type = mujoco.mjtGeom.mjGEOM_BOX
    top.size = [tx / 2, ty / 2, tt / 2]
    top.pos = [0.0, 0.0, h - tt / 2]
    top.rgba = list(c.table_rgba)
    leg_h = h - tt
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        g = t.add_geom()
        g.name = f"table_leg{i}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [leg / 2, leg / 2, leg_h / 2]
        g.pos = [sx * (tx / 2 - leg / 2), sy * (ty / 2 - leg / 2), leg_h / 2]
        g.rgba = list(c.table_rgba)
    vol = [tx * ty * tt] + [leg * leg * leg_h] * 4
    for g, v in zip(t.geoms, vol):
        g.mass = c.table_mass_kg * v / sum(vol)
    return t


def camera_xyaxes(pitch_deg: float) -> np.ndarray:
    """MuJoCo ``xyaxes`` (image right, image up) of a camera in ``torso_link`` (x fwd, y left, z up) looking forward and
    ``pitch_deg`` nose-down (example: module docstring).
    """
    p = np.radians(pitch_deg)
    fwd = np.array([np.cos(p), 0.0, -np.sin(p)])
    right = np.array([0.0, -1.0, 0.0])
    up = np.cross(right, fwd)
    return np.concatenate([right, up])


def fovy_deg(height: int, fy: float) -> float:
    """Vertical field of view (deg) of a pinhole camera ``height`` pixels tall with focal length ``fy`` (pixels)."""
    return float(np.degrees(2.0 * np.arctan(0.5 * height / fy)))


def build_scene_spec(sonic_root: Path, cfg: SceneConfig | None = None) -> Any:
    """``mujoco.MjSpec`` of the sim robot scene (see the module docstring)."""
    import mujoco

    from agentic_humanoids.sim.inspire_hand import InspireHandConfig
    from agentic_humanoids.sim.inspire_mujoco import inspire_robot_spec

    c = cfg or SceneConfig()
    icfg = InspireHandConfig.from_yaml()
    spec = mujoco.MjSpec.from_file(str(sonic_root / SONIC_SCENE))
    mesh_dir = (sonic_root / SONIC_SCENE).parent / spec.meshdir  # absolute mesh paths: the written scene.xml loads anywhere
    for mesh in spec.meshes:
        mesh.file = str(mesh_dir / mesh.file)
    spec.meshdir = ""
    spec.modelname = "g1_inspire_sim_robot"
    # Dex3 out: its motors first (they reference the joints), then the bodies below each wrist
    for a in [a for a in spec.actuators if "_hand_" in a.name]:
        spec.delete(a)
    ins = inspire_robot_spec(icfg)
    for g in ins.geoms:  # both specs carry the G1 body meshes (same names): the attached hands' meshes come over renamed
        if g.meshname:
            g.meshname = "insp_" + g.meshname
    for mesh in ins.meshes:
        mesh.name = "insp_" + mesh.name
    for side in ("left", "right"):
        wrist = spec.body(f"{side}_wrist_yaw_link")
        for child in list(wrist.bodies):
            spec.delete(child)
        frame = wrist.add_frame()
        for child in list(ins.body(f"{side}_wrist_yaw_link").bodies):
            frame.attach_body(child, "", "")
    hands = {side: add_hand_physics(spec, side, c, icfg) for side in ("left", "right")}
    if c.hand_mass_kg is not None:
        for names in hands.values():
            bodies = [spec.body(n) for n in names[1:]]  # below wrist_yaw_link (its own mass is SONIC's)
            f = c.hand_mass_kg / sum(b.mass for b in bodies)
            for b in bodies:
                b.mass *= f
                b.inertia = [v * f for v in b.inertia]
                b.fullinertia = [v * f for v in b.fullinertia]
    # nor between a hand and the robot's legs / pelvis / torso: the policy, trained with the slimmer Dex3 hands, keeps the
    # arms close to the body and the Inspire thumbs (measured: left_thumb_2, right_thumb_3) brushed the hip-roll links as
    # it stood up, tipping it over ~0.5 s after the gantry let go (gear_sonic's stock Dex3 sim stood free)
    own = [b.name for b in spec.bodies if b.name and b.name != "world" and not any(b.name in h for h in hands.values())
           and not b.name.startswith(("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"))]
    for names in hands.values():
        for a in names:
            for b in own:
                ex = spec.add_exclude()
                ex.bodyname1, ex.bodyname2 = a, b
    torso = spec.body("torso_link")
    cam = torso.add_camera()
    cam.name = "head_d435"
    cam.pos = list(c.cam_mount_pos)
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = camera_xyaxes(c.cam_pitch_deg).tolist()
    cam.fovy = fovy_deg(c.cam_height, c.cam_fy)
    add_box(spec, c)
    apply_solver_options(spec, c)
    spec.visual.global_.offwidth = max(1280, c.cam_width)
    spec.visual.global_.offheight = max(960, c.cam_height)
    return spec


def build_scene(sonic_root: Path, out_root: Path, cfg: SceneConfig | None = None) -> Path:
    """Write the scene (once per config, hand config, SONIC scene and this file) as ``<out_root>/<hash>/scene.xml``
    (absolute mesh paths: it loads from anywhere on this computer) plus ``scene.json`` (config, joint / actuator names
    the sim process maps by name, the hand config for :mod:`.inspire_registers`); returns the XML path. The CLI
    (``python -m agentic_humanoids.sim.sim_robot_scene [--out assets/sim_robot]``) prints it."""
    import mujoco

    from agentic_humanoids.sim.inspire_hand import InspireHandConfig, all_joint_names

    c = cfg or SceneConfig()
    icfg = InspireHandConfig.from_yaml()
    src = json.dumps([asdict(c), icfg.model_dump(mode="json")], sort_keys=True).encode()
    src += (sonic_root / SONIC_SCENE).read_bytes() + Path(__file__).read_bytes()  # a builder change rebuilds too
    key = hashlib.sha1(src).hexdigest()[:10]  # noqa: S324
    out = out_root / key / "scene.xml"
    if out.exists():
        return out
    spec = build_scene_spec(sonic_root, c)
    m = spec.compile()
    out.parent.mkdir(parents=True, exist_ok=True)
    xml = spec.to_xml()
    out.write_text(xml)
    meta = {"config": asdict(c), "nq": m.nq, "nu": m.nu,
            "joints": [m.joint(i).name for i in range(m.njnt)],
            "actuators": [m.actuator(i).name for i in range(m.nu)],
            "camera": "head_d435",
            # what the sim process needs to run the hands without pydantic (sim.inspire_registers takes this config)
            "inspire": icfg.model_dump(mode="json"),
            "hands": {side: {"joints": all_joint_names(side, icfg), "actuators": [f"{j}_pos" for j in all_joint_names(side, icfg)]}
                      for side in ("left", "right")}}  # fmt: skip
    (out.parent / "scene.json").write_text(json.dumps(meta, indent=1))
    mujoco.MjModel.from_xml_path(str(out))  # the written file loads by itself
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI: build (or find) the scene and print the ``scene.xml`` path (used by ``scripts/real/sim/sim_ui.sh``)."""
    import argparse
    import warnings

    from agentic_humanoids.sim.paths import repo_root, sonic_dir

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--out", default=str(repo_root() / "assets" / "sim_robot"))
    ap.add_argument("--hand-mass-kg", type=float, default=None, help="each Inspire hand's mass below the wrist (URDF: 0.878)")
    ap.add_argument("--table", action="store_true", help="fallback: the box on a collidable table (SceneConfig.table_*)")
    ap.add_argument("--table-height-m", type=float, default=None, help="table top above the floor (default SceneConfig, 0.40)")
    ap.add_argument("--cone", default=None, help="contact cone: pyramidal | elliptic (default: SceneConfig, elliptic)")
    ap.add_argument("--impratio", type=float, default=None, help="friction-to-normal impedance ratio (default: SceneConfig, 10)")
    a = ap.parse_args(argv)
    with warnings.catch_warnings():  # MjSpec warns that an empty attach prefix may not save: the written file is reloaded
        warnings.simplefilter("ignore", UserWarning)
        print(build_scene(sonic_dir(), Path(a.out), SceneConfig(hand_mass_kg=a.hand_mass_kg, table=a.table,
                                                               **{k: v for k, v in (("cone", a.cone), ("impratio", a.impratio),
                                                                                    ("table_height_m", a.table_height_m))
                                                                  if v is not None})))


if __name__ == "__main__":
    main()
