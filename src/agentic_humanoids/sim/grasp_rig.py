"""Grasp physics proof: one Inspire hand on a test-rig wrist closes on the sim robot's box and lifts it (MuJoCo, headless).

THIS IS A TEST RIG, NOT THE ROBOT. The hand hangs from a mocap body (``rig_mount``: a kinematic wrist driven along a
straight line); everything below the wrist is the sim robot's own hand (:func:`.sim_robot_scene.add_hand_physics`:
same meshes, finger actuators, gains, force clamp, friction) and the box / floor / table are the sim robot's
(:func:`.sim_robot_scene.add_box`). Gravity on, every contact on, no weld, no attachment, no scripted box motion. The
fingers are driven through the same register path the sim robot serves over Modbus
(:class:`.inspire_sim_hand.SimInspireHand` over ``scripts/real/sim/sim_robot.py``'s ``MujocoInspirePlant``), so
``force_act`` here is what the task loop's C3 / C4 / C5 gates would read.

Two jobs:

* :func:`measure_hand_geometry`: the hand's real opening, measured on the meshes (``mj_geomDistance`` between the thumb
  pads and each finger's distal pads, pinch centre, hand extents along each wrist axis) at closures 0..1; written to
  ``configs/sim/inspire_grasp_geometry.yaml``, which :mod:`agentic_humanoids.taskloop.grasp_plan` reads (no MuJoCo
  needed at planning time).
* :func:`run_trial`: one GraspPlan executed on the rig: pre-grasp ``standoff_m`` along the approach, descend, close to
  the plan's register targets, lift the wrist ``lift_m``, hold ``hold_s``; returns the measured box rise, slip
  relative to the wrist, finger forces and worst penetration (and an mp4 when asked).

CLI (``configs/sim/grasp_rig.yaml``)::

    MUJOCO_GL=egl python -m agentic_humanoids.sim.grasp_rig geometry          # rewrite the geometry yaml
    MUJOCO_GL=egl python -m agentic_humanoids.sim.grasp_rig sweep --out runs/grasp_rig   # sizes x frictions x approaches
    MUJOCO_GL=egl python -m agentic_humanoids.sim.grasp_rig video --out grasp_rig.mp4

Example (pure helper)::

    >>> import numpy as np
    >>> np.round(wrist_rotation("top", 0.0), 3).tolist()       # fingers (x) down, palm normal (y) along +x world
    [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]
"""

from __future__ import annotations

import importlib.util
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .paths import repo_root, sonic_dir
from .sim_robot_scene import SONIC_SCENE, SceneConfig, add_box, add_hand_physics, box_rest_z

__all__ = ["RigConfig", "wrist_rotation", "build_rig_spec", "measure_hand_geometry", "run_trial", "load_plant_class",
           "GEOMETRY_YAML", "RIG_YAML"]  # fmt: skip

RIG_YAML = repo_root() / "configs" / "sim" / "grasp_rig.yaml"
GEOMETRY_YAML = repo_root() / "configs" / "sim" / "inspire_grasp_geometry.yaml"
#: distal pad bodies per finger (link + its force-sensor pads) whose surface distance to the thumb's pads is measured
FINGERS = ("index", "middle", "ring", "little")


@dataclass
class RigConfig:
    """``configs/sim/grasp_rig.yaml`` (timing of a trial, the sweep, the video).

    Example:
        >>> c = RigConfig.from_yaml(); c.lift_m, c.hold_s, c.control_dt
        (0.15, 3.0, 0.005)
    """

    side: str = "right"
    control_dt: float = 0.005        # as scripts/real/sim/sim_robot.py (--control-dt)
    substeps: int = 2                # physics steps per control step (sim_robot.py --substeps)
    hand_dt: float = 0.02            # hand register model step (sim_robot.py --hand-dt)
    settle_s: float = 0.5            # box settles on the floor before anything moves
    descend_s: float = 1.0           # pre-grasp -> grasp pose
    close_s: float = 1.2             # register close time budget
    lift_m: float = 0.15
    lift_s: float = 1.5
    hold_s: float = 3.0
    held_rise_frac: float = 0.9      # "held": the box rose >= this fraction of lift_m ...
    held_slip_m: float = 0.01        # ... and moved less than this relative to the wrist during the hold
    closures: int = 41               # geometry table samples, closure 0..1
    sweep_sizes_m: list[float] = field(default_factory=lambda: [0.04, 0.055, 0.07, 0.09])
    sweep_frictions: list[float] = field(default_factory=lambda: [0.3, 0.45, 0.6, 0.8])
    sweep_masses_kg: list[float] = field(default_factory=lambda: [0.15, 0.3])
    sweep_approaches: list[str] = field(default_factory=lambda: ["top", "side"])
    video_width: int = 960
    video_height: int = 720
    video_fps: int = 30

    @classmethod
    def from_yaml(cls, path: str | Path = RIG_YAML) -> RigConfig:
        """Load the YAML (example: class docstring)."""
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls(**{k: v for k, v in raw.items() if k != "config_version"})


def wrist_rotation(approach: str, palm_yaw_rad: float, approach_yaw_rad: float = 0.0) -> np.ndarray:
    """World rotation (columns = wrist x, y, z) of the hand for an approach.

    Wrist frame (``configs/real/inspire_hand_model.yaml``): x along the hand to the fingertips, y = the closing axis
    (palm normal; the thumb opposes the fingers along it), z = x cross y (the finger spread axis).

    * ``top``: fingers straight down; closing axis horizontal at ``palm_yaw_rad``.
    * ``side``: fingers horizontal along ``approach_yaw_rad``; closing axis horizontal (``palm_yaw_rad`` must be
      perpendicular to the approach); spread axis vertical (z down: index on top, little finger lowest).

    Example: see the module docstring.
    """
    y = np.array([math.cos(palm_yaw_rad), math.sin(palm_yaw_rad), 0.0])
    if approach == "top":
        x = np.array([0.0, 0.0, -1.0])
    elif approach == "side":
        x = np.array([math.cos(approach_yaw_rad), math.sin(approach_yaw_rad), 0.0])
        y = y - x * float(x @ y)
        y = y / np.linalg.norm(y)
    else:
        raise ValueError(f"approach {approach!r}: top | side")
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1) + 0.0


def _quat(rot: np.ndarray) -> list[float]:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(rot, float).reshape(-1))
    return q.tolist()


def build_rig_spec(scene: SceneConfig, side: str = "right", box_xy: tuple[float, float] = (0.0, 0.0), box_yaw_deg: float = 0.0,
                   mount_pos: tuple[float, float, float] = (0.0, 0.0, 0.6), mount_rot: np.ndarray | None = None) -> Any:
    """``MjSpec`` of the rig: SONIC's floor (default friction 1.0, as the sim robot's), the box (and table) of ``scene``
    at ``box_xy``, and ``side``'s Inspire hand under the mocap wrist ``rig_mount`` (its wrist-yaw joint removed: the
    rig is rigid). Needs the fetched Inspire URDF (``scripts/setup/fetch_inspire_hand.sh``).

    Example::

        >>> m = build_rig_spec(SceneConfig()).compile(); m.nmocap, m.nu    # doctest: +SKIP
        (1, 12)
    """
    import mujoco

    from .inspire_hand import InspireHandConfig
    from .inspire_mujoco import inspire_robot_spec

    icfg = InspireHandConfig.from_yaml()
    sonic = mujoco.MjSpec.from_file(str(sonic_dir() / SONIC_SCENE))
    spec = mujoco.MjSpec()
    spec.modelname = "inspire_grasp_rig"
    spec.option.timestep = sonic.option.timestep
    spec.option.cone = sonic.option.cone
    spec.option.impratio = sonic.option.impratio
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    tex = spec.add_texture()
    tex.name, tex.type, tex.builtin = "grid", mujoco.mjtTexture.mjTEXTURE_2D, mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1, tex.rgb2, tex.width, tex.height = [0.2, 0.3, 0.4], [0.1, 0.2, 0.3], 300, 300
    mat = spec.add_material()
    mat.name = "grid"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    mat.texrepeat, mat.texuniform = [20, 20], True
    floor = spec.worldbody.add_geom()
    floor.name, floor.type, floor.size, floor.material = "floor", mujoco.mjtGeom.mjGEOM_PLANE, [0, 0, 0.05], "grid"
    floor.friction = [1.0, 0.005, 0.0001]  # SONIC scene default class: geom friction 1.0
    light = spec.worldbody.add_light()
    light.pos, light.dir, light.type = [0, 0, 1.5], [0, 0, -1], mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    mount = spec.worldbody.add_body()
    mount.name, mount.mocap = "rig_mount", True
    mount.pos = list(mount_pos)
    mount.quat = _quat(np.eye(3) if mount_rot is None else mount_rot)
    ins = inspire_robot_spec(icfg)
    wrist = ins.body(f"{side}_wrist_yaw_link")
    for j in list(wrist.joints):
        ins.delete(j)
    frame = mount.add_frame()
    frame.attach_body(wrist, "", "")
    add_hand_physics(spec, side, scene, icfg)
    add_box(spec, scene, list(box_xy), box_yaw_deg)
    cam = spec.worldbody.add_camera()
    cam.name = "rig_view"
    cam.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
    cam.targetbody = "box"
    cam.pos = [box_xy[0] + 0.45, box_xy[1] - 0.45, 0.35]
    cam.fovy = 45.0
    return spec


def _hand_geoms(m: Any, side: str, part: str) -> list[int]:
    """Collision geoms of the bodies whose name starts with ``<side>_<part>`` (e.g. ``right_thumb``)."""
    out = []
    for g in range(m.ngeom):
        b = m.body(int(m.geom_bodyid[g])).name
        if b.startswith(f"{side}_{part}") and (m.geom_contype[g] or m.geom_conaffinity[g]):
            out.append(g)
    return out


def _distal(m: Any, side: str, finger: str) -> list[int]:
    """Distal pad geoms: thumb = thumb_3 / thumb_4 and its tip pads; a finger = <finger>_2 and its pads."""
    if finger == "thumb":
        keep = ("thumb_3", "thumb_4", "thumb_force_sensor_2", "thumb_force_sensor_3", "thumb_force_sensor_4")
    else:
        keep = (f"{finger}_2", f"{finger}_force_sensor_2", f"{finger}_force_sensor_3")
    return [g for g in _hand_geoms(m, side, "") if m.body(int(m.geom_bodyid[g])).name[len(side) + 1:] in keep]


def _hand_vertices_w(m: Any, d: Any, side: str) -> np.ndarray:
    """World vertices of every collision mesh of the hand (wrist link included)."""
    pts = []
    for g in _hand_geoms(m, side, ""):
        mid = int(m.geom_dataid[g])
        if mid < 0:
            continue
        v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        pts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return np.concatenate(pts)


def _set_closure(m: Any, d: Any, side: str, closure: float, icfg: Any) -> None:
    import mujoco

    from .inspire_hand import all_joint_names
    from .inspire_registers import closure_registers, full_targets, registers_to_radians

    q = full_targets(registers_to_radians(closure_registers(closure, icfg), icfg), icfg)
    for j, v in zip(all_joint_names(side, icfg), q):
        d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d)  # geom_xpos / xmat for mj_geomDistance


def measure_hand_geometry(scene: SceneConfig | None = None, cfg: RigConfig | None = None) -> dict[str, Any]:
    """Measured opening of the sim robot's Inspire hand (right side; the left is its mirror in wrist y), in the wrist
    frame, at ``cfg.closures`` closures (0 = open registers, 1 = close registers, thumb opposed):

    ``aperture_m[finger]`` surface distance thumb pads <-> that finger's distal pads (``mj_geomDistance``, 0 = touching
    or crossed); ``pinch_m`` midpoint of the thumb <-> index / middle nearest points (where a held object's centre sits
    on the closing axis); ``pad_z_m[finger]`` the finger's nearest point along the spread axis z; ``extent_min_m`` /
    ``extent_max_m`` the hand's mesh extents along wrist x, y, z (floor clearance for each approach).

    Example::

        >>> g = measure_hand_geometry(); g["closure"][0], round(g["aperture_m"]["index"][0], 3)   # doctest: +SKIP
        (0.0, 0.121)
    """
    import mujoco

    from .inspire_hand import InspireHandConfig

    sc, rc = scene or SceneConfig(), cfg or RigConfig.from_yaml()
    icfg = InspireHandConfig.from_yaml()
    side = "right"
    m = build_rig_spec(sc, side, box_xy=(5.0, 5.0)).compile()  # box far away
    d = mujoco.MjData(m)
    thumb = _distal(m, side, "thumb")
    fingers = {f: _distal(m, side, f) for f in FINGERS}
    wid = m.body(f"{side}_wrist_yaw_link").id
    out: dict[str, Any] = {"closure": [], "aperture_m": {f: [] for f in FINGERS}, "pinch_m": [], "pad_z_m": {f: [] for f in FINGERS},
                           "extent_min_m": [], "extent_max_m": []}  # fmt: skip
    ft = np.zeros(6)
    for c in np.linspace(0.0, 1.0, rc.closures):
        _set_closure(m, d, side, float(c), icfg)
        R, p = d.xmat[wid].reshape(3, 3), d.xpos[wid]
        to_w = lambda x: (np.asarray(x) - p) @ R  # noqa: E731 (world -> wrist frame)
        near = {}
        for f, gs in fingers.items():
            best = (1e9, None, None)
            for a in thumb:
                for b in gs:
                    dist = mujoco.mj_geomDistance(m, d, a, b, 0.5, ft)
                    if dist < best[0]:
                        best = (dist, ft[:3].copy(), ft[3:].copy())
            out["aperture_m"][f].append(round(max(0.0, float(best[0])), 5))
            near[f] = best
            out["pad_z_m"][f].append(round(float(to_w(best[2])[2]), 5))
        mids = [0.5 * (near[f][1] + near[f][2]) for f in ("index", "middle")]
        out["pinch_m"].append([round(float(v), 5) for v in to_w(np.mean(mids, axis=0))])
        v = to_w(_hand_vertices_w(m, d, side))
        out["extent_min_m"].append([round(float(x), 5) for x in v.min(axis=0)])
        out["extent_max_m"].append([round(float(x), 5) for x in v.max(axis=0)])
        out["closure"].append(round(float(c), 4))
    out["side"] = side
    out["registers_open"] = list(icfg.open_registers)
    out["registers_close"] = list(icfg.close_registers)
    return out


def load_plant_class() -> Any:
    """``MujocoInspirePlant`` of ``scripts/real/sim/sim_robot.py`` (the sim robot's own finger plant: register targets
    on the finger actuators, ``force_act`` from contact forces), imported from the script file."""
    path = repo_root() / "scripts" / "real" / "sim" / "sim_robot.py"
    spec = importlib.util.spec_from_file_location("ah_sim_robot_script", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.MujocoInspirePlant, mod.inspire_cfg


def _plant_cfg(m: Any, side: str) -> tuple[Any, Any]:
    """(plant, register config namespace) for the rig hand, built as sim_robot.py builds them from scene.json."""
    from .inspire_hand import InspireHandConfig, all_joint_names

    icfg = InspireHandConfig.from_yaml()
    meta = {"inspire": icfg.model_dump(mode="json"),
            "hands": {side: {"joints": all_joint_names(side, icfg), "actuators": [f"{j}_pos" for j in all_joint_names(side, icfg)]}}}
    plant_cls, inspire_cfg = load_plant_class()
    ns = inspire_cfg(meta)
    return plant_cls, ns, meta


def run_trial(scene: SceneConfig, plan: Any, cfg: RigConfig | None = None, *, video: str | Path | None = None,
              label: str = "") -> dict[str, Any]:
    """Execute ``plan`` (:class:`agentic_humanoids.taskloop.grasp_plan.GraspPlan`, in the rig's frame = world, box at
    the origin) on the rig and measure. Returns ``held`` (rise >= ``held_rise_frac * lift_m`` and slip <
    ``held_slip_m``), ``rise_m`` (box centre rise, end of hold), ``slip_m`` (box motion relative to the wrist from lift
    end to hold end), ``forces_n`` (force_act / force_register_per_n per register at contact, after closing, end of
    hold), ``min_force_hold_n`` per finger over the hold, ``penetration_m`` (deepest box-hand and hand-floor contact),
    ``box_pushed_m`` (box displacement while closing, before the lift).

    Example::

        >>> r = run_trial(SceneConfig(), plan_grasp(target, hand_model(), GraspPlanConfig()))   # doctest: +SKIP
        >>> r["held"], r["rise_m"]                                                             # doctest: +SKIP
        (True, 0.149)
    """
    import mujoco

    from .inspire_sim_hand import SimInspireHand

    rc = cfg or RigConfig.from_yaml()
    side = plan.hand
    R = np.asarray(plan.wrist_rot_rb, float)
    p_grasp = np.asarray(plan.wrist_pos_rb, float)
    a_dir = np.array([0.0, 0.0, 1.0]) if plan.approach == "top" else -R[:, 0]  # pre-grasp offset direction
    p_pre = p_grasp + a_dir * plan.standoff_m
    spec = build_rig_spec(scene, side, box_xy=(0.0, 0.0), box_yaw_deg=math.degrees(plan.box_yaw_rad),
                          mount_pos=tuple(p_pre), mount_rot=R)
    m = spec.compile()
    m.opt.timestep = rc.control_dt / rc.substeps
    d = mujoco.MjData(m)
    plant_cls, ns, meta = _plant_cfg(m, side)
    plant = plant_cls(m, d, meta, ns)
    hand = SimInspireHand(plant, side, ns)
    hand.write("angle_set", plan.preshape_registers)
    hand.write("speed_set", [1000] * 6)
    box = m.body("box").id
    wid = m.body(f"{side}_wrist_yaw_link").id
    box_geom = m.geom("box_geom").id
    floor = m.geom("floor").id
    hand_bodies = {i for i in range(m.nbody) if m.body(i).name.startswith(side + "_")}
    hand_every = max(1, int(round(rc.hand_dt / rc.control_dt)))
    renderer = None
    frames: list[np.ndarray] = []
    if video:
        renderer = mujoco.Renderer(m, rc.video_height, rc.video_width)
    rec: dict[str, Any] = {"pen_box_hand_m": 0.0, "pen_hand_floor_m": 0.0, "t": [], "box_z": [], "wrist_z": [], "force_n": []}
    k = float(ns.force_register_per_n)

    def forces_n() -> list[float]:
        return [round(f / k, 3) for f in hand.read("force_act")]

    def step(tick: int, phase: str) -> None:
        if tick % hand_every == 0:
            plant.update_forces()
            hand.step(rc.hand_dt)
            plant.apply()
        for _ in range(rc.substeps):
            mujoco.mj_step(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            pen = max(0.0, -float(c.dist))
            if box_geom in (g1, g2) and (b1 in hand_bodies or b2 in hand_bodies):
                rec["pen_box_hand_m"] = max(rec["pen_box_hand_m"], pen)
            if floor in (g1, g2) and (b1 in hand_bodies or b2 in hand_bodies):
                rec["pen_hand_floor_m"] = max(rec["pen_hand_floor_m"], pen)
        if tick % 10 == 0:
            rec["t"].append(round(d.time, 3))
            rec["box_z"].append(round(float(d.xpos[box][2]), 5))
            rec["wrist_z"].append(round(float(d.xpos[wid][2]), 5))
            rec["force_n"].append(forces_n())
        if renderer is not None and tick % max(1, int(round(1.0 / (rc.video_fps * rc.control_dt)))) == 0:
            renderer.update_scene(d, camera="rig_view")
            img = renderer.render().copy()
            frames.append(_caption(img, f"{label}  {phase}  t={d.time:4.2f}s  box z={d.xpos[box][2]:.3f} m  "
                                        f"force N {forces_n()}"))

    tick = 0

    def run(seconds: float, phase: str, mount: Any = None) -> None:
        nonlocal tick
        n = max(1, int(round(seconds / rc.control_dt)))
        for i in range(n):
            if mount is not None:
                d.mocap_pos[0] = mount((i + 1) / n)
            step(tick, phase)
            tick += 1

    mujoco.mj_forward(m, d)
    z0 = float(d.xpos[box][2])
    run(rc.settle_s, "settle (pre-shape)")
    box0 = d.xpos[box].copy()
    run(rc.descend_s, "descend", lambda s: p_pre + (p_grasp - p_pre) * (0.5 - 0.5 * math.cos(math.pi * s)))
    hand.write("angle_set", plan.close_registers)
    run(rc.close_s, "close")
    f_closed = forces_n()
    act_closed = hand.read("angle_act")
    pushed = float(np.linalg.norm(d.xpos[box][:2] - box0[:2]))
    lift = np.array([0.0, 0.0, rc.lift_m])
    run(rc.lift_s, "lift", lambda s: p_grasp + lift * (0.5 - 0.5 * math.cos(math.pi * s)))
    rel0 = (d.xpos[box] - d.xpos[wid]) @ d.xmat[wid].reshape(3, 3)
    n0 = len(rec["force_n"])
    run(rc.hold_s, "hold 3 s")
    rel1 = (d.xpos[box] - d.xpos[wid]) @ d.xmat[wid].reshape(3, 3)
    hold_f = np.array(rec["force_n"][n0:]) if len(rec["force_n"]) > n0 else np.zeros((1, 6))
    rise = float(d.xpos[box][2]) - z0
    slip = float(np.linalg.norm(rel1 - rel0))
    out = {"label": label, "approach": plan.approach, "hand": side, "rise_m": round(rise, 4), "slip_m": round(slip, 4),
           "held": bool(rise >= rc.held_rise_frac * rc.lift_m and slip < rc.held_slip_m),
           "forces_closed_n": f_closed, "angles_closed": act_closed, "forces_end_n": forces_n(),
           "min_force_hold_n": [round(float(v), 3) for v in hold_f.min(axis=0)],
           "box_pushed_m": round(pushed, 4), "penetration_box_hand_m": round(rec["pen_box_hand_m"], 4),
           "penetration_hand_floor_m": round(rec["pen_hand_floor_m"], 4),
           "trace": {k2: rec[k2] for k2 in ("t", "box_z", "wrist_z", "force_n")}}  # fmt: skip
    if video and frames:
        _write_mp4(frames, Path(video), rc.video_fps)
        out["video"] = str(video)
    return out


def _caption(img: np.ndarray, text: str) -> np.ndarray:
    """Burn a caption bar into a frame (PIL; plain text if PIL is missing)."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:  # pragma: no cover
        return img
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, im.width, 26], fill=(0, 0, 0))
    dr.text((8, 7), text[:150], fill=(255, 255, 255))
    dr.rectangle([0, im.height - 22, im.width, im.height], fill=(0, 0, 0))
    dr.text((8, im.height - 17), "TEST RIG: Inspire hand on a mocap wrist (not the robot). Gravity on, no weld.", fill=(255, 210, 0))
    return np.asarray(im)


def _write_mp4(frames: list[np.ndarray], path: Path, fps: int) -> None:
    """H.264 mp4 via imageio-ffmpeg (or ffmpeg on PATH)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio

    with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=7, macro_block_size=8) as w:
        for f in frames:
            w.append_data(f)


def write_geometry_yaml(geom: dict[str, Any], path: str | Path = GEOMETRY_YAML) -> Path:
    """Write :func:`measure_hand_geometry` with its provenance header (the planner's hand model)."""
    head = ("# Inspire RH56 hand opening MEASURED on the sim robot's hand meshes (MuJoCo mj_geomDistance) by\n"
            "# `python -m agentic_humanoids.sim.grasp_rig geometry` (sim.grasp_rig.measure_hand_geometry). Do not edit by\n"
            "# hand: rerun the tool. Right hand, wrist frame (x to the fingertips, y closing axis / palm normal, z spread);\n"
            "# the left hand is the mirror (y negated). closure 0 = open registers, 1 = close registers (thumb opposed);\n"
            "# registers at a closure are linear between them (sim.inspire_registers.closure_registers).\n"
            "# Read by taskloop.grasp_plan (hand_model). Geometry of the URDF meshes, not measured on our real hands.\n")
    p = Path(path)
    p.write_text(head + yaml.safe_dump({"config_version": 1, **geom}, sort_keys=False, default_flow_style=None, width=140))
    return p


def main(argv: list[str] | None = None) -> None:
    """CLI: ``geometry`` | ``trial`` | ``sweep`` | ``video`` (module docstring)."""
    import argparse

    from agentic_humanoids.taskloop.grasp_plan import (BoxTarget, GraspPlanConfig, hand_model, plan_grasp,
                                                       plan_grasp_forced)

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("what", choices=["geometry", "trial", "sweep", "video"])
    ap.add_argument("--out", default="")
    ap.add_argument("--size", type=float, default=None)
    ap.add_argument("--friction", type=float, default=None)
    ap.add_argument("--mass", type=float, default=None)
    ap.add_argument("--approach", default=None, help="force top | side (the planner may refuse)")
    ap.add_argument("--yaw-deg", type=float, default=15.0)
    a = ap.parse_args(argv)
    rc = RigConfig.from_yaml()
    if a.what == "geometry":
        print(write_geometry_yaml(measure_hand_geometry(SceneConfig(), rc)))
        return
    gcfg = GraspPlanConfig.from_yaml()
    hm = hand_model()

    def one(size: float, mu: float, mass: float, approach: str | None, video: str | None = None) -> dict[str, Any]:
        sc = SceneConfig(box_size=[size] * 3, box_friction=mu, box_mass_kg=mass)
        tgt = BoxTarget(center_rb=(0.0, 0.0, box_rest_z(sc) - 0.001), extents_m=(size, size, size), yaw_rad=math.radians(a.yaw_deg))
        plan = plan_grasp(tgt, hm, gcfg) if approach is None else plan_grasp_forced(tgt, hm, gcfg, approach)
        lab = f"{plan.approach} {size * 100:.1f} cm {mass:.2f} kg mu={mu}"
        if not plan.feasible:
            return {"label": lab, "feasible": False, "reason": plan.reason, "approach": plan.approach}
        r = run_trial(sc, plan, rc, video=video, label=lab)
        r.update(feasible=True, plan_reason=plan.reason, size_m=size, friction=mu, mass_kg=mass,
                 expected_contacts=plan.expected_contacts, grasp_z=plan.grasp_point_rb[2])
        return r

    if a.what in ("trial", "video"):
        r = one(a.size or 0.055, a.friction or 0.6, a.mass or 0.15, a.approach, a.out or None if a.what == "video" else None)
        r.pop("trace", None)
        print(json.dumps(r, indent=1))
        return
    rows = []
    for ap_ in rc.sweep_approaches:
        for size in rc.sweep_sizes_m:
            for mu in rc.sweep_frictions:
                for mass in rc.sweep_masses_kg:
                    r = one(size, mu, mass, ap_)
                    r.pop("trace", None)
                    rows.append(r)
                    print(json.dumps({k: r.get(k) for k in ("label", "feasible", "held", "rise_m", "slip_m", "min_force_hold_n",
                                                             "box_pushed_m", "penetration_hand_floor_m", "reason")}), flush=True)  # fmt: skip
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
