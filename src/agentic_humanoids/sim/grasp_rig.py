"""Grasp physics proof: one Inspire hand on a test-rig wrist closes on the sim robot's box and lifts it (MuJoCo, headless).

THIS IS A TEST RIG, NOT THE ROBOT. The hand hangs from a free body ``rig_wrist`` welded (soft equality) to a mocap
target ``rig_mount`` that moves along straight lines (a stiff arm); everything below the wrist is the sim robot's own hand (:func:`.sim_robot_scene.add_hand_physics`:
same meshes, finger actuators, gains, force clamp, friction) and the box / floor / table are the sim robot's
(:func:`.sim_robot_scene.add_box`). Gravity on, every contact on, no weld, no attachment, no scripted box motion. The
fingers are driven through the same register path the sim robot serves over Modbus
(:class:`.inspire_sim_hand.SimInspireHand` over ``scripts/real/sim/sim_robot.py``'s ``MujocoInspirePlant``), so
``force_act`` here is what the task loop's C3 / C4 / C5 gates would read.

Two jobs:

* :func:`measure_hand_geometry`: the hand's real opening, measured on the meshes (gap along the closing axis between the
  thumb and the rest of the hand inside the box's footprint, pinch centre, hand extents along each wrist axis) at closures 0..1; written to
  ``configs/sim/inspire_grasp_geometry.yaml``, which :mod:`agentic_humanoids.taskloop.grasp_plan` reads (no MuJoCo
  needed at planning time).
* :func:`run_trial`: one GraspPlan executed on the rig: pre-grasp ``standoff_m`` along the approach, descend, close,
  lift the wrist ``lift_m``, hold ``hold_s``; returns the measured box rise, slip relative to the wrist, finger
  forces and worst penetration (and an mp4 when asked). ``close_mode``: ``registers`` writes the plan's
  ``close_registers`` straight into ``angle_set``; ``driver`` runs the task loop's own hand driver
  (``real.gripper.InspireHand``: jaw close with the contact stop at ``contact_force``, settings of
  ``taskloop.hands.gripper_cfg``) unchanged on the rig's clock (its ``time.sleep`` steps the physics);
  ``driver_squeeze`` = ``driver``, then the plan's ``force_set_registers`` and
  :func:`agentic_humanoids.taskloop.grasp_plan.squeeze_targets` on the contact angles the driver measured (the
  plan's squeeze; the hand stops pressing at the force set, as the real RH56).

CLI (``configs/sim/grasp_rig.yaml``)::

    MUJOCO_GL=egl python -m agentic_humanoids.sim.grasp_rig geometry          # rewrite the geometry yaml
    MUJOCO_GL=egl python -m agentic_humanoids.sim.grasp_rig sweep --cone elliptic --impratio 10 --out x.jsonl
                                       # what the loop would plan (no mass given) x sizes x frictions x masses, run
    MUJOCO_GL=egl python -m agentic_humanoids.sim.grasp_rig squeeze --cone elliptic --impratio 10 --out sq.jsonl
                                       # squeeze closure -> grip (FORCE_SET at max): taskloop_grasp.yaml squeeze_force_n
    MUJOCO_GL=egl python -m agentic_humanoids.sim.grasp_rig trial --size 0.055 --friction 0.6 --mass 0.15
    MUJOCO_GL=egl python -m agentic_humanoids.sim.grasp_rig montage --out grasp_rig.mp4   # grasp_rig.yaml montage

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
from .sim_robot_scene import SONIC_SCENE, SceneConfig, add_box, add_hand_physics, apply_solver_options, box_rest_z

__all__ = ["RigConfig", "wrist_rotation", "build_rig_spec", "measure_hand_geometry", "run_trial", "grip_n", "load_plant_class",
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
    footprints_m: list[float] = field(default_factory=lambda: [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1])
    touch_tol_m: float = 0.003       # a finger within this of the finger-side plane touches the box
    sweep_sizes_m: list[float] = field(default_factory=lambda: [0.04, 0.045, 0.05, 0.055, 0.06, 0.065, 0.07, 0.09])
    sweep_frictions: list[float] = field(default_factory=lambda: [0.3, 0.45, 0.6, 0.8])
    sweep_masses_kg: list[float] = field(default_factory=lambda: [0.15, 0.3])
    sweep_squeezes: list[float] = field(default_factory=lambda: [0.06, 0.12, 0.18, 0.24, 0.3])
    montage: list[dict[str, Any]] = field(default_factory=list)  # rig_job cases of the montage video, in order
    close_mode: str = "driver_squeeze"  # registers | driver | driver_squeeze (run_trial)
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
    # the rig wrist: a free body welded (soft equality, like a stiff arm) to the mocap target. A hand parented to the
    # mocap body directly is teleported (zero velocity): measured, the fingers then slid up a box squeezed at 2-3 N
    # with no friction force at all - the weld gives the hand real velocities, so friction acts.
    mount = spec.worldbody.add_body()
    mount.name, mount.mocap = "rig_mount", True
    mount.pos = list(mount_pos)
    mount.quat = _quat(np.eye(3) if mount_rot is None else mount_rot)
    rig = spec.worldbody.add_body()
    rig.name = "rig_wrist"
    rig.pos, rig.quat = list(mount.pos), list(mount.quat)
    rig.add_freejoint()
    eq = spec.add_equality()
    eq.name, eq.type, eq.objtype = "rig_weld", mujoco.mjtEq.mjEQ_WELD, mujoco.mjtObj.mjOBJ_BODY
    eq.name1, eq.name2 = "rig_wrist", "rig_mount"
    eq.data = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] + [0.0] * (len(eq.data) - 11)
    eq.solref = [0.01, 1.0]
    ins = inspire_robot_spec(icfg)
    wrist = ins.body(f"{side}_wrist_yaw_link")
    for j in list(wrist.joints):
        ins.delete(j)
    wrist.pos, wrist.quat = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]  # the rig wrist IS the wrist frame
    frame = rig.add_frame()
    frame.attach_body(wrist, "", "")
    add_hand_physics(spec, side, scene, icfg)
    add_box(spec, scene, list(box_xy), box_yaw_deg)
    apply_solver_options(spec, scene)
    cam = spec.worldbody.add_camera()
    cam.name = "rig_view"
    cam.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
    cam.targetbody = "box"
    cam.pos = [box_xy[0] + 0.20, box_xy[1] - 0.32, 0.17]
    cam.fovy = 50.0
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
    return _geom_vertices_w(m, d, _hand_geoms(m, side, ""))


def _geom_vertices_w(m: Any, d: Any, geoms: list[int]) -> np.ndarray:
    """World vertices of the given mesh geoms."""
    pts = []
    for g in geoms:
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


def measure_hand_geometry(scene: SceneConfig | None = None, cfg: RigConfig | None = None) -> dict[str, Any]:
    """Measured opening of the sim robot's Inspire hand (right side; the left is its mirror in wrist y), in the wrist
    frame, at ``cfg.closures`` closures (0 = open registers, 1 = close registers, thumb opposed):

    ``aperture_m[finger]`` surface distance thumb distal pads <-> that finger's distal pads (``mj_geomDistance``);
    ``pinch_m`` midpoint of the thumb <-> index / middle nearest points; ``footprint_centre_m`` = ``pinch_m`` at the
    first closure where the thumb meets the index / middle (where a pinched box's centre sits). A box face is a plane,
    so the opening that matters is footprint-aware: for each ``footprints_m`` s (box extent across the closing axis,
    square s x s around that centre's x / z) ``gap_m[s]`` =
    the gap along the closing axis (wrist y) between the innermost thumb vertex and the innermost vertex of the rest of
    the hand inside that footprint (-1 = the thumb does not reach into it); ``pinch_fp_m[s]`` the point midway between
    those two planes; ``fingers_fp[s]`` the fingers with a vertex within ``touch_tol`` of the finger-side plane (they
    touch a box of that width); ``sweep_planes_m[s]`` = [finger-side, thumb-side] innermost y of everything the box
    passes on the way in along wrist x (x >= centre - s/2; -1 / 1 = nothing there). ``extent_min_m`` / ``extent_max_m`` the hand's mesh extents along wrist x, y, z (floor
    clearance for each approach).

    Example::

        >>> g = measure_hand_geometry(); g["closure"][0], g["footprints_m"][:2]   # doctest: +SKIP
        (0.0, [0.03, 0.04])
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
    thumb_all = _hand_geoms(m, side, "thumb")
    rest = [g for g in _hand_geoms(m, side, "") if g not in thumb_all]
    per_finger = {f: _hand_geoms(m, side, f) for f in FINGERS}
    fps = [round(float(x), 3) for x in rc.footprints_m]
    wid = m.body(f"{side}_wrist_yaw_link").id
    out: dict[str, Any] = {"closure": [], "aperture_m": {f: [] for f in FINGERS}, "pinch_m": [], "footprints_m": fps,
                           "touch_tol_m": rc.touch_tol_m, "gap_m": {s: [] for s in fps}, "pinch_fp_m": {s: [] for s in fps},
                           "fingers_fp": {s: [] for s in fps}, "sweep_planes_m": {s: [] for s in fps},
                           "extent_min_m": [], "extent_max_m": []}  # fmt: skip
    ft = np.zeros(6)
    closures = np.linspace(0.0, 1.0, rc.closures)
    for c in closures:  # pass 1: thumb <-> finger nearest points
        _set_closure(m, d, side, float(c), icfg)
        R, p = d.xmat[wid].reshape(3, 3), d.xpos[wid]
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
        pinch = (np.mean([0.5 * (near[f][1] + near[f][2]) for f in ("index", "middle")], axis=0) - p) @ R
        out["pinch_m"].append([round(float(v), 5) for v in pinch])
        out["closure"].append(round(float(c), 4))
    # the box sits where the thumb meets the index / middle tips: the first closure at which they touch
    meet = next((i for i, (a, b) in enumerate(zip(out["aperture_m"]["index"], out["aperture_m"]["middle"])) if min(a, b) <= 0.0),
                len(closures) - 1)
    centre = np.asarray(out["pinch_m"][meet])
    out["footprint_centre_m"] = [round(float(v), 5) for v in centre]
    for c in closures:  # pass 2: gaps inside each footprint around that fixed centre
        _set_closure(m, d, side, float(c), icfg)
        R, p = d.xmat[wid].reshape(3, 3), d.xpos[wid]
        to_w = lambda x: (np.asarray(x) - p) @ R  # noqa: E731 (world -> wrist frame)
        tv, rv = to_w(_geom_vertices_w(m, d, thumb_all)), to_w(_geom_vertices_w(m, d, rest))
        fv = {f: to_w(_geom_vertices_w(m, d, gs)) for f, gs in per_finger.items()}
        for s in fps:
            inside = lambda v: (np.abs(v[:, 0] - centre[0]) <= s / 2) & (np.abs(v[:, 2] - centre[2]) <= s / 2)  # noqa: E731
            # the approach comes along wrist x: the box sweeps from beyond the fingertips to the centre, so everything of
            # the hand in that band (x >= centre - s/2) must stay outside the box's y-band on the way in
            swept = lambda v: (v[:, 0] >= centre[0] - s / 2) & (np.abs(v[:, 2] - centre[2]) <= s / 2)  # noqa: E731
            ts, rs = tv[swept(tv)], rv[swept(rv)]
            out["sweep_planes_m"][s].append([round(float(rs[:, 1].max()), 5) if len(rs) else -1.0,
                                             round(float(ts[:, 1].min()), 5) if len(ts) else 1.0])
            t_in, r_in = tv[inside(tv)], rv[inside(rv)]
            if not len(t_in) or not len(r_in):
                out["gap_m"][s].append(-1.0)
                out["pinch_fp_m"][s].append([round(float(v), 5) for v in centre])
                out["fingers_fp"][s].append([])
                continue
            y_t, y_f = float(t_in[:, 1].min()), float(r_in[:, 1].max())  # the thumb sits at +y, the fingers at lower y
            out["gap_m"][s].append(round(y_t - y_f, 5))
            out["pinch_fp_m"][s].append([round(float(centre[0]), 5), round(0.5 * (y_t + y_f), 5), round(float(centre[2]), 5)])
            out["fingers_fp"][s].append([f for f, v in fv.items() if inside(v).any() and v[inside(v), 1].max() >= y_f - rc.touch_tol_m])
        v = to_w(_hand_vertices_w(m, d, side))
        out["extent_min_m"].append([round(float(x), 5) for x in v.min(axis=0)])
        out["extent_max_m"].append([round(float(x), 5) for x in v.max(axis=0)])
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


class _RigClock:
    """``time`` stand-in for the hand driver: ``monotonic()`` = sim time, ``sleep(s)`` = advance the rig ``s``."""

    def __init__(self, now: Any, advance: Any) -> None:
        self.now, self.advance = now, advance

    def monotonic(self) -> float:
        return float(self.now())

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self.advance(seconds)


def run_trial(scene: SceneConfig, plan: Any, cfg: RigConfig | None = None, *, video: str | Path | list | None = None,
              label: str = "", close_mode: str | None = None) -> dict[str, Any]:
    """Execute ``plan`` (:class:`agentic_humanoids.taskloop.grasp_plan.GraspPlan`, in the rig's frame = world, box at
    the origin) on the rig and measure. Returns ``held`` (rise >= ``held_rise_frac * lift_m`` and slip <
    ``held_slip_m``), ``rise_m`` (box centre rise, end of hold), ``slip_m`` (box motion relative to the wrist from lift
    end to hold end), ``forces_n`` (force_act / force_register_per_n per register at contact, after closing, end of
    hold), ``min_force_hold_n`` per finger over the hold, ``penetration_m`` (deepest box-hand and hand-floor contact),
    ``box_pushed_m`` (box displacement while closing, before the lift); with the driver: ``contact`` (register index
    -> angle the contact stop held), ``forces_contact_n`` (after the contact stop), ``squeeze_sent``. ``close_mode``
    (default ``cfg.close_mode``): module docstring. ``video``: an mp4 path, or a list the frames are appended to
    (several trials in one video).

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
    # the hand pre-shapes in the air before the approach (the loop opens it before the reach): start the rig there
    from .inspire_registers import full_targets, registers_to_radians

    q_pre = full_targets(registers_to_radians(plan.preshape_registers, ns), ns)
    for j, v in zip(meta["hands"][side]["joints"], q_pre):
        d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
    plant.hold_registers(side, plan.preshape_registers)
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
    if video is not None:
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
                if pen > rec["pen_hand_floor_m"]:
                    rec["floor_worst"] = (m.body(b1 if b1 in hand_bodies else b2).name, round(d.time, 3), phase)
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
    mode = close_mode or rc.close_mode
    extra: dict[str, Any] = {"close_mode": mode}
    if mode == "registers":
        hand.write("angle_set", plan.close_registers)
        run(rc.close_s, "close")
    elif mode in ("driver", "driver_squeeze"):
        from agentic_humanoids.real import gripper as grip_mod
        from agentic_humanoids.taskloop.grasp_plan import squeeze_targets
        from agentic_humanoids.taskloop.hands import gripper_cfg

        t_close = d.time
        clock = _RigClock(lambda: d.time, lambda s: run(s, "close (driver contact stop)"))
        real_time, grip_mod.time = grip_mod.time, clock  # the driver's own code, on the rig's clock
        try:
            drv = grip_mod.InspireHand(hand, gripper_cfg({}))
            drv.configure()
            sent = drv.set_width(0.0)
            drv.wait(0.0)
        finally:
            grip_mod.time = real_time
        extra.update(contact={int(k): int(v) for k, v in drv.contact.items()}, forces_contact_n=forces_n(),
                     driver_peak_force_n=[round(f / k, 3) for f in drv.peak_force])
        if mode == "driver_squeeze":
            sq = squeeze_targets(plan, drv.contact, drv._target or sent)
            if plan.force_set_registers:
                hand.write("force_set", plan.force_set_registers)  # the hand stops pressing there (force stop)
            hand.write("angle_set", sq)
            extra["squeeze_sent"] = sq
            run(max(0.3, rc.close_s - (d.time - t_close)), "squeeze")
        else:
            run(max(0.0, rc.close_s - (d.time - t_close)), "close (held at contact)")
    else:
        raise ValueError(f"close_mode {mode!r}: registers | driver | driver_squeeze")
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
    grip_hold = float(grip_n(hold_f).min())
    rise = float(d.xpos[box][2]) - z0
    slip = float(np.linalg.norm(rel1 - rel0))
    out = {"label": label, "approach": plan.approach, "hand": side, "rise_m": round(rise, 4), "slip_m": round(slip, 4),
           "held": bool(rise >= rc.held_rise_frac * rc.lift_m and slip < rc.held_slip_m),
           "forces_closed_n": f_closed, "angles_closed": act_closed, "forces_end_n": forces_n(),
           "min_force_hold_n": [round(float(v), 3) for v in hold_f.min(axis=0)], "grip_hold_min_n": round(grip_hold, 3),
           "max_force_hold_n": [round(float(v), 3) for v in hold_f.max(axis=0)],
           "box_pushed_m": round(pushed, 4), "penetration_box_hand_m": round(rec["pen_box_hand_m"], 4),
           "penetration_hand_floor_m": round(rec["pen_hand_floor_m"], 4), "floor_worst": rec.get("floor_worst"),
           "trace": {k2: rec[k2] for k2 in ("t", "box_z", "wrist_z", "force_n")}, **extra}  # fmt: skip
    if isinstance(video, list):
        video.extend(frames)
    elif video and frames:
        _write_mp4(frames, Path(video), rc.video_fps)
        out["video"] = str(video)
    return out


def grip_n(forces: Any) -> np.ndarray:
    """Squeeze across the box from per-finger ``force_act`` in N (rows = samples, columns = the 6 registers): the
    thumb (``thumb_bend``) presses one face, the four fingers the other, so the squeeze is the smaller of the thumb and
    the fingers' sum. The planner's force check uses its minimum over the hold (``squeeze_force_n``).

    Example:
        >>> grip_n([[0.0, 0.0, 2.0, 5.0, 6.0, 0.0], [0.0, 0.0, 1.0, 3.0, 5.0, 0.0]]).tolist()
        [6.0, 4.0]
    """
    f = np.atleast_2d(np.asarray(forces, float))
    return np.minimum(f[:, 4], f[:, :4].sum(axis=1))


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
    dr.text((8, im.height - 17), "TEST RIG: Inspire hand on a welded mocap wrist (not the robot). Gravity on, no weld.", fill=(255, 210, 0))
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
    head = ("# Inspire RH56 hand opening MEASURED on the sim robot's hand meshes (mesh vertices: closing-axis gap inside each box footprint) by\n"
            "# `python -m agentic_humanoids.sim.grasp_rig geometry` (sim.grasp_rig.measure_hand_geometry). Do not edit by\n"
            "# hand: rerun the tool. Right hand, wrist frame (x to the fingertips, y closing axis / palm normal, z spread);\n"
            "# the left hand is the mirror (y negated). closure 0 = open registers, 1 = close registers (thumb opposed);\n"
            "# registers at a closure are linear between them (sim.inspire_registers.closure_registers).\n"
            "# Read by taskloop.grasp_plan (hand_model). Geometry of the URDF meshes, not measured on our real hands.\n")
    p = Path(path)
    p.write_text(head + yaml.safe_dump({"config_version": 1, **geom}, sort_keys=False, default_flow_style=None, width=140))
    return p


def rig_job(job: dict[str, Any], video: list | str | None = None) -> dict[str, Any]:
    """One planned grasp on the rig from a plain dict (picklable, for the sweeps' process pool): ``size`` (m, cube),
    ``mu``, ``mass`` (kg), optional ``approach`` (force top / side: the planner may refuse; the refused plan still
    runs, labelled), ``cone`` / ``impratio`` (contact solver; None = SONIC's scene options), ``squeeze`` (overrides
    ``squeeze_closure``), ``force_set`` (overrides the plan's ``force_set_registers``), ``close_mode``, ``yaw_deg``,
    ``mass_known`` (default False: the planner gets no mass, as in the loop - perception cannot weigh - and plans for
    ``assumed_mass_kg``). Returns the job, the plan's verdict and :func:`run_trial`'s numbers (no trace); a plan with
    no reachable wrist pose is not run.

    Example::

        >>> rig_job({"size": 0.055, "mu": 0.6, "mass": 0.15, "cone": "elliptic", "impratio": 10.0})["held"]   # doctest: +SKIP
        True
    """
    import warnings

    from agentic_humanoids.taskloop.grasp_plan import BoxTarget, GraspPlanConfig, hand_model, plan_grasp, plan_grasp_forced

    warnings.simplefilter("ignore")
    size, mu, mass = float(job["size"]), float(job["mu"]), float(job["mass"])
    sc = SceneConfig(box_size=[size] * 3, box_friction=mu, box_mass_kg=mass, cone=job.get("cone"),
                     impratio=job.get("impratio"))
    g = GraspPlanConfig.from_yaml()
    if job.get("squeeze") is not None:
        g = g.model_copy(update={"squeeze_closure": float(job["squeeze"])})
    tgt = BoxTarget(center_rb=(0.0, 0.0, box_rest_z(sc) - 0.001), extents_m=(size, size, size),
                    yaw_rad=math.radians(job.get("yaw_deg", 15.0)), mass_kg=mass if job.get("mass_known") else None)
    ap_ = job.get("approach")
    plan = plan_grasp(tgt, hand_model(), g) if ap_ is None else plan_grasp_forced(tgt, hand_model(), g, ap_)
    if job.get("force_set") is not None:
        plan = plan.model_copy(update={"force_set_registers": [int(job["force_set"])] * 6})
    solver = f"{job.get('cone') or 'pyramidal(SONIC)'}/{job.get('impratio') or 1}"
    lab = f"{plan.approach} {size * 100:.1f} cm {mass:.2f} kg mu={mu} {solver}"
    out = dict(job, label=lab, feasible=plan.feasible, plan_reason=plan.reason, approach=plan.approach,
               force_set=plan.force_set_registers[:1], plan_grip_n=plan.grip_force_n,
               squeeze_needed_n=plan.checks.get("squeeze_needed_n"))
    if not plan.feasible and (ap_ is None or plan.aperture_needed_m > plan.aperture_max_m):
        return out  # the planner refused and nothing was forced: nothing runs
    r = run_trial(sc, plan, RigConfig.from_yaml(), video=video,
                  label=lab + ("" if plan.feasible else " (PLANNER REFUSED)"), close_mode=job.get("close_mode"))
    r.pop("trace", None)
    r.pop("label", None)
    out.update(r)
    return out


def _pool_map(jobs: list[dict[str, Any]], workers: int, out: str) -> list[dict[str, Any]]:
    """Run ``jobs`` through :func:`rig_job` on ``workers`` processes; one JSON line per result to stdout and ``out``."""
    from multiprocessing import get_context

    rows: list[dict[str, Any]] = []
    fh = open(out, "w") if out else None
    try:
        with get_context("spawn").Pool(max(1, workers)) as pool:
            for r in pool.imap_unordered(rig_job, jobs):
                rows.append(r)
                line = json.dumps(r)
                print(line, flush=True)
                if fh:
                    fh.write(line + "\n")
                    fh.flush()
    finally:
        if fh:
            fh.close()
    return rows


def main(argv: list[str] | None = None) -> None:
    """CLI: ``geometry`` | ``trial`` | ``video`` | ``montage`` | ``sweep`` | ``squeeze`` (module docstring)."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("what", choices=["geometry", "trial", "sweep", "video", "montage", "squeeze"])
    ap.add_argument("--out", default="", help="mp4 (video / montage) or JSON-lines (sweep / squeeze)")
    ap.add_argument("--size", type=float, default=None)
    ap.add_argument("--friction", type=float, default=None)
    ap.add_argument("--mass", type=float, default=None)
    ap.add_argument("--approach", default=None, help="force top | side (the planner may refuse)")
    ap.add_argument("--yaw-deg", type=float, default=15.0)
    ap.add_argument("--cone", default=None, help="pyramidal | elliptic (default: SONIC's scene options)")
    ap.add_argument("--impratio", type=float, default=None)
    ap.add_argument("--close-mode", default=None, help="registers | driver | driver_squeeze (default: grasp_rig.yaml)")
    ap.add_argument("--squeeze", type=float, default=None, help="override configs/taskloop_grasp.yaml squeeze_closure")
    ap.add_argument("--force-set", type=int, default=None, help="override the plan's FORCE_SET (registers)")
    ap.add_argument("--mass-known", action="store_true", help="give the planner the box mass (the loop does not)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    rc = RigConfig.from_yaml()
    if a.what == "geometry":
        print(write_geometry_yaml(measure_hand_geometry(SceneConfig(), rc)))
        return
    base = {"cone": a.cone, "impratio": a.impratio, "close_mode": a.close_mode, "yaw_deg": a.yaw_deg,
            "mass_known": a.mass_known, "squeeze": a.squeeze, "force_set": a.force_set}
    if a.what in ("trial", "video"):
        job = dict(base, size=a.size or 0.055, mu=a.friction or 0.6, mass=a.mass or 0.15, approach=a.approach)
        r = rig_job(job, (a.out or "grasp_rig_trial.mp4") if a.what == "video" else None)
        print(json.dumps(r, indent=1))
        return
    if a.what == "montage":  # rig_montage in grasp_rig.yaml: the demo box per solver, the refused top grasp, a slip
        frames: list = []
        for case in rc.montage:
            r = rig_job(dict(base, **case), frames)
            print(json.dumps({k: r.get(k) for k in ("label", "feasible", "held", "rise_m", "slip_m", "grip_hold_min_n",
                                                     "min_force_hold_n", "plan_reason")}), flush=True)  # fmt: skip
        _write_mp4(frames, Path(a.out or "grasp_rig.mp4"), rc.video_fps)
        print(a.out or "grasp_rig.mp4")
        return
    if a.what == "squeeze":  # squeeze closure -> grip (configs/taskloop_grasp.yaml squeeze_force_n); FORCE_SET at max
        jobs = [dict(base, size=a.size or 0.055, mu=mu, mass=a.mass or 0.15, approach=a.approach or "side", squeeze=sq,
                     force_set=a.force_set or 1000)
                for sq in rc.sweep_squeezes for mu in ((a.friction,) if a.friction else rc.sweep_frictions)]
    else:  # sweep: what the loop would plan (no mass given), executed, per size x friction x mass
        jobs = [dict(base, size=size, mu=mu, mass=mass, approach=a.approach)
                for size in rc.sweep_sizes_m for mu in rc.sweep_frictions for mass in rc.sweep_masses_kg]
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    _pool_map(jobs, a.workers, a.out)


if __name__ == "__main__":
    main()
