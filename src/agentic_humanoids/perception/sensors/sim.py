"""SIM implementations of the G1 sensors (the Isaac twin, or the kinematic pick fake on CPU).

They read only what a simulator runtime exposes (duck-typed, so the Isaac ``PickRuntime`` and the CPU
``KinematicPickRuntime`` both work): ``robot_state()`` (``q``, ``qd`` when tracked, ``root_pos``, ``root_quat``,
``root_angvel`` when tracked), ``objects()`` / ``spec`` (the LiDAR twin casts its rays on these), ``attached()``, and,
when a runtime adds them, ``lidar_points()`` (an Isaac ray caster), ``hand_contact_forces()`` (``{link: N}``) and
``joint_torques()``. Anything the simulator does not have is ``None`` with a note, or a nominal value listed in
``simulated``; nothing is invented silently.

Example (kinematic fake: no joint velocities, no contact sensors):
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
    >>> from agentic_humanoids.perception.sensors.registry import SensorContext, SensorSuite
    >>> sim = KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t_sort_probe", layout=0))
    >>> _ = sim.reset(0, (-0.5, 0.0, 0.0)); s = SensorSuite(SensorContext(sim=sim))
    >>> r = s.read("lidar"); r.status, r.data["nearest"]["direction_deg"], r.images["topdown"].shape
    ('ok', -45, (320, 320, 3))
    >>> j = s.read("joint_encoders"); len(j.data["joints"]), j.simulated
    (29, ['temp_c'])
    >>> f = s.read("hand_force"); f.data["any_contact"], f.notes[0][:40]
    (False, 'no Inspire hand in this simulator: finge')
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from agentic_humanoids.perception.sensors.config import SensorSpec
from agentic_humanoids.perception.sensors.registry import SensorContext, SensorReading, SensorUnavailable, register

__all__ = ["rpy_deg", "tilt_deg", "FINGERS", "HANDS"]

FINGERS = ("thumb", "index", "middle", "ring", "little")
HANDS = ("left", "right")


def rpy_deg(r: np.ndarray) -> list[float]:
    """Roll, pitch, yaw (deg, ZYX) of a rotation matrix.

    Example:
        >>> rpy_deg(np.eye(3))
        [0.0, 0.0, 0.0]
    """
    roll = math.atan2(r[2, 1], r[2, 2])
    pitch = -math.asin(max(-1.0, min(1.0, r[2, 0])))
    yaw = math.atan2(r[1, 0], r[0, 0])
    return [round(math.degrees(a), 2) + 0.0 for a in (roll, pitch, yaw)]


def tilt_deg(r: np.ndarray) -> float:
    """Angle (deg) between the body z axis and world up.

    Example:
        >>> tilt_deg(np.eye(3))
        0.0
    """
    return round(math.degrees(math.acos(max(-1.0, min(1.0, float(r[2, 2]))))), 2) + 0.0


def _sim(ctx: SensorContext) -> Any:
    if ctx.sim is None:
        raise SensorUnavailable("no simulator in the sensor context")
    return ctx.sim


def _state(ctx: SensorContext) -> dict[str, Any]:
    st = _sim(ctx).robot_state()
    return {k: (np.asarray(v, np.float64) if k in ("q", "qd", "root_pos", "root_quat", "root_angvel") else v) for k, v in st.items()}


def _base(st: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """(robot_base origin, world->base rotation): the pelvis xy at floor height, yaw only."""
    from agentic_humanoids.frames import quat_to_mat

    r = quat_to_mat(st["root_quat"])
    yaw = math.atan2(r[1, 0], r[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([st["root_pos"][0], st["root_pos"][1], 0.0]), np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])


def _reading(name: str, spec: SensorSpec, **kw: Any) -> SensorReading:
    return SensorReading(sensor=name, kind=spec.kind, device=spec.device, mode="sim", **kw)


@register("camera", "sim")
def camera(ctx: SensorContext, spec: SensorSpec) -> SensorReading:
    """Head RGB-D camera of the simulator (the camera perceiver's ``fresh_frame``): size, depth range, valid fraction."""
    fn = getattr(ctx.perceiver, "fresh_frame", None)
    if not callable(fn):
        raise SensorUnavailable("no camera perceiver (gt perception has no camera)")
    f = fn()
    rgb, depth = np.asarray(f.obs.rgb), np.asarray(f.obs.depth, np.float64)
    ok = np.isfinite(depth) & (depth > 0)
    frac = float(ok.mean()) if depth.size else 0.0
    data = {"width": int(rgb.shape[1]), "height": int(rgb.shape[0]), "valid_depth_frac": round(frac, 3),
            "depth_min_m": round(float(depth[ok].min()), 3) if ok.any() else None,
            "depth_max_m": round(float(depth[ok].max()), 3) if ok.any() else None,
            "depth_reliable": frac >= spec.thresholds.get("min_valid_depth_frac", 0.5)}  # fmt: skip
    return _reading("camera", spec, summary=f"{data['width']}x{data['height']} RGB-D, depth {data['depth_min_m']}-"
                    f"{data['depth_max_m']} m, {frac:.0%} valid", data=data, values=dict(data), images={"frame": f})


@register("lidar", "sim")
def lidar(ctx: SensorContext, spec: SensorSpec) -> SensorReading:
    """LiDAR twin: the runtime's ``lidar_points()`` (Isaac ray caster) if it has one, else rays cast from the head mount
    on the scene's boxes and the floor (:mod:`.lidar`)."""
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies
    from agentic_humanoids.perception.sensors.lidar import cast_boxes, ray_directions, scene_boxes, summarise_points, topdown_plot

    sim, st, th = _sim(ctx), _state(ctx), spec.thresholds
    notes: list[str] = []
    rmax = float(th.get("max_range_m", 5.0))
    if callable(getattr(sim, "lidar_points", None)):
        pts_w, src = np.asarray(sim.lidar_points(), np.float64).reshape(-1, 3), "isaac ray caster"
    else:
        pos, rot = fk_bodies(st["q"], st["root_pos"], st["root_quat"])
        t = BODY_NAMES.index("torso_link")
        rx, ry, rz = spec.sim.get("mount_rpy_rad", [0.0, 0.0, 0.0])
        rm = _rpy_mat(rx, ry, rz)
        origin = pos[0, t] + rot[0, t] @ np.asarray(spec.sim.get("mount_xyz_m", [0, 0, 0.4]), np.float64)
        dirs = ray_directions(int(spec.sim.get("n_azimuth", 180)), list(spec.sim.get("elevation_deg", [0.0]))) @ (rot[0, t] @ rm).T
        live = sim.objects() if callable(getattr(sim, "objects", None)) else {}
        pts_w = cast_boxes(origin, dirs, scene_boxes(getattr(sim, "spec", None), live), rmax)
        src = "ray cast on the scene boxes"
        notes.append("simulator twin: rays cast on the scene's object boxes and the floor (no Isaac ray caster in this runtime)")
    o, r = _base(st)
    pts_b = (pts_w - o) @ r.T
    s = summarise_points(pts_b, sectors=spec.sectors, ground_z=th.get("ground_z_m", 0.03), near_m=th.get("near_m", 0.35),
                         max_range=rmax)  # fmt: skip
    near = s["nearest"]
    summ = ("no obstacle in range" if near is None else
            f"nearest obstacle {near['distance_m']} m at {near['direction_deg']} deg (top {near['top_z_m']} m); "
            f"front {'clear' if s['front_clear'] else 'BLOCKED'}")  # fmt: skip
    plot = topdown_plot(pts_b, px=int(spec.plot.get("px", 320)), range_m=float(spec.plot.get("range_m", 3.0)),
                        ground_z=th.get("ground_z_m", 0.03))  # fmt: skip
    vals = {f"{x['direction_deg']:+d} deg": (f"{x['distance_m']} m, top {x['top_z_m']} m" if x["distance_m"] is not None else "-")
            for x in s["sectors"]}  # fmt: skip
    return _reading("lidar", spec, summary=summ, data=s, values={"source": src, **vals}, images={"topdown": plot}, notes=notes)


def _rpy_mat(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]]) @ np.array([[cy, 0, sy], [0, 1.0, 0], [-sy, 0, cy]])
            @ np.array([[1.0, 0, 0], [0, cx, -sx], [0, sx, cx]]))  # fmt: skip


def imu_data(r_pelvis: np.ndarray, r_torso: np.ndarray, gyro_body: np.ndarray | None, th: dict[str, float]) -> dict[str, Any]:
    """IMU ``data`` from the pelvis / torso orientations and the pelvis angular rate (rad/s, body frame; None = unknown).

    Example:
        >>> d = imu_data(np.eye(3), np.eye(3), np.zeros(3), {"stable_tilt_deg": 10, "stable_gyro_deg_s": 20})
        >>> d["stable"], d["pelvis"]["gyro_deg_s"]
        (True, [0.0, 0.0, 0.0])
    """
    gyro = None if gyro_body is None else [round(math.degrees(float(g)), 2) + 0.0 for g in gyro_body]
    pel = {"rpy_deg": rpy_deg(r_pelvis), "tilt_deg": tilt_deg(r_pelvis), "gyro_deg_s": gyro}
    tor = {"rpy_deg": rpy_deg(r_torso), "tilt_deg": tilt_deg(r_torso)}
    upright = pel["tilt_deg"] < th.get("stable_tilt_deg", 10.0) and tor["tilt_deg"] < th.get("stable_tilt_deg", 10.0)
    still = gyro is None or max(abs(g) for g in gyro) < th.get("stable_gyro_deg_s", 20.0)
    return {"pelvis": pel, "torso": tor, "stable": bool(upright and still)}


def _imu_reading(d: dict[str, Any], spec: SensorSpec, mode: str, notes: list[str]) -> SensorReading:
    p = d["pelvis"]
    summ = (f"{'stable' if d['stable'] else 'NOT stable'}: pelvis tilt {p['tilt_deg']} deg (roll {p['rpy_deg'][0]}, "
            f"pitch {p['rpy_deg'][1]}), torso tilt {d['torso']['tilt_deg']} deg")  # fmt: skip
    vals = {"pelvis rpy (deg)": p["rpy_deg"], "pelvis tilt (deg)": p["tilt_deg"], "pelvis gyro (deg/s)": p["gyro_deg_s"],
            "torso rpy (deg)": d["torso"]["rpy_deg"], "torso tilt (deg)": d["torso"]["tilt_deg"], "stable": d["stable"]}  # fmt: skip
    return SensorReading(sensor="imu", kind=spec.kind, device=spec.device, mode=mode, summary=summ, data=d, values=vals, notes=notes)


@register("imu", "sim")
def imu(ctx: SensorContext, spec: SensorSpec) -> SensorReading:
    """Pelvis + torso IMU from the simulator's root pose and joint FK (``root_angvel`` when the tracker has it)."""
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies

    st = _state(ctx)
    _, rot = fk_bodies(st["q"], st["root_pos"], st["root_quat"])
    rp, rt = rot[0, 0], rot[0, BODY_NAMES.index("torso_link")]
    notes = []
    gyro = None
    if st.get("root_angvel") is not None:
        gyro = rp.T @ np.asarray(st["root_angvel"], np.float64)
    else:
        notes.append("this simulator does not expose the pelvis angular rate: gyro unknown, stable = upright only")
    return _imu_reading(imu_data(rp, rt, gyro, spec.thresholds), spec, "sim", notes)


def joints_data(q: np.ndarray, dq: np.ndarray | None, tau: np.ndarray | None, temp: list[float] | None,
                palms_base: dict[str, list[float]], th: dict[str, float]) -> dict[str, Any]:  # fmt: skip
    """Joint-encoder ``data``: per joint q / dq (deg, deg/s), torque (N m), temperature (C); the joints within
    ``near_limit_deg`` of a limit; hot motors; palm positions.

    Example:
        >>> d = joints_data(np.zeros(29), None, None, None, {}, {"near_limit_deg": 5.0})
        >>> d["joints"]["left_knee_joint"], d["near_limit"]
        ({'q_deg': 0.0}, [])
        >>> joints_data(np.zeros(29), None, None, None, {}, {"near_limit_deg": 6.0})["near_limit"]
        ['left_knee_joint', 'right_knee_joint']
    """
    from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES, JOINT_LOWER, JOINT_UPPER

    joints: dict[str, dict[str, float]] = {}
    for i, n in enumerate(G1_JOINT_NAMES):
        row = {"q_deg": round(math.degrees(float(q[i])), 1) + 0.0}
        if dq is not None:
            row["dq_deg_s"] = round(math.degrees(float(dq[i])), 1) + 0.0
        if tau is not None:
            row["tau_nm"] = round(float(tau[i]), 2)
        if temp is not None:
            row["temp_c"] = round(float(temp[i]), 1)
        joints[n] = row
    margin = math.radians(th.get("near_limit_deg", 5.0))
    near = [n for i, n in enumerate(G1_JOINT_NAMES) if q[i] - JOINT_LOWER[i] < margin or JOINT_UPPER[i] - q[i] < margin]
    hot = [n for i, n in enumerate(G1_JOINT_NAMES) if temp is not None and temp[i] >= th.get("hot_motor_c", 70.0)]
    return {"joints": joints, "near_limit": near, "hot_motors": hot, "palms_base_m": palms_base,
            "max_temp_c": None if temp is None else round(float(max(temp)), 1)}  # fmt: skip


def palms_base(st: dict[str, Any]) -> dict[str, list[float]]:
    """Palm (rubber-hand point) positions in robot_base from the adapter FK.

    Example (standing at the origin, zero pose):
        >>> p = palms_base({"q": np.zeros(29), "root_pos": np.array([0, 0, 0.793]), "root_quat": np.array([1.0, 0, 0, 0])})
        >>> sorted(p), len(p["left"])
        (['left', 'right'], 3)
    """
    from agentic_humanoids.adapter.fk import fk_positions

    pw = fk_positions(st["q"], st["root_pos"][None], st["root_quat"][None], ["left_rubber_hand", "right_rubber_hand"])[0]
    o, r = _base(st)
    pb = (pw - o) @ r.T
    return {"left": [round(float(x), 3) + 0.0 for x in pb[0]], "right": [round(float(x), 3) + 0.0 for x in pb[1]]}


def _joints_reading(d: dict[str, Any], spec: SensorSpec, mode: str, simulated: list[str], notes: list[str]) -> SensorReading:
    summ = (f"29 joints; near a limit: {', '.join(d['near_limit']) or 'none'}; palms (robot_base m) left "
            f"{d['palms_base_m'].get('left')} right {d['palms_base_m'].get('right')}")  # fmt: skip
    vals = {n: " · ".join(f"{k} {v}" for k, v in row.items()) for n, row in d["joints"].items()}
    vals |= {"palm left (m)": d["palms_base_m"].get("left"), "palm right (m)": d["palms_base_m"].get("right")}
    return SensorReading(sensor="joint_encoders", kind=spec.kind, device=spec.device, mode=mode, summary=summ, data=d,
                         values=vals, simulated=simulated, notes=notes)  # fmt: skip


@register("joint_encoders", "sim")
def joint_encoders(ctx: SensorContext, spec: SensorSpec) -> SensorReading:
    """29 joints from ``robot_state()`` (``qd`` when tracked), torques when the runtime has ``joint_torques()``, a
    nominal motor temperature (simulated), palms by the adapter FK."""
    sim, st = _sim(ctx), _state(ctx)
    notes = []
    dq = st.get("qd")
    if dq is None:
        notes.append("joint speeds not exposed by this simulator")
    tau = np.asarray(sim.joint_torques(), np.float64) if callable(getattr(sim, "joint_torques", None)) else None
    if tau is None:
        notes.append("joint torques not exposed by this simulator")
    temp = [float(spec.sim.get("nominal_temp_c", 35.0))] * 29
    d = joints_data(st["q"], dq, tau, temp, palms_base(st), spec.thresholds)
    return _joints_reading(d, spec, "sim", ["temp_c"], notes)


def _hands(arg: str | None) -> tuple[str, ...]:
    return HANDS if arg in (None, "both") else (str(arg),)


def force_data(per_hand: dict[str, dict[str, float | None]], contact_n: float) -> dict[str, Any]:
    """Hand-force ``data``: ``{hand: {finger / palm: N}}`` plus ``contact`` per hand and ``any_contact``.

    Example:
        >>> d = force_data({"left": {"thumb": 2.0, "palm": None}}, 1.0); d["contact"], d["any_contact"]
        ({'left': True}, True)
    """
    contact = {h: any(v is not None and v >= contact_n for v in f.values()) for h, f in per_hand.items()}
    return {"forces_n": per_hand, "contact": contact, "any_contact": any(contact.values())}


def _force_reading(d: dict[str, Any], spec: SensorSpec, mode: str, notes: list[str], simulated: list[str]) -> SensorReading:
    parts = [f"{h}: {'contact' if c else 'no contact'}" for h, c in d["contact"].items()]
    vals = {h: {k: v for k, v in f.items()} for h, f in d["forces_n"].items()}
    return SensorReading(sensor="hand_force", kind=spec.kind, device=spec.device, mode=mode, summary="; ".join(parts),
                         data=d, values={"forces_n": vals, "contact": d["contact"]}, notes=notes, simulated=simulated)  # fmt: skip


def _inspire_links() -> dict[str, dict[str, str]]:
    import yaml

    from agentic_humanoids.common.config import config_root

    m = yaml.safe_load((config_root() / "real" / "inspire_hand_model.yaml").read_text())
    return {h: {**m["hands"][h]["fingertip_links"], "palm": f"{h}_palm_force_sensor"} for h in HANDS}


@register("hand_force", "sim")
def hand_force(ctx: SensorContext, spec: SensorSpec, hand: str | None = None) -> SensorReading:
    """Inspire fingertip / palm contact sensors (link names from ``configs/real/inspire_hand_model.yaml``) when the
    runtime has ``hand_contact_forces()``; else the current hand's wrist contact sensor (SONIC's ``contact_forces``) as
    the palm value, fingers None, said in ``notes``."""
    sim = _sim(ctx)
    links = _inspire_links()
    per: dict[str, dict[str, float | None]] = {}
    notes: list[str] = []
    fn = getattr(sim, "hand_contact_forces", None)
    got = fn() if callable(fn) else {}
    if any(l in got for h in HANDS for l in links[h].values()):
        for h in _hands(hand):
            per[h] = {k: (round(float(got[l]), 2) if l in got else None) for k, l in links[h].items()}
    else:
        snap = getattr(getattr(sim, "tr", None), "_last_snap", None) or {}
        wrist = snap.get("hand_contact_force_n")
        notes.append("no Inspire hand in this simulator: fingertip sensors absent (None); palm = the current hand's "
                     + ("wrist contact sensor" if wrist is not None else "contact sensor, not exposed by this runtime (None)"))
        for h in _hands(hand):
            palm = None if wrist is None else round(float(wrist[HANDS.index(h)]), 2)
            per[h] = {**{f: None for f in FINGERS}, "palm": palm}
        att = getattr(sim, "attached", None)
        if callable(att) and att():
            notes.append(f"attachment grasp holds {att()} (welded, not a measured force)")
    return _force_reading(force_data(per, spec.thresholds.get("contact_n", 1.0)), spec, "sim", notes, [])


@register("hand_angles", "sim")
def hand_angles(ctx: SensorContext, spec: SensorSpec, hand: str | None = None) -> SensorReading:
    """Finger angles: ``hand_joint_closing()`` (``{hand: {finger: 0..1}}``) when the runtime has an Inspire hand; else
    the fixed fingers of the current asset (None) with the attachment state in ``notes``."""
    sim = _sim(ctx)
    fn = getattr(sim, "hand_joint_closing", None)
    notes: list[str] = []
    if callable(fn):
        got = fn()
        per = {h: {f: (None if got.get(h, {}).get(f) is None else round(float(got[h][f]), 3)) for f in FINGERS} for h in _hands(hand)}
    else:
        per = {h: {f: None for f in FINGERS} for h in _hands(hand)}
        notes.append("no Inspire hand in this simulator: the current hand's fingers are fixed (no finger joints)")
    width = {h: (None if any(v is None for v in per[h].values()) else round(1.0 - float(np.mean([per[h][f] for f in ("thumb", "index", "middle")])), 3))
             for h in per}  # fmt: skip
    att = getattr(sim, "attached", None)
    held = att() if callable(att) else None
    d = {"closing": per, "jaw_width": width, "holding": held}
    summ = "; ".join(f"{h}: width {width[h]}" for h in per) + (f"; holding {held} (attachment grasp)" if held else "")
    return SensorReading(sensor="hand_angles", kind=spec.kind, device=spec.device, mode="sim", summary=summ, data=d,
                         values={"closing": per, "jaw_width": width, "holding": held}, notes=notes)  # fmt: skip


@register("battery", "sim")
def battery(ctx: SensorContext, spec: SensorSpec) -> SensorReading:
    """Nominal battery values from ``library/sensors.yaml`` (every field simulated)."""
    s = spec.sim
    d = {"soc_pct": float(s.get("soc_pct", 100.0)), "voltage_v": float(s.get("voltage_v", 54.0)),
         "current_a": float(s.get("current_a", 0.0)), "max_motor_temp_c": default_temp(ctx)}  # fmt: skip
    d["low"] = d["soc_pct"] < spec.thresholds.get("low_soc_pct", 20.0)
    return SensorReading(sensor="battery", kind=spec.kind, device=spec.device, mode="sim", data=d, values=dict(d),
                         summary=f"battery {d['soc_pct']:.0f}% (simulated nominal), {d['voltage_v']} V",
                         simulated=["soc_pct", "voltage_v", "current_a", "max_motor_temp_c"])  # fmt: skip


def default_temp(ctx: SensorContext) -> float:
    """Nominal simulated motor temperature (``joint_encoders.sim.nominal_temp_c``).

    Example:
        >>> default_temp(SensorContext())
        35.0
    """
    from agentic_humanoids.perception.sensors.config import default_sensors_config

    return float(default_sensors_config().sensors["joint_encoders"].sim.get("nominal_temp_c", 35.0))


def odometry_data(xy: Any, yaw_rad: float) -> dict[str, Any]:
    """Odometry ``data``: pelvis xy displacement (m) and heading change (deg) since the first read in this context, in
    the start heading frame (x forward, y left at the first read).

    Example:
        >>> odometry_data([0.3, -0.4], math.radians(10))
        {'xy_m': [0.3, -0.4], 'distance_m': 0.5, 'yaw_deg': 10.0, 'frame': 'start (x forward, y left at the first read)'}
    """
    x, y = (round(float(v), 3) + 0.0 for v in xy)
    return {"xy_m": [x, y], "distance_m": round(math.hypot(x, y), 3), "yaw_deg": round(math.degrees(yaw_rad), 1) + 0.0,
            "frame": "start (x forward, y left at the first read)"}  # fmt: skip


def _odometry_reading(d: dict[str, Any], spec: SensorSpec, mode: str, notes: list[str], values: dict[str, Any] | None = None) -> SensorReading:
    return SensorReading(sensor="odometry", kind=spec.kind, device=spec.device, mode=mode, data=d, notes=notes,
                         values={"xy (m)": d["xy_m"], "distance (m)": d["distance_m"], "heading change (deg)": d["yaw_deg"], **(values or {})},
                         summary=f"moved {d['distance_m']} m (x {d['xy_m'][0]}, y {d['xy_m'][1]}), turned {d['yaw_deg']} deg since the first read")  # fmt: skip


@register("odometry", "sim")
def odometry(ctx: SensorContext, spec: SensorSpec) -> SensorReading:
    """The simulator's root pose relative to the first read in this context (ground truth of the twin)."""
    from agentic_humanoids.frames import quat_to_mat

    st = _state(ctx)
    r = quat_to_mat(st["root_quat"])
    yaw, xy = math.atan2(r[1, 0], r[0, 0]), np.asarray(st["root_pos"][:2], np.float64)
    if "odometry_start" not in ctx.cache:
        ctx.cache["odometry_start"] = (xy.copy(), yaw)
    xy0, yaw0 = ctx.cache["odometry_start"]
    c, s = math.cos(-yaw0), math.sin(-yaw0)
    d = xy - xy0
    rel = [c * d[0] - s * d[1], s * d[0] + c * d[1]]
    dyaw = math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0))
    return _odometry_reading(odometry_data(rel, dyaw), spec, "sim", ["simulator root pose (exact; the real robot integrates leg odometry)"])


@register("speaker", "sim")
def speaker(ctx: SensorContext, spec: SensorSpec, text: str = "") -> SensorReading:
    """Output only: the simulator has no speaker; the sentence is recorded in the reading (and the UI card)."""
    return SensorReading(sensor="speaker", kind=spec.kind, device=spec.device, mode="sim", summary=f"said: {text}"[:200],
                         data={"said": text}, values={"said": text}, notes=["simulator: no audio, text recorded only"])  # fmt: skip
