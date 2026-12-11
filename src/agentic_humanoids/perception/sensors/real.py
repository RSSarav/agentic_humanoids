"""REAL implementations of the G1 sensors: the same readings as ``sensors.sim``, from the robot.

Sources live in ``SensorContext.real`` (injected, so every reader is unit-tested without hardware):

* ``lowstate`` - ``() -> dict``: ``q``, ``dq``, ``tau``, ``temp_c`` (29 each, MuJoCo/SDK order), ``imu_quat`` (wxyz),
  ``imu_gyro`` (rad/s, pelvis frame), optionally ``battery`` (``soc_pct``, ``voltage_v``, ``current_a``). Build one
  from unitree_sdk2 ``rt/lowstate`` with :func:`unitree_lowstate_source` (needs ``unitree_sdk2py``; not run here);
* ``secondary_imu`` - ``() -> dict`` ``quat`` (wxyz), ``gyro`` (the torso IMU, ``rt/secondary_imu``); without it the
  torso orientation comes from the pelvis IMU + waist joint FK (noted);
* ``lidar`` - ``() -> (N, 3)`` points in robot_base, or ``() -> dict`` (``points_rb`` + ``points_per_s``, ``route``,
  ``pose_source``, ``notes``) from :func:`livox_lidar_source` (the head Livox MID-360's UDP point packets, parsed in
  pure Python by ``sensors.livox``; ``real_sensor_context(lidar=True)`` builds it);
* ``camera`` - ``() -> PerceptionFrame``: the live D435i stream of PC2 (:func:`rs_stream_source`, host in config) or a capture;
* ``hands`` - ``{"left": InspireHand, "right": InspireHand}`` (``real.gripper``; :func:`inspire_hands` builds them
  from ``configs/real/g1_real.yaml`` ``gripper:``). ``FORCE_ACT`` has the 6 finger actuators, no palm: palm is None.

A source that is not connected is a ``failed`` reading with ``SENSOR_NOT_CONNECTED`` (structured, never a crash).

Example (fake lowstate + fake Inspire hands, no hardware):
    >>> import numpy as np
    >>> from agentic_humanoids.real.gripper import DEFAULTS, FakeModbus, InspireHand
    >>> from agentic_humanoids.perception.sensors.registry import SensorContext, SensorSuite
    >>> ls = lambda: {"q": np.zeros(29), "dq": np.zeros(29), "tau": np.zeros(29), "temp_c": [40.0] * 29,
    ...               "imu_quat": [1.0, 0, 0, 0], "imu_gyro": [0.0, 0.0, 0.0]}
    >>> hands = {h: InspireHand(FakeModbus(), DEFAULTS) for h in ("left", "right")}
    >>> s = SensorSuite(SensorContext(mode="real", real={"lowstate": ls, "hands": hands}))
    >>> s.read("imu").data["stable"], s.read("joint_encoders").data["max_temp_c"]
    (True, 40.0)
    >>> s.read("hand_angles", hand="left").data["jaw_width"], s.read("hand_force").data["any_contact"]
    ({'left': 1.0}, False)
    >>> s.read("lidar").error_code
    'SENSOR_NOT_CONNECTED'
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.perception.sensors.config import SensorSpec
from agentic_humanoids.perception.sensors.registry import SensorContext, SensorReading, SensorUnavailable, register
from agentic_humanoids.perception.sensors.sim import (FINGERS, _force_reading, _hands, _imu_reading, _joints_reading,
                                                      _odometry_reading, force_data, imu_data, joints_data, odometry_data,
                                                      palms_base)  # fmt: skip

__all__ = ["unitree_lowstate_source", "unitree_secondary_imu_source", "capture_sources", "real_sensor_context", "rs_stream_source", "read_rs_stream",
           "inspire_hands", "INSPIRE_FINGER_ORDER", "SensorNotConnected", "livox_lidar_source", "lidar_points_rb"]

#: ``FORCE_ACT`` / ``ANGLE_ACT`` register order of real.gripper (little, ring, middle, index, thumb bend, thumb rotation)
INSPIRE_FINGER_ORDER = ("little", "ring", "middle", "index", "thumb", "thumb_rotation")


class SensorNotConnected(SensorUnavailable):
    """A real device whose transport is not wired up yet (e.g. the Livox LiDAR): a structured ``failed`` reading.

    Example:
        >>> SensorNotConnected("x").code
        'SENSOR_NOT_CONNECTED'
    """

    code = "SENSOR_NOT_CONNECTED"


def _src(ctx: SensorContext, key: str) -> Any:
    s = ctx.real.get(key)
    if s is None:
        raise SensorNotConnected(f"real {key!r} source not connected (SensorContext.real[{key!r}]; see real_sensor_context)")
    return s


def unitree_lowstate_source(iface: str, timeout_s: float = 0.5) -> Any:
    """``() -> dict`` over unitree_sdk2 ``rt/lowstate`` (``unitree_hg`` LowState_) on network interface ``iface``, read
    the way ``scripts/real/robot/capture_lowstate.py`` reads it (read-only subscriber, ``Read(timeout)`` per call,
    publishes nothing). Needs ``unitree_sdk2py`` + cyclonedds (the robot-side python); not run in this repo's tests.

    Example::

        src = unitree_lowstate_source("eth0"); src()["q"].shape      # (29,)
    """
    try:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    except ImportError as e:
        raise SensorNotConnected(f"unitree_sdk2py not installed here: {e}") from e
    ChannelFactoryInitialize(0, iface)
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init()

    def read() -> dict[str, Any]:
        m = sub.Read(timeout_s)
        if m is None:
            raise SensorNotConnected(f"no rt/lowstate within {timeout_s} s (robot on, network up, interface {iface!r}?)")
        ms = [m.motor_state[i] for i in range(29)]
        temp = [float(max(x.temperature)) if hasattr(x.temperature, "__len__") else float(x.temperature) for x in ms]
        return {"q": np.array([x.q for x in ms]), "dq": np.array([x.dq for x in ms]), "tau": np.array([x.tau_est for x in ms]),
                "temp_c": temp, "imu_quat": list(m.imu_state.quaternion), "imu_gyro": list(m.imu_state.gyroscope)}  # fmt: skip

    return read


def unitree_secondary_imu_source(iface: str, timeout_s: float = 0.5) -> Any:
    """``() -> {"quat", "gyro"}`` over ``rt/secondary_imu`` (torso IMU, ``unitree_hg`` IMUState_); call after
    :func:`unitree_lowstate_source` initialised the channel factory on ``iface``. Not run in this repo's tests.

    Example::

        unitree_secondary_imu_source("eth0")()["quat"]      # [w, x, y, z]
    """
    try:
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import IMUState_
    except ImportError as e:
        raise SensorNotConnected(f"unitree_sdk2py not installed here: {e}") from e
    sub = ChannelSubscriber("rt/secondary_imu", IMUState_)
    sub.Init()

    def read() -> dict[str, Any]:
        m = sub.Read(timeout_s)
        if m is None:
            raise SensorNotConnected(f"no rt/secondary_imu within {timeout_s} s")
        return {"quat": list(m.quaternion), "gyro": list(m.gyroscope)}

    return read


def read_rs_stream(sock_file: Any) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """``(header, rgb uint8 (H, W, 3), depth_m (H, W))`` of one frame of PC2's ``rs_stream_server.py``.

    Protocol: ``>I`` header length + JSON header (``width``, ``height``, ``fx``, ``fy``, ``cx``, ``cy``, ``dist``,
    ``depth_scale``), then per frame ``>II`` (jpeg_len, depth_png_len) + the colour JPEG (BGR-encoded by OpenCV, so
    decoded straight to RGB) + the aligned 16-bit depth PNG.

    Example (an in-memory stream):
        >>> import io, json, struct
        >>> from PIL import Image
        >>> j, p = io.BytesIO(), io.BytesIO()
        >>> Image.new("RGB", (4, 2), (255, 0, 0)).save(j, "JPEG"); Image.fromarray(np.full((2, 4), 1000, np.uint16)).save(p, "PNG")
        >>> h = json.dumps({"width": 4, "height": 2, "fx": 1, "fy": 1, "cx": 2, "cy": 1, "depth_scale": 0.001}).encode()
        >>> buf = struct.pack(">I", len(h)) + h + struct.pack(">II", len(j.getvalue()), len(p.getvalue())) + j.getvalue() + p.getvalue()
        >>> hdr, rgb, d = read_rs_stream(io.BytesIO(buf)); rgb.shape, float(d[0, 0]), hdr["depth_scale"]
        ((2, 4, 3), 1.0, 0.001)
    """
    import io
    import json
    import struct

    from PIL import Image

    def exact(n: int) -> bytes:
        b = sock_file.read(n)
        if b is None or len(b) < n:
            raise SensorNotConnected("rs_stream closed the connection mid-frame")
        return b

    (n,) = struct.unpack(">I", exact(4))
    hdr = json.loads(exact(n))
    jl, pl = struct.unpack(">II", exact(8))
    rgb = np.asarray(Image.open(io.BytesIO(exact(jl))).convert("RGB"), np.uint8)
    depth = np.asarray(Image.open(io.BytesIO(exact(pl))), np.float64) * float(hdr.get("depth_scale", 0.001))
    return hdr, rgb, depth


def rs_stream_source(host: str, port: int, timeout_s: float = 5.0, real: dict[str, Any] | None = None, cfg: Any = None) -> Any:
    """``() -> PerceptionFrame`` from PC2's D435i stream (:func:`read_rs_stream`; one fresh connection per read, read
    only). The pelvis / camera pose comes from ``real["lowstate"]`` when connected (``real.capture.frame_from_capture``),
    else the DreamControl stance with a level IMU (``frame.extra["pose_source"]`` says which).

    Example::

        rs_stream_source("192.168.123.164", 5005)().obs.rgb.shape      # (480, 640, 3)
    """
    import socket

    def read() -> Any:
        from agentic_humanoids.real.capture import Capture, dc_stance_q29, frame_from_capture
        from agentic_humanoids.real.config import load_real_config

        try:
            with socket.create_connection((host, int(port)), timeout=timeout_s) as s, s.makefile("rb") as f:
                hdr, rgb, depth = read_rs_stream(f)
        except OSError as e:
            raise SensorNotConnected(f"D435i stream {host}:{port} not reachable ({e}); is rs_stream_server.py running on PC2?") from e
        K = np.array([[hdr["fx"], 0, hdr["cx"]], [0, hdr["fy"], hdr["cy"]], [0, 0, 1.0]])
        ls_src = (real or {}).get("lowstate")
        ls = ls_src() if ls_src is not None else None
        q = np.asarray(ls["q"], float) if ls else dc_stance_q29()
        quat = np.asarray(ls["imu_quat"], float) if ls else np.array([1.0, 0, 0, 0])
        frame = frame_from_capture(Capture(rgb=rgb, depth_m=depth, K=K, q29=q, imu_quat_wxyz=quat), cfg or load_real_config())
        frame.extra["pose_source"] = "rt/lowstate" if ls else "assumed DreamControl stance, level IMU (lowstate not connected)"
        return frame

    return read


def capture_sources(cap: Any, cfg: Any = None) -> dict[str, Any]:
    """Real sources from one robot capture (``real.capture.Capture``: ``robot_capture.sh`` rgbd.npz + lowstate.npz),
    the transport the real planner already uses: ``lowstate`` (q, dq when captured, pelvis IMU) and ``camera``
    (``real.capture.frame_from_capture``). Torques / temperatures are not in a capture (None, said in the reading).

    Example:
        >>> from agentic_humanoids.real.capture import synthetic_capture
        >>> src = capture_sources(synthetic_capture()); sorted(src), src["lowstate"]()["q"].shape
        (['camera', 'lowstate'], (29,))
    """
    from agentic_humanoids.real.capture import frame_from_capture
    from agentic_humanoids.real.config import load_real_config

    rc = cfg or load_real_config()
    dq = cap.meta.get("dq")

    def lowstate() -> dict[str, Any]:
        return {"q": np.asarray(cap.q29, np.float64), "dq": None if dq is None else np.asarray(dq, np.float64), "tau": None,
                "temp_c": None, "imu_quat": list(cap.imu_quat_wxyz), "imu_gyro": None}  # fmt: skip

    return {"lowstate": lowstate, "camera": lambda: frame_from_capture(cap, rc)}


def lidar_points_rb(pts_sensor: Any, real_cfg: dict[str, Any], state: dict[str, Any] | None) -> tuple[np.ndarray, str]:
    """LiDAR-frame points -> ``robot_base`` with the ``lidar.real`` mount, the robot's own body removed. ``state``:
    ``{"q", "imu_quat" | "imu_rpy"}`` measured (lowstate); None = the DreamControl stance, level IMU (said in the
    returned pose source).

    Example (zero joints, level; sensor-frame +z points down on the upside-down, 2.3 deg pitched mount):
        >>> c = {"mount_xyz_m": [0.0003, 0.0, 0.4162], "mount_rpy_rad": [3.141593, 0.0401, 0.0]}
        >>> p, how = lidar_points_rb([[2.0, 0.0, 1.25]], c, {"q": np.zeros(29), "imu_rpy": [0, 0, 0]})
        >>> [round(float(v), 2) + 0.0 for v in p[0]], how
        ([1.94, 0.0, -0.08], 'rt/lowstate')
    """
    from agentic_humanoids.perception.sensors.lidar import drop_self, sensor_to_base, torso_pose_rb

    if state:
        if state.get("imu_rpy") is not None:
            roll, pitch = float(state["imu_rpy"][0]), float(state["imu_rpy"][1])
        else:  # ZYX roll / pitch of the pelvis IMU quaternion (wxyz)
            m = _quat_mat(state.get("imu_quat", state.get("imu_quat_wxyz")))
            roll, pitch = float(np.arctan2(m[2, 1], m[2, 2])), float(-np.arcsin(np.clip(m[2, 0], -1.0, 1.0)))
        q, how = np.asarray(state["q"], np.float64), "rt/lowstate"
    else:
        from agentic_humanoids.real.capture import dc_stance_q29

        q, roll, pitch, how = dc_stance_q29(), 0.0, 0.0, "assumed DreamControl stance, level IMU (lowstate not connected)"
    pos, rot = torso_pose_rb(q, roll, pitch)
    pts = sensor_to_base(pts_sensor, pos, rot, real_cfg.get("mount_xyz_m", [0.0, 0.0, 0.4]), real_cfg.get("mount_rpy_rad", [0.0, 0.0, 0.0]))
    box = real_cfg.get("self_box_m")
    return (drop_self(pts, box) if box else pts), how


def livox_lidar_source(real_cfg: dict[str, Any] | None = None, hosts: dict[str, str] | None = None, lowstate: Any = None,
                       capture: Any = None) -> Any:  # fmt: skip
    """``() -> dict`` for ``SensorContext.real["lidar"]``: one :class:`~agentic_humanoids.perception.sensors.livox.LivoxSource`
    capture (``library/sensors.yaml`` ``lidar.real``; hosts from ``configs/real/hosts.env``), into ``robot_base`` by
    :func:`lidar_points_rb` with the ``lowstate`` source's joints + IMU at that moment. ``capture``: an injected
    ``() -> LidarCapture`` (tests). Receive-only toward the LiDAR.

    Example (injected capture: a wall 1.5 m ahead):
        >>> from agentic_humanoids.perception.sensors.livox import LidarCapture
        >>> wall = np.c_[np.full(50, 1.5), np.linspace(-0.2, 0.2, 50), np.full(50, 0.6)]
        >>> cap = lambda: LidarCapture(wall, 1, 0.5, "local")
        >>> d = livox_lidar_source({"mount_xyz_m": [0, 0, 0], "mount_rpy_rad": [0, 0, 0]}, capture=cap)()
        >>> d["points_rb"].shape, d["points_per_s"], d["route"]
        ((50, 3), 100.0, 'local')
    """
    from agentic_humanoids.perception.sensors.livox import LivoxSource, LivoxUnavailable

    if real_cfg is None:
        from agentic_humanoids.perception.sensors.config import default_sensors_config

        real_cfg = dict(default_sensors_config().sensors["lidar"].real)
    if capture is None:
        if hosts is None:
            from agentic_humanoids.real.config import load_hosts

            hosts = load_hosts()
        capture = LivoxSource(real_cfg, hosts)

    def read() -> dict[str, Any]:
        try:
            cap = capture()
        except LivoxUnavailable as e:
            raise SensorNotConnected(str(e)) from e
        state = lowstate() if lowstate is not None else None
        pts, how = lidar_points_rb(cap.points, real_cfg, state)
        return {"points_rb": pts, "points_per_s": cap.points_per_s, "packets": cap.packets, "route": cap.route,
                "window_s": cap.window_s, "pose_source": how, "notes": list(cap.notes)}  # fmt: skip

    return read


def real_sensor_context(capture: Any = None, *, iface: str | None = None, hands: Any = None, cfg: Any = None,
                        extra: dict[str, Any] | None = None, camera_stream: bool = True, lidar: bool = False) -> SensorContext:  # fmt: skip
    """A ``mode="real"`` context: a capture's lowstate + camera (no capture: the live D435i stream,
    :func:`rs_stream_source`, unless ``camera_stream=False``), live DDS (``iface``: rt/lowstate + rt/secondary_imu,
    replacing the capture's lowstate), the Inspire hands (``hands=True``: :func:`inspire_hands`, or a dict of
    ``InspireHand``), the head LiDAR (``lidar=True``: :func:`livox_lidar_source`), plus ``extra`` sources. Modbus
    sockets open, and LiDAR packets are received, only on a read.

    Example:
        >>> from agentic_humanoids.real.capture import synthetic_capture
        >>> sorted(real_sensor_context(synthetic_capture()).real)
        ['camera', 'lowstate']
    """
    real: dict[str, Any] = {}
    if capture is not None:
        real |= capture_sources(capture, cfg)
    elif camera_stream:  # live D435i from PC2's rs_stream_server (library/sensors.yaml camera.real)
        from agentic_humanoids.perception.sensors.config import default_sensors_config

        cr = default_sensors_config().sensors["camera"].real
        real["camera"] = rs_stream_source(cr["host"], int(cr["port"]), float(cr.get("timeout_s", 5.0)), real, cfg)
    if iface:
        real["lowstate"] = unitree_lowstate_source(iface)
        real["secondary_imu"] = unitree_secondary_imu_source(iface)
    if hands is True:
        real["hands"] = inspire_hands()
    elif hands:
        real["hands"] = hands
    if lidar:  # the head Livox MID-360 (receive-only UDP, sensors.livox), posed with the lowstate source when there is one
        real["lidar"] = livox_lidar_source(lowstate=real.get("lowstate"))
    return SensorContext(mode="real", real=real | dict(extra or {}))



def inspire_hands(real_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """``{"left", "right"} -> real.gripper.InspireHand`` over Modbus TCP, hosts from ``configs/real/g1_real.yaml``
    ``gripper:`` (or ``real.gripper.DEFAULTS``). Opens no socket until a read.

    Example:
        >>> sorted(inspire_hands())
        ['left', 'right']
    """
    from agentic_humanoids.real.gripper import DEFAULTS, InspireHand, ModbusTCP

    cfg = {**DEFAULTS, **(real_cfg or {})}
    return {h: InspireHand(ModbusTCP(c["ip"], int(c.get("port", 6000)), int(c.get("unit", 1))), cfg) for h, c in cfg["hands"].items()}


def _quat_mat(q: Any) -> np.ndarray:
    from agentic_humanoids.frames import quat_to_mat

    return quat_to_mat(np.asarray(q, np.float64))


@register("imu", "real")
def imu(ctx: SensorContext, spec: SensorSpec) -> SensorReading:
    """Pelvis IMU (``rt/lowstate``) + torso IMU (``rt/secondary_imu``, else pelvis + waist FK)."""
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies

    ls = _src(ctx, "lowstate")()
    rp = _quat_mat(ls["imu_quat"])
    notes: list[str] = []
    sec = ctx.real.get("secondary_imu")
    if sec is not None:
        rt = _quat_mat(sec()["quat"])
    else:
        _, rot = fk_bodies(np.asarray(ls["q"], np.float64), np.zeros(3), np.asarray(ls["imu_quat"], np.float64))
        rt = rot[0, BODY_NAMES.index("torso_link")]
        notes.append("torso orientation from the pelvis IMU + waist joints (rt/secondary_imu not connected)")
    gyro = None if ls.get("imu_gyro") is None else np.asarray(ls["imu_gyro"], np.float64)
    return _imu_reading(imu_data(rp, rt, gyro, spec.thresholds), spec, "real", notes)


@register("joint_encoders", "real")
def joint_encoders(ctx: SensorContext, spec: SensorSpec) -> SensorReading:
    """29 motors from ``rt/lowstate``; palms by the adapter FK at the configured pelvis height."""
    ls = _src(ctx, "lowstate")()
    st = {"q": np.asarray(ls["q"], np.float64), "root_quat": np.asarray(ls["imu_quat"], np.float64),
          "root_pos": np.array([0.0, 0.0, float(spec.real.get("pelvis_z_m", 0.793))])}  # fmt: skip
    d = joints_data(st["q"], None if ls.get("dq") is None else np.asarray(ls["dq"]), None if ls.get("tau") is None else np.asarray(ls["tau"]),
                    None if ls.get("temp_c") is None else list(ls["temp_c"]), palms_base(st), spec.thresholds)  # fmt: skip
    notes = [f"palm z assumes pelvis height {st['root_pos'][2]} m"]
    notes += [f"{k} not in this source (e.g. a capture)" for k in ("dq", "tau", "temp_c") if ls.get(k) is None]
    return _joints_reading(d, spec, "real", [], notes)


@register("battery", "real")
def battery(ctx: SensorContext, spec: SensorSpec) -> SensorReading:
    """Battery from the lowstate source's ``battery`` block (BMS) and the hottest motor."""
    ls = _src(ctx, "lowstate")()
    b = ls.get("battery")
    if b is None:
        raise SensorNotConnected("the lowstate source has no battery block (BMS not subscribed)")
    d = {k: (None if b.get(k) is None else float(b[k])) for k in ("soc_pct", "voltage_v", "current_a")}
    d["max_motor_temp_c"] = None if ls.get("temp_c") is None else float(max(ls["temp_c"]))
    d["low"] = d["soc_pct"] is not None and d["soc_pct"] < spec.thresholds.get("low_soc_pct", 20.0)
    return SensorReading(sensor="battery", kind=spec.kind, device=spec.device, mode="real", data=d, values=dict(d),
                         summary=f"battery {d['soc_pct']}%, {d['voltage_v']} V, hottest motor {d['max_motor_temp_c']} C")  # fmt: skip


@register("hand_force", "real")
def hand_force(ctx: SensorContext, spec: SensorSpec, hand: str | None = None) -> SensorReading:
    """Inspire ``FORCE_ACT`` per finger (real.gripper ``InspireHand.forces``), counts / ``counts_per_n`` = N."""
    hands = _src(ctx, "hands")
    k = float(spec.real.get("counts_per_n", 100.0))
    per: dict[str, dict[str, float | None]] = {}
    for h in _hands(hand):
        raw = dict(zip(INSPIRE_FINGER_ORDER, hands[h].forces()))
        per[h] = {**{f: round(raw[f] / k, 2) for f in FINGERS}, "palm": None}
    return _force_reading(force_data(per, spec.thresholds.get("contact_n", 1.0)), spec, "real",
                          ["FORCE_ACT has no palm channel (palm None); counts_per_n not measured on our hands"], [])  # fmt: skip


@register("hand_angles", "real")
def hand_angles(ctx: SensorContext, spec: SensorSpec, hand: str | None = None) -> SensorReading:
    """Inspire ``ANGLE_ACT`` per finger as closing 0..1 (1000 = open), jaw width by ``real.gripper.width_of``."""
    from agentic_humanoids.real.gripper import width_of

    hands = _src(ctx, "hands")
    per, width = {}, {}
    for h in _hands(hand):
        a = hands[h].angles()
        raw = dict(zip(INSPIRE_FINGER_ORDER, a))
        per[h] = {f: round(1.0 - raw[f] / 1000.0, 3) for f in FINGERS}
        width[h] = round(float(width_of(a, hands[h].cfg)), 3)
    d = {"closing": per, "jaw_width": width, "holding": None}
    return SensorReading(sensor="hand_angles", kind=spec.kind, device=spec.device, mode="real", data=d,
                         values={"closing": per, "jaw_width": width},
                         summary="; ".join(f"{h}: width {w}" for h, w in width.items()))  # fmt: skip


@register("lidar", "real")
def lidar(ctx: SensorContext, spec: SensorSpec) -> SensorReading:
    """Livox MID-360 points (robot_base) from the source (:func:`livox_lidar_source` or injected): the twin's sector
    summary + the walk corridor ahead (``lidar.corridor_ahead``), floor height and points per second."""
    from agentic_humanoids.perception.sensors.lidar import corridor_ahead, corridor_text, floor_height, summarise_points, topdown_plot

    if ctx.real.get("lidar") is None:
        raise SensorNotConnected(f"Livox MID-360 ({spec.real.get('host')}) not connected: build the context with "
                                 "real_sensor_context(lidar=True) or inject SensorContext.real['lidar']")
    raw = ctx.real["lidar"]()
    meta: dict[str, Any] = raw if isinstance(raw, dict) else {}
    pts = np.asarray(meta.get("points_rb", raw), np.float64).reshape(-1, 3)
    th = spec.thresholds
    gz = th.get("ground_z_m", 0.03)
    s = summarise_points(pts, sectors=spec.sectors, ground_z=gz, near_m=th.get("near_m", 0.35), max_range=float(th.get("max_range_m", 5.0)))
    corr = corridor_ahead(pts, dict(spec.real.get("corridor") or {}))
    fz = floor_height(pts, float(spec.real.get("floor_band_m", 0.15)))
    rate = meta.get("points_per_s")
    notes = list(meta.get("notes") or [])
    if meta.get("pose_source", "rt/lowstate") != "rt/lowstate":
        notes.append(f"pose: {meta['pose_source']}")
    tol = float(spec.real.get("floor_tol_m", 0.05))
    if fz is None or abs(fz) > tol:
        notes.append(f"floor z {fz} m (expected about 0 within {tol:g} m): check the mount in library/sensors.yaml lidar.real")
    s |= {"corridor": corr, "floor_z_m": fz, "points_per_s": rate, "route": meta.get("route"), "pose_source": meta.get("pose_source")}
    n = s["nearest"]
    img = topdown_plot(pts, px=int(spec.plot.get("px", 320)), range_m=float(spec.plot.get("range_m", 3.0)), ground_z=gz)
    near = "no obstacle in range" if n is None else f"nearest obstacle {n['distance_m']} m at {n['direction_deg']} deg"
    return SensorReading(sensor="lidar", kind=spec.kind, device=spec.device, mode="real", data=s, images={"topdown": img},
                         summary=f"{near}; {corridor_text(corr, fz, rate)}", notes=notes,
                         values={"nearest": n, "front_clear": s["front_clear"], "points": s["n_points"], "points_per_s": rate,
                                 "floor_z_m": fz, "nearest_surface_ahead_m": corr["nearest_surface_ahead_m"],
                                 "table_edge_ahead_m": corr["table_edge_ahead_m"], "table_top_z_m": corr["table_top_z_m"],
                                 "corridor_obstacles": corr["obstacles"], "route": meta.get("route")})  # fmt: skip


@register("camera", "real")
def camera(ctx: SensorContext, spec: SensorSpec) -> SensorReading:
    """D435i frame from the injected source (same summary as the sim camera)."""
    from agentic_humanoids.perception.sensors import sim

    frame = _src(ctx, "camera")()
    holder = SensorContext(mode="real", perceiver=type("P", (), {"fresh_frame": staticmethod(lambda: frame)})())
    return sim.camera(holder, spec).model_copy(update={"mode": "real"})


@register("odometry", "real")
def odometry(ctx: SensorContext, spec: SensorSpec) -> SensorReading:
    """Leg odometry (``real.leg_odometry.LegOdometry``: lowstate joints + pelvis IMU, stance-foot anchoring), kept in the
    context so successive reads integrate; displacement since the first read."""
    from agentic_humanoids.real.leg_odometry import LegOdometry

    ls = _src(ctx, "lowstate")()
    odo = ctx.cache.setdefault("odometry", LegOdometry(float(spec.real.get("switch_margin_m", 0.01))))
    xy = odo.update(np.asarray(ls["q"], np.float64), np.asarray(ls["imu_quat"], np.float64))
    notes = ["leg odometry from joint angles + IMU: drifts with every step; reset when the context is new"]
    return _odometry_reading(odometry_data(xy, odo.yaw), spec, "real", notes, {"stance foot": odo.stance, "foot switches": odo.switches})


@register("speaker", "real")
def speaker(ctx: SensorContext, spec: SensorSpec, text: str = "") -> SensorReading:
    """Say ``text`` through the injected ``speaker(text)`` (unitree_sdk2 audio client on the robot)."""
    _src(ctx, "speaker")(text)
    return SensorReading(sensor="speaker", kind=spec.kind, device=spec.device, mode="real", summary=f"said: {text}"[:200],
                         data={"said": text}, values={"said": text})  # fmt: skip


