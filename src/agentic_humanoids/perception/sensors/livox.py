"""Livox MID-360 point packets over UDP, in pure Python + numpy (no Livox SDK build), receive-only.

Protocol (Livox SDK2 ``include/livox_lidar_def.h``, ``#pragma pack(1)``, little-endian): every point packet is a 36-byte
``LivoxLidarEthernetPacket`` header (``version u8, length u16, time_interval u16 (0.1 us), dot_num u16, udp_cnt u16,
frame_cnt u8, data_type u8, time_type u8, rsvd[12], crc32 u32, timestamp u64 (ns)``) followed by ``dot_num`` points of
``data_type``: 1 = Cartesian high (``int32 x, y, z`` mm + reflectivity + tag, 14 B), 2 = Cartesian low (``int16`` cm,
8 B), 3 = spherical (``uint32 depth`` mm, ``uint16 theta, phi`` 0.01 deg, 10 B), 0 = IMU (``float gyro xyz`` rad/s,
``acc xyz`` g). The MID-360 sends points to UDP port 56301 of the host IP configured in it (IMU 56401, push 56201;
Livox SDK2 ``mid360_config.json``), about 200 000 points/s at 10 Hz in 96-point packets.

Routes (``library/sensors.yaml`` ``lidar.real``):

* ``local`` - :func:`capture_local`: bind the port on THIS computer (packets arrive here when the LiDAR's host IP is
  this computer, or with multicast);
* ``pc2`` - :func:`capture_ssh`: run ``livox_dump.py`` (stdlib only, streamed over ssh stdin) on the host the LiDAR
  sends to (``AH_ROBOT_PC2`` of ``configs/real/hosts.env``) and parse its bytes here;
* ``auto`` - :class:`LivoxSource`: ``local`` then ``pc2``; the first that returns points is kept.

Nothing is ever SENT to the LiDAR (no Livox control commands): its IP, host and mode are never changed.

Example (a synthetic packet, parsed back):
    >>> import numpy as np
    >>> pkt = make_packet(np.array([[1.0, -0.5, 0.25], [0.0, 0.0, 0.0]]), data_type=1)
    >>> p = parse_packet(pkt); p.data_type, p.points.tolist(), len(pkt)
    (1, [[1.0, -0.5, 0.25], [0.0, 0.0, 0.0]], 64)
    >>> points_from_packets([pkt]).tolist()          # the all-zero (no return) point is dropped
    [[1.0, -0.5, 0.25]]
"""

from __future__ import annotations

import io
import json
import socket
import struct
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["HEADER", "LivoxPacket", "parse_packet", "parse_imu", "make_packet", "points_from_packets", "read_dump",
           "capture_local", "capture_ssh", "LidarCapture", "LivoxSource", "LivoxUnavailable", "DUMP_SCRIPT"]  # fmt: skip

#: the 36-byte point-packet header
HEADER = struct.Struct("<BHHHHBBB12sIQ")
_REC = struct.Struct("<dH")
_PT = {
    1: (np.dtype([("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("refl", "u1"), ("tag", "u1")]), 0.001),
    2: (np.dtype([("x", "<i2"), ("y", "<i2"), ("z", "<i2"), ("refl", "u1"), ("tag", "u1")]), 0.01),
    3: (np.dtype([("depth", "<u4"), ("theta", "<u2"), ("phi", "<u2"), ("refl", "u1"), ("tag", "u1")]), 0.001),
}
_IMU = struct.Struct("<6f")
#: the stdlib-only receiver sent over ssh (``capture_ssh``)
DUMP_SCRIPT = Path(__file__).with_name("livox_dump.py")


class LivoxUnavailable(RuntimeError):
    """No point packet could be received on a route (port busy, nothing arrives, ssh failed); the message says why.

    Example:
        >>> str(LivoxUnavailable("no packets"))
        'no packets'
    """


@dataclass
class LivoxPacket:
    """One parsed point packet: header fields, ``points`` (N, 3) metres in the LiDAR frame, ``refl`` and ``tag`` (N,).

    Example: see the module docstring.
    """

    version: int
    dot_num: int
    udp_cnt: int
    frame_cnt: int
    data_type: int
    time_type: int
    timestamp_ns: int
    points: np.ndarray
    refl: np.ndarray
    tag: np.ndarray


def parse_packet(buf: bytes) -> LivoxPacket | None:
    """A point packet (data types 1 / 2 / 3), or None for IMU, unknown or truncated packets.

    Example:
        >>> parse_packet(b"short") is None, parse_packet(make_packet(np.zeros((0, 3)), data_type=0)) is None
        (True, True)
        >>> parse_packet(make_packet(np.array([[2.0, 0.0, 0.0]]), data_type=3)).points.round(3).tolist()
        [[2.0, 0.0, 0.0]]
    """
    if len(buf) < HEADER.size:
        return None
    ver, _len, _ti, dots, cnt, frame, dtype, ttype, _r, _crc, ts = HEADER.unpack_from(buf)
    if dtype not in _PT:
        return None
    dt, scale = _PT[dtype]
    n = min(dots, (len(buf) - HEADER.size) // dt.itemsize)
    a = np.frombuffer(buf, dt, count=n, offset=HEADER.size)
    if dtype == 3:
        d = a["depth"].astype(np.float64) * scale
        th, ph = np.radians(a["theta"] * 0.01), np.radians(a["phi"] * 0.01)
        pts = np.stack([d * np.sin(th) * np.cos(ph), d * np.sin(th) * np.sin(ph), d * np.cos(th)], -1)
    else:
        pts = np.stack([a["x"], a["y"], a["z"]], -1).astype(np.float64) * scale
    return LivoxPacket(ver, dots, cnt, frame, dtype, ttype, ts, pts, a["refl"].copy(), a["tag"].copy())


def parse_imu(buf: bytes) -> dict[str, list[float]] | None:
    """``{"gyro" rad/s, "acc_g"}`` of an IMU packet (data type 0), else None.

    Example:
        >>> parse_imu(make_packet(np.zeros((0, 3)), data_type=0, imu=(0.0, 0.0, 0.1, 0.0, 0.0, -1.0)))["acc_g"]
        [0.0, 0.0, -1.0]
    """
    if len(buf) < HEADER.size + _IMU.size or HEADER.unpack_from(buf)[6] != 0:
        return None
    v = [round(float(x), 6) for x in _IMU.unpack_from(buf, HEADER.size)]
    return {"gyro": v[:3], "acc_g": v[3:]}


def make_packet(points_m: Any, data_type: int = 1, *, tag: int = 0, udp_cnt: int = 0, timestamp_ns: int = 0,
                imu: tuple[float, ...] | None = None) -> bytes:  # fmt: skip
    """Encode points (N, 3) metres as a MID-360 packet (tests, fixtures); ``data_type=0`` encodes ``imu`` instead.

    Example:
        >>> len(make_packet(np.zeros((96, 3))))       # a full MID-360 Cartesian-high packet
        1380
    """
    p = np.asarray(points_m, np.float64).reshape(-1, 3)
    if data_type == 0:
        body = _IMU.pack(*(imu or (0.0,) * 6))
        n = 1
    else:
        dt, scale = _PT[data_type]
        a = np.zeros(len(p), dt)
        if data_type == 3:
            d = np.linalg.norm(p, axis=1)
            th = np.degrees(np.arccos(np.divide(p[:, 2], d, out=np.ones_like(d), where=d > 0)))
            ph = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360.0
            a["depth"], a["theta"], a["phi"] = np.round(d / scale), np.round(th * 100), np.round(ph * 100)
        else:
            a["x"], a["y"], a["z"] = (np.round(p[:, i] / scale) for i in range(3))
        a["tag"] = tag
        body, n = a.tobytes(), len(p)
    return HEADER.pack(0, HEADER.size + len(body), 0, n, udp_cnt, 0, data_type, 0, b"\0" * 12, 0, timestamp_ns) + body


def points_from_packets(packets: list[bytes], drop_noise: bool = True) -> np.ndarray:
    """All points (N, 3) of the point packets, without no-return (all-zero) points and, with ``drop_noise``, without
    points whose tag says "high-confidence noise" (tag bits 0-1 == 01, Livox point tag).

    Example:
        >>> pk = [make_packet(np.array([[1.0, 0, 0]])), make_packet(np.array([[2.0, 0, 0]]), tag=1)]
        >>> len(points_from_packets(pk)), len(points_from_packets(pk, drop_noise=False))
        (1, 2)
    """
    out = []
    for b in packets:
        p = parse_packet(b)
        if p is None:
            continue
        keep = np.any(p.points != 0.0, axis=1)
        if drop_noise:
            keep &= (p.tag & 0x03) != 0x01
        out.append(p.points[keep])
    return np.concatenate(out) if out else np.zeros((0, 3))


def read_dump(stream: Any) -> list[tuple[float, bytes]]:
    """``[(arrival time s, packet bytes)]`` from ``livox_dump.py``'s stdout.

    Example:
        >>> b = struct.pack("<dH", 1.5, 3) + b"abc"
        >>> read_dump(io.BytesIO(b))
        [(1.5, b'abc')]
    """
    out = []
    while True:
        h = stream.read(_REC.size)
        if len(h) < _REC.size:
            return out
        t, n = _REC.unpack(h)
        b = stream.read(n)
        if len(b) < n:
            return out
        out.append((t, b))


def capture_local(port: int, window_s: float, src_ip: str = "", *, bind_ip: str = "0.0.0.0", multicast: str = "",
                  reuse_port: bool = False, max_packets: int = 20000) -> list[tuple[float, bytes]]:  # fmt: skip
    """Receive point packets on this computer for ``window_s`` (receive only). Raises :class:`LivoxUnavailable` when the
    port is owned by another program (``reuse_port`` would make Linux split the packets with it: off by default).

    Example (nothing sends: an empty list after the window)::

        capture_local(56301, 0.2)      # []
    """
    import select

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if reuse_port and hasattr(socket, "SO_REUSEPORT"):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
        try:
            s.bind((bind_ip, int(port)))
        except OSError as e:
            raise LivoxUnavailable(f"UDP port {port} on this computer is owned by another program ({e})") from e
        if multicast:
            s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, socket.inet_aton(multicast) + socket.inet_aton("0.0.0.0"))
        out: list[tuple[float, bytes]] = []
        end = time.monotonic() + window_s
        while len(out) < max_packets:
            left = end - time.monotonic()
            if left <= 0 or not select.select([s], [], [], left)[0]:
                break
            b, addr = s.recvfrom(65535)
            if not src_ip or addr[0] == src_ip:
                out.append((time.time(), b))
        return out
    finally:
        s.close()


def capture_ssh(login: str, port: int, window_s: float, src_ip: str = "", *, python: str = "python3", multicast: str = "",
                reuse_port: bool = False, max_packets: int = 20000, connect_timeout_s: float = 5.0) -> list[tuple[float, bytes]]:  # fmt: skip
    """Receive on the host ``login`` (``user@address``; the host the LiDAR sends to) with ``livox_dump.py`` streamed over
    ssh stdin (nothing installed there), parse here. Raises :class:`LivoxUnavailable` with the remote status.

    Example::

        capture_ssh("unitree@192.168.123.164", 56301, 0.5, "192.168.123.120")      # [(t, packet bytes), ...]
    """
    args = ["--port", str(int(port)), "--secs", str(window_s), "--max-packets", str(max_packets)]
    args += ["--src", src_ip] if src_ip else []
    args += ["--multicast", multicast] if multicast else []
    args += ["--reuse-port"] if reuse_port else []
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={int(connect_timeout_s)}", login, python, "-", *args]
    try:
        r = subprocess.run(cmd, input=DUMP_SCRIPT.read_bytes(), capture_output=True, timeout=window_s + connect_timeout_s + 10)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise LivoxUnavailable(f"ssh {login}: {e}") from e
    status: dict[str, Any] = {}
    for line in r.stderr.decode(errors="replace").splitlines():
        if line.startswith("{"):
            status = json.loads(line)
    if r.returncode != 0 or not status.get("ok"):
        err = status.get("error") or r.stderr.decode(errors="replace").strip()[-300:]
        raise LivoxUnavailable(f"livox_dump on {login} port {port}: {err} (exit {r.returncode})")
    return read_dump(io.BytesIO(r.stdout))


@dataclass
class LidarCapture:
    """One capture: ``points`` (N, 3) metres in the LiDAR frame, how many packets / points per second, the route.

    Example:
        >>> LidarCapture(np.zeros((5, 3)), 1, 0.5, "local").points_per_s
        10.0
    """

    points: np.ndarray
    packets: int
    window_s: float
    route: str
    imu: dict[str, list[float]] | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def points_per_s(self) -> float:
        """Points received per second of the window.

        Example: see the class docstring.
        """
        return round(len(self.points) / self.window_s, 1) if self.window_s > 0 else 0.0


class LivoxSource:
    """``() -> LidarCapture``: the routes of the module docstring from the ``lidar.real`` config block (``host``,
    ``receive_on`` local | pc2 | auto, ``point_port``, ``window_s``, ``multicast``, ``reuse_port``, ``drop_noise``,
    ``max_packets``) and the hosts.env values (``AH_ROBOT_PC2``). ``auto`` remembers the first route that got points.

    Example (an injected route instead of the network):
        >>> pk = [(0.0, make_packet(np.array([[1.0, 0, 0]] * 96)))] * 10
        >>> src = LivoxSource({"receive_on": "local", "window_s": 0.5}, routes={"local": lambda: pk})
        >>> c = src(); c.points.shape, c.points_per_s, c.route
        ((960, 3), 1920.0, 'local')
    """

    def __init__(self, real_cfg: dict[str, Any], hosts: dict[str, str] | None = None, routes: dict[str, Any] | None = None) -> None:
        self.cfg, self.hosts = dict(real_cfg), dict(hosts or {})
        c, w = self.cfg, float(self.cfg.get("window_s", 0.5))
        kw = {"multicast": c.get("multicast") or "", "reuse_port": bool(c.get("reuse_port", False)),
              "max_packets": int(c.get("max_packets", 20000))}  # fmt: skip
        port, src = int(c.get("point_port", 56301)), str(c.get("host") or "")
        pc2 = self.hosts.get("AH_ROBOT_PC2") or ""
        self.routes: dict[str, Any] = routes or {
            "local": lambda: capture_local(port, w, src, **kw),
            "pc2": (lambda: capture_ssh(pc2, port, w, src, **kw)) if pc2 else None,
        }
        self.window_s = w
        self.chosen: str | None = None

    def order(self) -> list[str]:
        """Routes to try, in order.

        Example:
            >>> LivoxSource({"receive_on": "auto"}, {"AH_ROBOT_PC2": "u@h"}).order()
            ['local', 'pc2']
        """
        mode = str(self.cfg.get("receive_on", "auto"))
        if mode != "auto":
            return [mode]
        return [self.chosen] if self.chosen else [r for r in ("local", "pc2") if self.routes.get(r)]

    def __call__(self) -> LidarCapture:
        """One capture (class docstring); :class:`LivoxUnavailable` with every route's reason when none got points."""
        why: list[str] = []
        for r in self.order():
            fn = self.routes.get(r)
            if fn is None:
                why.append(f"{r}: not configured (AH_ROBOT_PC2 unset in configs/real/hosts.env)")
                continue
            try:
                recs = fn()
            except LivoxUnavailable as e:
                why.append(f"{r}: {e}")
                continue
            pkts = [b for _, b in recs]
            pts = points_from_packets(pkts, bool(self.cfg.get("drop_noise", True)))
            if not len(pts):
                why.append(f"{r}: {len(pkts)} packet(s), no points in {self.window_s:g} s")
                continue
            imu = next((x for x in map(parse_imu, pkts) if x), None)
            self.chosen = r
            return LidarCapture(pts, len(pkts), self.window_s, r, imu)
        raise LivoxUnavailable("no LiDAR points: " + "; ".join(why))
