"""Inspire dexterous hands (Ethernet, Modbus TCP) driven like a parallel-jaw gripper: one ``width`` in [0, 1].

Standard library only, so the robot runs this file as is (``g1_task.sh setup`` copies it to ``ah_tools/`` with a
``gripper.json`` exported from ``configs/real/g1_real.yaml`` ``gripper:``). Measured on the G1 (2026-12-08, read-only):
two hands at 192.168.123.210 and 192.168.123.211, Modbus TCP port 6000, unit 1; ``HAND_ID`` (1000) = 1, finger
angles ``ANGLE_ACT`` (1546) about 1000 = open. Registers per hand (6 values each, finger order little, ring, middle,
index, thumb bend, thumb rotation; angles 0 = closed, 1000 = open): ``ANGLE_SET`` 1486, ``FORCE_SET`` 1498,
``SPEED_SET`` 1522, ``ANGLE_ACT`` 1546, ``FORCE_ACT`` 1582.

Parallel jaw: :func:`jaw_angles` interpolates every finger between its ``closed`` and ``open`` preset, so
``width = 0`` pinches (thumb against index + middle; ring and little stay out of the way) and ``width = 1`` opens.
``FORCE_SET`` limits the grip force: a close stops when the fingers meet the object.

Example (fake transport, no hardware):
    >>> hand = InspireHand(FakeModbus(), DEFAULTS)
    >>> hand.set_width(0.5)
    [500, 500, 500, 500, 600, 0]
    >>> hand.width(), hand.wait(0.5)[0]
    (0.5, 0.5)

CLI (on the robot; you run it, it moves the fingers):
    python3 gripper.py status --hand both --config gripper.json
    python3 gripper.py close --hand right        # also: open, width 0.4
Sample output:
    right 192.168.123.211: set width 0.00 -> angles [0, 0, 0, 0, 200, 0]; measured width 0.31 after 0.4 s (object in the jaw)
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import time
from typing import Any

__all__ = ["DEFAULTS", "ModbusTCP", "FakeModbus", "InspireHand", "jaw_angles", "width_of"]

#: Defaults, mirrored by ``configs/real/g1_real.yaml`` ``gripper:`` (exported to ``gripper.json`` for the robot).
DEFAULTS: dict[str, Any] = {
    "hands": {"left": {"ip": "192.168.123.210", "port": 6000, "unit": 1},
              "right": {"ip": "192.168.123.211", "port": 6000, "unit": 1}},
    "registers": {"hand_id": 1000, "angle_set": 1486, "force_set": 1498, "speed_set": 1522, "angle_act": 1546,
                  "force_act": 1582},
    # little, ring, middle, index, thumb bend, thumb rotation (0 = closed, 1000 = open)
    "open": [1000, 1000, 1000, 1000, 1000, 0],
    "closed": [0, 0, 0, 0, 200, 0],
    "force_limit": [500, 500, 500, 500, 500, 500],
    "speed": [600, 600, 600, 600, 600, 600],
    "jaw_fingers": [2, 3, 4],  # middle, index, thumb bend: the two jaws; width_of reads these
    "timeout_s": 2.0,
    "settle_tol": 0.05,
}


def jaw_angles(width: float, cfg: dict[str, Any]) -> list[int]:
    """Finger angles (0-1000) for a jaw opening ``width`` in [0, 1] (0 = closed preset, 1 = open preset).

    Example:
        >>> jaw_angles(0.0, DEFAULTS), jaw_angles(1.0, DEFAULTS)[:4]
        ([0, 0, 0, 0, 200, 0], [1000, 1000, 1000, 1000])
    """
    w = min(max(float(width), 0.0), 1.0)
    return [int(round(c + w * (o - c))) for c, o in zip(cfg["closed"], cfg["open"])]


def width_of(angles: list[int], cfg: dict[str, Any]) -> float:
    """Jaw opening in [0, 1] from measured finger angles (mean over ``jaw_fingers``).

    Example:
        >>> width_of([0, 0, 500, 500, 600, 0], DEFAULTS)
        0.5
    """
    ws = []
    for i in cfg["jaw_fingers"]:
        span = cfg["open"][i] - cfg["closed"][i]
        if span:
            ws.append(min(max((angles[i] - cfg["closed"][i]) / span, 0.0), 1.0))
    return round(sum(ws) / len(ws), 4) if ws else 0.0


class ModbusTCP:
    """Minimal Modbus TCP client: read holding registers (0x03), write multiple registers (0x10)."""

    def __init__(self, ip: str, port: int = 6000, unit: int = 1, timeout_s: float = 1.5) -> None:
        self.ip, self.port, self.unit, self.timeout_s, self._tid = ip, port, unit, timeout_s, 0

    def _call(self, pdu: bytes) -> bytes:
        self._tid = (self._tid + 1) & 0xFFFF
        with socket.create_connection((self.ip, self.port), timeout=self.timeout_s) as s:
            s.sendall(struct.pack(">HHHB", self._tid, 0, len(pdu) + 1, self.unit) + pdu)
            head = b""
            while len(head) < 7:
                chunk = s.recv(7 - len(head))
                if not chunk:
                    raise ConnectionError(f"{self.ip}:{self.port} closed the connection")
                head += chunk
            n = struct.unpack(">H", head[4:6])[0] - 1
            body = b""
            while len(body) < n:
                chunk = s.recv(n - len(body))
                if not chunk:
                    raise ConnectionError(f"{self.ip}:{self.port} closed the connection")
                body += chunk
        if body[0] & 0x80:
            raise IOError(f"Modbus exception {body[1]} from {self.ip} (function {body[0] & 0x7F})")
        return body

    def read(self, addr: int, n: int) -> list[int]:
        """Read ``n`` holding registers from ``addr`` (function 0x03); signed 16-bit values.

        Example (hardware: a hand on the network)::

            ModbusTCP("192.168.123.211").read(1546, 6)     # finger angles, e.g. [1000, 1000, 1000, 1000, 1000, 0]
        """
        body = self._call(struct.pack(">BHH", 3, addr, n))
        return list(struct.unpack(f">{n}h", body[2:2 + 2 * n]))

    def write(self, addr: int, values: list[int]) -> None:
        """Write ``values`` to consecutive holding registers from ``addr`` (function 0x10).

        Example (hardware: this moves the fingers)::

            ModbusTCP("192.168.123.211").write(1486, [500, 500, 500, 500, 600, 0])   # angle setpoint, width 0.5
        """
        vals = [int(v) for v in values]
        self._call(struct.pack(f">BHHB{len(vals)}h", 0x10, addr, len(vals), 2 * len(vals), *vals))


class FakeModbus:
    """In-memory stand-in for :class:`ModbusTCP` (tests; fingers reach their setpoint at once)."""

    def __init__(self) -> None:
        self.regs = [0] * 2000
        self.regs[1000] = 1
        self.regs[1546:1552] = [1000, 1000, 1000, 1000, 1000, 0]
        self.writes: list[tuple[int, list[int]]] = []

    def read(self, addr: int, n: int) -> list[int]:
        """Registers ``addr .. addr + n - 1`` of the in-memory bank.

        Example:
            >>> FakeModbus().read(1000, 1), FakeModbus().read(1546, 6)
            ([1], [1000, 1000, 1000, 1000, 1000, 0])
        """
        return list(self.regs[addr:addr + n])

    def write(self, addr: int, values: list[int]) -> None:
        """Store ``values`` from ``addr`` and log the write; an angle setpoint (1486) is reached at once.

        Example:
            >>> m = FakeModbus(); m.write(1486, [0, 0, 0, 0, 200, 0]); m.read(1546, 6), m.writes
            ([0, 0, 0, 0, 200, 0], [(1486, [0, 0, 0, 0, 200, 0])])
        """
        self.writes.append((addr, list(values)))
        self.regs[addr:addr + len(values)] = list(values)
        if addr == 1486:  # angle setpoint: the fake fingers get there immediately
            self.regs[1546:1552] = list(values)


class InspireHand:
    """One Inspire hand as a parallel jaw: :meth:`set_width`, :meth:`width`, :meth:`wait`."""

    def __init__(self, transport: Any, cfg: dict[str, Any]) -> None:
        self.transport, self.cfg, self.r = transport, cfg, cfg["registers"]

    def configure(self) -> None:
        """Write the force limit and finger speed (before the first move)."""
        self.transport.write(self.r["force_set"], self.cfg["force_limit"])
        self.transport.write(self.r["speed_set"], self.cfg["speed"])

    def set_width(self, width: float) -> list[int]:
        """Command a jaw opening ``width`` in [0, 1] (writes the ``angle_set`` registers); returns the finger angles sent.

        Example:
            >>> InspireHand(FakeModbus(), DEFAULTS).set_width(0.0)
            [0, 0, 0, 0, 200, 0]
        """
        a = jaw_angles(width, self.cfg)
        self.transport.write(self.r["angle_set"], a)
        return a

    def angles(self) -> list[int]:
        """Measured finger angles (``angle_act``, 6 values, 0 = closed, 1000 = open).

        Example:
            >>> InspireHand(FakeModbus(), DEFAULTS).angles()
            [1000, 1000, 1000, 1000, 1000, 0]
        """
        return self.transport.read(self.r["angle_act"], 6)

    def forces(self) -> list[int]:
        """Measured finger forces (``force_act``, 6 raw register values).

        Example:
            >>> InspireHand(FakeModbus(), DEFAULTS).forces()
            [0, 0, 0, 0, 0, 0]
        """
        return self.transport.read(self.r["force_act"], 6)

    def width(self) -> float:
        """Measured jaw opening in [0, 1] (:func:`width_of` of :meth:`angles`).

        Example:
            >>> h = InspireHand(FakeModbus(), DEFAULTS); _ = h.set_width(0.25); h.width()
            0.25
        """
        return width_of(self.angles(), self.cfg)

    def wait(self, width: float, timeout_s: float | None = None) -> tuple[float, float]:
        """Poll until the jaw is within ``settle_tol`` of ``width`` or stops moving (it met an object); returns
        ``(measured width, seconds)``."""
        t0, last, still = time.monotonic(), None, 0
        timeout_s = self.cfg["timeout_s"] if timeout_s is None else timeout_s
        while time.monotonic() - t0 < timeout_s:
            w = self.width()
            if abs(w - width) <= self.cfg["settle_tol"]:
                break
            still = still + 1 if last is not None and abs(w - last) < 0.005 else 0
            if still >= 5:  # blocked by the object (force limit)
                break
            last = w
            time.sleep(0.05)
        return self.width(), round(time.monotonic() - t0, 2)


def load_cfg(path: str | None) -> dict[str, Any]:
    """``DEFAULTS`` updated with a ``gripper.json`` (exported from ``configs/real/g1_real.yaml``)."""
    cfg = json.loads(json.dumps(DEFAULTS))
    if path:
        with open(path) as f:
            cfg.update(json.load(f))
    return cfg


def main(argv: list[str] | None = None) -> int:
    """CLI ``status | open | close | width W`` for ``--hand left|right|both``; returns 0, or 1 if a hand did not answer.

    Example (on the robot, moves the fingers)::

        main(["close", "--hand", "right"])
        # right 192.168.123.211: set width 0.00 -> angles [0, 0, 0, 0, 200, 0]; measured width 0.31 after 0.4 s
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["status", "open", "close", "width"])
    ap.add_argument("value", nargs="?", type=float, help="width: 0 (closed) .. 1 (open)")
    ap.add_argument("--hand", default="right", choices=["left", "right", "both"])
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    target = {"open": 1.0, "close": 0.0, "width": a.value}.get(a.cmd)
    if a.cmd == "width" and target is None:
        ap.error("width needs a value in [0, 1]")
    rc = 0
    for side in (["left", "right"] if a.hand == "both" else [a.hand]):
        h = cfg["hands"][side]
        hand = InspireHand(ModbusTCP(h["ip"], h["port"], h["unit"]), cfg)
        try:
            if a.cmd == "status":
                print(f"{side} {h['ip']}: id {hand.transport.read(cfg['registers']['hand_id'], 1)[0]}, angles {hand.angles()},"
                      f" width {hand.width():.2f}, forces {hand.forces()}", flush=True)
                continue
            hand.configure()
            ang = hand.set_width(target)
            w, t = hand.wait(target)
            print(f"{side} {h['ip']}: set width {target:.2f} -> angles {ang}; measured width {w:.2f} after {t:.1f} s", flush=True)
        except OSError as e:
            print(f"{side} {h['ip']}:{h['port']}: {type(e).__name__}: {e}", file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
