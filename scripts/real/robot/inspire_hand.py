#!/usr/bin/env python3
"""Find, read and move Inspire RH56 dexterous hands (G1 hands) with no SDK: Python 3.8+ standard library only.

Runs on the robot's computer (PC2) or on a workstation on the robot network. Talks to the hand's registers directly,
so no Unitree hand service may be using the same serial port at the same time.

Three wire protocols, one register map (pinky, ring, middle, index, thumb_bend, thumb_rot; angles 0-1000):
  serial:PORT[#ID]     RH56DFX over a USB-RS485 adapter, Inspire frames (EB 90 ...), 115200 baud
  rtu:PORT[#ID]        Modbus RTU over RS-485 (RH56DFTP without the Ethernet cable), 115200 baud
  tcp:IP[:PORT][#ID]   Modbus TCP (RH56DFTP; Unitree's G1 defaults: left 192.168.123.210, right 192.168.123.211, port 6000)
A hand is given as [name=]spec, e.g. `--hand right=tcp:192.168.123.211` or `--hand left=serial:/dev/ttyUSB1`.

Usage:
  inspire_hand.py probe [--serial all|PORT ...]      # read-only: which hands answer, and their --hand spec
  inspire_hand.py status --hand SPEC [--hand SPEC]   # read-only: angles, forces, currents, errors, temperatures
  inspire_hand.py wiggle --hand SPEC [--yes]         # MOVES: each finger by --delta and back, PASS/FAIL per finger
  inspire_hand.py move --hand SPEC --pose open|half|close [--yes]   # MOVES: all six joints
  inspire_hand.py clear --hand SPEC                  # clear latched faults (stall, overcurrent)
  inspire_hand.py calibrate --hand SPEC [--yes]      # MOVES: opens the hand, then zeroes the fingertip force sensors
  inspire_hand.py grasp --hand SPEC [--yes]          # MOVES: opens, closes the fingers, then the thumb; HELD or EMPTY
                                                     # (REFUSED, exit 2, when an open finger already reads force)
  inspire_hand.py track --hand SPEC --at 12.5:right:grasp --at 20:right:release --start-on CSV [--yes]
                                                     # MOVES: timed actions from the start of a reference playback
  inspire_hand.py track --config gripper.json --track FILE --start-on epoch --t0 UNIX_SECONDS --result FILE [--yes]
                                                     # MOVES: the same from a clock time; hands from a gripper.json
  inspire_hand.py track ... --grasps hand_grasps.json   # grasp actions with "grasp": "TYPE" run hand_skill.py's close

Sample output (wiggle on one hand):
  right tcp:192.168.123.211 id 1
    pinky       1000 ->  800 -> 1000  PASS
    ...
  WIGGLE PASS right: 6/6 joints moved

Sources: Unitree dfx_inspire_service include/inspire.h (serial frames), NaCl-1374/inspire_hand_ws inspire_sdk.py
(Modbus registers), Unitree G1 developer pages "DFX Dexterous Hand" and "Dexterous Hand SDK" (wiring, addresses).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import select
import signal
import socket
import struct
import sys
import threading
import time

FINGERS = ("pinky", "ring", "middle", "index", "thumb_bend", "thumb_rot")
WORD_FIELDS = {"pos_set": 1474, "angle_set": 1486, "force_set": 1498, "speed_set": 1522,
               "pos_act": 1534, "angle_act": 1546, "force_act": 1582, "current": 1594}   # 6 x int16 each
BYTE_FIELDS = {"err": 1606, "status": 1612, "temp": 1618}                                # 6 x uint8 each
REG_HAND_ID = 1000
REG_CLEAR_ERROR = 1004
REG_FORCE_CALIBRATE = 1009   # Modbus hands (inspire_hand_ws init_set_inspire_hand.py: open the hand, then write 1)
LIMITS = {"angle_set": (-1, 1000), "pos_set": (-1, 2000), "force_set": (0, 1000), "speed_set": (0, 1000)}
STATUS = {0: "releasing", 1: "grasping", 2: "position reached", 3: "force reached", 5: "current protection",
          6: "stalled", 7: "actuator fault", 255: "error"}
ERR_BITS = ("stall", "overheat", "overcurrent", "motor fault", "communication")
STOPPED = (2, 3, 5, 6, 7, 255)
POSES = {"open": [1000] * 6, "half": [500] * 6, "close": [0] * 6}
G1_TCP = (("left", "192.168.123.210"), ("right", "192.168.123.211"), ("factory", "192.168.11.210"))
MOVING = ("wiggle", "move", "calibrate", "grasp", "track")
TRACK_ACTIONS = ("open", "grasp", "release")
CONTACT_FORCE = 150   # default --contact-force; a --config file's contact_force replaces it
SERIAL_GLOBS = ("/dev/ttyUSB*", "/dev/ttyACM*", "/dev/cu.usbserial*", "/dev/cu.wchusbserial*", "/dev/cu.usbmodem*")


class HandError(Exception):
    """A hand did not answer, or answered something that is not a valid reply."""


class Interrupted(Exception):
    """SIGTERM or SIGINT arrived during grasp or track; the message is the signal's name."""


# ---------------------------------------------------------------- links (bytes in, bytes out)
class SerialLink:
    """A serial port in raw 8N1 mode through termios (no pyserial)."""

    def __init__(self, path, baud=115200):
        import termios
        self.path = path
        try:
            self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        except PermissionError:
            raise HandError(f"{path}: permission denied (add the user to the dialout group, or run with sudo)") from None
        except OSError as e:
            raise HandError(f"{path}: {e.strerror}") from None
        attrs = termios.tcgetattr(self.fd)
        speed = getattr(termios, f"B{baud}")
        attrs[0], attrs[1], attrs[3] = 0, 0, 0
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[4], attrs[5] = speed, speed
        attrs[6][termios.VMIN], attrs[6][termios.VTIME] = 0, 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        termios.tcflush(self.fd, termios.TCIOFLUSH)

    def write(self, data):
        while data:
            _, w, _ = select.select([], [self.fd], [], 1.0)
            if not w:
                raise HandError(f"{self.path}: write timed out")
            data = data[os.write(self.fd, data):]

    def read(self, n, timeout):
        """Up to n bytes; fewer (possibly none) when the timeout passes first."""
        buf, end = b"", time.monotonic() + timeout
        while len(buf) < n:
            r, _, _ = select.select([self.fd], [], [], max(end - time.monotonic(), 0))
            if not r:
                break
            try:
                chunk = os.read(self.fd, n - len(buf))
            except OSError as e:
                raise HandError(f"{self.path}: {e.strerror}") from None
            if not chunk:
                break
            buf += chunk
        return buf

    def drain(self):
        while self.read(256, 0):
            pass

    def close(self):
        os.close(self.fd)


class TcpLink:
    """A TCP connection (Modbus TCP)."""

    def __init__(self, host, port, timeout=1.0):
        self.path = f"{host}:{port}"
        try:
            self.sock = socket.create_connection((host, port), timeout=timeout)
        except OSError as e:
            raise HandError(f"{self.path}: {e.strerror or e}") from None
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def write(self, data):
        self.sock.sendall(data)

    def read(self, n, timeout):
        buf, end = b"", time.monotonic() + timeout
        while len(buf) < n:
            left = end - time.monotonic()
            if left <= 0:
                break
            self.sock.settimeout(left)
            try:
                chunk = self.sock.recv(n - len(buf))
            except socket.timeout:  # noqa: UP041 (not an alias of TimeoutError before Python 3.10)
                break
            except OSError as e:
                raise HandError(f"{self.path}: {e.strerror or e}") from None
            if not chunk:
                raise HandError(f"{self.path}: connection closed by the hand")
            buf += chunk
        return buf

    def drain(self):
        pass

    def close(self):
        self.sock.close()


# ---------------------------------------------------------------- protocols (registers in, registers out)
def inspire_frame(unit, cmd, addr, payload):
    """One Inspire serial frame: EB 90, id, length, command (0x11 read, 0x12 write), address (LE), data, checksum.

    >>> inspire_frame(1, 0x11, 1546, bytes([12])).hex()
    'eb900104110a060c32'
    """
    body = bytes([unit, len(payload) + 3, cmd, addr & 0xFF, addr >> 8]) + payload
    return b"\xEB\x90" + body + bytes([sum(body) & 0xFF])


def crc16(data):
    """Modbus RTU CRC (sent low byte first).

    >>> hex(crc16(bytes.fromhex("01030000000a")))
    '0xcdc5'
    """
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


class InspireSerial:
    """Inspire's own RS-485 protocol (RH56DFX). Addresses count bytes; values are little-endian."""

    def __init__(self, link, unit=1, timeout=0.25):
        self.link, self.unit, self.timeout = link, unit, timeout

    def _exact(self, n, end):
        data = self.link.read(n, max(end - time.monotonic(), 0))
        if len(data) < n:
            raise HandError(f"no complete reply from hand id {self.unit} on {self.link.path}")
        return data

    def _read_frame(self, end):
        window = b""
        while window not in (b"\x90\xEB", b"\xEB\x90"):
            window = (window + self._exact(1, end))[-2:]
        head = self._exact(2, end)
        return window + head + self._exact(head[1] + 1, end)

    def _transact(self, cmd, addr, payload):
        req = inspire_frame(self.unit, cmd, addr, payload)
        self.link.drain()
        self.link.write(req)
        end = time.monotonic() + self.timeout
        frame = self._read_frame(end)
        if frame == req:                        # RS-485 adapters that echo what they send
            frame = self._read_frame(end)
        if sum(frame[2:-1]) & 0xFF != frame[-1]:
            raise HandError(f"bad checksum in the reply from {self.link.path}")
        if frame[2] != self.unit or frame[4] != cmd or frame[5:7] != req[5:7]:
            raise HandError(f"unexpected reply {frame.hex()} from {self.link.path}")
        return frame[7:-1]

    def read_words(self, addr, n):
        return list(struct.unpack(f"<{n}h", self._transact(0x11, addr, bytes([2 * n]))))

    def read_bytes(self, addr, n):
        return list(self._transact(0x11, addr, bytes([n])))

    def write_words(self, addr, values):
        self._transact(0x12, addr, struct.pack(f"<{len(values)}h", *values))

    def write_flag(self, addr, value):
        self._transact(0x12, addr, bytes([value]))

    def read_id(self):
        return self.read_bytes(REG_HAND_ID, 1)[0]


class Modbus:
    """Modbus holding registers (RH56DFTP). Addresses count registers; values are big-endian."""

    def _request(self, pdu):
        rep = self._pdu(pdu)
        if rep[0] & 0x80:
            raise HandError(f"Modbus exception {rep[1]} from {self.link.path}")
        if rep[0] != pdu[0]:
            raise HandError(f"unexpected reply {rep.hex()} from {self.link.path}")
        return rep

    def _read(self, addr, n):
        rep = self._request(struct.pack(">BHH", 3, addr, n))
        if rep[1] != 2 * n or len(rep) != 2 + 2 * n:
            raise HandError(f"short reply from {self.link.path}")
        return rep[2:]

    def read_words(self, addr, n):
        return list(struct.unpack(f">{n}h", self._read(addr, n)))

    def read_bytes(self, addr, n):
        return list(self._read(addr, (n + 1) // 2)[:n])   # each register: high byte, then low byte

    def write_words(self, addr, values):
        n = len(values)
        self._request(struct.pack(f">BHHB{n}h", 16, addr, n, 2 * n, *values))

    def write_flag(self, addr, value):
        self._request(struct.pack(">BHH", 6, addr, value))

    def read_id(self):
        return struct.unpack(">H", self._read(REG_HAND_ID, 1))[0]


class ModbusTcp(Modbus):
    def __init__(self, link, unit=1, timeout=0.5):
        self.link, self.unit, self.timeout, self.tid = link, unit, timeout, 0

    def _pdu(self, pdu):
        self.tid = (self.tid + 1) & 0xFFFF
        self.link.write(struct.pack(">HHHB", self.tid, 0, len(pdu) + 1, self.unit) + pdu)
        head = self.link.read(7, self.timeout)
        if len(head) < 7:
            raise HandError(f"no reply from {self.link.path}")
        tid, _, length, _ = struct.unpack(">HHHB", head)
        body = self.link.read(length - 1, self.timeout)
        if tid != self.tid or len(body) != length - 1 or not body:
            raise HandError(f"broken reply from {self.link.path}")
        return body


class ModbusRtu(Modbus):
    def __init__(self, link, unit=1, timeout=0.25):
        self.link, self.unit, self.timeout = link, unit, timeout

    @staticmethod
    def _complete(buf):
        """The first whole, CRC-correct frame at the start of buf, else None."""
        if len(buf) < 3:
            return None
        n = 5 if buf[1] & 0x80 else (5 + buf[2] if buf[1] == 3 else 8)
        if len(buf) < n or crc16(buf[:n - 2]) != struct.unpack("<H", buf[n - 2:n])[0]:
            return None
        return buf[:n]

    def _pdu(self, pdu):
        adu = bytes([self.unit]) + pdu
        adu += struct.pack("<H", crc16(adu))
        self.link.drain()
        self.link.write(adu)
        buf, end = b"", time.monotonic() + self.timeout
        while True:
            echoed = buf.startswith(adu) and len(buf) > len(adu)     # adapters that echo what they send
            frame = self._complete(buf[len(adu):] if echoed else buf)
            if frame and frame[0] == self.unit:
                return frame[1:-2]
            chunk = self.link.read(256, min(0.02, max(end - time.monotonic(), 0)))
            buf += chunk
            if not chunk and time.monotonic() >= end:
                raise HandError(f"no complete reply from hand id {self.unit} on {self.link.path}")


# ---------------------------------------------------------------- one hand
def parse_spec(text):
    """[name=]kind:target[#id] -> (name, kind, target, id).

    >>> parse_spec("right=tcp:192.168.123.211")
    ('right', 'tcp', '192.168.123.211', 1)
    >>> parse_spec("serial:/dev/ttyUSB1#2")
    ('hand', 'serial', '/dev/ttyUSB1', 2)
    """
    name, _, rest = text.rpartition("=")
    kind, sep, target = rest.partition(":")
    target, _, unit = target.partition("#")
    if not sep or kind not in ("serial", "rtu", "tcp") or not target:
        raise HandError(f"bad hand '{text}' (want [name=]serial:PORT[#ID], rtu:PORT[#ID] or tcp:IP[:PORT][#ID])")
    return name or "hand", kind, target, int(unit or 1)


class Hand:
    """One hand: named fields of six values each (see WORD_FIELDS, BYTE_FIELDS)."""

    def __init__(self, spec, timeout=None):
        self.name, self.kind, self.target, self.unit = parse_spec(spec)
        self.moved = False   # True once a joint angle was commanded through this object
        self.spec = f"{self.kind}:{self.target}" + (f"#{self.unit}" if self.unit != 1 else "")
        kw = {} if timeout is None else {"timeout": timeout}
        if self.kind == "tcp":
            host, _, port = self.target.partition(":")
            self.proto = ModbusTcp(TcpLink(host, int(port or 6000)), self.unit, **kw)
        else:
            self.proto = (InspireSerial if self.kind == "serial" else ModbusRtu)(SerialLink(self.target), self.unit, **kw)

    def read(self, field):
        if field in WORD_FIELDS:
            return self.proto.read_words(WORD_FIELDS[field], 6)
        return self.proto.read_bytes(BYTE_FIELDS[field], 6)

    def write(self, field, values):
        lo, hi = LIMITS[field]
        values = [int(v) for v in values]
        if len(values) != 6 or any(not lo <= v <= hi for v in values):
            raise HandError(f"{field} wants 6 values in [{lo}, {hi}], got {values}")
        self.moved = self.moved or field == "angle_set"
        self.proto.write_words(WORD_FIELDS[field], values)

    def clear_errors(self):
        self.proto.write_flag(REG_CLEAR_ERROR, 1)

    def snapshot(self):
        return {f: self.read(f) for f in ("angle_act", "force_act", "current", "err", "status", "temp")}

    def close(self):
        self.proto.link.close()


def err_text(code):
    return "+".join(n for i, n in enumerate(ERR_BITS) if code >> i & 1) or "-"


def print_snapshot(hand, snap):
    print(f"{hand.name} {hand.spec} id {hand.unit}")
    print(f"  {'joint':<11} {'angle':>5} {'force':>6} {'current':>7} {'temp':>5}  {'status':<20} error")
    for i, f in enumerate(FINGERS):
        st = snap["status"][i]
        status = f"{st} {STATUS.get(st, '?')}"
        print(f"  {f:<11} {snap['angle_act'][i]:5d} {snap['force_act'][i]:6d} {snap['current'][i]:7d} "
              f"{snap['temp'][i]:5d}  {status:<20} {err_text(snap['err'][i])}")


def settle(hand, joints, target, tol, timeout):
    """Poll until the given joints rest within tol of target or report a stop; returns (angles, status)."""
    t0, prev = time.monotonic(), None
    while True:
        time.sleep(0.05)
        act, status = hand.read("angle_act"), hand.read("status")
        waited = time.monotonic() - t0
        if act == prev and all(abs(act[i] - target[i]) <= tol for i in joints):
            return act, status
        prev = act
        if waited > 0.4 and all(status[i] in STOPPED for i in joints) or waited > timeout:
            return act, status


def prepare(hand, a):
    """Clear latched faults (as the hand SDK does on start), then set the speed and force limits for the motion."""
    if any(hand.read("err")):
        print(f"  clearing faults: {[err_text(e) for e in hand.read('err')]}")
    hand.clear_errors()
    time.sleep(0.2)
    hand.write("speed_set", [a.speed] * 6)
    hand.write("force_set", [a.force] * 6)


# ---------------------------------------------------------------- commands
def cmd_probe(a):
    found = []
    for label, ip in G1_TCP if a.tcp is None else [("hand", ip) for ip in a.tcp]:
        try:
            hand = Hand(f"{label}=tcp:{ip}")
            found.append((hand.name, hand.spec, hand.proto.read_id(), hand.read("angle_act")))
            hand.close()
        except HandError as e:
            print(f"tcp {ip:<16} no hand ({e})")
    ports = sorted(p for g in SERIAL_GLOBS for p in glob.glob(g))
    by_id = {os.path.realpath(p): os.path.basename(p) for p in glob.glob("/dev/serial/by-id/*")}
    for p in ports:
        print(f"serial port {p} {by_id.get(os.path.realpath(p), '')}")
    if not ports:
        print("no USB serial ports on this computer")
    scan = ports if a.serial == ["all"] else (a.serial or [])
    if ports and not scan:
        print("(serial ports are not queried unless asked: --serial all, or --serial PORT)")
    for p in scan:
        hits = 0
        for kind in ("serial", "rtu"):
            for unit in a.ids:
                try:
                    hand = Hand(f"{kind}:{p}#{unit}", timeout=0.15)
                except HandError as e:
                    print(e)
                    break
                try:
                    found.append(("hand", hand.spec, unit, hand.read("angle_act")))
                    hits += 1
                except HandError:
                    pass
                hand.close()
        if not hits:
            print(f"serial {p} no hand answered (protocols serial, rtu; ids {a.ids})")
    for name, spec, unit, angles in found:
        print(f"FOUND {name}={spec} id {unit} angles {angles}")
    if found:
        print("next: inspire_hand.py status " + " ".join(f"--hand {n}={s}" for n, s, _, _ in found))
    else:
        print("NO HAND FOUND")
    return 0 if found else 1


def cmd_status(a, hands):
    out = {}
    end = time.monotonic() + a.watch
    while True:
        for hand in hands:
            out[hand.name] = hand.snapshot()
            print_snapshot(hand, out[hand.name])
        if time.monotonic() >= end:
            return 0, out
        time.sleep(0.5)


def cmd_clear(a, hands):
    for hand in hands:
        hand.clear_errors()
        time.sleep(0.2)
        print(f"{hand.name} faults after clear: {[err_text(e) for e in hand.read('err')]}")
    return 0, {}


def cmd_wiggle(a, hands):
    out, ok = {}, True
    for hand in hands:
        print(f"{hand.name} {hand.spec} id {hand.unit}")
        prepare(hand, a)
        target = [min(max(v, 0), 1000) for v in hand.read("angle_act")]   # other joints hold where they are
        rows, passed = [], 0
        for i, f in enumerate(FINGERS):
            if a.joints and f not in a.joints:
                continue
            start = target[i]
            target[i] = start - a.delta if start >= 500 else start + a.delta   # toward mid-range: stays in 0-1000
            hand.write("angle_set", target)
            act, status = settle(hand, [i], target, a.tol, a.timeout)
            reached, st = act[i], status[i]
            target[i] = start
            hand.write("angle_set", target)
            back = settle(hand, [i], target, a.tol, a.timeout)[0][i]
            moved = abs(reached - start) >= a.delta / 2
            passed += moved
            hint = "; try a higher --force" if st == 3 else ""
            note = "" if moved else f"  (status {st} {STATUS.get(st, '?')}{hint})"
            print(f"  {f:<11} {start:4d} -> {reached:4d} -> {back:4d}  {'PASS' if moved else 'FAIL'}{note}")
            rows.append({"joint": f, "start": start, "reached": reached, "back": back, "status": st,
                         "moved": bool(moved)})
        ok = ok and passed == len(rows)
        out[hand.name] = rows
        verdict = "PASS" if passed == len(rows) else "FAIL"
        print(f"WIGGLE {verdict} {hand.name}: {passed}/{len(rows)} joints moved")
    return 0 if ok else 1, out


def cmd_move(a, hands):
    target = POSES[a.pose] if a.pose else a.angles
    out = {}
    for hand in hands:
        prepare(hand, a)
        hand.write("angle_set", target)
    for hand in hands:
        joints = [i for i in range(6) if target[i] >= 0]
        settle(hand, joints, target, a.tol, a.timeout)
        out[hand.name] = hand.snapshot()
        print_snapshot(hand, out[hand.name])
    return 0, out


def cmd_calibrate(a, hands):
    """Open each hand, zero its fingertip force sensors, and report the idle force readings before and after."""
    out, ok = {}, True
    for hand in hands:
        if hand.kind == "serial":
            raise HandError(f"calibrate is only implemented for Modbus hands (tcp, rtu), not {hand.spec}")
        prepare(hand, a)
        hand.write("angle_set", POSES["open"])
        act, _ = settle(hand, range(6), POSES["open"], a.tol, a.timeout)
        before = hand.read("force_act")
        hand.proto.write_flag(REG_FORCE_CALIBRATE, 1)
        time.sleep(a.wait)
        after = hand.read("force_act")
        worst = max(abs(v) for v in after)
        good = worst <= a.max_idle
        ok = ok and good
        out[hand.name] = {"angles": act, "force_before": before, "force_after": after, "ok": good}
        print(f"{hand.name} {hand.spec} angles {act}")
        print(f"  idle force before {before}")
        print(f"  idle force after  {after}")
        print(f"CALIBRATE {'PASS' if good else 'FAIL'} {hand.name}: largest idle force {worst} (limit {a.max_idle})")
    return 0 if ok else 1, out


def close_to_contact(hand, target, joints, goal, a, peak):
    """Command joints toward goal and freeze each one where its fingertip force first reaches a.contact_force.

    The hand's own force limit does not cap the squeeze (a finger read 3505 against a limit of 500), so the stop is
    done here: on contact the joint's command becomes its measured angle. Updates target and peak in place; returns
    {joint: angle at contact}. On return every other joint is also commanded to its measured angle (as hand_skill.py
    does): one resting within a.tol of the goal on an object, stalled, or still moving at the timeout would otherwise
    stay commanded to the goal and keep pushing.
    """
    for i in joints:
        target[i] = goal
    hand.write("angle_set", target)
    touched, t0, prev = {}, time.monotonic(), None
    while True:
        time.sleep(a.poll)
        act, force, status = hand.read("angle_act"), hand.read("force_act"), hand.read("status")
        for i in range(6):
            peak[i] = max(peak[i], force[i])
        new = [i for i in joints if i not in touched and force[i] >= a.contact_force]
        for i in new:
            touched[i] = act[i]
            target[i] = min(max(act[i], goal), 1000)
        if new:
            hand.write("angle_set", target)
        free = [i for i in joints if i not in touched]
        waited = time.monotonic() - t0
        arrived = act == prev and all(abs(act[i] - target[i]) <= a.tol for i in free)
        if not free or arrived or waited > a.timeout or waited > 0.4 and all(status[i] in STOPPED for i in free):
            if free:
                for i in free:
                    target[i] = min(max(act[i], goal), 1000)
                hand.write("angle_set", target)
            return touched
        prev = act


def grasp_close(hand, a):
    """Close the four fingers, then rotate and bend the thumb, each joint stopping at contact; returns the result.

    A joint is in contact when its force reached --contact-force short of its commanded angle. held = the thumb and
    at least one finger are in contact.
    """
    stages = (((0, 1, 2, 3), a.fingers), ((5,), a.thumb_rot), ((4,), a.thumb_bend))
    target = [min(max(v, 0), 1000) for v in hand.read("angle_act")]
    # force sensors not zeroed: an open joint that already reads force would be held where it is, so refuse instead
    force, limit = hand.read("force_act"), a.idle_fraction * a.contact_force
    loaded = [i for joints, angle in stages for i in joints
              if angle < target[i] >= POSES["open"][i] - a.tol and force[i] >= limit > 0]
    if loaded:
        why = (f"force already {[force[i] for i in loaded]} on open {[FINGERS[i] for i in loaded]} (limit {limit:.0f} = "
               f"{a.idle_fraction} x contact force {a.contact_force}): the force sensors are not zeroed, or something "
               f"already presses on those fingers; run calibrate with nothing touching the fingers")
        return dict(hand.snapshot(), target=target, goal=list(target), contact=[False] * 6, held=False,
                    peak_force=force, contact_angle=[None] * 6, refused=why)
    goal, touched, peak = list(target), {}, [0] * 6
    for joints, angle in stages:
        for i in joints:
            goal[i] = angle
        touched.update(close_to_contact(hand, target, joints, angle, a, peak))
    time.sleep(0.3)
    snap = hand.snapshot()
    peak = [max(p, f) for p, f in zip(peak, snap["force_act"])]  # noqa: B905 (strict= needs Python 3.10)
    contact = [i in touched and touched[i] - goal[i] > a.tol for i in range(6)]
    return dict(snap, target=target, goal=goal, contact=contact, held=contact[4] and any(contact[:4]),
                peak_force=peak, contact_angle=[touched.get(i) for i in range(6)])


def load_grasps(path, rows):
    """--grasps FILE for track: (hand_skill module, checked library) after checking every typed grasp in rows.

    hand_skill.py sits next to this file and imports it, so it is imported here and not at the top. A missing or
    invalid file, an unknown type, or a two-hand type (one without closing stages: the clamp) that is not scheduled
    for exactly two hands at the same t_s is a HandError: nothing moves.
    """
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    if here not in sys.path:
        sys.path.insert(0, here)
    if __name__ == "__main__":
        sys.modules.setdefault("inspire_hand", sys.modules["__main__"])   # hand_skill gets this module, not a copy
    try:
        import hand_skill as hs
    except ImportError as e:
        raise HandError(f"track --grasps needs hand_skill.py next to inspire_hand.py ({e})") from None
    try:
        lib = hs.load_library(path)
        for t, hand, _, kind in rows:
            one = sorted(n for n, g in lib["grasps"].items() if g["stages"])
            if kind and kind not in lib["grasps"]:
                raise HandError(f"track: action {t}:{hand}:grasp asks for grasp type '{kind}'; --grasps {path} has "
                                f"the one-hand types {one} and the two-hand types "
                                f"{sorted(set(lib['grasps']) - set(one))}; nothing moved")
            if kind and not lib["grasps"][kind]["stages"] and len({r[1] for r in rows if r[0] == t and r[3] == kind}) != 2:
                raise HandError(f"track: action {t}:{hand}:grasp asks for the two-hand grasp type '{kind}': schedule it "
                                f"for both hands at the same t_s (one-hand types: {one}); nothing moved")
            if kind:
                hs.Params(lib, lib["grasps"][kind])
    except hs.SkillError as e:
        raise HandError(f"track: {e.message}; nothing moved") from None
    return hs, lib


class _Stopped(Exception):
    """Raised in a job of run_together once another job failed or this tool is being stopped."""


class _Guarded:
    """A Hand for one job of run_together: its reads and writes raise _Stopped once stop is set (every close and
    settle loop reads the hand on every pass, so a job ends within one of them)."""

    def __init__(self, hand, stop):
        self._hand, self._stop = hand, stop

    def read(self, field):
        if self._stop.is_set():
            raise _Stopped
        return self._hand.read(field)

    def write(self, field, values):
        if self._stop.is_set():
            raise _Stopped
        return self._hand.write(field, values)

    def __getattr__(self, name):
        return getattr(self._hand, name)


def run_together(jobs, give_up_s=2.0):
    """Run jobs = [(hands, function(*hands) -> result)] at the same time, one thread per job (every hand has its own
    connection); returns the results in the order of jobs. A single job runs here, without a thread.

    If a job raises, or this thread is interrupted (SIGTERM, SIGINT), the other jobs stop at their next read or write
    of a hand, and the error is raised here once they have ended (waited for give_up_s each): no job writes to a hand
    afterwards, so the hold main() then does stands.
    """
    if len(jobs) == 1:
        return [jobs[0][1](*jobs[0][0])]
    stop, out, errors = threading.Event(), [None] * len(jobs), []

    def work(k, hands, fn):
        try:
            out[k] = fn(*[_Guarded(hand, stop) for hand in hands])
        except BaseException as e:  # noqa: BLE001 (handed to the thread that started the jobs)
            errors.append(e)
            stop.set()

    threads = [threading.Thread(target=work, args=(k, hands, fn), daemon=True) for k, (hands, fn) in enumerate(jobs)]
    try:
        for th in threads:
            th.start()
        while any(th.is_alive() for th in threads):
            time.sleep(0.005)          # not join(): this thread must stay free for the signal handler
    finally:
        stop.set()
        for th in threads:
            th.join(give_up_s)
    failed = [e for e in errors if not isinstance(e, _Stopped)]
    if failed:
        raise failed[0]
    return out


def typed_grasp(hand, name, kind, a, check_idle=True):
    """One schedule grasp of a library type: hand_skill.py's pre-shape, idle-force check and staged contact-stop close,
    with the library's numbers (speed, force limit, contact force, tolerances). Returns what grasp_close returns, plus
    grasp_type and reason; refused is set when the library's idle-force check stopped it. check_idle=False skips that
    check (see idle_check_due)."""
    hs, lib, grasp, p, run = skill_run(hand, name, kind, a)
    ok = hs.close_one(run, grasp, lib, p, check_idle)
    return skill_result(hand, run, run.report(p, "HELD" if ok else "NOT_HELD", kind), a)


def skill_run(hand, name, kind, a):
    """A hand_skill.py Run for library type kind on an already connected hand, with the library's speed and force
    limit written to the hand. Returns (hand_skill module, library, grasp, its numbers, run)."""
    hs, lib = a.skill
    grasp = lib["grasps"][kind]
    p = hs.Params(lib, grasp)
    hand.write("speed_set", [p.speed] * 6)
    hand.write("force_set", [p.force] * 6)
    run = hs.Run(name, None, p, hand=hand)
    run.kind, run.target = kind, hs.clamp(hand.read("angle_act"))
    return hs, lib, grasp, p, run


def skill_result(hand, run, report, a):
    """A hand_skill.py report as the result grasp_close returns, plus grasp_type and reason (refused when the idle-force
    check stopped the grasp); writes this command's own speed and force limit back for the actions that follow."""
    hand.write("speed_set", [a.speed] * 6)
    hand.write("force_set", [a.force] * 6)
    joints = report["joints"]
    res = {"angle_act": [joints[f]["angle"] for f in FINGERS], "force_act": [joints[f]["force"] for f in FINGERS],
           "contact": [bool(c) for c in run.contact], "held": report["verdict"] == "HELD", "peak_force": list(run.peak),
           "grasp_type": run.kind, "reason": run.reason}
    return dict(res, refused=run.reason) if run.refused else res


def two_hand_grasp(pair, kind, a, check_idle, then=None):
    """A two-hand library type (the clamp) on two hands at once: hand_skill.py's close_both (pre-shape if a hand is
    not there, then both hands watched together until both feel the object or the type's hold_wait_s passes).
    Returns {hand name: result as typed_grasp, plus together_with and wait_s}; held is true on both or on neither.

    then = (wall time this grasp was planned for, seconds from it to the next action of these hands, what that action
    is): the wait ends early enough for that action to fire on time, which is a.grasp_margin plus the settle pause of
    each hand's final reading before it. A wait that ran out at that limit is marked wait_cut_short, also in reason.
    """
    made = [skill_run(hand, hand.name, kind, a) for hand in pair]
    hs, lib, grasp, p, _ = made[0]
    wait_s, deadline = grasp["hold_wait_s"], None
    if then:
        cut = max(0.0, round(then[1] - len(pair) * p.settle_s - a.grasp_margin, 2))
        if cut < wait_s:
            wait_s, deadline = cut, time.monotonic() + (then[0] + cut - time.time())
    out = hs.close_both([m[4] for m in made], grasp, lib, p, wait_s, kind, start=False, check_idle=check_idle,
                        deadline=deadline)
    res = {}
    for k, hand in enumerate(pair):
        run = made[k][4]
        if deadline is not None and not run.refused and (run.reason or "").startswith(("no contact", "the other hand")):
            why = f"the schedule has {then[2]}; the library's hold_wait_s is {grasp['hold_wait_s']:g} s"
            run.reason += f", the wait cut short by the schedule ({then[2]})" if run.reason.startswith("no contact") else ""
            res[hand.name] = dict(skill_result(hand, run, out[hand.name], a), wait_cut_short=why)
        else:
            res[hand.name] = skill_result(hand, run, out[hand.name], a)
        res[hand.name].update(together_with=pair[1 - k].name, wait_s=wait_s)
    return res


def idle_check_due(hand, name, kind, a, pre, fresh):
    """Whether a typed grasp that fires now must run the library's idle-force check: (True or False, why).

    Not due only when the hand passed the check at its pre-shape at the start (pre: preshape_early's records), this is
    its first grasp since (fresh: the hands for which that still holds; the hand is taken out here) and it is still at
    the pre-shape: the sensors were zeroed with the hand free, so a force now is the object it was brought to.
    """
    hs, lib = a.skill
    rec = pre.get(name)
    if name not in fresh:
        return True, ("the hand was not pre-shaped at the start" if rec is None else
                      "the pre-shape at the start was not reached" if not rec["reached"] else
                      "the check failed at the pre-shape at the start" if not rec["idle_ok"] else
                      "the check at the start covers the hand's first grasp only")
    fresh.discard(name)
    grasp = lib["grasps"][kind]
    want, act, tol = hs._pose(grasp["preshape"], "preshape"), hand.read("angle_act"), hs.Params(lib, grasp).tol
    if any(abs(act[i] - angle) > tol for i, angle in want.items()):
        return True, "the hand is no longer at the pre-shape"
    return False, "passed at the pre-shape at the start and the hand is still there; it may already touch the object"


def preshape_early(hand, name, kind, a):
    """Before the first action: the hand goes to the pre-shape of the typed grasp that is its first action, so it
    travels pre-shaped and only closes at the grasp time; then the library's idle-force check on the joints the grasp
    uses (the hand is free now, so a reading here is a sensor that is not zeroed). Returns the record for the log and
    the result: reached, idle_ok (None when the pre-shape was not reached), reason, seconds, angle."""
    hs, lib, grasp, p, run = skill_run(hand, name, kind, a)
    t0 = time.monotonic()
    reached = run.to_preshape(grasp, lib, p)
    used = {j for st in grasp["stages"] for j in st["goals"]} or {j for rule in grasp["held_when"] for j in rule["joints"]}
    idle_ok = run.idle_ok(sorted(FINGERS.index(j) for j in used), p) if reached else None
    hand.write("speed_set", [a.speed] * 6)
    hand.write("force_set", [a.force] * 6)
    return {"event": "preshape", "hand": name, "grasp_type": kind, "reached": reached, "idle_ok": idle_ok,
            "reason": run.reason, "seconds": round(time.monotonic() - t0, 2), "angle": hand.read("angle_act")}


def grasp_line(name, res):
    kind = f" ({res['grasp_type']})" if res.get("grasp_type") else ""
    if res.get("refused"):
        return f"GRASP REFUSED {name}{kind}, nothing {'closed' if kind else 'moved'}: {res['refused']}"
    names = [f for f, c in zip(FINGERS, res["contact"]) if c]  # noqa: B905
    return (f"GRASP {'HELD' if res['held'] else 'EMPTY'} {name}{kind}: contact on {names or 'no joint'}; "
            f"peak force {max(res['peak_force'])}" + (f"; {res['reason']}" if res.get("reason") else ""))


def cmd_grasp(a, hands):
    """Open, then grasp_close; prints HELD, EMPTY or REFUSED (exit code 2) per hand."""
    out, ok = {}, True
    for hand in hands:
        prepare(hand, a)
        hand.write("angle_set", POSES["open"])
        settle(hand, range(6), POSES["open"], a.tol, a.timeout)
        out[hand.name] = res = grasp_close(hand, a)
        ok = ok and res["held"]
        print_snapshot(hand, res)
        print(grasp_line(hand.name, res))
    return 2 if any(r.get("refused") for r in out.values()) else 0 if ok else 1, out


class Playback:
    """Follows the deploy's motion_playing.csv (index,time_ms,time_realtime_ms,time_monotonic_ms,ros_timestamp,playing).

    pattern is a path or a glob (the newest match is used). Rows already in a file when the player starts are skipped,
    so only a playback that starts afterwards counts. t0 is the wall-clock time of the first rising edge: the row's
    own time_realtime_ms when it is a plausible clock reading (a late flush then costs no accuracy), else the time the
    row was seen. stopped turns True when playing falls back to 0.
    """

    def __init__(self, pattern):
        self.pattern, self.path, self.pos, self.buf = os.path.expanduser(pattern), None, 0, ""
        self.old = {p: os.path.getsize(p) for p in glob.glob(self.pattern)}
        self.playing, self.t0, self.lag, self.stopped = False, None, None, False

    def poll(self):
        """Read the rows added since the last call; returns False once the playback has stopped."""
        if self.t0 is None:
            paths = glob.glob(self.pattern)
            newest = max(paths, key=os.path.getmtime) if paths else None
            if newest != self.path:
                self.path, self.pos, self.buf = newest, self.old.get(newest, 0), ""
        if self.path is None:
            return True
        with open(self.path) as f:
            f.seek(self.pos)
            self.buf += f.read()
            self.pos = f.tell()
        lines = self.buf.split("\n")
        self.buf = lines.pop()
        for line in lines:
            cols = line.split(",")
            try:
                wall, playing = float(cols[2]) / 1000.0, float(cols[5]) > 0.5
            except (ValueError, IndexError):
                continue
            now = time.time()
            if playing and not self.playing and self.t0 is None:
                self.t0 = wall if abs(now - wall) < 120.0 else now
                self.lag = now - self.t0
            elif self.playing and not playing:
                self.stopped = True
            self.playing = playing
        return not self.stopped


def load_config(a):
    """Apply --config, a gripper.json as written by GripperCfg.robot_json(): {"hands": {name: {"ip", "port", "unit"}}}
    gives the hands when no --hand was given, "contact_force" the contact force when no --contact-force was given.
    Other keys are ignored.

    >>> a = argparse.Namespace(cmd="grasp", hand=None, config=None, contact_force=None)
    >>> a.hand = ["right=tcp:127.0.0.1"]; load_config(a); a.contact_force
    150
    """
    cfg = {}
    if a.config:
        try:
            with open(a.config) as f:
                cfg = json.load(f)
            if not a.hand:
                a.hand = [f"{n}=tcp:{h['ip']}:{h.get('port', 6000)}#{h.get('unit', 1)}" for n, h in cfg["hands"].items()]
            if a.contact_force is None and "contact_force" in cfg:
                a.contact_force = int(cfg["contact_force"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise HandError(f"--config {a.config}: cannot read the hands ({e!r})") from None
    if a.contact_force is None:
        a.contact_force = CONTACT_FORCE
    if not a.hand:
        raise HandError(f"{a.cmd} needs --hand SPEC or --config FILE")


def write_result(path, data):
    """Write data as JSON to path through a temporary file and a rename: a reader never sees half a file.

    Returns False (and says why) when the file cannot be written.
    """
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, path)
    except OSError as e:
        print(f"ERROR: cannot write {path}: {e}", file=sys.stderr)
        return False
    return True


def parse_track(a, names):
    """Sorted [(t_s, hand name, action)] from --track FILE ({"actions": [{"t_s", "hand", "action"}]}) and --at.

    Any other key in the file or in an action (version, motion, fps, frames, duration_s, arm, before, frame) is ignored.
    """
    return [row[:3] for row in track_rows(a, names)]


def track_rows(a, names):
    """parse_track with the grasp type: sorted [(t_s, hand name, action, grasp type or "")]. A grasp action may name
    a library type: "grasp": "tripod" in the file, T:HAND:grasp:TYPE in --at."""
    rows = []
    try:
        if a.track:
            with open(a.track) as f:
                rows += [(float(r["t_s"]), r["hand"], r["action"], str(r.get("grasp") or "") if r["action"] == "grasp" else "")
                         for r in json.load(f)["actions"]]
        for text in a.at or []:
            parts = text.split(":")
            t, hand, action, kind = parts + [""] * (len(parts) == 3)
            rows.append((float(t), hand, action, kind if action == "grasp" else ""))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise HandError(f"track: cannot read the actions ({e}); --at takes T:HAND:ACTION[:TYPE], e.g. 12.5:right:grasp") from None
    for t, hand, action, _ in rows:
        if t < 0 or hand not in names or action not in TRACK_ACTIONS:
            raise HandError(f"track: bad action {t}:{hand}:{action} (hands {sorted(names)}, actions {TRACK_ACTIONS})")
    if not rows:
        raise HandError("track: no actions given (--track FILE or --at T:HAND:ACTION)")
    return sorted(rows)


def cmd_track(a, hands):
    """Fire timed hand actions from the start of a reference playback (or from now, or from the clock time --t0),
    logging what the hands did.

    grasp = grasp_close; open and release = open the hand. While a hand holds, the lowest force seen on its contact
    joints is tracked and reported at its release. If the playback stops early no further action fires and the hands
    stay as they are. With --start-on epoch no playback is watched: every action fires, one already due at once.
    With --grasps: a hand whose first action is a typed grasp is pre-shaped before anything is waited for, and a
    two-hand type scheduled for two hands at the same t_s runs on both at once. Actions of different hands due at the
    same time, and those pre-shapes, run at the same time (run_together).
    """
    by = {h.name: h for h in hands}
    rows = track_rows(a, by)
    epoch = a.start_on == "epoch"
    if epoch != (a.t0 is not None):
        raise HandError("track: --start-on epoch and --t0 UNIX_SECONDS go together")
    if epoch and a.t0 - time.time() > a.wait:
        raise HandError(f"track: --t0 is {a.t0 - time.time():.0f} s ahead, more than --wait {a.wait:.0f} s; nothing moved")
    a.skill = load_grasps(a.grasps, rows) if a.grasps else None
    if not a.skill and any(kind for _, _, _, kind in rows):
        print("note: actions name a grasp type but no --grasps was given: they run the fixed fingers-then-thumb close")
    for hand in hands:
        prepare(hand, a)
    events, log = [], open(a.log, "a") if a.log else None
    a.progress = prog = {"events": events, "planned": len(rows), "in_progress": None}   # read if interrupted

    def emit(rec, keep=True, wall=None):
        rec = dict(rec, wall=round(time.time(), 3) if wall is None else wall)
        if keep:
            events.append(rec)
        if log:
            log.write(json.dumps(rec) + "\n")
            log.flush()
        return rec

    src = None if a.start_on == "now" or epoch else Playback(a.start_on)   # before the pre-shape: a playback that
    first, pre = {}, {}                                                     # starts during it must still be seen
    prog["preshaped"] = pre      # hand name -> its early pre-shape record
    for t, name, action, kind in rows:
        first.setdefault(name, (kind if action == "grasp" and a.skill else "", t))
    early = [(name, kind, t) for name, (kind, t) in first.items() if kind]
    if early:                    # every such hand at the same time
        prog["in_progress"] = ", ".join(f"preshape:{name}:{kind}" for name, kind, _ in early)
        done = run_together([((by[name],), lambda hand, name=name, kind=kind: (preshape_early(hand, name, kind, a), time.time()))
                             for name, kind, _ in early])
    for k, (name, kind, t) in enumerate(early):
        pre[name] = rec = emit(done[k][0], wall=round(done[k][1], 3))
        print(f"PRESHAPE {name} ({kind}) for the grasp at t={t:.2f}: "
              + (f"reached in {rec['seconds']} s" if rec["idle_ok"] else f"{rec['reason']}; the grasp checks again "
                 "when it fires and pre-shapes then if it still has to"), flush=True)
    prog["in_progress"] = None
    fresh = {n for n, rec in pre.items() if rec["idle_ok"]}   # hands whose idle-force check at the start still counts
    if src:
        print(f"waiting for a playback to start in {a.start_on} (up to {a.wait:.0f} s)", flush=True)
        end = time.monotonic() + a.wait
        while src.t0 is None:
            if time.monotonic() > end:
                raise HandError(f"track: no playback started in {a.start_on} within {a.wait:.0f} s; "
                                + (f"{sorted(pre)} pre-shaped, nothing else moved" if pre else "nothing moved"))
            src.poll()
            time.sleep(a.poll)
    prog["t0"] = t0 = src.t0 if src else a.t0 if epoch else time.time()
    lag = src.lag if src else max(0.0, time.time() - t0)   # epoch: how long after time zero this tool started
    emit({"event": "start", "t0": round(t0, 3), "seen_late_s": round(lag, 3)})
    if epoch:
        due = sum(row[0] <= time.time() - t0 for row in rows)
        print(f"time zero is --t0 {t0:.3f}, {abs(time.time() - t0):.2f} s {'ago' if lag else 'ahead'}; {due} of "
              f"{len(rows)} actions are already due and fire now; no playback is watched", flush=True)
    else:
        print(f"playback started{f' (seen {src.lag:.2f} s after it was logged)' if src else ''}", flush=True)
    holding, fired, sampled, ok = {}, 0, 0.0, True   # holding: hand name -> [contact joints, lowest force on them]

    def fire(t, names, action, kind, typed, check_idle, then, *acting):
        """One action on its hand, or a two-hand grasp on both: [(event record, grasp result or None, wall time)]."""
        rec = {"event": action, "t_s": t, "late_s": round(time.time() - t0 - t, 3)}
        if action != "grasp":
            acting[0].write("angle_set", POSES["open"])
            rec["angle"] = settle(acting[0], range(6), POSES["open"], a.tol, a.timeout)[0]
            results = {names[0]: None}
        elif len(names) == 2:
            results = two_hand_grasp(list(acting), kind, a, check_idle, then)
        else:
            results = {names[0]: typed_grasp(acting[0], names[0], kind, a, check_idle) if typed else grasp_close(acting[0], a)}
        return [(dict(rec, hand=n), res, round(time.time(), 3)) for n, res in results.items()]

    groups, nth = {}, {}         # actions due at the same time run together: the k-th of each hand at that time
    for row in rows:
        nth[row[:2]] = nth.get(row[:2], -1) + 1
        groups.setdefault((row[0], nth[row[:2]]), []).append(row)
    for group in groups.values():
        t = group[0][0]
        while True:
            alive = src is None or src.poll()
            if not alive or time.time() - t0 >= t:
                break
            if time.monotonic() - sampled >= a.sample:
                sampled = time.monotonic()
                for hand in hands:
                    angle, force = hand.read("angle_act"), hand.read("force_act")
                    if hand.name in holding:
                        joints, low = holding[hand.name]
                        holding[hand.name][1] = min([low] + [force[i] for i in joints])
                    emit({"event": "sample", "t_s": round(time.time() - t0, 3), "hand": hand.name, "angle": angle,
                          "force": force}, keep=False)
            time.sleep(max(0.0, min(a.poll, t - (time.time() - t0))))
        if not alive:
            break
        jobs, labels, checks, paired = [], [], {}, set()
        for _, name, action, kind in group:
            if name in paired:
                continue
            typed = bool(action == "grasp" and kind and a.skill)
            both = [name] + [r[1] for r in group if typed and r[1] != name and r[2:] == (action, kind)
                             and not a.skill[1]["grasps"][kind]["stages"]]          # the other hand of a two-hand grasp
            paired.update(both[1:])
            labels.append(f"{t}:{'+'.join(both)}:{action}" + (f":{kind}" if typed else ""))
            # a hand that passed the idle-force check at its pre-shape at the start, free, may already touch the object
            # now: the check is repeated only when that does not hold (idle_check_due); two hands together share it
            due = {n: idle_check_due(by[n], n, kind, a, pre, fresh) for n in both} if typed else {}
            if len(both) == 2 and any(d for d, _ in due.values()):
                due = {n: (True, why if d else "the other hand needs the check") for n, (d, why) in due.items()}
            checks.update(due)
            nxt = min([r for r in rows if r[1] in both and r[0] > t], default=None)   # a two-hand wait ends before it
            then = (t0 + t, nxt[0] - t, f"{nxt[1]} {nxt[2]} at {nxt[0]:.2f} s") if nxt and len(both) == 2 else None
            args = (t, both, action, kind, typed, due[name][0] if typed else True, then)
            jobs.append(([by[n] for n in both], lambda *acting, args=args: fire(*args, *acting)))
        prog["in_progress"] = ", ".join(labels)
        for rec, res, wall in [item for job in run_together(jobs) for item in job]:
            n, late = rec["hand"], rec["late_s"]
            if res is None:
                if n in holding:
                    rec["lowest_force_while_held"] = holding.pop(n)[1]
                print(f"t={t:.2f} late {late:.2f} s  {rec['event']} {n}: angles {rec['angle']}", flush=True)
                emit(rec, wall=wall)
                continue
            rec["grasp_type"] = res.get("grasp_type", "fixed")   # the library type, or the fixed staging
            if n in checks:
                rec.update(idle_check="ran" if checks[n][0] else "skipped", idle_check_why=checks[n][1])
                print(f"  {n}: idle-force check {rec['idle_check']}: {checks[n][1]}", flush=True)
            for key in ("reason", "together_with", "wait_s", "wait_cut_short"):
                if res.get(key) not in (None, ""):
                    rec[key] = res[key]
            joints = [i for i in range(6) if res["contact"][i]]
            holding[n] = [joints, min([res["force_act"][i] for i in joints] or [0])]
            ok = ok and res["held"]
            rec.update(held=res["held"], contact=res["contact"], peak_force=res["peak_force"],
                       angle=res["angle_act"], force=res["force_act"])
            if res.get("refused"):
                rec["refused"] = res["refused"]
            print(f"t={t:.2f} late {late:.2f} s  {grasp_line(n, res)}", flush=True)
            emit(rec, wall=wall)
        prog["in_progress"] = None
        fired += len(group)
    stopped = fired < len(rows)
    refused = any(e.get("refused") for e in events)
    if stopped:
        emit({"event": "playback_stopped", "t_s": round(time.time() - t0, 3), "not_fired": len(rows) - fired})
        print(f"TRACK STOPPED: the playback ended before {len(rows) - fired} of {len(rows)} actions; the hands hold")
    else:
        print(f"TRACK {'DONE' if ok else 'DONE, A GRASP WAS REFUSED' if refused else 'DONE, A GRASP WAS EMPTY'}: "
              f"{fired}/{len(rows)} actions")
    if log:
        log.close()
    return 2 if refused else 0 if ok and not stopped else 1, {
        "t0": t0, "events": events, "stopped_early": stopped, "planned": len(rows), "fired": fired, "preshaped": pre,
        "grasps": [e for e in events if e["event"] == "grasp"],                 # each has held, contact, peak_force
        "still_holding": {n: {"joints": j, "lowest_force": low} for n, (j, low) in holding.items() if j}}


def _interrupt(signum, frame):
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, signal.SIG_IGN)   # one stop is under way: let it finish
    raise Interrupted(signal.Signals(signum).name)


def hold_all(hands):
    """Command every joint of every hand to its measured angle, each over a new connection (the old one may be in the
    middle of a request). Returns {hand name: the angles commanded, or why the hand could not be held}."""
    held, fresh = {}, []
    for hand in hands:
        try:
            hand.close()
            hand = Hand(f"{hand.name}={hand.kind}:{hand.target}#{hand.unit}")
            fresh.append(hand)
            held[hand.name] = [min(max(v, 0), 1000) for v in hand.read("angle_act")]
            hand.write("angle_set", held[hand.name])
        except (HandError, OSError) as e:
            held[hand.name] = f"NOT HELD: {e}"
    hands[:] = fresh
    return held


def interrupted(a, hands, signame):
    """After SIGTERM or SIGINT in grasp or track: hold_all, then (exit code 128 + signal number, result with error)."""
    held, prog = hold_all(hands), getattr(a, "progress", {})
    fired = [f"{e['t_s']}:{e['hand']}:{e['event']}" for e in prog.get("events", []) if e["event"] in TRACK_ACTIONS]
    cur = prog.get("in_progress")
    error = (f"interrupted by {signame}" + (f" during {cur}" if cur else "")
             + (f"; {len(fired)} of {prog['planned']} actions had fired: {fired or 'none'}" if prog else "")
             + f"; every joint was commanded to its measured angle: {held}")
    print(f"INTERRUPTED: {error}", file=sys.stderr, flush=True)
    if getattr(a, "log", None):
        with open(a.log, "a") as f:
            f.write(json.dumps({"event": "interrupted", "signal": signame, "in_progress": cur, "held_at": held,
                                "wall": round(time.time(), 3)}) + "\n")
    return 128 + signal.Signals[signame].value, dict(prog, error=error, interrupted=signame, fired_actions=fired,
                                                     fired=len(fired), held_at=held)


def confirm(a, what):
    if a.yes:
        return True
    if not sys.stdin.isatty():
        print("refusing to move without a terminal to confirm on: pass --yes")
        return False
    return input(f"{what}. Keep fingers and cables clear of the hands. Type yes to move: ").strip() == "yes"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe", help="read-only: find hands")
    p.add_argument("--tcp", nargs="*", help="addresses to try instead of Unitree's G1 defaults")
    p.add_argument("--serial", nargs="*", help="'all' or serial ports to query (a read request is sent to each)")
    p.add_argument("--ids", type=int, nargs="+", default=[1, 2])
    for name, text in (("status", "read-only: print the hand state"), ("clear", "clear latched faults"),
                       ("wiggle", "MOVES each joint a little and back"), ("move", "MOVES all joints to a pose"),
                       ("calibrate", "MOVES: opens the hand, then zeroes the fingertip force sensors"),
                       ("grasp", "MOVES: opens, closes the fingers, then the thumb; reports HELD or EMPTY"),
                       ("track", "MOVES: timed open/grasp/release actions from the start of a reference playback")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--hand", action="append", required=name not in ("grasp", "track"), metavar="[name=]spec")
        p.add_argument("--json", help="also write the result to this file")
        if name == "status":
            p.add_argument("--watch", type=float, default=0.0, help="repeat for this many seconds")
        if name in MOVING:
            p.add_argument("--speed", type=int, default=300, help="0-1000 (default 300)")
            p.add_argument("--force", type=int, default=1000 if name == "calibrate" else 500,
                           help="fingertip force limit, 0-1000 g (default 500; calibrate 1000)")
            p.add_argument("--tol", type=int, default=30, help="angle tolerance for 'arrived'")
            p.add_argument("--timeout", type=float, default=4.0, help="seconds to wait for one motion")
            p.add_argument("--yes", action="store_true", help="do not ask before moving")
        if name == "calibrate":
            p.add_argument("--wait", type=float, default=10.0, help="seconds to leave the hand alone after the command")
            p.add_argument("--max-idle", type=int, default=50, help="largest idle force reading that counts as zeroed")
        if name == "track":
            p.add_argument("--at", action="append", metavar="T:HAND:ACTION[:TYPE]",
                           help="e.g. 12.5:right:grasp, or 12.5:right:grasp:tripod with --grasps; repeatable")
            p.add_argument("--track", help='JSON file: {"actions": [{"t_s": 12.5, "hand": "right", "action": "grasp"}]}; '
                                           'a grasp may add "grasp": "TYPE" (see --grasps)')
            p.add_argument("--grasps", metavar="FILE",
                           help="grasp library JSON (the file hand_skill.py --grasps reads): a grasp action that names "
                                "a type runs that type's pre-shape and staged contact-stop close from hand_skill.py, "
                                "with the library's numbers; a hand whose first action is such a grasp pre-shapes "
                                "when track starts; a two-hand type needs both hands at the same time. Without it a "
                                "type is ignored")
            p.add_argument("--start-on", default="now", metavar="now|epoch|CSV",
                           help="time zero: now; or the playback start in this motion_playing.csv (path or glob); or "
                                "epoch = the clock time --t0. With epoch no playback is watched: actions already due "
                                "fire at once, and actions KEEP FIRING if the controller stops")
            p.add_argument("--t0", type=float, metavar="UNIX_SECONDS",
                           help="with --start-on epoch: time zero on this computer's clock, e.g. 1765200000.123")
            p.add_argument("--result", metavar="FILE",
                           help="write the final result as JSON (t0, events, grasps with held, exit_code; or error), "
                                "through a temporary file and a rename")
            p.add_argument("--wait", type=float, default=600.0,
                           help="seconds to wait for the playback to start (epoch: how far ahead --t0 may be)")
            p.add_argument("--sample", type=float, default=0.2, help="seconds between logged hand readings")
            p.add_argument("--grasp-margin", type=float, default=0.5,
                           help="a two-hand grasp stops waiting for contact this many seconds (plus its settle pauses) "
                                "before the next scheduled action of those hands (default 0.5)")
            p.add_argument("--log", help="append every event and reading to this file, one JSON object per line")
        if name in ("grasp", "track"):
            p.add_argument("--config", metavar="FILE",
                           help="gripper.json (GripperCfg.robot_json()): its hands when no --hand is given, and its "
                                "contact_force when no --contact-force is given")
            p.add_argument("--fingers", type=int, default=0, help="commanded angle of the four fingers (default 0)")
            p.add_argument("--thumb-rot", type=int, default=0, help="commanded thumb rotation (default 0)")
            p.add_argument("--thumb-bend", type=int, default=0, help="commanded thumb bend (default 0)")
            p.add_argument("--contact-force", type=int,
                           help=f"fingertip force at which a joint stops closing (default {CONTACT_FORCE})")
            p.add_argument("--poll", type=float, default=0.03, help="seconds between force readings while closing")
            p.add_argument("--idle-fraction", type=float, default=0.5,
                           help="refuse a grasp (exit 2) when an open joint about to close already reads this fraction "
                                "of --contact-force: its force sensor is not zeroed, run calibrate (default 0.5; 0 = no check)")
        if name == "wiggle":
            p.add_argument("--delta", type=int, default=200, help="how far each joint moves, of 1000 (default 200)")
            p.add_argument("--joints", nargs="+", choices=FINGERS, help="only these joints")
        if name == "move":
            g = p.add_mutually_exclusive_group(required=True)
            g.add_argument("--pose", choices=sorted(POSES))
            g.add_argument("--angles", type=int, nargs=6, metavar="A", help="six angles 0-1000 (1000 open), -1 = leave")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "probe":
            return cmd_probe(a)
        if a.cmd == "track" and a.result and os.path.exists(a.result):
            try:
                os.remove(a.result)   # a result left by an earlier run must not be taken for this one
            except OSError as e:
                raise HandError(f"--result {a.result}: cannot remove the old file ({e.strerror})") from None
        if a.cmd in ("grasp", "track"):
            load_config(a)
        if a.cmd in MOVING and not confirm(a, f"About to {a.cmd} {', '.join(a.hand)}"):
            return 2
        hands, old = [Hand(s) for s in a.hand], {}
        try:
            if a.cmd in ("grasp", "track"):   # SIGTERM / SIGINT: hold every joint where it is, then report and exit
                try:
                    old = {s: signal.signal(s, _interrupt) for s in (signal.SIGTERM, signal.SIGINT)}
                except ValueError:            # not the main thread: signals keep their usual effect
                    pass
            code, out = {"status": cmd_status, "clear": cmd_clear, "wiggle": cmd_wiggle, "move": cmd_move,
                         "calibrate": cmd_calibrate, "grasp": cmd_grasp, "track": cmd_track}[a.cmd](a, hands)
        except Interrupted as e:
            code, out = interrupted(a, hands, str(e))
        except HandError as e:
            if a.cmd in ("grasp", "track") and any(h.moved for h in hands):   # best effort, as hand_skill.py does
                e.held_at = hold_all(hands)
                print(f"after the error every joint was commanded to its measured angle: {e.held_at}", file=sys.stderr)
            raise
        finally:
            for s, h in old.items():
                signal.signal(s, h)
            for hand in hands:
                hand.close()
        if a.json:
            with open(a.json, "w") as f:
                json.dump({"cmd": a.cmd, "stamp": time.strftime("%Y%m%d_%H%M%S"), "hands": out}, f, indent=1)
        if getattr(a, "result", None) and not write_result(a.result, dict(out, cmd=a.cmd, exit_code=code)):
            return 2
        return code
    except HandError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        if getattr(a, "result", None):
            write_result(a.result, dict({"cmd": a.cmd, "exit_code": 2, "error": str(e)},
                                        **({"held_at": e.held_at} if hasattr(e, "held_at") else {})))
        return 2


if __name__ == "__main__":
    sys.exit(main())
