#!/usr/bin/env python3
"""A fake Inspire RH56 hand for dry runs and tests of inspire_hand.py: no hardware, Python 3.8+ standard library only.

Six joints move toward angle_set at speed_set (speed 1000 = full stroke in 0.8 s); joints listed in --stuck never
move and report a stall. A joint blocked by an object (FakeHand(block=...)) reads a force that keeps rising while it is
commanded further closed, past force_set, as measured on the real hand; it holds its force once the command stops. Serves the same three wire protocols as the real hands.

Usage:
  inspire_hand_sim.py tcp [--port 6000] [--stuck index]         # Modbus TCP on 127.0.0.1
  inspire_hand_sim.py pty --protocol serial|rtu [--stuck index] # a pseudo serial port; prints its path
Then, in another terminal:
  inspire_hand.py wiggle --yes --hand right=tcp:127.0.0.1:6000
Sample output:
  fake hand (Modbus TCP) on 127.0.0.1:6000
"""
from __future__ import annotations

import argparse
import os
import select
import socket
import struct
import threading
import time

FINGERS = ("pinky", "ring", "middle", "index", "thumb_bend", "thumb_rot")
WORDS = {1474: "pos_set", 1486: "angle_set", 1498: "force_set", 1522: "speed_set", 1534: "pos_act", 1546: "angle_act",
         1582: "force_act", 1594: "current"}
BYTES = {1606: "err", 1612: "status", 1618: "temp"}
FULL_STROKE_S = 0.8
FORCE_RAMP, FORCE_MAX = 5000, 4000   # a blocked finger: force rise per second while commanded on, and its cap


class FakeHand:
    """Register-level model of one hand.

    >>> h = FakeHand(); h.write_regs(1486, [500] * 6); h.step(10.0); h.read_regs(1546, 6)
    [500, 500, 500, 500, 500, 500]
    """

    def __init__(self, hand_id=1, stuck=(), angles=(1000,) * 6, force=(0,) * 6, block=None):
        self.hand_id, self.stuck = hand_id, set(stuck)
        self.block = block or {}   # joint index -> angle where an object stops it from closing further
        self.f = {n: [0] * 6 for n in list(WORDS.values()) + list(BYTES.values())}
        self.f["angle_act"], self.f["angle_set"] = list(angles), list(angles)
        self.f["speed_set"], self.f["force_set"] = [1000] * 6, [500] * 6
        self.f["status"], self.f["temp"], self.f["force_act"] = [2] * 6, [30] * 6, list(force)   # force: idle offsets
        self.angle = [float(a) for a in angles]
        self.press = [0.0] * 6     # force of each blocked joint on its object
        self.clears, self.last = 0, time.monotonic()
        self.lock = threading.Lock()

    def step(self, dt=None):
        now = time.monotonic()
        dt, self.last = (now - self.last if dt is None else dt), now
        for i, name in enumerate(FINGERS):
            goal = self.f["angle_set"][i]
            gap = 0.0 if goal < 0 else goal - self.angle[i]
            if i in self.block and gap < 0 and self.angle[i] <= self.block[i]:   # pressing on the object
                self.press[i] = min(FORCE_MAX, self.press[i] + FORCE_RAMP * dt)   # keeps rising past force_set
                self.f["force_act"][i], self.f["current"][i] = int(self.press[i]), 300
                self.f["status"][i] = 3 if self.press[i] >= self.f["force_set"][i] else 1
            elif abs(gap) < 0.5:
                self.f["status"][i], self.f["current"][i] = 2, 0
            elif name in self.stuck:
                self.f["status"][i], self.f["err"][i], self.f["current"][i] = 6, 1, 900
            else:
                move = min(abs(gap), self.f["speed_set"][i] / FULL_STROKE_S * dt)
                self.angle[i] += move if gap > 0 else -move
                if i in self.block:
                    self.angle[i], self.f["force_act"][i], self.press[i] = max(self.angle[i], self.block[i]), 0, 0.0
                self.f["status"][i], self.f["current"][i] = (0 if gap > 0 else 1), 200
            self.f["angle_act"][i] = self.f["pos_act"][i] = int(round(self.angle[i]))

    # Modbus view: one register per value; err/status/temp packed two per register (high byte first)
    def read_regs(self, addr, n):
        with self.lock:
            self.step()
            out = []
            for a in range(addr, addr + n):
                out.append(self._reg(a))
            return out

    def _reg(self, a):
        if a == 1000:
            return self.hand_id
        for base, name in WORDS.items():
            if base <= a < base + 6:
                return self.f[name][a - base] & 0xFFFF
        for base, name in BYTES.items():
            if base <= a < base + 3:
                k = 2 * (a - base)
                return self.f[name][k] << 8 | self.f[name][k + 1]
        return 0

    def write_regs(self, addr, values):
        with self.lock:
            self.step()
            for k, v in enumerate(values):
                a = addr + k
                v = v - 0x10000 if v >= 0x8000 else v
                if a == 1004 and v == 1:
                    self.f["err"], self.clears = [0] * 6, self.clears + 1
                if a == 1009 and v == 1 and min(self.f["angle_act"]) >= 990:   # force calibration: open hand only
                    self.f["force_act"] = [0] * 6
                for base, name in WORDS.items():
                    if base <= a < base + 6 and name.endswith("_set"):
                        self.f[name][a - base] = v

    # Inspire serial view: byte addresses, little-endian words
    def read_mem(self, addr, n):
        with self.lock:
            self.step()
            return bytes(self._byte(a) for a in range(addr, addr + n))

    def _byte(self, a):
        if a == 1000:
            return self.hand_id
        for base, name in WORDS.items():
            if base <= a < base + 12:
                return (self.f[name][(a - base) // 2] & 0xFFFF) >> (8 * ((a - base) % 2)) & 0xFF
        for base, name in BYTES.items():
            if base <= a < base + 6:
                return self.f[name][a - base]
        return 0

    def write_mem(self, addr, data):
        if addr == 1004:
            return self.write_regs(1004, [data[0]])
        for base in WORDS:
            if base <= addr < base + 12 and (addr - base) % 2 == 0:
                vals = struct.unpack(f"<{len(data) // 2}H", data)
                return self.write_regs(base + (addr - base) // 2, list(vals))


def crc16(data):
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def modbus_reply(hand, pdu):
    """Reply PDU for a Modbus request PDU (functions 3, 6 and 16)."""
    fc = pdu[0]
    if fc == 3:
        addr, n = struct.unpack(">HH", pdu[1:5])
        return struct.pack(f">BB{n}H", 3, 2 * n, *hand.read_regs(addr, n))
    if fc == 6:
        addr, value = struct.unpack(">HH", pdu[1:5])
        hand.write_regs(addr, [value])
        return pdu
    if fc == 16:
        addr, n, _ = struct.unpack(">HHB", pdu[1:6])
        hand.write_regs(addr, list(struct.unpack(f">{n}H", pdu[6:6 + 2 * n])))
        return pdu[:5]
    return bytes([fc | 0x80, 1])


def serve_tcp(hand, port=0, host="127.0.0.1"):
    """Serve Modbus TCP in a background thread; returns (port, stop)."""
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(4)
    done = threading.Event()

    def client(conn):
        with conn:
            while not done.is_set():
                head = conn.recv(7, socket.MSG_WAITALL)
                if len(head) < 7:
                    return
                tid, _, length, unit = struct.unpack(">HHHB", head)
                rep = modbus_reply(hand, conn.recv(length - 1, socket.MSG_WAITALL))
                conn.sendall(struct.pack(">HHHB", tid, 0, len(rep) + 1, unit) + rep)

    def accept():
        srv.settimeout(0.2)
        while not done.is_set():
            try:
                conn, _ = srv.accept()
            except OSError:
                continue
            threading.Thread(target=client, args=(conn,), daemon=True).start()
        srv.close()

    threading.Thread(target=accept, daemon=True).start()
    return srv.getsockname()[1], done.set


def serve_pty(hand, protocol, echo=False):
    """Serve the Inspire serial protocol or Modbus RTU on a pseudo serial port; returns (path, stop).

    echo=True repeats every request before the reply, like RS-485 adapters that hear their own transmission.
    """
    master, slave = os.openpty()
    done = threading.Event()

    def reply(buf):
        """(reply, bytes consumed) for the first whole request in buf, else (None, 0)."""
        if protocol == "serial":
            if len(buf) < 4 or len(buf) < buf[3] + 5:
                return None, 0
            n = buf[3] + 5
            unit, cmd, addr, data = buf[2], buf[4], buf[5] | buf[6] << 8, buf[7:n - 1]
            if unit != hand.hand_id or sum(buf[2:n - 1]) & 0xFF != buf[n - 1]:
                return b"", n
            if cmd == 0x11:
                body = bytes([unit, data[0] + 3, cmd, buf[5], buf[6]]) + hand.read_mem(addr, data[0])
            else:
                hand.write_mem(addr, data)
                body = bytes([unit, 4, cmd, buf[5], buf[6], 1])
            return b"\x90\xEB" + body + bytes([sum(body) & 0xFF]), n
        if len(buf) < 8 or (buf[1] == 16 and len(buf) < 9 + buf[6]):
            return None, 0
        n = 9 + buf[6] if buf[1] == 16 else 8
        if buf[0] != hand.hand_id or crc16(buf[:n - 2]) != struct.unpack("<H", buf[n - 2:n])[0]:
            return b"", n
        rep = bytes([buf[0]]) + modbus_reply(hand, buf[1:n - 2])
        return rep + struct.pack("<H", crc16(rep)), n

    def loop():
        buf = b""
        while not done.is_set():
            if select.select([master], [], [], 0.1)[0]:
                buf += os.read(master, 256)
            rep, n = reply(buf)
            if n:
                os.write(master, (buf[:n] if echo else b"") + rep)
                buf = buf[n:]
        os.close(master)
        os.close(slave)

    threading.Thread(target=loop, daemon=True).start()
    return os.ttyname(slave), done.set


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["tcp", "pty"])
    ap.add_argument("--port", type=int, default=6000)
    ap.add_argument("--protocol", choices=["serial", "rtu"], default="serial")
    ap.add_argument("--stuck", nargs="*", default=[], choices=FINGERS)
    a = ap.parse_args()
    hand = FakeHand(stuck=a.stuck)
    if a.mode == "tcp":
        print(f"fake hand (Modbus TCP) on 127.0.0.1:{serve_tcp(hand, a.port)[0]}", flush=True)
    else:
        print(f"fake hand ({a.protocol}) on {serve_pty(hand, a.protocol)[0]}", flush=True)
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
