"""Standalone (stdlib only) receiver of Livox MID-360 UDP packets: listen, write the raw packets to stdout, exit.

It is the remote half of :func:`agentic_humanoids.perception.sensors.livox.capture_ssh`: the packets of the head LiDAR
go to one host of the robot network (the host IP configured IN the LiDAR, typically PC2), so the workstation sends this
file over ssh to that host (``ssh <login> python3 - --port 56301 ... < livox_dump.py``: nothing is installed there)
and parses the bytes it gets back. It only RECEIVES: it never sends a byte to the LiDAR, so the LiDAR's IP, host and
mode are never changed.

Output (stdout, binary): one record per packet, ``<dH`` (arrival time s, length) + the packet bytes. Status (stderr):
one JSON line ``{"ok", "packets", "error", "errno"}``. Exit code 0 = bound and listened (even with 0 packets),
3 = the port could not be bound (another program owns it: ``errno`` 98 EADDRINUSE).

Example (loopback: one fake packet sent to the dump while it listens)::

    python3 livox_dump.py --port 56301 --secs 0.5 > dump.bin      # on the host the LiDAR sends to
"""

from __future__ import annotations

import argparse
import json
import select
import socket
import struct
import sys
import time

REC = struct.Struct("<dH")


def main(argv: list[str] | None = None) -> int:
    """Listen ``--secs`` seconds on ``--port`` and dump the packets (module docstring); returns the exit code.

    Example::

        main(["--port", "56301", "--secs", "0.2"])      # 0 (writes the records to stdout)
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=56301)
    ap.add_argument("--secs", type=float, default=0.5)
    ap.add_argument("--src", default="", help="only packets from this LiDAR address")
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--multicast", default="", help="join this group first (a LiDAR configured for multicast)")
    ap.add_argument("--reuse-port", action="store_true", help="SO_REUSEPORT: share a bound port (Linux then SPLITS packets)")
    ap.add_argument("--max-packets", type=int, default=20000)
    a = ap.parse_args(argv)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if a.reuse_port and hasattr(socket, "SO_REUSEPORT"):
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
    try:
        s.bind((a.bind, a.port))
    except OSError as e:
        sys.stderr.write(json.dumps({"ok": False, "packets": 0, "error": str(e), "errno": e.errno}) + "\n")
        return 3
    if a.multicast:
        s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, socket.inet_aton(a.multicast) + socket.inet_aton("0.0.0.0"))
    out, n, end = sys.stdout.buffer, 0, time.monotonic() + a.secs
    while n < a.max_packets:
        left = end - time.monotonic()
        if left <= 0 or not select.select([s], [], [], left)[0]:
            break
        buf, addr = s.recvfrom(65535)
        if a.src and addr[0] != a.src:
            continue
        out.write(REC.pack(time.time(), len(buf)) + buf)
        n += 1
    out.flush()
    sys.stderr.write(json.dumps({"ok": True, "packets": n, "error": None, "errno": None}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
