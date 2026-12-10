#!/usr/bin/env python
"""Measure a live UI server (ticket M9) as a headless browser would see it: emit-to-browser latency of every event,
the live camera stream's frame rate and frame age, and (``--replay-check``) whether a fetched run replays the same way.

Live: connect BEFORE the episode starts emitting (the server waits for ``events.jsonl``), so every event is received
as it happens. The server's clock offset is estimated from ``/api/time`` (fastest of ``--clock-rounds`` round trips),
so the numbers also hold through an ``ssh -L`` tunnel from another host. Latency = receive time (server clock) -
``event.t_wall`` (stamped by the emitter in the episode process). The MJPEG reader records every part's ``X-Frame``
(``f<step>.jpg``) and ``X-Frame-Mtime``; fps is reported over the whole stream and over the 1 s bins in which at least
one new frame arrived (the sim does not step while the agent's model is thinking, so no frames are made then).

Examples:
    .envs/sonic/bin/python scripts/ui/measure_live.py --url http://127.0.0.1:8200 --camera world --out logs/live_measure.json
    python scripts/ui/measure_live.py --replay-check outputs/<cluster>/<branch>/runs/ui/live_sort/t200_sort_L0_s0 \
        --received logs/live_measure.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def percentiles(v: list[float], ps: tuple[int, ...] = (50, 90, 99)) -> dict[str, float | None]:
    """Nearest-rank percentiles, min, max and count of ``v`` (None when empty).

    Example:
        >>> percentiles([1.0, 2.0, 3.0, 4.0])
        {'n': 4, 'min': 1.0, 'p50': 2.0, 'p90': 4.0, 'p99': 4.0, 'max': 4.0}
    """
    s = sorted(v)
    out: dict[str, Any] = {"n": len(s), "min": s[0] if s else None}
    for p in ps:
        out[f"p{p}"] = None if not s else s[min(len(s) - 1, max(0, -(-p * len(s) // 100) - 1))]
    out["max"] = s[-1] if s else None
    return out


def parse_mjpeg(buf: bytearray) -> tuple[dict[str, str], bytes] | None:
    """Pop one complete part (headers, JPEG) from the front of a ``multipart/x-mixed-replace`` buffer, or None.

    Example:
        >>> from agentic_humanoids.ui.frames import mjpeg_part
        >>> b = bytearray(mjpeg_part(b"JPG", {"X-Frame": "f000002.jpg"}) + b"--ahfr")
        >>> h, body = parse_mjpeg(b); h["X-Frame"], body, bytes(b)
        ('f000002.jpg', b'JPG', b'--ahfr')
    """
    start = buf.find(b"--")
    if start < 0:
        return None
    hend = buf.find(b"\r\n\r\n", start)
    if hend < 0:
        return None
    lines = bytes(buf[start:hend]).decode("latin-1").split("\r\n")[1:]
    h = dict(ln.split(": ", 1) for ln in lines if ": " in ln)
    n = int(h.get("Content-Length", "-1"))
    if n < 0 or len(buf) < hend + 4 + n + 2:
        return None
    body = bytes(buf[hend + 4 : hend + 4 + n])
    del buf[: hend + 4 + n + 2]
    return h, body


def frame_stats(frames: list[dict[str, Any]], every_n: int = 2) -> dict[str, Any]:
    """fps (whole stream and over 1 s bins with a new frame), frame age and frames skipped, from MJPEG receipts
    ``{"t_recv", "mtime", "name"}`` (server clock).

    Example:
        >>> fr = [{"t_recv": 10.0 + 0.04 * k, "mtime": 9.99 + 0.04 * k, "name": f"f{2 * k + 2:06d}.jpg"} for k in range(50)]
        >>> s = frame_stats(fr); s["n_frames"], s["fps_active_bins"]["p50"], s["skipped_frames"], s["age_ms"]["p50"]
        (50, 25, 0, 10.0)
    """
    if not frames:
        return {"n_frames": 0}
    t = [f["t_recv"] for f in frames]
    span = t[-1] - t[0]
    bins: dict[int, int] = {}
    for x in t:
        bins[int(x - t[0])] = bins.get(int(x - t[0]), 0) + 1
    steps = [int(f["name"][1:7]) for f in frames if f["name"][1:7].isdigit()]
    gaps = [b - a for a, b in zip(steps, steps[1:])]
    return {"n_frames": len(frames), "span_s": round(span, 2), "fps_overall": round((len(t) - 1) / span, 2) if span > 0 else None,
            "fps_active_bins": percentiles(list(bins.values())), "n_active_bins": len(bins),
            "skipped_frames": sum(max(0, g // every_n - 1) for g in gaps),
            "age_ms": percentiles([round(1000 * (f["t_recv"] - f["mtime"]), 1) for f in frames])}  # fmt: skip


async def clock_offset(base: str, rounds: int) -> dict[str, float]:
    """Server clock - local clock (s) from the fastest ``/api/time`` round trip.

    Example: ``asyncio.run(clock_offset("http://127.0.0.1:8200", 5))`` -> ``{"offset_s": 0.0001, "rtt_s": 0.0012}``.
    """
    import httpx

    best = None
    async with httpx.AsyncClient() as c:
        for _ in range(rounds):
            t0 = time.time()
            r = (await c.get(base + "/api/time")).json()
            t1 = time.time()
            if best is None or t1 - t0 < best["rtt_s"]:
                best = {"rtt_s": t1 - t0, "offset_s": r["t"] - (t0 + t1) / 2}
    return {k: round(v, 6) for k, v in best.items()}


async def read_events(base: str, off: float, out: list[dict[str, Any]], info: dict[str, Any], retries: int = 20) -> None:
    """Receive every event of a live run; ``out`` gets ``{"event", "t_recv", "t_send"}`` (server clock). A dropped
    connection (a stalled tunnel) reconnects with ``resume_from`` / ``state_from`` as the page does; ``info["reconnects"]``
    counts them.

    Example: see the module docstring.
    """
    import websockets

    info.setdefault("reconnects", 0)
    for attempt in range(retries + 1):
        nxt = out[-1]["event"]["seq"] + 1 if out else 0
        url = base.replace("http", "ws", 1) + f"/ws?resume_from={nxt}&state_from={info.get('state_rows', 0)}"
        try:
            async with websockets.connect(url, max_size=None) as ws:
                t_conn = time.time() + off
                async for raw in ws:
                    t = time.time() + off
                    m = json.loads(raw)
                    if m["type"] == "hello":
                        info["hello"] = m
                    elif m["type"] == "event":
                        out.append({"event": m["event"], "t_recv": t, "t_send": m.get("t_send"), "t_conn": t_conn})
                    elif m["type"] == "state":
                        info["state_rows"] = info.get("state_rows", 0) + len(m["rows"])
                        info.setdefault("state_lag_ms", []).extend(round(1000 * (t - r["t_wall"]), 1) for r in m["rows"])
                    elif m["type"] == "end":
                        info["end"] = m
                        return
        except (OSError, websockets.exceptions.WebSocketException) as e:
            info["reconnects"] += 1
            info.setdefault("disconnects", []).append({"t": round(time.time() + off, 3), "error": f"{type(e).__name__}: {e}"[:200]})
            await asyncio.sleep(min(1.0 + attempt, 5.0))
    raise RuntimeError(f"gave up after {retries} reconnects")


async def read_mjpeg(base: str, camera: str, off: float, out: list[dict[str, Any]], info: dict[str, Any],
                     max_s: float = 0.0) -> None:  # fmt: skip
    """Read ``/live/mjpeg/<camera>`` until the server ends it (or ``max_s`` s after the first frame, when > 0); ``out``
    gets one receipt per frame.

    Example: see the module docstring.
    """
    import httpx

    buf = bytearray()
    async with httpx.AsyncClient(timeout=None) as c:
        while "end" not in info and not out:  # the run may not be recording yet: retry until frames come
            async with c.stream("GET", f"{base}/live/mjpeg/{camera}") as r:
                async for chunk in r.aiter_bytes():
                    buf.extend(chunk)
                    while (p := parse_mjpeg(buf)) is not None:
                        h, body = p
                        out.append({"t_recv": time.time() + off, "mtime": float(h.get("X-Frame-Mtime", "nan")),
                                    "name": h.get("X-Frame", ""), "bytes": len(body)})  # fmt: skip
                    if max_s > 0 and out and out[-1]["t_recv"] - out[0]["t_recv"] > max_s:
                        return
            if not out:
                await asyncio.sleep(1.0)


async def measure(a: argparse.Namespace) -> dict[str, Any]:
    """Run the event and MJPEG readers until the run ends; returns the report.

    Example: see the module docstring.
    """
    base = a.url.rstrip("/")
    clk = await clock_offset(base, a.clock_rounds)
    evs: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    info: dict[str, Any] = {}
    tasks = [asyncio.create_task(read_events(base, clk["offset_s"], evs, info))]
    if a.camera:
        tasks.append(asyncio.create_task(read_mjpeg(base, a.camera, clk["offset_s"], frames, info, a.video_s)))
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=a.timeout_s)
    live = [e for e in evs if e["event"]["t_wall"] >= e["t_conn"]]  # emitted while connected (no reconnect backlog)
    lat = [round(1000 * (e["t_recv"] - e["event"]["t_wall"]), 2) for e in live]
    srv = [round(1000 * (e["t_send"] - e["event"]["t_wall"]), 2) for e in live if e["t_send"] is not None]
    return {"url": base, "clock": clk,
            "n_events": len(evs), "n_events_live": len(live), "latency_ms": percentiles(lat),
            "latency_server_side_ms": percentiles(srv),
            "state_rows": info.get("state_rows", 0), "state_lag_ms": percentiles(info.get("state_lag_ms", [])),
            "end": info.get("end"), "reconnects": info.get("reconnects", 0), "disconnects": info.get("disconnects", []),
            "camera": a.camera, "video": frame_stats(frames, a.every_n),
            "frames": [{k: f[k] for k in ("name", "t_recv", "mtime", "bytes")} for f in frames],
            "received": [e["event"] for e in evs]}  # fmt: skip


def replay_check(run_dir: str, received_file: str) -> dict[str, Any]:
    """Replay ``run_dir`` through the replay server (speed 0) and compare it with the events received live.

    Example:
        >>> import tempfile
        >>> from agentic_humanoids.common.runs import repo_root
        >>> run = repo_root() / "tests/fixtures/ui/sort3_out_of_reach"
        >>> rec = [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines()]
        >>> f = Path(tempfile.mkdtemp()) / "m.json"; _ = f.write_text(json.dumps({"received": rec}))
        >>> r = replay_check(str(run), str(f)); r["identical"], r["n_replayed"]
        (True, 54)
    """
    from fastapi.testclient import TestClient

    from agentic_humanoids.ui.config import load_ui_config
    from agentic_humanoids.ui.server import create_app

    received = json.loads(Path(received_file).read_text())["received"]
    c = TestClient(create_app(run_dir, load_ui_config(["replay.speed=0"])))
    got = []
    with c.websocket_connect("/ws?resume_from=0") as ws:
        while True:
            m = ws.receive_json()
            if m["type"] == "event":
                got.append(m["event"])
            elif m["type"] == "end":
                break
    diff = [i for i, (x, y) in enumerate(zip(got, received)) if x != y]
    return {"n_replayed": len(got), "n_received_live": len(received), "identical": got == received,
            "first_differences": diff[:5], "problems": c.get("/api/run").json()["problems"]}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    """Measure (default) or ``--replay-check``; writes ``--out`` JSON and prints a summary."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8200")
    ap.add_argument("--camera", default="world", help="live camera to read ('' = none)")
    ap.add_argument("--every-n", type=int, default=2, help="control steps per captured frame (video.world_camera.every_n_steps)")
    ap.add_argument("--video-s", type=float, default=0.0, help="stop reading frames this long after the first (0 = whole run)")
    ap.add_argument("--clock-rounds", type=int, default=7)
    ap.add_argument("--timeout-s", type=float, default=7200.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--replay-check", default=None, help="run folder to replay and compare with --received")
    ap.add_argument("--received", default=None, help="a measure_live --out JSON (its 'received' events)")
    a = ap.parse_args(argv)
    if a.replay_check:
        rep = replay_check(a.replay_check, a.received)
        print(json.dumps(rep, indent=1))
        return 0 if rep["identical"] else 1
    rep = asyncio.run(measure(a))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("received", "frames")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
