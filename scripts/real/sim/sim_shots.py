#!/usr/bin/env python
"""Screenshots of the real UI driving the sim robot (headless Chromium), each paired with a MuJoCo ground-truth render.

The browser does what a user does: optionally clicks a button (``--click '#btn-bringup'``: Init) or types a command
into the chat box and presses Send (``--say "pick up the box"``); browser confirm dialogs are accepted. Then it saves
a page screenshot every ``--every`` seconds (``<out>/<name>_NN.png``) and, for each, drops ``<name>_NN.req`` in the
sim robot's ``--shot-dir`` (``scripts/real/sim/sim_robot.py`` answers with ``<name>_NN_mujoco.png``: a third-person
view beside the head camera). It stops after ``--duration`` seconds or once the page text contains ``--until`` (one
of its ``|``-separated alternatives) more often than when the action was taken. ``--video out.mp4`` also records the whole page at real time (Playwright's
``record_video`` at ``--width`` x ``--height``, default 1920x1080, converted with ffmpeg to a constant ``--video-fps``);
a recording of a whole task (minutes) is kept when it is stopped (SIGTERM / Ctrl-C / its tmux session closed: SIGHUP) or the page errors: the browser
context is always closed (Playwright writes the video only then) and converted. ``--layout dash`` opens the
one-screen layout (chat over the Plan view | scene camera over the head camera), ``--every 0`` takes no periodic screenshots.

Needs only Playwright + its Chromium, so it runs from its own venv (as ``scripts/ui/capture_page.py``)::

    PLAYWRIGHT_BROWSERS_PATH=.tmp/pw_browsers .tmp/pw_venv/bin/python scripts/real/sim/sim_shots.py \\
        --url http://127.0.0.1:8202 --out logs/sim_robot/shots_ui --shot-dir logs/sim_robot/shots \\
        --name 02_init --click '#btn-bringup' --every 6 --duration 120 --until "init: robot standing"

Example (the pure helper)::

    >>> shot_name("02_init", 3)
    '02_init_03'
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path


def shot_name(name: str, k: int) -> str:
    """File stem of the ``k``-th capture (example: module docstring)."""
    return f"{name}_{k:02d}"


def parse_cpus(spec: str) -> set[int]:
    """Cores of a ``taskset``-style list.

    >>> sorted(parse_cpus("14-16,20"))
    [14, 15, 16, 20]
    """
    out: set[int] = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def page_url(url: str, layout: str | None) -> str:
    """The page URL with the layout switch (``?layout=dash|page``; None keeps the configured one).

    >>> page_url("http://127.0.0.1:8202", "dash"), page_url("http://h:1/?x=1", "page"), page_url("http://h:1", None)
    ('http://127.0.0.1:8202/?layout=dash', 'http://h:1/?x=1&layout=page', 'http://h:1')
    """
    if not layout:
        return url
    if "?" in url:
        return f"{url}&layout={layout}"
    return f"{url.rstrip('/')}/?layout={layout}"


def to_mp4(webm: str | Path, out: str | Path, fps: int) -> None:
    """Playwright's webm (variable frame rate, real time) -> H.264 mp4 at a constant ``fps`` (even size, faststart)."""
    import subprocess

    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(webm), "-vf", f"fps={fps},scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart",
                    str(out)], check=True)  # fmt: skip


def main() -> None:  # noqa: C901 (one browser session)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8202")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shot-dir", default=None, help="sim_robot.py --shot-dir (ground-truth render requests)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--click", default=None, help="CSS selector to click once the page is up")
    ap.add_argument("--say", default=None, help="text to type into #instruction, then #btn-start")
    ap.add_argument("--every", type=float, default=6.0, help="seconds between screenshots (0: only the final one)")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--until", default=None, help="stop once the page text contains this ('|' = alternatives)")
    ap.add_argument("--video", default=None, help="also record the page to this .mp4 (real time)")
    ap.add_argument("--video-fps", type=int, default=25, help="constant frame rate of the mp4")
    ap.add_argument("--tail", type=float, default=8.0, help="seconds recorded after --until matched")
    ap.add_argument("--settle", type=float, default=6.0, help="seconds before the first action (camera, 3D view)")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--layout", choices=["dash", "page"], default=None, help="?layout= of the page (default: the configured one)")
    ap.add_argument("--gl", default="swiftshader", help="Chromium --use-gl (swiftshader: CPU WebGL, works everywhere; egl: the GPU)")
    ap.add_argument("--eval", default=None, help="JavaScript run in the page after the action (scripted demos)")
    ap.add_argument("--cpus", default=None, help="pin this recorder (browser + its video encoder) to these cores, e.g. 14-23, "
                    "off the sim's (measured on the Legion: unpinned, the recorder pulled the sim from rtf 1.00 to ~0.92)")
    a = ap.parse_args()
    if a.cpus:
        os.sched_setaffinity(0, parse_cpus(a.cpus))  # the browser and ffmpeg inherit it
    import signal

    from playwright.sync_api import sync_playwright

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shots = Path(a.shot_dir) if a.shot_dir else None
    stop: dict[str, str | None] = {"why": None}
    # SIGTERM / SIGINT end the recording cleanly: the context is closed (Playwright writes the webm only then) and the
    # mp4 converted, so a stopped long recording is never lost
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):  # SIGHUP: its tmux session closed
        signal.signal(sig, lambda n, f: stop.update(why=f"signal {n}"))
    webm = None
    with sync_playwright() as p:
        b = p.chromium.launch(args=[f"--use-gl={a.gl}", "--enable-webgl", "--ignore-gpu-blocklist"])
        size = {"width": a.width, "height": a.height}
        vdir = Path(a.video).with_suffix("") if a.video else None
        ctx = b.new_context(viewport=size, **({"record_video_dir": str(vdir), "record_video_size": size} if vdir else {}))
        pg = ctx.new_page()
        try:
            pg.on("dialog", lambda d: d.accept())
            pg.goto(page_url(a.url, a.layout), wait_until="domcontentloaded")
            time.sleep(a.settle)
            if a.click:
                pg.click(a.click)
                print(f"clicked {a.click}", flush=True)
            if a.say:
                pg.fill("#instruction", a.say)
                pg.click("#btn-start")
                print(f"sent {a.say!r}", flush=True)
            if a.eval:
                pg.evaluate(a.eval)
            alts = [u for u in (a.until or "").split("|") if u]
            base = {u: pg.inner_text("body").count(u) for u in alts}  # only NEW matches count (Init left ': success' up)
            t0, k, t_shot = time.monotonic(), 0, -1e9
            while stop["why"] is None:
                now = time.monotonic()
                if a.every > 0 and now - t_shot >= a.every:
                    t_shot = now
                    stem = shot_name(a.name, k)
                    if shots is not None:
                        shots.mkdir(parents=True, exist_ok=True)
                        (shots / f"{stem}.req").touch()
                    pg.screenshot(path=str(out / f"{stem}.png"))
                    print(f"{now - t0:6.1f}s {stem}.png", flush=True)
                    k += 1
                text = pg.inner_text("body") if alts else ""
                hit = next((u for u in alts if text.count(u) > base[u]), None)
                if hit:
                    print(f"page shows {hit!r}", flush=True)
                    time.sleep(a.tail)
                    break
                if now - t0 > a.duration:
                    break
                time.sleep(0.5)
            if stop["why"]:
                print(f"stopped by {stop['why']}", flush=True)
            time.sleep(1.0)
            pg.screenshot(path=str(out / f"{a.name}_final.png"))
        except Exception as e:  # noqa: BLE001 - keep what was recorded
            print(f"recording ended early: {type(e).__name__}: {e}", flush=True)
        finally:
            webm = pg.video.path() if vdir and pg.video else None
            ctx.close()
            b.close()
    if webm and Path(webm).is_file():
        to_mp4(webm, a.video, a.video_fps)
        print(f"video {a.video}", flush=True)


if __name__ == "__main__":
    main()
