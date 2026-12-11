#!/usr/bin/env python
"""Screenshots of the real UI driving the sim robot (headless Chromium), each paired with a MuJoCo ground-truth render.

The browser does what a user does: optionally clicks a button (``--click '#btn-bringup'``: Init) or types a command
into the chat box and presses Send (``--say "pick up the box"``); browser confirm dialogs are accepted. Then it saves
a page screenshot every ``--every`` seconds (``<out>/<name>_NN.png``) and, for each, drops ``<name>_NN.req`` in the
sim robot's ``--shot-dir`` (``scripts/real/sim/sim_robot.py`` answers with ``<name>_NN_mujoco.png``: a third-person
view beside the head camera). It stops after ``--duration`` seconds or once the page text contains ``--until`` (one
of its ``|``-separated alternatives) more often than when the action was taken. ``--video out.mp4`` also records the whole page at real time (Playwright's
``record_video``, converted with ffmpeg).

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
import time
from pathlib import Path


def shot_name(name: str, k: int) -> str:
    """File stem of the ``k``-th capture (example: module docstring)."""
    return f"{name}_{k:02d}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8202")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shot-dir", default=None, help="sim_robot.py --shot-dir (ground-truth render requests)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--click", default=None, help="CSS selector to click once the page is up")
    ap.add_argument("--say", default=None, help="text to type into #instruction, then #btn-start")
    ap.add_argument("--every", type=float, default=6.0)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--until", default=None, help="stop once the page text contains this ('|' = alternatives)")
    ap.add_argument("--video", default=None, help="also record the page to this .mp4 (real time)")
    ap.add_argument("--tail", type=float, default=8.0, help="seconds recorded after --until matched")
    ap.add_argument("--settle", type=float, default=6.0, help="seconds before the first action (camera, 3D view)")
    ap.add_argument("--width", type=int, default=1680)
    ap.add_argument("--height", type=int, default=1050)
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shots = Path(a.shot_dir) if a.shot_dir else None
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
        size = {"width": a.width, "height": a.height}
        vdir = Path(a.video).with_suffix("") if a.video else None
        ctx = b.new_context(viewport=size, **({"record_video_dir": str(vdir), "record_video_size": size} if vdir else {}))
        pg = ctx.new_page()
        pg.on("dialog", lambda d: d.accept())
        pg.goto(a.url, wait_until="domcontentloaded")
        time.sleep(a.settle)
        if a.click:
            pg.click(a.click)
            print(f"clicked {a.click}", flush=True)
        if a.say:
            pg.fill("#instruction", a.say)
            pg.click("#btn-start")
            print(f"sent {a.say!r}", flush=True)
        alts = [u for u in (a.until or "").split("|") if u]
        base = {u: pg.inner_text("body").count(u) for u in alts}  # only NEW matches count (Init left ': success' up)
        t0, k = time.monotonic(), 0
        while True:
            stem = shot_name(a.name, k)
            if shots is not None:
                shots.mkdir(parents=True, exist_ok=True)
                (shots / f"{stem}.req").touch()
            pg.screenshot(path=str(out / f"{stem}.png"))
            text = pg.inner_text("body")
            print(f"{time.monotonic() - t0:6.1f}s {stem}.png", flush=True)
            k += 1
            hit = next((u for u in alts if text.count(u) > base[u]), None)
            if hit:
                print(f"page shows {hit!r}", flush=True)
                time.sleep(a.tail)
                break
            if time.monotonic() - t0 > a.duration:
                break
            time.sleep(a.every)
        time.sleep(1.0)
        pg.screenshot(path=str(out / f"{a.name}_final.png"), full_page=True)
        webm = pg.video.path() if vdir else None
        ctx.close()
        b.close()
    if webm:
        import subprocess

        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(webm), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "23", "-movflags", "+faststart", a.video], check=True)
        print(f"video {a.video}", flush=True)


if __name__ == "__main__":
    main()
