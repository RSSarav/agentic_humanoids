#!/usr/bin/env python
"""Record the harness page in a headless browser while it runs a sort: type the task into the chat box, press Start,
record the page until the run ends, then write ``<run>/ui_capture.mp4`` and ``<run>/ui_capture_stats.json``.

The browser does exactly what a user does (Playwright fills ``#instruction``, picks ``#layout`` and clicks
``#btn-start``, i.e. ``POST /api/start``); nothing is started behind the page's back. Stats come from the page itself:
``window.ahStats.lags`` (emit-to-browser lag of every live event, server clock offset removed, as the header shows it),
the run's job (GPU, run folder) and the final task verdict text.

Needs only ``playwright`` (+ its Chromium) and ``ffmpeg`` for the webm -> mp4 conversion (``--ffmpeg <binary>``
when it is not on PATH; without one the webm is kept); it does not import the
project, so it runs from a separate venv (never the project envs), e.g. on the GPU cluster:

    python3 -m venv .tmp/pw_venv && .tmp/pw_venv/bin/pip install playwright
    PLAYWRIGHT_BROWSERS_PATH=.tmp/pw_browsers .tmp/pw_venv/bin/playwright install chromium
    PLAYWRIGHT_BROWSERS_PATH=.tmp/pw_browsers .tmp/pw_venv/bin/python scripts/ui/capture_page.py \\
        --url http://127.0.0.1:8200 --instruction "sort the cubes into the buckets by colour" --layout 0

Example (the pure helper)::

    >>> lag_summary([{"lag_ms": 30}, {"lag_ms": 10}, {"lag_ms": 20}])
    {'n': 3, 'min': 10, 'p50': 20, 'p90': 30, 'max': 30}
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def lag_summary(lags: list[dict]) -> dict:
    """Nearest-rank p50 / p90, min, max of the page's lag samples (ms).

    Example: see the module docstring.
    """
    v = sorted(x["lag_ms"] for x in lags)
    if not v:
        return {"n": 0}
    pick = lambda p: v[min(len(v) - 1, max(0, -(-p * len(v) // 100) - 1))]  # noqa: E731
    return {"n": len(v), "min": v[0], "p50": pick(50), "p90": pick(90), "max": v[-1]}


def api_run(url: str) -> dict:
    """``GET <url>/api/run`` as JSON.

    Example: ``api_run("http://127.0.0.1:8200")["mode"]`` -> ``'idle'`` before the first run.
    """
    with urllib.request.urlopen(url.rstrip("/") + "/api/run", timeout=10) as r:
        return json.loads(r.read())


def main(argv: list[str] | None = None) -> int:
    """Start the run from the page, record it, write the mp4 + stats; exit 0 when the run ended within the timeout."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8200")
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--layout", type=int, default=0)
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--timeout-s", type=float, default=3600.0)
    ap.add_argument("--tail-s", type=float, default=8.0, help="keep recording this long after the run ended")
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--ffmpeg", default=None, help="ffmpeg binary (default: ffmpeg on PATH; e.g. the imageio_ffmpeg one)")
    a = ap.parse_args(argv)
    from playwright.sync_api import sync_playwright

    vid_dir = ROOT / ".tmp" / f"ui_capture_{int(time.time())}"
    vid_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": a.width, "height": a.height}, record_video_dir=str(vid_dir),
                                  record_video_size={"width": a.width, "height": a.height})  # fmt: skip
        page = ctx.new_page()
        page.goto(a.url)
        page.wait_for_selector("#composer:not(.hidden)", timeout=30000)
        page.wait_for_timeout(1500)
        page.fill("#instruction", a.instruction)
        page.select_option("#layout", str(a.layout))
        page.wait_for_timeout(800)
        t_click = time.time()
        page.click("#btn-start")
        page.wait_for_function("window.ahStats && window.ahStats.runs.length > 0", timeout=60000)
        job = page.evaluate("window.ahStats.runs[0]")
        print(json.dumps({"event": "started", "job": job}), flush=True)
        ended = False
        while time.time() - t_click < a.timeout_s:
            if page.query_selector("#chat .final") is not None:
                ended = True
                break
            page.wait_for_timeout(2000)
        page.wait_for_timeout(int(a.tail_s * 1000))
        stats = page.evaluate("window.ahStats")
        final = page.inner_text("#chat .final") if ended else None
        lag_text = page.inner_text("#c-lag")
        ctx.close()
        webm = page.video.path()
        browser.close()
    after = api_run(a.url)
    run_dir = ROOT / after["harness"]["runs_subdir"] / job["run_dir"]  # repo-relative folder the server names
    mp4 = run_dir / "ui_capture.mp4"
    ff = a.ffmpeg or shutil.which("ffmpeg")
    if ff is None:
        shutil.copy(webm, run_dir / "ui_capture.webm")
        mp4 = run_dir / "ui_capture.webm"
    else:
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(webm), "-c:v", "libx264", "-crf", str(a.crf),
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)], check=True)  # fmt: skip
    out = {"url": a.url, "instruction": a.instruction, "layout": a.layout, "job": job, "ended": ended, "final": final,
           "recorded_s": round(time.time() - t0, 1), "lag_ms": lag_summary(stats.get("lags", [])),
           "lags": stats.get("lags", []), "events_handled": stats.get("events"), "last_lag_text": lag_text,
           "capture": mp4.name, "api_run_after": {k: v for k, v in after.items() if k in ("mode", "finished", "n_events", "videos", "harness")}}  # fmt: skip
    (run_dir / "ui_capture_stats.json").write_text(json.dumps(out, indent=1))
    shutil.rmtree(vid_dir, ignore_errors=True)
    print(json.dumps({k: v for k, v in out.items() if k not in ("lags", "api_run_after")}), flush=True)
    return 0 if ended else 1


if __name__ == "__main__":
    sys.exit(main())
