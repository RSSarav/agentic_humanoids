#!/usr/bin/env python3
"""Build runs/real/plan_graph.html: what every run tried, as a graph (real.plan_graph). Robot runs show the agent's
plan (its skills, their order and dependencies, its reasoning) and what each step went through (perception and
grounding, target and aim shifts, DreamControl motion, approach shaping, collision check, export checks, sim gate);
touch bench trials (scripts/real/touch_sim.py) show the harness's steps (place the box, walk, re-perceive, plan,
stream, score) with the same stages.

--fetch first copies the touch bench results (result.json / plan.json / summary.json / config.json only, a few KB per trial)
from the planning machine (configs/real/hosts.env AH_SERVER, AH_SERVER_REPO) into runs/real/touch_bench/.

--serve makes it live: a local web server (127.0.0.1 only) whose page re-reads the runs every --poll seconds and
redraws what changed; with --fetch it also pulls the bench results every --fetch-every seconds, so trials appear as
the bench runs them.

Usage (workstation, repo root):
  python3 scripts/real/make_plan_graph.py [--fetch] [--out runs/real/plan_graph.html]
  python3 scripts/real/make_plan_graph.py --serve --fetch          # then open http://127.0.0.1:8765
Sample output:
  fetched touch bench results from <server> -> runs/real/touch_bench
  plan graph: 36 robot runs, 3 bench runs (36 trials) -> runs/real/plan_graph.html
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def fetch(bench: Path) -> None:
    """rsync the bench's small JSON files from the planning machine (results, plans: no references, no sim logs)."""
    from agentic_humanoids.real.config import load_hosts

    h = load_hosts()
    src = f"{h['AH_SERVER']}:{h['AH_SERVER_REPO']}/runs/real/touch_bench/"
    bench.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-a", "--prune-empty-dirs", "--include=*/", "--include=result.json", "--include=summary.json",
           "--include=config.json", "--include=plan.json", "--exclude=*", src, str(bench) + "/"]
    subprocess.run(cmd, check=True)
    print(f"fetched touch bench results from {h['AH_SERVER'].split('@')[-1]} -> {bench.relative_to(REPO)}", flush=True)


def serve(runs: Path, bench: Path, port: int, poll_s: float, fetch_every: float | None) -> None:
    """Live page: GET / = the page, GET /data.json = the graphs collected now; a thread re-fetches the bench."""
    from agentic_humanoids.real.plan_graph import collect
    from agentic_humanoids.real.plan_graph_html import render

    if fetch_every:
        def loop() -> None:
            while True:
                try:
                    fetch(bench)
                except (subprocess.CalledProcessError, OSError, KeyError) as e:
                    print(f"fetch failed ({e}); retrying in {fetch_every:g} s", flush=True)
                time.sleep(fetch_every)

        threading.Thread(target=loop, daemon=True).start()

    class H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                body, ctype = render(collect(runs, bench), poll_s=poll_s).encode(), "text/html; charset=utf-8"
            elif path == "/data.json":
                body, ctype = json.dumps(collect(runs, bench), default=str).encode(), "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a) -> None:  # quiet: one request every few seconds
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"plan graph live at http://127.0.0.1:{port} (refresh every {poll_s:g} s"
          + (f", bench fetched every {fetch_every:g} s" if fetch_every else "") + "); Ctrl-C to stop", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def main() -> int:
    from agentic_humanoids.real.plan_graph import collect
    from agentic_humanoids.real.plan_graph_html import render

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="runs/real", help="robot runs (folders with summary.json)")
    ap.add_argument("--bench", default="runs/real/touch_bench", help="touch bench runs (folders with trial_*/result.json)")
    ap.add_argument("--fetch", action="store_true", help="copy the bench results from the planning machine first")
    ap.add_argument("--out", default="runs/real/plan_graph.html")
    ap.add_argument("--serve", action="store_true", help="live page on http://127.0.0.1:<port> instead of a file")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--poll", type=float, default=5.0, help="--serve: the page re-reads the runs every N s")
    ap.add_argument("--fetch-every", type=float, default=30.0, help="--serve --fetch: pull the bench results every N s")
    a = ap.parse_args()
    runs, bench, out = (REPO / p if not Path(p).is_absolute() else Path(p) for p in (a.runs, a.bench, a.out))
    if a.serve:
        serve(runs, bench, a.port, a.poll, a.fetch_every if a.fetch else None)
        return 0
    if a.fetch:
        fetch(bench)
    groups = collect(runs, bench)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(groups))
    robot = sum(len(g["graphs"]) for g in groups if g["group"].startswith("Robot"))
    b = [g for g in groups if g["group"].startswith("Touch")]
    print(f"plan graph: {robot} robot runs, {len(b)} bench runs ({sum(len(g['graphs']) for g in b)} trials) -> {out.relative_to(REPO) if out.is_relative_to(REPO) else out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
