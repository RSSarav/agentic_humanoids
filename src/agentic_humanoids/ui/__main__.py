"""``python -m agentic_humanoids.ui --replay <run dir>``, ``--live <run dir>`` or ``--harness``: serve the agent UI.

``--replay`` (ticket M8) streams a finished run, paced by its recorded times. ``--live`` (ticket M9) watches a run an
episode is writing right now (the folder may not exist yet): events as they appear, the cameras as MJPEG, the mp4s
once the run has finished. ``--harness`` serves the chat page: type a task, press Start, and the server launches a sort
run with Claude as the agent on a GPU of ``harness.gpus`` (``run_job.sh``) and shows it live; Stop kills that job. Binds ``server.host:server.port`` of ``configs/ui.yaml`` (127.0.0.1:8200); from a laptop:
``ssh -N -L 8200:localhost:8200 <cluster>``, then open http://localhost:8200.

Example:
    >>> a = parse_args(["--replay", "tests/fixtures/ui/sort3_out_of_reach", "--speed", "2", "--set", "server.port=8300"])
    >>> a.replay, a.live, a.speed, a.set
    ('tests/fixtures/ui/sort3_out_of_reach', None, 2.0, ['server.port=8300'])
    >>> parse_args(["--live", "runs/ui/live_sort/t200_sort_L0_s0"]).live
    'runs/ui/live_sort/t200_sort_L0_s0'
    >>> parse_args(["--harness", "--set", "harness.gpus=[9]"]).harness
    True
    >>> a = parse_args(["--real", "--dry-run"]); a.real, a.dry_run
    (True, True)

``--real`` serves the same chat page for the real G1 (one command on the Legion, docs/real_robot.md "Live UI"): each
typed instruction runs ``scripts/real/ui_run.py`` here (capture -> perceive -> Claude -> API-1 -> sim gate -> push /
stream, every step streamed to the chat), and a side panel shows the robot head camera continuously (MJPEG of
``cam_stream.py`` on the robot, ``AH_ROBOT_CAM_URL`` in ``configs/real/hosts.env``). ``--real --dry-run``: no robot
(recorded or synthetic frames; nothing sent). With the sim hosts profile (``scripts/real/sim/sim_ui.sh``) the page also
shows the sim's third-person "Scene camera (sim)" (:mod:`agentic_humanoids.ui.scene_camera`).
"""

from __future__ import annotations

import argparse
import sys

__all__ = ["parse_args", "main"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments (see module docstring).

    Example: see the module docstring.
    """
    ap = argparse.ArgumentParser(prog="python -m agentic_humanoids.ui", description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", default=None, help="finished run folder holding events.jsonl (e.g. runs/ui/<run>)")
    mode.add_argument("--live", default=None, help="run folder an episode is writing now (may not exist yet)")
    mode.add_argument("--harness", action="store_true", help="chat page that starts a sort run (harness block of configs/ui.yaml)")
    mode.add_argument("--real", action="store_true", help="chat page that runs the real G1 agent + live head camera (real block)")
    ap.add_argument("--dry-run", action="store_true", help="with --real: no robot (recorded / synthetic frames, nothing sent)")
    ap.add_argument("--host", default=None, help="bind address (default server.host)")
    ap.add_argument("--port", type=int, default=None, help="port (default server.port)")
    ap.add_argument("--speed", type=float, default=None, help="replay speed (default replay.speed; 0 = instant)")
    ap.add_argument("--set", nargs="*", default=[], help="configs/ui.yaml overrides a.b=value")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load the run, print the URL, serve until SIGINT / SIGTERM (exits within ``server.shutdown_grace_s`` even with a
    page open: ``ui.server.serve``); returns 2 when a replay's run folder is missing.

    Example: ``main(["--replay", "runs/ui/sort_001"])`` serves http://127.0.0.1:8200 (blocks).
    """
    a = parse_args(argv)
    from agentic_humanoids.ui.config import load_ui_config
    from agentic_humanoids.ui.server import create_app, serve

    sets = list(a.set) + ([f"replay.speed={a.speed}"] if a.speed is not None else [])
    cfg = load_ui_config(sets)
    host, port = a.host or cfg.server.host, a.port or cfg.server.port

    if a.real:
        from agentic_humanoids.real.ask import PerceptionService, grounder_for
        from agentic_humanoids.real.config import load_hosts
        from agentic_humanoids.real.head_camera import SwitchableHeadCamera, head_camera
        from agentic_humanoids.ui.harness import Harness
        from agentic_humanoids.ui.real_launcher import RealLauncher

        rc = cfg.real
        hosts = load_hosts()
        url = hosts.get("AH_ROBOT_CAM_URL") or None
        rs = (hosts.get("AH_ROBOT_RS_HOST", ""), int(hosts.get("AH_ROBOT_RS_PORT") or 5005))
        frames = rc.dry_run_frames or None

        def real_cam():
            c = head_camera(False, url, frames, rc.camera_fps, rc.camera_jpeg_quality, rs=rs)
            c.stale_s = rc.camera_stale_s
            return c

        cam = SwitchableHeadCamera(lambda: head_camera(True, url, frames, rc.camera_fps, rc.camera_jpeg_quality), real_cam, a.dry_run)
        if not a.dry_run and cam.cur is None:
            print(f"ui: {cam.error} (or start with --dry-run)", file=sys.stderr)
            return 2
        launcher = RealLauncher(rc, dry_run=a.dry_run)
        launcher.camera, launcher.ui_url = cam, f"http://127.0.0.1:{port}"
        perception = None
        if rc.ask.enabled:  # the models load once here (rc.ask.preload: at start, in the background)
            perception = PerceptionService(cam, grounder_for(rc.ask.grounder, offline=rc.ask.hf_offline, device=rc.ask.device))
            if rc.ask.preload:
                perception.preload()
        from agentic_humanoids.ui.scene_camera import scene_camera_from_hosts

        scene = scene_camera_from_hosts(hosts, rc.camera_stale_s)  # the sim profile's third-person camera (None: real robot)
        app = create_app(cfg=cfg, harness=Harness(cfg, launcher), head_camera=cam, perception=perception, scene_camera=scene,
                         robot_kind=(hosts.get("AH_ROBOT_KIND") or "").strip() or None)
        print(f"ui: real G1 page ({'DRY RUN: no robot, ' + cam.describe()['source'] + ' frames' if a.dry_run else 'head camera ' + cam.describe()['source']}; "
              f"after a ready plan: {'nothing sent' if a.dry_run else rc.execute}; perception {rc.ask.grounder if rc.ask.enabled else 'off'}"
              f"{' (loading in the background)' if perception is not None and rc.ask.preload else ''}"
              f"{'; ' + scene.describe()['source'] if scene is not None else ''}) at http://{host}:{port}", flush=True)  # fmt: skip
        serve(app, host, port, cfg)
        return 0
    if a.harness:
        from agentic_humanoids.ui.harness import Harness
        from agentic_humanoids.ui.launcher import JobLauncher

        app = create_app(cfg=cfg, harness=Harness(cfg, JobLauncher(cfg.harness)))
        hc = cfg.harness
        print(f"ui: harness ({hc.agent} sort runs on GPUs {hc.gpus}, task {hc.task}) at http://{host}:{port}", flush=True)
        serve(app, host, port, cfg)
        return 0
    try:
        app = create_app(a.live or a.replay, cfg, live=a.live is not None)
    except FileNotFoundError as e:
        print(f"ui: {e}", file=sys.stderr)
        return 2

    run = app.state.run
    if a.live is not None:
        run.refresh()
        print(f"ui: live view of {run.run_dir.name} ({len(run.events)} events so far"
              f"{'' if run.has_events_file() else ', waiting for events.jsonl'}) at http://{host}:{port}", flush=True)
    else:
        print(f"ui: replaying {run.run_id} ({len(run.events)} events, {len(run.videos)} videos"
              f"{', problems: ' + '; '.join(run.problems) if run.problems else ''}) at http://{host}:{port}", flush=True)
    serve(app, host, port, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
