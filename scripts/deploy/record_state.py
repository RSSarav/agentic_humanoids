#!/usr/bin/env python3
"""Record the robot state SONIC's deployment binary publishes while it runs. Read-only: nothing is sent.

  python scripts/deploy/record_state.py --robot real --unit g1-a --routine example-motions --condition cold
  python scripts/deploy/record_state.py --robot sim --unit mujoco --routine squat --repeat 3 --seconds 60
  python scripts/deploy/record_state.py ... host=192.168.123.222        # any configs/deploy_recorder.yaml key=value
  python scripts/deploy/record_state.py --decode runs/deploy_logs/<recording>   # redo state.npz from state.raw

Start it in its own terminal before or after scripts/deploy/run_sonic.sh; Ctrl-C stops it. The binary publishes
state only while its policy runs (after `]`). Each recording is one directory under runs/deploy_logs/ with
session.json (labels, versions, the binary's configuration, a summary), state.raw (every message as received)
and state.npz (the same as arrays). Needs pyzmq.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from agentic_humanoids.common.runs import (  # noqa: E402
    git_info,
    repo_root,
    submodule_shas,
    write_manifest,
)
from agentic_humanoids.deploy import (  # noqa: E402
    StateRecorder,
    decode_config,
    decode_state,
    load_recorder_config,
    read_raw,
    session_name,
    summarize,
)

FORMAT = "agentic_humanoids.deploy_recording.v1"
_STAMP = "%Y%m%dT%H%M%SZ"
_MODEL_KEYS = ("model_path", "encoder_file", "planner_path")


def _model_hashes(robot_config: dict) -> dict[str, str]:
    """SHA-256 of the model files the binary reports, for those found in the SONIC checkout on this machine."""
    sonic = os.environ.get("SONIC_DIR") or repo_root() / "submodules" / "GR00T-WholeBodyControl"
    out = {}
    for key in _MODEL_KEYS:
        path = Path(sonic) / "gear_sonic_deploy" / str(robot_config.get(key, ""))
        if path.is_file():
            digest = hashlib.sha256()
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    digest.update(block)
            out[key] = digest.hexdigest()
    return out


def finish(out: Path) -> int:
    """Decode ``state.raw`` in ``out`` into ``state.npz`` and complete ``session.json``; 0 if state was recorded."""
    session = json.loads((out / "session.json").read_text())
    records = read_raw(out / "state.raw")
    try:
        state = decode_state(records, topic=session["topic"])
        robot_config = decode_config(records, topic=session["config_topic"])
    except ValueError as e:
        print(f"state.raw is kept, but it could not be decoded: {e}", file=sys.stderr)
        return 1
    summary = summarize(state)
    if summary["messages"]:
        np.savez_compressed(out / "state.npz", **state)
    session.update(
        config_messages=sum(
            1 for *_, m in records if m.startswith(session["config_topic"].encode())
        ),
        robot_config=robot_config,
        model_sha256=_model_hashes(robot_config or {}),
        summary=summary,
    )
    write_manifest(out / "session.json", session)
    print(f"{out}: {json.dumps(summary)}")
    if not summary["messages"]:
        reached = "the binary was reachable" if robot_config else "nothing was received"
        print(
            f"no state recorded ({reached}); it is published only while the policy runs",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--robot", choices=("real", "sim"), help="what the binary is driving")
    ap.add_argument(
        "--unit", help="which robot, e.g. its serial number or lab name; 'mujoco' in sim"
    )
    ap.add_argument(
        "--routine", help="what is run, the same word for the same routine on every unit"
    )
    ap.add_argument("--condition", default="na", help="e.g. cold, warm (default: na)")
    ap.add_argument(
        "--repeat", type=int, default=1, help="repetition number of this routine (default: 1)"
    )
    ap.add_argument("--notes", default="", help="free text stored in session.json")
    ap.add_argument("--seconds", type=float, help="stop after this long; default: until Ctrl-C")
    ap.add_argument("--decode", type=Path, help="decode an existing recording directory and exit")
    ap.add_argument(
        "overrides", nargs="*", help="configs/deploy_recorder.yaml overrides, key=value"
    )
    args = ap.parse_args(argv)
    if args.decode is not None:
        return finish(args.decode)
    if not (args.robot and args.unit and args.routine):
        ap.error("--robot, --unit and --routine are required")

    cfg = load_recorder_config(args.overrides)
    started = datetime.now(timezone.utc)
    try:
        name = session_name(
            started.strftime(_STAMP), args.unit, args.routine, args.condition, args.repeat
        )
    except ValueError as e:
        ap.error(str(e))
    root = Path(cfg.out_dir)
    out = (root if root.is_absolute() else repo_root() / root) / name
    out.mkdir(parents=True)
    write_manifest(
        out / "session.json",
        {
            "format": FORMAT,
            "robot": args.robot,
            "unit": args.unit,
            "routine": args.routine,
            "condition": args.condition,
            "repeat": args.repeat,
            "notes": args.notes,
            "started_utc": started.strftime(_STAMP),
            "endpoint": f"tcp://{cfg.host}:{cfg.port}",
            "topic": cfg.topic,
            "config_topic": cfg.config_topic,
            **git_info(),
            "sonic_sha": submodule_shas()["GR00T-WholeBodyControl"],
        },
    )

    with StateRecorder(out / "state.raw", cfg) as rec:
        print(f"recording tcp://{cfg.host}:{cfg.port} into {out}; Ctrl-C to stop")
        t0 = last_t = time.monotonic()
        last_n = 0
        try:
            while args.seconds is None or time.monotonic() - t0 < args.seconds:
                time.sleep(0.1)
                now = time.monotonic()
                if now - last_t < cfg.status_every_s:
                    continue
                n = rec.state_messages
                if n > last_n:
                    print(f"  {n} state messages, {(n - last_n) / (now - last_t):.1f} per second")
                elif rec.config_messages:
                    print(
                        "  the binary is up but sends no state: its policy is not running (press ] there)"
                    )
                else:
                    print("  nothing received yet: is the binary running?")
                last_t, last_n = now, n
        except KeyboardInterrupt:
            pass
    return finish(out)


if __name__ == "__main__":
    raise SystemExit(main())
