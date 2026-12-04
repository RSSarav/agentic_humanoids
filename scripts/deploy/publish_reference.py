#!/usr/bin/env python3
"""Stream a reference to SONIC's deployment binary: a held pose, or one CanonicalMotion played on Enter.

  python scripts/deploy/publish_reference.py                                # hold the default standing pose
  python scripts/deploy/publish_reference.py --motion runs/<run>/motion.npz # hold its first frame, Enter plays it
  python scripts/deploy/publish_reference.py bind_host=0.0.0.0              # any configs/deploy.yaml key=value

On the other side run the binary with ``--input-type zmq --zmq-host <this machine>`` and press ENTER there. The
robot moves straight to the streamed pose at that moment, so start from a pose close to it. Ctrl-C here stops the
stream, and the binary then holds the last frame it received. Needs pyzmq and scipy.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from agentic_humanoids.deploy import (  # noqa: E402
    STREAM_FPS,
    ReferencePublisher,
    ReferenceTimeline,
    load_stream_config,
)
from agentic_humanoids.schemas.motion import load_npz  # noqa: E402
from agentic_humanoids.tracking.reference import DEFAULT_STAND_Q, resample_reference  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--motion", type=Path, help="CanonicalMotion .npz; default: hold the standing pose"
    )
    ap.add_argument("--onboard", action="store_true", help="Use the onboard G1 MessagePack command input")
    ap.add_argument("overrides", nargs="*", help="configs/deploy.yaml overrides, key=value")
    args = ap.parse_args(argv)

    if args.motion is None:
        q, root_quat = DEFAULT_STAND_Q[None], [[1.0, 0.0, 0.0, 0.0]]
    else:
        m = load_npz(args.motion)
        ref = resample_reference(m.q, m.root_pos, m.root_quat, m.fps, STREAM_FPS)
        q, root_quat = ref.q, ref.root_quat

    cfg = load_stream_config(args.overrides, onboard=args.onboard)
    with ReferencePublisher(ReferenceTimeline(q[0], root_quat[0]), cfg) as pub:
        print(f"streaming on tcp://{cfg.bind_host}:{pub.port} topic {cfg.topic!r}; Ctrl-C to stop")
        try:
            if args.motion is not None:
                input(
                    f"holding frame 0 of {args.motion}; press Enter to play {len(q) / STREAM_FPS:.2f} s "
                )
                first, last = pub.play(q[1:], root_quat[1:])
                print(f"playing as stream frames {first}..{last}")
                while pub.now() < last:
                    time.sleep(0.1)
                print("played; holding the last frame")
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        print(f"stopped: {pub.sent} messages sent, {pub.skipped} frames skipped by late ticks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
