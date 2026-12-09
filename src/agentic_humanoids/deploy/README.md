# deploy — reference stream to SONIC's deployment binary, and a recorder of its state

The publisher streams upstream pose windows or onboard MessagePack commands. The recorder subscribes to controller telemetry. The onboard decoder has been exercised independently of motor tracking. See the [deployment guide](../../../docs/modules/deploy.md).

## Public interface

| File | Contents |
|---|---|
| `wire.py` | `pack(fields, *, topic="pose", version=1)` / `unpack(message, *, topic="pose")`: `[topic][1280-byte JSON header][fields]` (`HEADER_SIZE`); `pack_onboard_command(fields, *, topic="command")`: `[topic][MessagePack map]` for the onboard input (uses the `msgpack` package; not re-exported from the package) |
| `timeline.py` | `ReferenceTimeline(q, root_quat, start=0)` (`splice`, `window`, `drop_before`, `first`, `last`), `STREAM_FPS` = 50.0: frames on the global frame index, splice, hold, protocol v1 window |
| `publisher.py` | `ReferencePublisher(timeline, cfg=None, *, send=None, clock=time.monotonic)` (`start`, `stop`, `play`, `now`, `tick`, `sent`, `skipped`, `port`): one look-ahead window per 50 Hz tick over a ZMQ PUB socket; with `wire_format: onboard_command` it sends 10 frames per message instead of `lookahead_frames + 1` |
| `recorder.py` | `StateRecorder(path, cfg=None, *, recv=None, clock=..., wall_ns=...)` (`start`, `stop`, `poll`): appends every message of the binary's state socket (ZMQ SUB) to a raw log |
| `recording.py` | `RawLog`, `read_raw`, `decode_state`, `decode_config`, `summarize`, `session_name`: a recording on disk |
| `msgpack_lite.py` | `unpackb`, `packb`: the msgpack subset the binary writes, standard library only (used by the recorder) |
| `config.py` | `StreamConfig` (`bind_host`, `port`, `wire_format` = `pose` \| `onboard_command`, `topic`, `lookahead_frames` >= `MIN_LOOKAHEAD_FRAMES` = 45, `send_queue_messages`), `load_stream_config(overrides=None, *, onboard=False)` (`configs/deploy.yaml`, or `configs/deploy_onboard.yaml` with `onboard=True`, which `extends: deploy` and sets `wire_format: onboard_command`, `topic: command`); `RecorderConfig`, `load_recorder_config` (`configs/deploy_recorder.yaml`) |

Entry points: `scripts/deploy/publish_reference.py [--motion <npz>] [--onboard] [key=value ...]` and `scripts/deploy/record_state.py [--robot real|sim] [--unit U] [--routine R] [--condition C] [--repeat N] [--notes T] [--seconds S] [--decode DIR] [key=value ...]`; `scripts/deploy/setup_sonic.sh`, `preflight.sh` and
`run_sonic.sh` (`setup_sonic.sh [--no-sim] [--tensorrt-tar F]`, `preflight.sh build|sim|real [--stream]`, `run_sonic.sh warmup|sim|real [--stream [--zmq-host H]]`; shared helpers in `common.sh`) install, check and start the binary on an Ubuntu machine (`docs/modules/deploy.md`). `pyzmq` is imported only when the publisher opens its own
socket and the recorder its own (`pip install -e '.[deploy]'`, which installs `pyzmq`, `scipy` and `msgpack`; `msgpack` is needed only for the onboard format); tests inject `send=`, `recv=` and a clock instead.

## Example

```bash
scripts/deploy/publish_reference.py --motion runs/<run>/motion.npz   # stream one CanonicalMotion to the binary
```

## Tests

```bash
.envs/sonic/bin/python -m pytest -q tests/unit/test_deploy_stream.py tests/unit/test_deploy_recorder.py \
    --doctest-modules src/agentic_humanoids/deploy
```

## Extending this module
- Wire-format changes go in `wire.py` (keep `pack` byte-identical to upstream's `pack_pose_message`), frame bookkeeping
  in `timeline.py`, socket and tick logic in `publisher.py` / `recorder.py`, decoding in `recording.py`. New settings go in
  `configs/deploy*.yaml` and the pydantic models in `config.py`. Keep `pyzmq` / `msgpack` imports lazy so the module imports
  without them.
- Tests: `tests/unit/test_deploy_stream.py` (publisher against the `BinaryPlayback` port of the binary's merge rules) and
  `tests/unit/test_deploy_recorder.py` (recorder against `StandInBinary`); inject `send=`, `recv=` and a clock instead of
  real sockets, and give every public function a docstring example.
- Contracts: inputs are `(N, 29)` MuJoCo/SDK order at 50 Hz with wxyz quaternions; the stream is Isaac Lab order;
  `lookahead_frames` >= 45; a window is never re-sent (that resets playback); the recorder's socket stays SUB-only.
