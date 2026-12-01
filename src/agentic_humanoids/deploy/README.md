# deploy — reference stream to SONIC's deployment binary, and a recorder of its state

Sends 50 Hz joint references to `g1_deploy_onnx_ref --input-type zmq` (stream protocol v1), and records the
state the binary publishes on its output socket, read-only. Neither has been run against the binary yet. Interface, the binary behaviour it is built around, and limits: [docs/modules/deploy.md](../../../docs/modules/deploy.md).

## Public interface

| File | Contents |
|---|---|
| `wire.py` | `pack` / `unpack`: `[topic][1280-byte JSON header][fields]` |
| `timeline.py` | `ReferenceTimeline`: frames on the global frame index, splice, hold, protocol v1 window |
| `publisher.py` | `ReferencePublisher`: one look-ahead window per 50 Hz tick over a ZMQ PUB socket |
| `recorder.py` | `StateRecorder`: appends every message of the binary's state socket (ZMQ SUB) to a raw log |
| `recording.py` | `RawLog`, `read_raw`, `decode_state`, `decode_config`, `summarize`, `session_name`: a recording on disk |
| `msgpack_lite.py` | the msgpack subset the binary writes, standard library only |
| `config.py` | `StreamConfig`, `load_stream_config` (`configs/deploy.yaml`); `RecorderConfig`, `load_recorder_config` (`configs/deploy_recorder.yaml`) |

## Example

Entry points: `scripts/deploy/publish_reference.py` and `scripts/deploy/record_state.py`; `scripts/deploy/setup_sonic.sh`, `preflight.sh` and
`run_sonic.sh` install, check and start the binary on an Ubuntu machine (`docs/modules/deploy.md`). `pyzmq` is imported only when the publisher opens its own
socket and the recorder its own (`pip install -e '.[deploy]'`); tests inject `send=`, `recv=` and a clock instead.

```bash
.envs/sonic/bin/python scripts/deploy/record_state.py --help        # record the binary's state, read-only
```

## Tests

```bash
.envs/sonic/bin/python -m pytest -q tests/unit/test_deploy_stream.py tests/unit/test_deploy_recorder.py \
    --doctest-modules src/agentic_humanoids/deploy
```
