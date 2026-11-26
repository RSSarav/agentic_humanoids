# deploy — reference stream to SONIC's deployment binary

Sends 50 Hz joint references to `g1_deploy_onnx_ref --input-type zmq` (stream protocol v1). Not run against the
binary yet. Interface, the binary behaviour it is built around, and limits: [docs/modules/deploy.md](../../../docs/modules/deploy.md).

| File | Contents |
|---|---|
| `wire.py` | `pack` / `unpack`: `[topic][1280-byte JSON header][fields]` |
| `timeline.py` | `ReferenceTimeline`: frames on the global frame index, splice, hold, protocol v1 window |
| `publisher.py` | `ReferencePublisher`: one look-ahead window per 50 Hz tick over a ZMQ PUB socket |
| `config.py` | `StreamConfig`, `load_stream_config` (`configs/deploy.yaml`) |

Entry point: `scripts/deploy/publish_reference.py`; `scripts/deploy/setup_sonic.sh`, `preflight.sh` and
`run_sonic.sh` install, check and start the binary on an Ubuntu machine (`docs/modules/deploy.md`). `pyzmq` is imported only when the publisher opens its own
socket (`pip install -e '.[deploy]'`); tests inject `send=` and a clock instead.

```bash
.envs/sonic/bin/python -m pytest -q tests/unit/test_deploy_stream.py --doctest-modules src/agentic_humanoids/deploy
```
