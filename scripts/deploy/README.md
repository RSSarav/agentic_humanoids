# `scripts/deploy/`

Entry points for the `deploy` module (`src/agentic_humanoids/deploy/README.md`, `docs/modules/deploy.md`): installing and
running SONIC's deployment binary, streaming references to it, and recording its state.

| Script | What it does |
|---|---|
| `setup_sonic.sh` | Install the deployment binary (`[--no-sim] [--tensorrt-tar F]`) |
| `preflight.sh` | Checks before a run: `build`, `sim` or `real` (`[--stream]`) |
| `run_sonic.sh` | Run the binary: `warmup`, `sim` or `real` (`[--stream [--zmq-host H]]`) |
| `publish_reference.py` | Stream a `CanonicalMotion` to the binary (`--motion <npz>`, `--onboard`, `key=value` overrides) |
| `record_state.py` | Record controller telemetry to a raw log (read-only subscriber) |
| `common.sh` | Shared shell helpers |
