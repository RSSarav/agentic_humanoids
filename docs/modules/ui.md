# ui: agent UI (replay and live mode)

`src/agentic_humanoids/ui/`. **Env:** `.envs/sonic` (`fastapi`, `uvicorn`; pinned in `scripts/env/install_sonic_env.sh`).
CPU only. Tickets M8 (replay) and M9 (live) of [plan_generalist_mvp.md](../plan_generalist_mvp.md) section 4.

## Purpose

This module shows what the **agent** decided in a run, and what happened when the robot carried it out. It is a
browser page served by its own process. The page reads a run folder that the episode wrote through
`common.events` ([common.md](common.md)): `events.jsonl`, optionally `state.jsonl` and `video/*.mp4`.

## What the page shows

- **Chat:**
  - the instruction;
  - one card per tool call: `T4 place(bucket_green)`, with attempt / retry-of chips;
  - the result chip with `ErrorCode`, failure mode and measured details (`err_xy_mm=...`, `still holding cube_green`);
  - the step's detector chips.
- **"why?"** on each card: the model's text for that turn, its reasoning summary when the provider gives one, and the
  path that handled the call (catalogue entry → executor → motion source → handler → grasp mode). "details" shows the
  raw arguments, result data and metrics.
- **Header:**
  - run id and mode;
  - session status (`running`, `finished`, `failed`);
  - the agent: the model that made the decisions (from `tool_call_start.model`, "(replayed)" for a recorded run),
    else the provider (a mock or scripted policy); each card says "chosen by" the same;
  - turn, tool-call, failure and event counters;
  - replay controls: pause/play, speed, restart.
- **Side panels:**
  - per-cube sort chips (final `per_object` verdicts);
  - every `detector_status` as a chip;
  - a top-down canvas of objects, buckets and the robot pelvis, in one labelled frame: world with `state.jsonl`
    (perceived objects the state lacks are moved into world, or left out), else the perception frame;
  - the run video (a card click seeks it to that event's `video_frame`); in live mode the Isaac RTX cameras as they
    record (camera menu: `world`, `closeup`, `hand`), then the encoded mp4s once the run has finished.

## Run it

**Live** (M9): watch an agent sort in Isaac on the GPU host from a laptop browser. Exact commands (server, the sort job,
the `ssh -N -L 8200:localhost:8200 <cluster>` tunnel) are in
[getting_started.md section 7](../getting_started.md#7-watch-a-live-agent-sort-from-a-laptop-browser):

```bash
.envs/sonic/bin/python -m agentic_humanoids.ui --live runs/ui/live_sort/t200_sort_L0_s0   # folder may not exist yet
.envs/sonic/bin/python scripts/ui/run_episode.py --isaac --agent claude_cli --out runs/ui/live_sort --layouts 0 ...
.envs/sonic/bin/python scripts/ui/measure_live.py --url http://127.0.0.1:8200 --out logs/live_measure.json   # headless client
```

**Replay** (M8):

```bash
.envs/sonic/bin/python -m agentic_humanoids.ui --replay runs/ui/<run>      # or tests/fixtures/ui/sort3_out_of_reach
# laptop: ssh -L 8200:localhost:8200 <cluster>  ->  http://localhost:8200
```

Replay on a laptop (no Isaac Sim, no GPU): copy the run folder over, then in the repository root, in any Python 3.11
environment (venv, conda, uv):

```bash
pip install -e . --no-deps && pip install fastapi uvicorn websockets pydantic pyyaml numpy
python -m agentic_humanoids.ui --replay <run folder>                        # -> http://127.0.0.1:8200
```

These are the server's whole third-party imports (`fastapi`, `uvicorn`, `pydantic`, `yaml`, `numpy`) plus `websockets`,
which `uvicorn` needs to serve `/ws` (without it the page loads and the event stream gets 404). Checked in a fresh
Python 3.11.17 venv with only these packages (fastapi 0.166.0, uvicorn 0.56.0, websockets 17.4): `/api/run` and all
52 events of `tests/fixtures/ui/sort3_claude_replay` over `/ws`.

## Interface

The routes are `GET /`, `/static/*`, `/api/run`, `/api/events?resume_from=N`, `/api/state` and `/video/<name>`.
The event stream is the WebSocket `/ws?resume_from=N&speed=S`:
- the server sends `hello`, then one `event` message per event (the `events.jsonl` line, in seq order), then `end`;
- `resume_from` is the next seq wanted, so a reconnect continues with no gap and no repeat;
- the browser may send `{"cmd": "pause" | "play"}` or `{"cmd": "speed", "value": S}`.

Live mode (`create_app(run, live=True)`, `--live`): the same socket sends each new `events.jsonl` line as soon as the
server's poll (`live.poll_s`, 20 ms) sees it, with `t_send`; new `state.jsonl` rows come as `state` messages
(`state_from=K` to resume them); `end` follows `task_complete`. `GET /live/mjpeg/<cam>` streams the newest complete
JPEG of `<run>/video/frames/<cam>/` as `multipart/x-mixed-replace`; `GET /live/frame/<cam>` returns one frame;
`GET /api/time` gives the server clock for latency measurements from another host.

Pacing (replay): each event waits for its recorded `t_wall` gap, clamped to `[replay.min_gap_s, replay.max_gap_s]` and divided
by the speed (`configs/ui.yaml`). Full table in the [module README](../../src/agentic_humanoids/ui/README.md).

## Measured (live)

Two live Claude sorts on the GPU cluster (details in the [module README](../../src/agentic_humanoids/ui/README.md#measured-m9-live-mode)):
emit-to-browser latency p50 10 ms / p99 23 ms on the cluster, p50 30 ms / p99 164 ms on a laptop through `ssh -L`;
the live camera delivered every frame the sim made (2559, about 2 per second while the sim steps, frame age p50 17 ms);
the StateSampler slowed the sim by a median 3.2% with video on (1.0% with video off); both fetched runs replayed
event-for-event identically.

## Fixtures

`tests/fixtures/ui/sort3_out_of_reach` and `sort3_claude_replay` come from `scripts/ui/run_episode.py`, which runs the
real agent loop and emitter on the pure-Python sort world. That world has **no physics**, and its failures are
injected:
- `sort3_out_of_reach`: one `out_of_reach` place, then re-perceive and a retry that succeeds. Text from a templated
  test-double policy, not a model.
- `sort3_claude_replay`: the recorded live Claude run, with the model's own text.
