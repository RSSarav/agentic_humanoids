# ui: agent UI (replay, live and harness mode)

`src/agentic_humanoids/ui/`. **Env:** `.envs/sonic` (`fastapi`, `uvicorn`; pinned in `scripts/env/install_sonic_env.sh`).
CPU only. Tickets M8 (replay) and M9 (live) of [plan_generalist_mvp.md](../plan_generalist_mvp.md) section 4.

## Purpose

This module shows what the **agent** decided in a run, and what happened when the robot carried it out. It is a
browser page served by its own process. The page reads a run folder that the episode wrote through
`common.events` ([common.md](common.md)): `events.jsonl`, optionally `state.jsonl` and `video/*.mp4`.

## Harness: start a sort run from the page

`python -m agentic_humanoids.ui --harness` serves a chat page. Type a task ("sort the cubes into the buckets by colour"),
pick a layout and press **Start**: the server starts one sort run in Isaac with **Claude** as the agent
(`scripts/ui/run_episode.py --isaac --agent claude_cli --instruction "<typed text>"`) as a GPU job through
`scripts/remote/clifford/run_job.sh` on the first GPU of `harness.gpus` (default `[8, 9]`) that is idle (busy GPUs are
refused), in a new folder `runs/ui/harness/<YYYYmmdd_HHMMSS>_L<layout>/` (with the job's `job.log`), and the page follows
it live. **Stop run** kills only that job's process group. Claude orchestrates every movement by calling skills, and the
page shows each turn:

- **Prompt → Claude**: what the loop sent this turn (`agent_prompt` event): turn 1 the system prompt, the user message
  with the instruction highlighted and the scene graph, and the tool list; later turns the tool results sent back.
- **"Claude is thinking…"** with a seconds counter until the reply, then **Claude answered · after N s** with its text.
- **One skill card per call**, labelled in the project's wording: perception skill, **DC-SONIC motion** (DreamControl
  generates, SONIC tracks), **IK motion** (IK computes, SONIC tracks); `pick_side_table` is DC-SONIC + IK (DreamControl
  reach, IK fine grasp and lift), `place` IK, `shift_stance` DC-SONIC, `return_to_ready` a ready-pose joint blend. The
  card runs a timer, then shows the measured result (status, ErrorCode, failure mode, `err_xy_mm`, detectors, duration).
- The live Isaac camera, the task verdict, detectors and the top-down scene beside it.

Routes: `POST /api/start` `{"instruction", "layout"}` (200 / 400 bad input / 409 a run is running / 503 no GPU, with
what each GPU answered), `POST /api/stop` (200 / 409). A stopped run, or a job that exits before `task_complete`, gets
closing events (`session_state` + `task_complete` with status `stopped` / `job_exited`) written by the server.
Configuration: `harness` and `skills` blocks of `configs/ui.yaml`. Open it from a laptop:
[getting_started.md section 7](../getting_started.md#7-watch-a-live-agent-sort-from-a-laptop-browser).

## What the page shows

- **Chat:**
  - the instruction;
  - one card per tool call: `T4 place(bucket_green)`, with attempt / retry-of chips;
  - the result chip with `ErrorCode`, failure mode and measured details (`err_xy_mm=...`, `still holding cube_green`);
  - the step's detector chips.
- **Stage strip** on each card: one chip per stage that ran inside the call.
  - Pick: approach → plan → generate (DreamControl, API-1: bank / cache / live) → refine (IK) → track (SONIC + servo)
    → grasp → verify.
  - Place: plan → track → refine (release corrections) → release → verify.
  - Perception: perceive → segment → localize.
  - A chip opens the stage's detail: a source badge (simulator-privileged, perception, bank, IK, SONIC, detector), a
    video-frame link, camera frames, plots and a numbers table.
  - Pictures this run does not have are shown as labelled placeholders (camera completion check; segmentation masks
    under `gt` perception).
  - Live runs show `running` chips for generate / track while they run.
  - Older runs get stages through `scripts/ui/add_stages.py`.
  - Design and the CaP-X comparison: [docs/ui_pipeline_design.md](../ui_pipeline_design.md).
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
52 events of `tests/fixtures/ui/sort3_claude_replay` over `/ws` (61 since the `agent_prompt` event was added).

## Interface

The routes are `GET /`, `/static/*`, `/api/run`, `/api/events?resume_from=N`, `/api/state`, `/video/<name>`,
`/api/frame/<cam>/<k>` (one run-video frame as JPEG, for a stage) and `/api/file/<rel>` (a stage image inside the run
folder).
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
