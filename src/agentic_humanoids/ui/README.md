# ui - agent UI server and page (ticket M8: replay mode)

## Purpose

This module shows the **agentic part** of a run in a browser. Each decision the agent made appears as a chat card.
The card shows the tool it called and the arguments it chose, for example `place(bucket_green)` or, once a skill has
more options, `place(bucket_red, release_point=center)`. It also shows the measured result: an `OK` / `FAILED` /
`REJECTED` chip, the `ErrorCode`, the failure mode (such as `out_of_reach`) and details such as `err_xy_mm=...` or
`still holding cube_green`.

A **"why?"** toggle on each card shows the text the model wrote in that turn (and its reasoning summary when the
provider returns one). It also shows the path that handled the call: catalogue entry → executor → motion source →
handler → grasp mode. Around the chat the page shows:
- the session status and counters (turn, tool calls, failures);
- per-cube sort chips (final `per_object` verdicts at the end);
- detector chips (`pick` / `container` verdicts per step);
- a top-down 2D canvas of objects, buckets and the robot pelvis, in one frame named under it: world when the run has
  `state.jsonl` (an object missing from a state row is moved from its `robot_base` perception into world with the pelvis
  pose at perception time, or not drawn when that pose is unknown), else the perception frame with the robot at its origin;
- the run video when `<run>/video/*.mp4` exists. Clicking a card seeks the video to that event's frame.

Replay mode only: `python -m agentic_humanoids.ui --replay runs/ui/<run>` streams a recorded `events.jsonl` (schema
`schemas/ui_events.py`, written by `common.events`) in seq order over a WebSocket. A reconnect resumes with
`resume_from`. Live mode (tailing a running Isaac episode, MJPEG frames, start/stop) is ticket M9.

## How it works

- **Separate process.** The server only reads a run folder (`events.jsonl`, optional `state.jsonl`, `video/*.mp4`).
  Nothing in the episode imports `ui` (plan section 4). The page is vanilla HTML/JS/CSS in `static/` with no build
  step.
- **Event order.** `tail.EventTail` reads the file incrementally (a line cut off mid-write stays buffered) and checks
  every line against the event schema; a bad line is skipped and reported in `/api/run` `problems`.
  `tail.load_run_events` sorts by `seq` and reports gaps and duplicates.
- **Pacing.** `replay.replay_delays` waits for each event's recorded `t_wall` gap, clamped to
  `[replay.min_gap_s, replay.max_gap_s]` and divided by the speed. So a CPU run that wrote everything within
  milliseconds is still watchable, and a minutes-long API-1 generation does not stall the replay. `speed = 0` sends
  everything at once. `replay.ReplayControl` applies the browser's `pause` / `play` / `speed` commands mid-gap.
- **Resume.** `resume_from` is the next seq the browser wants (last received + 1). The page reconnects on its own
  (1 s, 2 s, ... up to 5 s back-off) with that value, so the chat continues with no gap and no repeat.
- **Canvas.** Object positions come from the last `perception_result`. Holding and placed come from the last tool
  result's `data.state`. When the run has `state.jsonl` (`common.events.StateSampler`, Isaac runs), the pelvis
  position, yaw and object poses come from the row at the current event's `t_wall` (world frame); an object the row
  lacks is moved from `robot_base` into world with the row at its `perception_result`'s `t_wall`
  (`perceivedToWorld`), or left out when that pose is unknown. Without it, everything is drawn in the perception
  frame (`robot_base`) with the robot at its origin. The label under the canvas names the frame and any moved or
  left-out objects.

## Environment

`.envs/sonic` (Python 3.11): `fastapi` 0.115.7, `uvicorn` 0.29.0, `starlette` 0.45.3, `httpx` 0.28.1 (TestClient) and
`websockets` were already installed there as Isaac Sim dependencies (checked on the GPU cluster).
`scripts/env/install_sonic_env.sh` now pins them explicitly, so a rebuilt env keeps them. `config`, `tail`, `replay`,
`frames` and `demo_episode` are pure Python (pydantic only); only `server` and `__main__` need fastapi/uvicorn.
Replay on a laptop, without the sonic env: any Python 3.11 env with
`pip install -e . --no-deps && pip install fastapi uvicorn websockets pydantic pyyaml numpy` (see
[docs/modules/ui.md](../../../docs/modules/ui.md#run-it)). `websockets` (or `wsproto`) is required: plain `uvicorn` has
no WebSocket implementation, so the page loads but `/ws` answers 404.

## Public interface

| Item | Purpose |
|---|---|
| `python -m agentic_humanoids.ui --replay <run> [--port N] [--host H] [--speed S] [--set k=v ...]` | serve the page for one run (also `scripts/ui/serve.py`) |
| `server.create_app(run_dir, cfg=None) -> FastAPI` | the app. Routes: `GET /`, `/static/*`, `/api/run`, `/api/events?resume_from=N`, `/api/state`, `/video/<name>`, `WS /ws?resume_from=N&speed=S` |
| `server.ReplayRun(run_dir, cfg)`, `.summary()` | loaded run: events, problems, videos, `has_state` |
| `server.load_state_rows(run_dir)` | `state.jsonl` rows without the joint vector |
| `tail.EventTail(run).poll(final=False)`, `tail.load_run_events(run) -> (events, problems)`, `tail.events_path(run)` | validated incremental reading |
| `replay.events_from(events, resume_from)`, `replay.replay_delays(events, speed, min_gap_s, max_gap_s)`, `replay.ReplayControl` | which events, how long to wait, browser commands |
| `frames.list_videos(run_dir, order)`, `frames.video_file(run_dir, name)`, `frames.frame_time_s(video_frame, fps)`, `frames.video_fps(events)` | run videos and event → player time |
| `config.load_ui_config(overrides) -> UIConfig` (`ServerConfig`, `ReplayConfig`, `CanvasConfig`) | the `server` / `replay` / `canvas` blocks of `configs/ui.yaml` |
| `demo_episode.run_demo_episode(out_dir, scenario)`, `DemoSortWorld`, `NarratedSortPolicy`, `SCENARIOS` | CPU demo runs through the real loop + emitter (fixtures; `scripts/ui/run_episode.py`) |

**WebSocket messages** (server → browser): `{"type": "hello", "mode": "replay", "run_id", "n_events", "resume_from",
"speed"}`, then `{"type": "event", "event": {...}}` per event (exactly the `events.jsonl` line), then `{"type": "end",
"last_seq", "n_events"}`. The socket then stays open. Browser → server: `{"cmd": "pause" | "play"}`,
`{"cmd": "speed", "value": 2}`, each answered with `{"type": "ack", "cmd", "result"}`; text that is not JSON gets
`result` `"bad json"`, JSON that is not an object `"not a command object"`, a binary frame `"not a text frame"` (all
`cmd` null), and the stream goes on. A negative, non-numeric or non-finite (`nan`, `inf`) `resume_from` / `speed`, or a
`speed` between 0 and `replay.min_speed` (0.05; e.g. `1e-300`, which made every wait endless), closes the socket with
code 1008; a `speed` command with such a value is answered `"bad speed"` and changes nothing (`replay.finite_nonneg`,
`replay.valid_speed`). Speed 0 means instant.

**What a card reads** (`static/app.js`):
- header: `tool_call_start` (`turn`, `skill`, `args`, `tool_kind`, `attempt`, `retry_of`); "chosen by" names its `model`
  (the model that wrote the reply, also for a replayed cassette), else the `provider=` of `session_state` (a mock);
- result: `tool_call_result` (`status`, `error_code`, `summary`, `duration_s`, `data.state.holding`, `data.wrist`)
  and `skill_result` (`failure_mode`, numeric `metrics` whose key matches `err` / `error` / `margin` / `dist` / `_mm`,
  `why`, `grasp_mode`);
- chips: `detector_status`;
- progress line: `generation_status` / `motion_progress`; a finished `generation_status` adds a chip with the text
  DreamControl sampled from (from the agent's `motion_prompt` or the catalogue), and "why?" shows `skill_result.why`
  `motion_text` / `motion_prompt` / `motion_fallback` (wave6);
- "why?": `agent_text` of the same `turn` (`text`, `thinking`).

## Example

```bash
# on the cluster (sonic env); laptop: ssh -L 8200:localhost:8200 <cluster>, then open http://localhost:8200
.envs/sonic/bin/python scripts/ui/serve.py --replay tests/fixtures/ui/sort3_out_of_reach
# -> ui: replaying sort3_out_of_reach (54 events, 0 videos) at http://127.0.0.1:8200
.envs/sonic/bin/python scripts/ui/run_episode.py --scenario claude_replay     # writes runs/ui/demo_claude_replay/
```

```python
>>> from fastapi.testclient import TestClient
>>> from agentic_humanoids.ui.server import create_app
>>> from agentic_humanoids.ui.config import load_ui_config
>>> c = TestClient(create_app("tests/fixtures/ui/sort3_out_of_reach", load_ui_config(["replay.speed=0"])))
>>> with c.websocket_connect("/ws?resume_from=52") as ws:
...     msgs = [ws.receive_json() for _ in range(4)]
>>> [m["type"] for m in msgs], msgs[1]["event"]["kind"], msgs[2]["event"]["kind"]
(['hello', 'event', 'event', 'end'], 'session_state', 'task_complete')
```

## Fixtures

`tests/fixtures/ui/<name>/{events.jsonl, meta.json}` are written by `scripts/ui/run_episode.py --scenario <s> --out
...` through the real `AgentLoop` + strict `EventEmitter`. The world is `DemoSortWorld`: `agent.fake_sort` (pure
Python, **no physics, no motion**) plus the `skill_start` / `detector_status` / `skill_result` events API-2 emits,
with `why.executor = "fake_sort"`. `test_fixture_regenerates_from_the_emit_path` checks that the files still match
what the code writes (wall-clock fields aside).

- `sort3_out_of_reach` (54 events): 3 cubes. The first `place(bucket_green)` fails with `TARGET_UNREACHABLE` /
  `out_of_reach` and the cube stays in the hand. The failure is **injected**: the fake world has no reach model, so
  there is no `err_xy_mm` here. The policy calls `perceive`, then retries (`attempt 2`, `retry_of c4_0`), and the
  retry succeeds. 9 tool calls, 1 failure, 3/3 sorted. Provider: `NarratedSortPolicy`, the deterministic
  `SortPolicyProvider` test double with one templated sentence per decision. It is **not a model**.
- `sort3_claude_replay` (52 events): the recorded live Claude run `tests/fixtures/agent/loop_sort_claude_cli.jsonl`
  (`claude-haiku-5-5`), replayed by hash. Its "why?" texts are the model's own. The injected `TRACKING_FAULT` on
  `bucket_green` leads the model to call `get_state` and retry. 9 tool calls, 1 failure, 3/3 sorted.

## Measured

- CPU, cluster `.envs/sonic`: `tests/unit/test_ui_server.py` 22 passed (3 consecutive runs); `--doctest-modules
  src/agentic_humanoids/ui` passed.
- A real uvicorn server on loopback (`scripts/ui/serve.py`, fixture `sort3_out_of_reach`) answered `GET /` (200,
  2521 B) and `/static/app.js` (200). A `websockets` client at `speed=4` received all 54 events in seq order in
  4.17 s wall. The configured pacing predicts 53 × 0.3 s / 4 = 3.98 s. A second connection with `resume_from=50`
  received `[50, 51, 52, 53]`.
- The page was rendered in headless Chrome through an `ssh -L` tunnel, with the fixture replayed at speed 0. All 9
  cards appeared, with the failed place card in red showing `TARGET_UNREACHABLE`, `out_of_reach` and
  `still holding cube_green`. The task verdict showed 3/3 correct, and the canvas showed the cubes in their buckets.

## Tests

`tests/unit/test_ui_server.py` (CPU, `.envs/sonic`):
- both fixtures are valid against `schemas/json/ui_events.json` and the stream invariants, and regenerate from the
  emit path;
- the out_of_reach failure and its recovery are present;
- the Claude fixture's texts equal the cassette's;
- the page and static files are served;
- the WebSocket returns every event in seq order, including from a shuffled file;
- reconnect with `resume_from` (k = 1, 20, 53) has no gap or repeat; resume past the end works; bad parameters close
  with 1008;
- command acks work and speed changes mid-stream;
- pacing clamps; pause holds;
- the tail handles a growing file and bad lines;
- videos are listed, served with HTTP Range (206) and checked by name;
- `/api/state` drops `q`;
- CLI arguments are parsed;
- the JS helpers run in node (skipped without node).

## Configuration

`configs/ui.yaml`:
- `server` (host 127.0.0.1, port 8200, poll_s, video_order);
- `replay` (speed, min_gap_s, max_gap_s, speeds menu);
- `canvas` (x/y range, hand_offset_m, footprint_m per class).

The `video` block belongs to `sim.cameras` and the `events` block to `common.events`.

## Not done here (later tickets)

- **Live mode (M9):** tail a running episode, MJPEG from `frames/`, `POST /api/start`, stop / inject / pause through
  `control.jsonl`, emit-to-browser latency.
- `scripts/ui/render_run_video.py` (in the M8 file list, a demo video from a UI replay) is not written. It needs a run
  with `state.jsonl` from Isaac (M9/M11).

## Extending this module

- A new event kind: add a `case` in `handle()` in `static/app.js`; the server forwards any valid event unchanged.
- A new detail on cards: return a numeric `skill_result.metrics` key matching the `DETAIL_KEY` pattern in `app.js`, or
  extend `errorDetails` (pure, node-tested).
- Live mode: reuse `EventTail.poll()` in a WebSocket loop and keep the same message types.
