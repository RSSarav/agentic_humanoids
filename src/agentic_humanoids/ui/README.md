# ui - agent UI server and page (ticket M8: replay mode; ticket M9: live mode)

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

Two modes, one page and one protocol:
- **Replay** (M8): `python -m agentic_humanoids.ui --replay runs/ui/<run>` streams a recorded `events.jsonl` (schema
  `schemas/ui_events.py`, written by `common.events`) in seq order over a WebSocket, paced by the recorded times. A
  reconnect resumes with `resume_from`.
- **Live** (M9): `python -m agentic_humanoids.ui --live runs/ui/live_sort/<run>` watches a run an Isaac episode is
  writing now (`scripts/ui/run_episode.py --isaac`). Each new event goes out as soon as the server's poll sees it,
  `state.jsonl` rows follow as `state` messages (the canvas moves with the robot), and the Isaac RTX cameras stream as
  MJPEG from the frames the run video writes. Once the run has finished the page switches to the encoded mp4s.
  Laptop access: `ssh -N -L 8200:localhost:8200 <cluster>` (exact commands in
  [docs/getting_started.md](../../../docs/getting_started.md#7-watch-a-live-agent-sort-from-a-laptop-browser)).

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
- **Live events.** `server.LiveRun` keeps ONE `EventTail` and one state tail per server, shared by every connection.
  Each live socket loops every `live.poll_s` (20 ms): `refresh()` reads only the bytes appended since the last call,
  then new state rows and events are sent. The emitter writes one line per event under a lock, so file order is seq
  order; a line out of order is skipped and reported in `problems`. `task_complete` ends the stream with
  `end` (`finished: true`). Each event message also carries `t_send` (server clock), and `GET /api/time` lets a client on
  another host estimate the clock offset; the page shows the resulting emit-to-browser "lag" in the header.
- **Live camera.** The run video's writer threads write `<run>/video/frames/<cam>/f<step>.jpg`. `frames.LiveFrames`
  lists that folder again only when its mtime changes (a new file) and returns the newest frame whose JPEG is complete
  (ends with the end-of-image marker; a file still being written is skipped and re-checked). It does not read
  `<run>/video/index.jsonl`: the recorder writes that file block-buffered, so in the first live sort it lagged the
  frames on disk by ~30 captures and the stream delivered 259 of 3026 frames (fixed; measured below).
  `/live/mjpeg/<cam>` sends it as one part of a `multipart/x-mixed-replace` stream whenever a newer one appears (at most
  `live.max_frame_hz`), which a plain `<img>` shows as video. The episode process is not touched: no extra encode,
  no socket in the sim loop.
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
| `python -m agentic_humanoids.ui (--replay <run> \| --live <run>) [--port N] [--host H] [--speed S] [--set k=v ...]` | serve the page for one run (also `scripts/ui/serve.py`) |
| `server.create_app(run_dir, cfg=None, *, live=False) -> FastAPI` | the app. Routes: `GET /`, `/static/*`, `/api/run`, `/api/events?resume_from=N`, `/api/state`, `/api/time`, `/video/<name>`, `WS /ws?resume_from=N&speed=S` (live: `&state_from=K`); live only: `/live/mjpeg/<cam>`, `/live/frame/<cam>` |
| `server.ReplayRun(run_dir, cfg)`, `.summary()` | loaded run: events, problems, videos, `has_state` |
| `server.LiveRun(run_dir, cfg)`, `.refresh()`, `.summary()`, `.finished` | a run being written: events and state rows read incrementally |
| `server.load_state_rows(run_dir)`, `server.state_row(row)` | `state.jsonl` rows without the joint vector |
| `tail.EventTail(run).poll(final=False)`, `tail.load_run_events(run) -> (events, problems)`, `tail.events_path(run)` | validated incremental reading |
| `replay.events_from(events, resume_from)`, `replay.replay_delays(events, speed, min_gap_s, max_gap_s)`, `replay.ReplayControl` | which events, how long to wait, browser commands |
| `frames.list_videos(run_dir, order)`, `frames.video_file(run_dir, name)`, `frames.frame_time_s(video_frame, fps)`, `frames.video_fps(events)` | run videos and event → player time |
| `frames.LiveFrames(run_dir, recent).latest(cam) -> (name, jpeg, mtime) \| None`, `frames.live_cameras(run_dir, order)`, `frames.is_complete_jpeg(b)`, `frames.mjpeg_part(jpeg, headers)`, `frames.valid_camera_name(n)` | live camera frames |
| `config.load_ui_config(overrides) -> UIConfig` (`ServerConfig`, `ReplayConfig`, `LiveConfig`, `CanvasConfig`) | the `server` / `replay` / `live` / `canvas` blocks of `configs/ui.yaml` |
| `demo_episode.run_demo_episode(out_dir, scenario)`, `DemoSortWorld`, `NarratedSortPolicy`, `SCENARIOS` | CPU demo runs through the real loop + emitter (fixtures; `scripts/ui/run_episode.py`) |

**WebSocket messages** (server → browser): `{"type": "hello", "mode": "replay", "run_id", "n_events", "resume_from",
"speed"}`, then `{"type": "event", "event": {...}}` per event (exactly the `events.jsonl` line), then `{"type": "end",
"last_seq", "n_events"}`. The socket then stays open. Browser → server: `{"cmd": "pause" | "play"}`,
`{"cmd": "speed", "value": 2}`, each answered with `{"type": "ack", "cmd", "result"}`; text that is not JSON gets
`result` `"bad json"`, JSON that is not an object `"not a command object"`, a binary frame `"not a text frame"` (all
`cmd` null), and the stream goes on.

**Live WebSocket** (same URL plus `state_from=K`): `hello` has `"mode": "live"`, `n_events` seen so far, `"speed": null`
and `cameras`; each `event` message also has `t_send`; `{"type": "state", "rows": [...], "next": K'}` carries new
`state.jsonl` rows (no `q`); `end` has `"finished": true` after `task_complete`, or `false` when no `events.jsonl`
appeared within `live.wait_for_run_s`. `pause` holds the stream (nothing is lost), `play` releases it, `speed` is
answered `"live: no speed"`. `/api/run` in live mode adds `finished` and `cameras` (`[{name, url}]`) and the `live`
config block. A negative, non-numeric or non-finite (`nan`, `inf`) `resume_from` / `speed`, or a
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
- progress line: `generation_status` / `motion_progress`;
- "why?": `agent_text` of the same `turn` (`text`, `thinking`).

## Example

```bash
# on the cluster (sonic env); laptop: ssh -N -L 8200:localhost:8200 <cluster>, then open http://localhost:8200
.envs/sonic/bin/python scripts/ui/serve.py --live runs/ui/live_sort/t200_sort_L0_s0     # while run_episode.py --isaac runs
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

## Measured (M9, live mode)

Two live Claude sorts (`run_episode.py --isaac --agent claude_cli`, `t200_sort` layout 0 seed 0, the `claude` CLI on
`PATH`, model reported by the provider `claude-haiku-5-5`), Isaac RTX run video on (world + close-up + hand, 1280x720,
`AH_ISOLATE=bwrap`), one GPU of the cluster, the live server (`serve.py --live`) on the same host. Perception = simulator
ground truth (privileged); grasp = attachment abstraction. Clients: `scripts/ui/measure_live.py` on the cluster
(loopback) and on the laptop through `ssh -N -L 8200:localhost:8200`, connected before the episode started.

| | Run 1 | Run 2 |
|---|---|---|
| Sort outcome | 2/3 correct, `agent:report_infeasible` (the robot fell during a `place` into `bucket_blue`, `ABORTED`; Claude then reported it infeasible) | 2/3 correct, `agent:report_infeasible` (`cube_blue` pick failed twice, not placed) |
| Events / state rows written | 103 / 1211 | 115 / 1041 |
| Emit-to-browser latency, cluster loopback (ms) | p50 10.5, p90 21.0, p99 23.4, max 60.6 (n 103) | p50 10.0, p90 20.2, p99 22.7, max 53.0 (n 115) |
| of which server side (emit → `t_send`, ms) | p50 10.1, p90 20.7 | p50 9.6, p90 19.8 |
| Emit-to-browser latency, laptop through `ssh -L` (ms, clock offset removed) | p50 29.8, p90 52.2, p99 163.6, max 165.8 (n 103) | no result: the client died twice on a WebSocket keepalive timeout while the SSH tunnel stalled (the server answered on the cluster in 2-3 ms throughout) |
| State-row lag, loopback (ms) | p50 11.8, p90 20.4 | p50 11.2, p90 19.9 (1023 of 1041 rows: 18 were written after `task_complete`, when the live socket ends) |
| Live camera `world`, loopback | **broken**: 259 of 3026 frames delivered (index.jsonl lag, fixed) | 2559 frames delivered, 0 skipped; 1-s bins with a frame: p50 2 fps (max 3); frame age p50 16.9 ms, p99 30.2 ms. The last 3 frames were re-sent ~214 s old during the `frames/` cleanup (fixed after the run: frames only move forward, unit-tested) |
| Frames produced by the sim | 1.85 frames/s median while stepping: the sim ran 3.7 steps/s (p10 2.9, p90 4.5) with the three RTX cameras; 1658 of 2192 s were spent stepping | same setup |
| Replay of the fetched run on the laptop (`measure_live.py --replay-check`) | 103 of 103 events identical to what the laptop received live; page rendered in headless Chrome: 20 tool calls, 6 failures, all cards | 115 of 115 identical to what the cluster client received live |

**StateSampler cost** (run 2, after the sort, sim reset to a standing robot, `--steps-probe 4 --steps-probe-hold-s 5`,
on/off order shuffled per round, paired per round):

| Run video | Sampler on (median steps/s) | Sampler off | Paired slowdown median (min, max) | Sampler time per step |
|---|---|---|---|---|
| on (as in a live run) | 4.37 | 4.53 | 3.2% (1.5%, 4.6%) | 1.84 ms |
| off | 8.22 | 8.36 | 1.0% (-8.2%, 4.9%) | 0.25 ms |

The target was a slowdown of 5% or less: met in the medians and in every paired round, but the video-off spread (-8.2%
to 4.9%) shows that 4 rounds of 5 s cannot resolve a 1% effect. The live camera's fps is set by the sim: about 2 new
frames per second while it steps, none while Claude is deciding. The emit-to-browser latency is mostly the server's
20 ms poll (`live.poll_s`).

## Tests

`tests/unit/test_ui_live.py` (CPU, M9): a run folder that grows while a live socket is open is streamed in seq order,
exactly the file's lines, with its state rows (no `q`) and `end` after `task_complete`; `resume_from` / `state_from`;
pause holds and play releases; no events → `end` with `finished: false`; `/api/run` lists cameras and mp4s; the newest
complete frame is chosen (a half-written JPEG is skipped; a lagging `index.jsonl` is ignored); `/live/frame` (204 / 200 /
404 for a bad name) and the MJPEG stream's parts and end; an out-of-order seq is skipped; a replay of the finished
run sends exactly what the live socket sent.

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
- `live` (poll_s, frame_poll_s, max_frame_hz, frame_recent, wait_for_run_s, end_idle_s, camera_order);
- `canvas` (x/y range, hand_offset_m, footprint_m per class).

The `video` block belongs to `sim.cameras` and the `events` block to `common.events`.

## Not done here (later tickets)

- **Starting and steering a run from the page** (`POST /api/start`, stop / inject through `control.jsonl`): not done.
  Live mode watches a run started from a shell; the page's pause holds only the browser's stream, not the robot.
- `render/scene.py` (quat) and `render/core.py` (key aliases), in the M9 file list for a MuJoCo-rendered live view, were
  not needed: the live view streams the Isaac RTX frames the run video already writes.
- `scripts/ui/render_run_video.py` (in the M8 file list, a demo video from a UI replay) is not written. It needs a run
  with `state.jsonl` from Isaac (M9/M11).

## Extending this module

- A new event kind: add a `case` in `handle()` in `static/app.js`; the server forwards any valid event unchanged.
- A new detail on cards: return a numeric `skill_result.metrics` key matching the `DETAIL_KEY` pattern in `app.js`, or
  extend `errorDetails` (pure, node-tested).
- A new live data stream: tail its file in `LiveRun.refresh()` and send it from the live loop in `create_app` as a new
  message `type` (the page ignores types it does not know).
