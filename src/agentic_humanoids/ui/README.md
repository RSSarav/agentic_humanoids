# ui - agent UI server and page (ticket M8: replay mode; ticket M9: live mode; harness: start a sort run from the page)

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

Three modes, one page and one protocol:
- **Replay** (M8): `python -m agentic_humanoids.ui --replay runs/ui/<run>` streams a recorded `events.jsonl` (schema
  `schemas/ui_events.py`, written by `common.events`) in seq order over a WebSocket, paced by the recorded times. A
  reconnect resumes with `resume_from`.
- **Live** (M9): `python -m agentic_humanoids.ui --live runs/ui/live_sort/<run>` watches a run an Isaac episode is
  writing now (`scripts/ui/run_episode.py --isaac`). Each new event goes out as soon as the server's poll sees it,
  `state.jsonl` rows follow as `state` messages (the canvas moves with the robot), and the Isaac RTX cameras stream as
  MJPEG from the frames the run video writes. Once the run has finished the page switches to the encoded mp4s.
  Laptop access: `ssh -N -L 8200:localhost:8200 <cluster>` (exact commands in
  [docs/getting_started.md](../../../docs/getting_started.md#7-watch-a-live-agent-sort-from-a-laptop-browser)).

- **Harness**: `python -m agentic_humanoids.ui --harness` is the chat page that starts the run itself. Type a task
  ("sort the cubes into the buckets by colour"), pick a layout, press **Start**: the server launches one sort run with
  **Claude** as the agent (`scripts/ui/run_episode.py --isaac --agent claude_cli --instruction "<the typed text>"`) as
  a GPU job through `scripts/remote/clifford/run_job.sh` on the first GPU of `harness.gpus` (default `[8, 9]`) that it
  accepts (it refuses busy GPUs), in a new folder `runs/ui/harness/<YYYYmmdd_HHMMSS>_L<layout>/`, and the page switches to
  live mode for it. **Stop** kills only that job (its process group). See "Harness" below.

- **Real robot** (wave7): `python -m agentic_humanoids.ui --real [--dry-run]` is the harness page for the real G1,
  served on the planning laptop (the Legion). See "Real robot" below and
  [docs/real_robot.md](../../../docs/real_robot.md#live-ui-chat-with-the-robot-from-the-legion-one-command).

## Plan panel: steps, retries and stages of a typed-task run

A typed-task run (`taskloop`: Claude declares a plan graph, then runs it node by node) gets a **Plan** panel above
the chat: the graph's **steps** left to right with arrows (`depends_on`), and under each step every **attempt** of it.
The newest attempt is open, earlier ones are folded to one line with their failure (click to unfold). An attempt says
**why it was tried again**: the failure code of the attempt before it, then what this attempt changed (`IK correction
6.1 cm`, `regenerate DreamControl, goal shifted 1.6x`, `explore: step back 0.15 m`). Under that is a stack of
**stages**: perceive / locate, explore move, reachable / stance, DreamControl generate (`new` / `cached` / `saved`,
candidates, seconds), IK correct, export checks, approval, SONIC stream, monitors, verify (palm error in mm and the
HERO decision), Inspire hand.

**What the harness is doing now** (top of the panel, `plan_view.harness_summary`): `NOW` / `WAITING` / `LAST` / `TASK
DONE` with the step, its tool, attempt k of n, the stage and its one-line numbers, the seconds it has been running, and
counters: explore moves, retries (attempts after the first), replans (accepted graph versions after the first), refused
plans, gate verdicts passed / failed. While the run is live the current step's column is outlined and scrolled into view
(not while you scroll the row yourself: 8 s). Each gate chip says its measured value against its threshold
(`C2_pregrasp FAIL · error_m 0.061 vs pass_m 0.02`, `plan_view.gate_brief`).

How each box shows its state:
- **Status colour** on its left border: ok, warning, failed / refused, skipped, running and waiting for you. Running
  and waiting boxes pulse.
- **"Uses" chips** name what did the work: Claude agent, Perception, DreamControl new / cached / saved, SONIC policy /
  planner, Inspire hand, you (approval), our code. Click a chip to highlight every box that used it.
- **Gate verdicts** (`gate_verdicts.jsonl`, R13) are attached to the stage they judged: first by failure code
  (`plan_view.CODE_STAGE`: `INFEASIBLE` -> reachable / stance, `GENERATION_FAILED` / `EXPORT_REFUSED` -> generate,
  `HAND_FAILED` -> hand, the loop's own refusals such as `IDENTICAL_RETRY` / `PRECONDITION_UNMET` -> a `gate` box), then
  by gate (`C2_pregrasp` -> verify, `C0` -> locate, `motion_done` -> monitors, ...). A failed verdict with no such
  stage goes to the attempt's newest failed / running box; only then does it get a box of its own. Each shows which
  sensor decided, the measured value against the threshold, whether it was overridden, and (from the gate log) the
  sensor kind, explanation and secondary votes.
- **Approval stage**: while it waits, a link scrolls to its approval card in the chat. It shows who approved or
  rejected it and the note. A rejection ends the attempt. A card that names no node goes to the tool call still open
  (the hand card); an `ask_user` question between nodes is not put into any step (counted in `unattached`).
- **Replans** appear as a version strip (`v1 -> v2 · reason`). A step that is not in the current graph is greyed out.
  A refused graph is struck through, with the static-check issues in its tooltip.

Click a box (or focus it with Tab and press Enter / Space) to see its numbers; the chips and attempt headers are
buttons. The selection (its attempt stays open when a newer one arrives), the folding, the focus and both scroll
positions survive live updates. A highlighted component also marks folded attempts that used it. The panel and its
wrapper stay hidden for runs without a plan (sort runs), so the other panels do not move. It follows the page's
light theme and stops pulsing under `prefers-reduced-motion`.

How it works:
- `plan_view.reduce(events, gate_verdicts)` is pure and reads only events that already exist:
  - `plan_graph` and `plan_stage`, the two kinds added for the panel. The loop emits them with
    `taskloop.trace.emit_plan` / `emit_stage`.
  - `tool_call_start` / `tool_call_result` of the catalogue tools: without stage events, each call is one attempt and
    its result is one stage. `StepFeedback` in `data["feedback"]` becomes the stage text.
  - `skill_stage` inside such a call, `approval_request` / `approval_result`, `detector_status` gate verdicts
    (deduplicated against the gate log), `task_complete` / `session_state` and `user_message`. These are the exact
    shapes `taskloop.loop_events.LoopEvents` (wave7/tl-loop) emits: the graph comes from the `plan_graph` result's
    `data["graph"]`, and the loop's own IK correction inside one `dc_motion` call becomes a new attempt.
- Unknown kinds and malformed rows are ignored and counted, never raised; non-finite numbers become `null` (the route
  also answers 200 with `error` if the reducer ever raised). A stage with no end stays `running` until a newer attempt
  of its step starts (then `skip`). A stage a verdict or a rejection closed is reopened by its own end event, so it is
  never drawn twice. `gate_verdicts.jsonl` alone still gives steps, attempts and gate stages.
- `GET /api/run/<run>/plan` returns the view as JSON. The current run is read from memory; any other run folder is
  read from its files (strict name check, inside the runs folder) in a worker thread. The parsed files are cached by
  size + mtime, and the number of events kept is capped by `plan`. `?until_seq=N` returns the plan as it stood at
  event N, so a replay shows the plan at the event on screen.
- `static/plan.js` refetches it, at most every `plan.refresh_ms`, whenever an event of a kind the reducer reads arrives
  over the WebSocket (`window.ahPlan.onEvent`, called by `app.js`). There is one reducer, on the server: no
  JavaScript copy to keep in parity.
- Replay the demo fixture to see every case:
  `python -m agentic_humanoids.ui --replay tests/fixtures/ui/taskloop_plan`.

Design adapted from `plan_graph_html.py` on `feat/touch-harness-encoder-offsets` (Shamak Gowda: steps as columns,
stage cards stacked under each step, status borders, uses chips with a highlight filter, legend, click for numbers,
live refresh keeping the selection). Only the UI design was copied; that branch was not merged.

## Real robot: chat, approval mode, head camera, quick actions

`ui.real_launcher.RealLauncher` (same `Launcher` protocol as the GPU harness, so `Harness`, the routes and the page are
shared) runs `scripts/real/ui_run.py --instruction=<typed text> --out runs/real/ui_<time>/ --approval on|off
--execute <real.execute> [--dry-run] [--action <name>]` locally, in its own process group. The run writes the same
`events.jsonl` (`real.live_events`); every existing card type appears: capture and perceive tool cards with
`sensor_call` cards (head camera frame + HSV masks / boxes / projected points; `rt/lowstate`), Claude's prompt and
plan, one card per plan step with stages plan / generate (DreamControl text) / refine (export + gantry checks) /
verify (sim gate), the `execute` card, the verdict. Config: `real` block of `configs/ui.yaml` (`RealUIConfig`).

**Typed actions run the generic task loop** (`taskloop`, `ui_run.run_taskloop`; questions still go to `real.ask`;
the old press pipeline is no longer used for typed text): cards are `plan_graph` (static check verdict), `locate`
(perception overlay, localize), `explore`, `dc_motion` / `ik_correct` (feasibility, DreamControl / IK motion summary,
approval card, SONIC execute, HERO verify numbers), `hand`, `walk`, `ask_user` (a question on the approval card: type
the answer in the note box, Approve), `done`; every gate verdict as a detector status. Every motion's card is always
asked (`moves_robot=True`); a rejection ends the task (no re-plan with `--max-replans`). Robot streaming only with
`--execute stream` on a real run. See `src/agentic_humanoids/taskloop/README.md`.

- **Chat**: the left column is titled "Chat with the robot"; Send starts a run; the chat keeps earlier commands
  (a "new command" line separates them; a page reload shows the current run only).
- **Approval mode**: header button (`POST /api/approval_mode {"on"}`; default `real.approval_default: true`). The ONLY
  blocking step: the run blocks once, before a motion goes to the robot (`real.approval.ApprovalGate`; sensors,
  perception and planning never wait) and writes `approval_request` (tool, args, summary, details: plan text,
  DreamControl text, export checks, advisory sim-check result + numbers, command); the
  page's Approve / Reject (+ note) posts `POST /api/approval/<id>`, the server writes `<run>/approval/<id>.json` and
  wakes the run at once: the run waits on `GET /api/approval/<id>/wait?timeout=S&run=<run>` (a long poll the server
  parks on an in-memory `asyncio.Event` per approval, `approval_board.ApprovalBoard`; an approval-mode switch or a
  shutdown wakes it too), and falls back to watching the answer file when the server cannot be reached. The run
  writes `approval_result`. A rejection is a `tool_call_result` with status `rejected`, `error_code
  USER_REJECTED`, and Claude re-plans with the note (`ui_run.py --max-replans`, default 2). Mode off skips the card
  only for steps that do not move the robot: `--execute stream`, Stand and the Init bring-up steps always wait for an
  explicit Approve (one rule: `ApprovalGate` with `details["moves_robot"]` / `always=True`). `configs/ui.yaml` ships
  `real.execute: stream`, so an approved motion plays on the robot.
- **Quick actions** (`configs/real/quick_actions.yaml`, `POST /api/action {"action"}`): Stand (`real.robot_init.stand`:
  the checks and robot command of `g1_task.sh start` over the run's ssh link, after the approval card; nothing is
  piped into a prompt; explicit Approve even with approval mode off, started only with `real.execute: stream`),
  Raise right arm (joint-space reference, export checks, approval, push / stream).
- **Sim check**: header button (`POST /api/sim_gate_mode {"on"}`; default `real.sim_gate: false`): the next runs get
  `ui_run.py --sim-gate` (off: `--no-gate`, so the toggle wins over `g1_real.yaml` `sim_gate.enabled`), the MuJoCo
  sim2sim check per planned motion. Advisory: shown on the step and approval cards, never blocks.
- **Questions** (`real.ask`, `configs/ui.yaml` `real.ask`): each typed line starts with a `look` (one head-camera
  frame); Claude calls the perception primitives `detect` / `segment` / `deproject` / `colour_of` / `locate`
  (skill-library entries: `library/perception.yaml`) one per turn and answers, or says it is an action (then the plan path
  above). The models live in this server (`real.ask.PerceptionService`, preloaded at start); the run calls
  `GET /api/perception/frame` and `POST /api/perception/call` (`AH_UI_URL` in its environment).
- **Mode switch + init**: header **Mode: DRY RUN / REAL ROBOT** (`POST /api/mode {"dry_run"}`, refused while a run
  is active; the camera panel follows: `real.head_camera.SwitchableHeadCamera`) and **Re-init** (`POST /api/init`):
  a `ui_run.py --init` run with the read-only checklist (`real.init_check`).
- **Init + Soft stop** (real mode only): **Init** (`POST /api/bringup`) runs `ui_run.py --bringup`: the checklist,
  then `real.robot_init` releases the built-in locomotion, starts the WALK=1 SONIC controller in tmux on the robot,
  stands, and opens both Inspire hands (`real.hand_open`, so the hands are never left closed from an earlier session;
  the card shows each hand's measured angles, 1000 = open); each of those four steps waits for Approve in the chat even
  when approval mode is off. The run is async
  (`real.robot_link`, `docs/real_robot.md` "Init"): checks concurrent, one ssh connection, the controller's output
  streamed and matched as it comes, Stop (SIGTERM) cancels it cleanly within `real.bringup.cancel_cleanup_s` (a
  controller Init had started is soft-stopped first). **Soft stop** (`POST /api/soft_stop`, also while a run is
  active) sends Ctrl-C to the controller's tmux session: an `async` route with its own bounded ssh
  (`real.bringup.soft_stop_timeout_s`), so it never blocks the server; its command record (`by: ui_server`) goes to
  the active run's `commands.jsonl` (else `<real.runs_subdir>/soft_stop.jsonl`) and its result to the
  `ah.bringup.soft_stop` logger.
- **Home** (real mode only; `POST /api/home`, disabled and refused with 409 while a run is active) puts the robot in
  its default position: standing straight at the SONIC planner's default height (IDLE, mode 0,
  `real.bringup.standing_height_m` = 0.789 m) with both Inspire hands fully open. It runs `ui_run.py --home`
  (`real.robot_home`): (1) read-only controller check (a `g1_deploy_onnx_` in walk mode; Init is not re-run, and if
  no controller runs the chat says "press Init first" and nothing is sent); (2) ONE approval card "Home: stand straight
  + open both hands" (always shown, nothing moves before Approve); (3) on the robot
  `sonic_planner.py release --port P && sonic_planner.py idle --port P` (stops a squat holder, then 1 s of IDLE at the
  default height with the current facing), followed by one read-only `rt/lowstate` capture whose foot-sole FK gives
  the measured pelvis height shown on the card; (4) both hands to `real.bringup.hand_open_angles` (`[1000] * 6`, the
  pose of `hand_task.sh move --pose open`) over Modbus TCP from this computer (`AH_HAND_LEFT` / `AH_HAND_RIGHT`),
  the card listing each hand's measured angles. Settings: `real.bringup.home_stand_timeout_s`, `hand_open_*`,
  `hand_connect_timeout_s`.
- **Why a step failed**: a failed bring-up card names the step, the failing command (its id in `commands.jsonl`) and the
  cause line (the matched fail pattern or the last stderr line), shows the last output lines, and links the run's logs:
  `GET /api/run/<run>/log/<file>` serves `bringup.log`, `commands.jsonl`, `controller.log`, `steps.log` or `job.log`
  of `<real.runs_subdir>/<run>/` as text/plain (anything else, or a name that is not a plain folder name, or a path
  that resolves outside the runs folder: 400 / 404).
- **Head camera**: `GET /real/camera.mjpg` / `/real/camera.jpg` from `real.head_camera`: `RsStreamHeadCamera`
  (`AH_ROBOT_RS_HOST` / `AH_ROBOT_RS_PORT`: `rs_stream_server.py` on PC2), else `StreamHeadCamera`
  (`AH_ROBOT_CAM_URL`: `cam_stream.py`), `ReplayHeadCamera` in a dry run (`real.dry_run_frames` or synthetic).
  `/api/run` carries `head_camera` (source, measured rate, last error).
  The newest perception call (`sensor_call` with a picture) is drawn on the live image: its boxes / points for 8 s
  (they fade: the robot moves and the frame changes), and one line under it stays (`perception: box at (x, y, z) m
  robot_base · conf 0.58 · owlv2`, or why it was not found).
- **Scene camera (sim)**: `GET /real/scene.mjpg` / `/real/scene.jpg` (`ui/scene_camera.py`), a third-person view of
  the simulated robot and the box rendered by `scripts/real/sim/sim_robot.py --scene-cam-port` (a tracking three-quarter
  view, `configs/real/sim_robot.yaml` `scene_camera`) at `real.scene_camera_fps`. Shown **only** when the hosts profile
  is the sim (`AH_ROBOT_KIND=sim` and `AH_ROBOT_SCENE_CAM=host:port`, written by `scripts/real/sim/sim_ui.sh`): a real
  robot profile never has the panel (a physical scene camera could feed the same panel through the same rs_stream
  protocol, behind its own switch). `/api/run` carries `scene_camera` (source, measured rate, age, error).
- **One-screen layout** (`real.dashboard`: `auto` = on when the scene camera is there; header button "Layout"; the
  URL's `?layout=dash|page` wins): one 16:9 screen holds, on the left, the chat (top 60 %, scrolling inside its
  column, composer at its bottom) over the Plan / harness graph (40 %), and on the right the scene camera (sim) over
  the head camera with its detections. The 3D model panel is not part of this layout; the other panels (Isaac camera,
  verdict, top-down scene) follow below. "Layout: page" is the old page with every panel. Made for real-time
  recordings (`scripts/real/sim/sim_shots.py --layout dash --video`, 1920x1080). The scene camera's caption names the
  red ball (the scene's `com_marker` debug site: shown in the scene camera, never rendered in the head camera).

Verified (dry run, CPU, no robot): `tests/unit/test_real_live_ui.py` (event sequence of a dry-run instruction,
approval gate, reject -> re-plan, quick action, rs_stream client against a local stand-in server, server routes) and a
`curl` session against `--real --dry-run` (docs/real_robot.md). Needs the robot: the rs_stream panel and capture
against PC2, lowstate over ssh, the sim gate of a real plan on the Legion, push / stream, Stand.

## Harness: what the page shows

Claude orchestrates every movement by calling skills: **perception skills**, **DC-SONIC motions** (DreamControl
generates, SONIC tracks; standard movements) and **IK motions** (IK computes, SONIC tracks; specific things such as the
fine grasp and the place). The page shows that loop turn by turn:

- **Chat box** (bottom of the chat column): the task text, the layout menu and **Start** (Enter starts too). Disabled
  while a run is running. A refused start shows why (empty text, a run already running, or every GPU refused, with
  `run_job.sh`'s message per GPU).
- **Header**: run folder, `live` badge, session status, the agent (model name once the first reply arrives), turn /
  tool-call / failure / event counters, the emit-to-browser **lag** of the last event, the job line (`GPU 9 ·
  <run folder> · running · 312 s`) and the red **Stop run** button while the job runs.
- **Chat, per turn**:
  1. **Prompt → Claude** card (`agent_prompt` event): what the loop sent this turn. Turn 1: the system prompt
     (collapsed), the user message with the **instruction** highlighted (the full message with the scene graph
     collapsed) and the **tool list** (collapsed: each tool's name, its skill label, description and argument schema).
     Later turns: only what is new, Claude's own previous reply echoed back (one line) and the **tool result** sent
     back (`OK: ...` / `FAILED <ErrorCode>: ...`, full JSON collapsed); "tool list unchanged (N tools)" unless the list
     changed. The header gives the transcript size actually sent (messages, characters).
  2. **"Claude is thinking… (turn N, 12 s)"** while the request is out (from `agent_prompt` until the turn's
     `agent_text` / `tool_call_start` / `error`; the seconds tick in live mode).
  3. **Claude answered · after 8.4 s · <model>**, then Claude's text for the turn (its one-sentence reasoning) as a
     purple bubble.
  4. One **skill card** per call: the skill label in the project's wording (`perception skill`, `DC-SONIC motion`,
     `DC-SONIC motion + IK motion` for `pick_side_table`, `IK motion` for `place`, ...; `skills` block of
     `configs/ui.yaml`) with what does the work ("DreamControl generates, SONIC tracks"), the call as Claude wrote it
     (`place(bucket_green, release_point=center)`), a "running 34 s" timer, then the measured result: `OK` / `FAILED`
     chip, `ErrorCode`, failure mode, measured details (`err_xy_mm=...`, `still holding cube_green`), duration, the
     motion source API-2 reports, detector chips, and the "why?" / "details" toggles as in replay.
  5. At the end the task verdict card (`task_complete`: success, per-cube verdicts, counters). A stopped run ends with
     "Task stopped"; a job that died with "Task job_exited" (these closing events are written by the UI server; a
     call that was running then shows "NO RESULT").
- **Side panels**: the live **Isaac camera** (MJPEG of the run video's frames; menu `world` / `closeup` / `hand`; the
  encoded mp4s once the run has finished), the task verdict and detector chips, and the top-down scene, which in live
  mode follows the newest `state.jsonl` row (the robot moves in real time).

`window.ahStats` (lag samples per live event, events handled, the runs started) is what
`scripts/ui/capture_page.py` reads back when it records the page.

## Pipeline stages: what ran inside one skill call

Each skill card (and each perception call) has a **stage strip**, one chip per stage in pipeline order, in the style of
the CaP-X per-API steps (design: [docs/ui_pipeline_design.md](../../../docs/ui_pipeline_design.md)). A chip is
coloured by its status (`running` / `ok` / `failed` / `skipped`). Clicking a chip opens its detail:
- a title and a **source badge**: `sim_privileged`, `perception`, `bank` / `cache` / `live` (where the DreamControl
  motion came from), `ik`, `sonic`, `detector`. This says where each number came from;
- a "frame N" link that seeks the run video (live: the live frame) to the stage;
- the summary, the camera frames of the stage (world / closeup / hand), the plots (SVG; e.g. arm tracking error per
  control step, palm height, servo error, release error per check) and the numbers table.

Stages per skill (from the `ExecutionResult` and the call's `telemetry.npz`; `orchestrator/stages.py`):

| skill | stages |
|---|---|
| `pick_side_table` / `pick_ground` | approach (walks into the pick band), plan (grasp plan), generate (DreamControl, API-1: bank / cache / live, candidates), refine (IK pick block, clearance re-plans), track (SONIC + pick servo: arm error, palm height, servo error), grasp (attach event, hand camera; or "fingers (physics)", below), verify (pick detector, + camera check when present) |
| `place` | plan (IK release pose), track (SONIC carry), refine (IK release corrections: error per check), release (detach; or the fingers opening in physics mode), verify (container detector, + camera check when present) |
| perception (`perceive` / `locate` / `inspect`) | perceive, segment, localize; wording and source badge follow the backend (below) |
| any other skill | generate (if it used API-1), track (if it has telemetry), execute (metrics) |

When the API-1 call recorded a DreamControl text prompt (`extra.api1.text`, `prompt_source`; the live-DC path),
the `generate` stage leads with it and lists both; a `generation_status` event's `text` / `prompt_source` show in the
card's progress line. Without them nothing changes.

In live mode, `generate` and `track` appear as `running` chips while API-1 and SONIC are working. The final stages
then replace them, before the call's `detector_status` / `skill_result`. A marker that no final stage replaces (the
call raised after it, e.g. before API-1 answered) is closed twice over: `execute_skill` emits a `failed` stage for it
before the `skill_result` (`stages.mark_running` / `close_running`), and the page turns any chip of the card still
`running` at `skill_result` into `failed` (`closeRunningStages` in `app.js`).

**Perception wording** (`stages.perception_stages`): `gt` = the simulator's scene graph (`sim_privileged`, "no
pixels"); `oracle` = camera with the renderer's segmentation ids, marked privileged; any other backend (`hsv_ransac`,
`learned`, ...) = `camera (<backend>)`, and its masks show only if it exposes `last_stage_info` (else the placeholder
says the backend did not expose them). With a camera backend, objects of the perceiver's `fixture_classes` (pick config
`sort.perception.fixture_classes`: the buckets) come from the layout and their rows say `sim_privileged (layout fixture)`.

**Grasp** (`stages.is_physics_grasp`): when the pick's `grasp_mode` starts with `physics` or its telemetry has
`finger_closure`, the grasp stage is "Grasp: fingers (physics)": close / held step, lost events, closure and contact
force series, finger q at held (keys `finger_closure` (N,2), `finger_q` (N,2,7), `finger_contact_n` (N),
`hand_body_pos` / `hand_body_quat` / `hand_body_names`; grasp events `close` / `held` / `lost` / `open`). The place
release then shows the fingers opening. Otherwise the attach stage is unchanged.

**Camera completion check** (`stages.camera_check_parts` / `camera_check_stage`): when the result's `extra` has
`camera_check` (`verdict`, `success`, `confidence`, `backend`, `object_id`, `container_id`, `frame_path`, `mask_path`,
`overlay_path` or `camera` + `video_frame`, `detector_success`, `agrees_with_detector`, `numbers`), the verify stage
shows its frame / mask / overlay, its numbers (prefixed `camera_`) and whether it agrees with the simulator detector;
without it a dashed placeholder says the check did not run.

What the stages show is measured. A dashed **placeholder** marks a picture this run does not have (no camera check, a
camera backend that does not expose its masks, gt perception).

A call's `telemetry.npz` is cumulative since reset, and its `segment` column is a counter. So the stages keep only the
rows after the call's `skill_start` time (`call_rows`). Within those rows, the pick's track and grasp window starts at
`extra.pick_segment`, or at the segment that holds the attach.

**Older runs:** `scripts/ui/add_stages.py --run <run> --out <new run folder>` adds the stages to a run recorded before
`skill_stage` existed. It reads `calls/<request_id>/{result.json, telemetry.npz}` and `video/index.jsonl`, and puts the
stages exactly where a live run writes them. The output is a new folder: new `events.jsonl` and `state.jsonl`,
`video/` and `calls/` linked, `scene.json` for the 3D view, and `stages_backfill.json` as the report. The source run is
not changed: an `--out` that is the source run, or that already holds an `events.jsonl`, is refused (exit 2, nothing
written). A call without a `calls/` folder takes its status, metrics and error from its own `skill_result`.

## Sensor calls in the chat

Every sensor an agent tool reads shows **inline in that tool's chat card** (CaP-X style), from one event type,
`sensor_call` (schema `schemas/ui_events.py` `SensorCall`; builders `orchestrator/sensor_calls.py`), and one renderer
(`renderSensorCall` in `static/app.js`):
- a header: sensor (kind), the tool, the backend, "simulator-privileged" when a real robot would not have the data
  (dashed border), duration; then the summary;
- each image of the call (`media`: a run file, or a run-camera frame) drawn on a canvas, with its **overlays drawn by
  the page from the event data**: masks (a PNG per object, tinted), boxes, the projected 3D position (dot) and a label
  with the position the agent got. One checkbox per overlay kind toggles it; nothing is baked into the picture. The
  line under it says where the boxes came from (`mask bbox`, `detector box`, `3D estimate projected`, `crop sent to
  the VLM`); a click opens the image full size;
- the readings as a compact table (`values`: one row per object, or one per value; any sensor: IMU, joint states,
  tactile, lidar summaries).

Emitted by the perception tools inside the tool call (`SkillToolEnv`): `perceive` (camera frame + tabletop targets
with a camera perceiver; the simulator's scene graph, privileged, with gt), `locate` (the frame, the found object, its
position, confidence and mask size), `inspect` (the frame, the crop box sent to the VLM, its answer). A
`verify_placed` tool emits through the same builder (`camera_sensor_call`). A call outside a tool card (the loop's
own first look) gets its own chat bubble. Images go to `<run>/sensors/s<NNN>/` (`rgb.jpg`, `mask_<object>.png`),
served by `/api/file`. Masks show when the perceiver exposes them (`last_stage_info["masks"]`); until then a camera
perceive's boxes are its 3D estimates projected with the frame's camera (requested from perception: see its README).

**Older runs:** `scripts/ui/add_sensor_calls.py --run <run> --frame <PerceptionFrame .npz> --out <new run>` runs the
camera backend (default `hsv_ransac`) on a recorded head-camera frame and adds the camera card to the chosen
perception calls (default the first); the others get the card of what the run used. The card states the frame's
source (`values.frame_source`) and each estimate's error vs the simulator (`values.eval_err_mm`, evaluation only).
Same refusals as `add_stages.py`.

Verified on the recorded sort replay `t200_sort_L0_s0` (`runs/ui/replay_r2_sensors`, from `replay_r2_stages_v2`), with
the P1 Isaac RTX head-camera capture of the same layout and seed (`L0_s0.npz`, 848x480, captured separately at the
sort stance; the run's own perception was gt): hsv_ransac found the three cubes, each 0.5 mm from the simulator
centre; the chat shows the frame with the three masks, mask boxes, projected points and robot_base labels, and the
seven later `perceive` calls show the privileged scene-graph card inside their tool cards (8 sensor cards, 7 in tool
cards). The backend took 52.4 s on that frame on a CPU shared with other jobs (that is the duration in the card).

## 3D simulation view

A three.js panel next to the chat (like CaP-X's Viser panel) shows the G1, the table, the buckets and the cubes of the
run, moving with the run (`ui/sim3d.py`, `static/sim3d.js`):
- **robot**: `sim3d.hand_model` picks the hands. `inspire` (default on the `--real` page: `auto`) is the real robot's
  G1 with the **Inspire RH56DFTP** hands: the grafted URDF of `sim.inspire_hand.build_inspire_urdf` compiled by MuJoCo
  (`sim.inspire_mujoco`, 93 drawn bodies, 24 finger joints; needs `scripts/setup/fetch_inspire_hand.sh`, otherwise the
  view falls back to Dex3 and its status line says so). `dex3` (sim pages) is the render module's model
  (`configs/render.yaml`: SONIC's G1 MJCF + Dex3 meshes). The 29 body joints are set by name, so `q[29]` means the same
  in both (same body positions to < 2 mm, `test_inspire_model_keeps_the_29_body_joints_and_moves_the_fingers`). The
  server runs forward kinematics (`mj_kinematics`) on each `state.jsonl` row (`root_pos`, `root_quat_wxyz`, `q`, and for
  Inspire `hand_q`: 6 actuated finger radians per hand, register order; a hand without it is drawn open) and sends one
  pose per drawn body per row; the browser never sees joint angles or file paths. Large meshes are simplified by vertex
  clustering (`sim3d.mesh_cell_m` 1.5 mm above `mesh_simplify_min_faces`: the Inspire G1 goes from 932k to 300k faces). Meshes go out once each, quantized (`AHM1`: uint16 vertices in
  the bounding box, uint16 / uint32 indices; `sim3d.encode_mesh`), by mesh id: only the meshes the model draws are
  served (the allow-list), so no path from the URL ever reaches the file system;
- **scene**: `<run>/scene.json` (the `SceneSpec` written by `scripts/ui/run_episode.py` and by the backfill), else
  rebuilt from a run name `<task>_L<layout>_s<seed>`; static prims as boxes / cylinders, the dynamic objects posed by
  the rows' `objects` (`[x, y, z, qw, qx, qy, qz]`);
- **replay**: the view follows the chat (the newest event's `t_sim`); play / scrub with the slider, untick `follow` to
  move freely. Clicking a chat event seeks the view too. **Live**: it polls for new rows and shows the newest.

### Event scene: what perception saw and where every movement went

On top of that, the view rebuilds a rough scene from the **event stream alone** (no robot I/O; `static/scene_view.js`
turns events into data, `static/sim3d.js` draws it; settings in `configs/ui.yaml` `sim3d.scene_view`). Everything is in
`robot_base` (x forward, y left, z up from the soles, yaw-only, captured at request time) and approximate on purpose:

| Event | Drawn |
|---|---|
| `perception_result` + `sensor_call` (`point_rb`, `extents_m` w/d/h, `confidence`) | the object as a box (a cylinder when its name has one of `cylinder_words`: bottle, cup, ...) of its extents at its point; a fixed-size table slab (`table_size_m`) under it, top at object z - half its height, near edge `table_front_from_object_m` in front of it; label `name confidence` |
| dc_motion reach / place / retract, ik_correct, regenerated reaches (`plan` / `generate` stage numbers `kind`, `hand`, `goal_rb`, `target_rb`; else the `generate` summary `goal (x, y, z)`; else the located object) | a target marker at the goal and an arrow from that hand's palm to it (colour per kind); a retract / posture without a target point gets no arrow (the caption says so) |
| walk / explore step / turn (`approach` stage + tool args `dx_m`, `dy_m`, `dyaw_deg` or the explore `move`; `walk_rb` numbers) | an arrow from the pelvis to the destination (dx, dy), a disc on the floor there and a short arrow for the heading after the turn |
| `verify` stage (numbers `palm_rb`, `target_rb`, `hand`, `error_cm`; older runs: the summary `palm (x, y, z) vs target (x, y, z)`) | the **measured** palm (dark dot) and the error vector palm -> palm goal (red arrow, wireframe goal, `error .. cm` label) |
| generate / plan failed, execute rejected, call failed before moving | that movement greyed (`refused` / `rejected`) |

All movements of the run stay (up to `history_max`); the newest is highlighted with labels, earlier ones are drawn at
`history_opacity`. A legend sits in the view's corner, and a caption under it lists the perceived objects and the
last three movements (`describeMove`: e.g. `reach (right hand) -> water bottle (0.45, -0.08, 0.85) · done · verify:
palm (0.25, 0.10, 1.13), 41.7 cm off`). A replay restart (event `seq` going backwards) clears the scene.

The robot: with state rows it moves as above and the scene is placed at the shown row's pelvis (x, y, yaw). **Real
runs write the MEASURED robot** (`real.measured_state`, started by `scripts/real/ui_run.py`; `sim3d.measured`): at
`measured.hz` (10) the newest `rt/lowstate` sample of the run's read-only stream becomes a row: `q[29]` as measured,
the IMU attitude (yaw relative to the run start), pelvis height from the feet on the floor, xy from leg odometry,
`source: "rt/lowstate"`, and the Inspire finger angles of the last `hand_angles` read the task loop made (teed, no
extra Modbus reads; `hand_src` says which hands were read). The task loop shares its own stream; `home` / `stand` runs
open one (`measured.own_stream_kinds`); `init` / `bringup` do not. The view labels these rows "measured N s ago" and
uses the close camera (`scene_view.camera_eye_m`). Before the first measured row (dry runs, a run without a stream,
and before this change: every real run) it draws the **standing G1 at the `robot_base` origin** (`q = 0`, pelvis at
`standing_pelvis_height_m`; `sim3d.standing_view`) and says that this is NOT the robot's pose. When idle (no run) the
page keeps the last run's last measured row: the UI server holds no robot link of its own, so nothing is streamed
between runs. Arrows start at the palm points (`palm_bodies` + `palm_offset_m`, ~ the Inspire palm centre) of the
shown row.
After a walk, earlier points are still in their own (older) `robot_base`: the view does not chain frames.

Where the numbers come from: `taskloop.loop_events.LoopEvents.goal_numbers(spec)` (on the `plan` and `generate`
stages) and `LoopEvents.verify` (`palm_rb`, `target_rb`, `hand`); `skill_stage.numbers` is a free dict, so the event
schema and its golden are unchanged. Replay of the recorded real runs `ui_20261210_195204` / `ui_20261210_200209`
(before these numbers) uses the summary fallbacks: the first reach shows the palm 51.5 / 41.7 cm off, up at head height
(the DreamControl clip that continued after contact).

```bash
python -m agentic_humanoids.ui --replay runs/real/<ui_run> --speed 0     # the event scene of a recorded real run
```

Routes: `GET /api/sim3d` (config, robot summary or error, scene, `n_rows`, `row_bytes`, `standing`: the standing G1's
body poses, the `pelvis` / `left` / `right` anchors in robot_base and their body indices), `GET /api/sim3d/mesh/<id>`
(404 unless drawn; cached for `sim3d.mesh_max_age_s`), `GET /api/sim3d/frames?start=K&n=N` (`{frames: [{k, t, tw, vf,
b, o, a, src, hs}], next, n_rows, t_send}`; `src` = the row's `source`, `hs` = where the finger angles came from).

Offscreen proof of what the view draws (same model, drawn geoms and FK, rendered by MuJoCo EGL; no browser, no robot):

```bash
PYTHONPATH=src MUJOCO_GL=egl .envs/sonic/bin/python scripts/ui/sim3d_snapshot.py --out runs/sim3d_snapshots \
    --lowstate runs/real/<run>/lowstate.npz     # inspire_model.png + lowstate_compare.png (before Dex3 q=0 | after measured)
```

**three.js** is an ES module loaded by the browser from `sim3d.three_url` / `sim3d.addons_url` (default the jsdelivr CDN,
three 0.160.0); the server writes them into the page's importmap. Without internet the page says so in the panel (the
module script's `error` event) instead of staying blank. For an offline host, copy three once into the git-ignored
`src/agentic_humanoids/ui/static/vendor/` and point the config there:

```bash
mkdir -p src/agentic_humanoids/ui/static/vendor && cd src/agentic_humanoids/ui/static/vendor
curl -sL https://registry.npmjs.org/three/-/three-0.160.0.tgz | tar xz && mv package three   # on a host with internet
python -m agentic_humanoids.ui --replay <run> --set sim3d.three_url=/static/vendor/three/build/three.module.js \
    --set sim3d.addons_url=/static/vendor/three/examples/jsm/
```

`sim3d.enabled: false` removes the panel and its script.

Measured (cluster, CPU only, recorded sort run `t200_sort_L0_s0`, 1041 rows): 644-660 B per state row on disk
(unchanged); frames JSON 1.90 MB for the run (about 1.8 kB per row), meshes 5.67 MB once. Live (rows re-written at
10 Hz into a `--live` run): row written -> received over `/api/sim3d/frames` p50 105 ms, p90 185 ms, max 207 ms (the
0.2 s poll dominates); in headless Chromium with software GL on a shared CPU the page had each row p50 605 ms,
p90 4.8 s after it was written. The view redraws only on a change (pose, camera, mesh, size), and one frames
request is in flight at a time.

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
| `python -m agentic_humanoids.ui (--replay <run> \| --live <run> \| --harness \| --real [--dry-run]) [--port N] [--host H] [--speed S] [--set k=v ...]` | serve the page for one run, or the harness / real-robot chat page (also `scripts/ui/serve.py`); exits within `server.shutdown_grace_s` of SIGTERM / Ctrl-C even with a page open |
| `server.serve(app, host, port, cfg)`, `server.request_shutdown(app)` | uvicorn with a shutdown that ends the never-ending responses (MJPEG, `/ws`, approval long polls) first, then cancels what is left after `server.shutdown_grace_s` |
| real routes: `POST /api/approval/<id>`, `GET /api/approval/<id>/wait`, `POST /api/bringup`, `POST /api/home`, `POST /api/soft_stop`, `GET /api/run/<run>/log/<file>` (`server.run_log_path`, `server.RUN_LOG_FILES`); `approval_board.ApprovalBoard` | approvals without polling, Init, Home, Soft stop, the logs behind a failure card (section "Real robot") |
| `server.create_app(run_dir=None, cfg=None, *, live=False, harness=None) -> FastAPI` | the app. Routes: `GET /`, `/static/*`, `/api/run`, `/api/events?resume_from=N`, `/api/state`, `/api/time`, `/video/<name>`, `/api/frame/<cam>/<k>` (run video frame k as JPEG: the live frame file, else decoded from `<cam>_camera.mp4`), `/api/file/<rel>` (an image inside the run folder; relative paths only), `WS /ws?resume_from=N&speed=S` (live: `&state_from=K`); live only: `/live/mjpeg/<cam>`, `/live/frame/<cam>` |
| `server.ReplayRun(run_dir, cfg)`, `.summary()` | loaded run: events, problems, videos, `has_state` |
| `server.LiveRun(run_dir, cfg)`, `.refresh()`, `.summary()`, `.finished` | a run being written: events and state rows read incrementally |
| `server.load_state_rows(run_dir)`, `server.state_row(row)` | `state.jsonl` rows without the joint vector |
| `tail.EventTail(run).poll(final=False)`, `tail.load_run_events(run) -> (events, problems)`, `tail.events_path(run)` | validated incremental reading |
| `replay.events_from(events, resume_from)`, `replay.replay_delays(events, speed, min_gap_s, max_gap_s)`, `replay.ReplayControl` | which events, how long to wait, browser commands |
| `frames.list_videos(run_dir, order)`, `frames.video_file(run_dir, name)`, `frames.frame_time_s(video_frame, fps)`, `frames.video_fps(events)` | run videos and event → player time |
| `frames.LiveFrames(run_dir, recent).latest(cam) -> (name, jpeg, mtime) \| None`, `frames.live_cameras(run_dir, order)`, `frames.is_complete_jpeg(b)`, `frames.mjpeg_part(jpeg, headers)`, `frames.valid_camera_name(n)` | live camera frames |
| `frames.frame_jpeg(run_dir, camera, k, every_n) -> bytes \| None`, `frames.run_file(run_dir, rel) -> Path \| None` | a stage's camera frame / image |
| `backfill.add_stages(events, run_dir, n_max) -> (events, report)`, `backfill.write_backfilled_run(src, dst)`, `backfill.read_run_events(run_dir)` | stages for a run recorded without them (`scripts/ui/add_stages.py`) |
| `config.load_ui_config(overrides) -> UIConfig` (`ServerConfig`, `ReplayConfig`, `LiveConfig`, `CanvasConfig`, `Sim3DConfig`, `HarnessConfig`, `SkillsConfig`, `PlanConfig`) | the `server` / `replay` / `live` / `canvas` / `sim3d` / `harness` / `skills` / `plan` blocks of `configs/ui.yaml`; `SkillsConfig.label_of(tool)` |
| `plan_view.reduce(events, gate_verdicts) -> dict`, `plan_view.read_jsonl_rows(path, max_rows, kinds, keep_all)`, `plan_view.load_plan_inputs(run_dir, ...)`, `PLAN_STAGES`, `GATE_STAGE`, `PLAN_EVENT_KINDS` | the Plan panel's view of a typed-task run (section "Plan panel") |
| `GET /api/run/<run>/plan[?until_seq=N]` (`server.run_folder_path`, `server.PlanCache`); page: `static/plan.js` (`window.ahPlan`; pure helpers `planChipLabel`, `planAttemptLine`, `planComponents`, node-tested) | the Plan panel's JSON (400 bad name, 404 no such run folder) and its rendering |
| `sim3d.RobotModel(render_overrides, hand_model="dex3"\|"inspire", mesh_cell_m, simplify_min_faces)`: `.summary()` (+ `hand_model`, `fingers`, `note`), `.mesh_bytes(mesh_id) -> bytes \| None`, `.body_poses(row) -> [[x, y, z, qw, qx, qy, qz]]`, `.qpos(row)`, `.hand_qpos(side, q6)` | the 3D view's robot: drawn geoms, quantized (simplified) meshes, forward kinematics of a state row (body joints by name, Inspire fingers from `hand_q`) |
| `sim3d.cluster_mesh(vert, face, cell_m) -> (vert, face)` | vertex-clustering mesh simplification of the served meshes |
| `sim3d_snapshot.snapshot(robot, row, width, height, lookat, distance, azimuth, elevation) -> rgb`, `.label(img, text)` | offscreen MuJoCo render of the view's robot (`scripts/ui/sim3d_snapshot.py`) |
| `sim3d.StateRows(run_dir)`: `.refresh()`, `.frames(robot, start, n_max)`, `.row_bytes()`; `sim3d.encode_mesh` / `decode_mesh` | state rows read incrementally (restart on rewrite) and turned into 3D frames |
| `sim3d.scene_for_run(run_dir)`, `sim3d.scene_spec_for_run(run_dir) -> (SceneSpec \| None, source)`, `sim3d.write_scene(run_dir, spec)` | the run's scene (`scene.json`, else from the run name) |
| `sim3d.standing_view(robot, scene_view_cfg) -> {b, anchors, idx, source}` | the standing G1 + palm / pelvis anchors of the event scene (runs without state rows) |
| `static/scene_view.js` (`AHSceneView.newScene`, `.reduceEvent(scene, ev, history_max)`, `.describeMove`, `.parseTriple`) | the 3D view's event scene as data (node-testable) |
| sim3d routes: `GET /api/sim3d`, `/api/sim3d/mesh/<id>`, `/api/sim3d/frames?start&n` | 3D view data (section above) |
| `sensor_call` events (`orchestrator.sensor_calls`; page: `renderSensorCall`, pure helpers `overlayOps`, `sensorValueRows`, `sensorHeader`) | sensor reads inline in the chat (section above) |
| `backfill.check_new_run_folder(src, dst)`, `backfill.write_run_copy(src, dst, events, report_file, report)` | the derived-run writing both backfill scripts share |
| harness routes (`--harness`): `POST /api/start` `{"instruction", "layout"}` -> 200 `{"ok", "job"}` / 400 / 409 (a run is running) / 503 (no GPU, `tried`); `POST /api/stop` (header `X-AH-UI: 1`, which the page sends; without it 403, so another site open in the browser cannot stop the run through the tunnel) -> 200 / 409; `/api/run` adds `harness` (`busy`, `job`, `layouts`, `default_layout`, `gpus`, `example`, `runs_subdir`) and is `mode: idle` before the first run | start / stop a sort run from the page |
| `harness.Harness(cfg, launcher)`: `.start(text, layout)`, `.stop()`, `.check()`, `.status()`, `.run` (the `LiveRun`), `.job`; `harness.append_closing_events(run_dir, status, detail, error)` | one running job and its live run; `session_state` + `task_complete` (`stopped` / `job_exited`) appended when the episode could not write them |
| `launcher.JobLauncher(cfg.harness, root)`: `.start(RunRequest) -> Job`, `.poll(job)`, `.stop(job)`; `launcher.episode_argv(...)`, `run_name(layout, now)`, `job_exit_code(log)`, `LaunchError(tried)` | the run as a `run_job.sh` GPU job: GPUs tried in order (exit 3 = busy -> next), typed text as one argv element, SIGTERM / SIGKILL to the job's own process group only |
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
- progress line: `generation_status` / `motion_progress`; a finished `generation_status` adds a chip with the text
  DreamControl sampled from (from the agent's `motion_prompt` or the catalogue), and "why?" shows `skill_result.why`
  `motion_text` / `motion_prompt` / `motion_fallback` (wave6);
- "why?": `agent_text` of the same `turn` (`text`, `thinking`);
- prompt card: `agent_prompt` (`turn`, `messages` with `role` / `content` / `name` / `tool_call_id` / `tool_calls`,
  `chars`, `truncated`; `tools` when the list changed, `tool_names`, `n_messages`, `chars`, `provider`); the "thinking"
  indicator runs from it to the turn's first `agent_text` / `tool_call_start` / `error`;
- skill label: the `skills` config of `/api/run` (`config.skills`) for the card's tool;
- stage strip: `skill_stage` (`request_id`, `stage`, `status`, `title`, `summary`, `numbers`, `series`, `images`,
  `frame_start` / `frame_end`, `source`); a perception stage without a call card gets its own "Perception" card.

## Example

```bash
# on the cluster (sonic env); laptop: ssh -N -L 8200:localhost:8200 <cluster>, then open http://localhost:8200
.envs/sonic/bin/python scripts/ui/serve.py --live runs/ui/live_sort/t200_sort_L0_s0     # while run_episode.py --isaac runs
.envs/sonic/bin/python scripts/ui/serve.py --replay tests/fixtures/ui/sort3_out_of_reach
# -> ui: replaying sort3_out_of_reach (63 events, 0 videos) at http://127.0.0.1:8200
PATH="<dir of the claude CLI>:$PATH" .envs/sonic/bin/python scripts/ui/serve.py --harness   # chat page: type a task, Start
.envs/sonic/bin/python scripts/ui/run_episode.py --scenario claude_replay     # writes runs/ui/demo_claude_replay/
```

```python
>>> from fastapi.testclient import TestClient
>>> from agentic_humanoids.ui.server import create_app
>>> from agentic_humanoids.ui.config import load_ui_config
>>> c = TestClient(create_app("tests/fixtures/ui/sort3_out_of_reach", load_ui_config(["replay.speed=0"])))
>>> with c.websocket_connect("/ws?resume_from=61") as ws:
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

- `sort3_out_of_reach` (63 events, 9 of them `agent_prompt`): 3 cubes. The first `place(bucket_green)` fails with `TARGET_UNREACHABLE` /
  `out_of_reach` and the cube stays in the hand. The failure is **injected**: the fake world has no reach model, so
  there is no `err_xy_mm` here. The policy calls `perceive`, then retries (`attempt 2`, `retry_of c4_0`), and the
  retry succeeds. 9 tool calls, 1 failure, 3/3 sorted. Provider: `NarratedSortPolicy`, the deterministic
  `SortPolicyProvider` test double with one templated sentence per decision. It is **not a model**.
- `taskloop_plan` (42 events + 4 gate verdicts): a typed-task run for the Plan panel, written by
  `tests/unit/test_plan_view.py::build_demo` through the strict emitter and `GateLog`, with hand-set numbers. No robot
  and no model are involved. It contains:
  - `find`: not found, then found after a step back;
  - `reach`: 61 mm off (HERO `ik_correct`), then an IK correction that passes;
  - a replan to v2 (pinch instead of grasp);
  - a pinch whose approval the user rejects.
- `sort3_claude_replay` (61 events, 9 of them `agent_prompt`): the recorded live Claude run `tests/fixtures/agent/loop_sort_claude_cli.jsonl`
  (`claude-haiku-5-5`), replayed by hash. Its "why?" texts are the model's own. The injected `TRACKING_FAULT` on
  `bucket_green` leads the model to call `get_state` and retry. 9 tool calls, 1 failure, 3/3 sorted.

## Measured

- CPU, cluster `.envs/sonic`: `tests/unit/test_ui_server.py` 22 passed (3 consecutive runs); `--doctest-modules
  src/agentic_humanoids/ui` passed.
- A real uvicorn server on loopback (`scripts/ui/serve.py`, fixture `sort3_out_of_reach`) answered `GET /` (200,
  2521 B) and `/static/app.js` (200). A `websockets` client at `speed=4` received all 54 events (the fixture before `agent_prompt` existed) in seq order in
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

`tests/unit/test_ui_scene_camera.py` (CPU): the scene camera's framing (`scripts/real/sim/scene_camera.py`: follows the
robot towards the box with a lag, snaps on a reset, does not swing while the robot turns in place, frames the robot
alone when the box is far), its config file = its defaults, the panel only with the sim profile, the rs_stream reader on
JPEG + empty-depth frames, `/real/scene.*` and `/api/run` keys (absent without a scene camera), every panel still in the
page, and the page helpers in node (layout choice, detection line, Plan now line / counters / gate text).
`tests/unit/test_plan_view.py::test_harness_*`: the now line, counters and gate briefs of the demo run.


`tests/unit/test_ui_stages.py` (CPU, pipeline stages):
- the stage vocabulary is the schema literal;
- pick stages: pipeline order, sources, numbers, frames, and a failed generation stops the strip;
- pick stages on a cumulative telemetry use only the call's rows: track window, error, servo times and the call's own
  attach. Tested three ways: from the events, from `attach_step`, and from `pick_segment`;
- place stages show the release corrections;
- perception stages with `gt` and with the camera contract;
- `execute_skill` emits its stages before the result;
- the backfill puts stages where a live run writes them, is idempotent, and leaves the source run alone (also tested
  through the script);
- `/api/file` and `/api/frame` are served;
- the JS stage helpers run in node.

`tests/unit/test_plan_view.py` (CPU, Plan panel):
- the reducer covers:
  - a 2-attempt reach whose second attempt is an IK correction, with the C2 gate verdict on its verify;
  - explore found after a step back;
  - an approval rejection that stops the step;
  - a monitor breach that soft-stops;
  - a replan to version 2;
  - a pending approval and a running stage that stay open;
  - unknown and malformed events, which are ignored;
  - a view from gate verdicts only;
  - a view from tool calls + `StepFeedback` only;
  - the wave7/tl-loop `LoopEvents` shapes: graph in the result data, `skill_stage` per call, the IK correction split
    into an attempt, approval `details.node`, `detector_status` deduplicated against the gate log;
  - tl-loop scenarios with exact stage keys and counts: a rejected reach, a hand C4 failure, `ask_user` between
    nodes and as a node, `INFEASIBLE`, `EXPORT_REFUSED`, `IDENTICAL_RETRY`, the gate log's detail merged into a
    `detector_status` verdict, an explore retry worded from its move, a superseded running attempt;
  - NaN / malformed gate rows and 300 fuzzed runs, which always give strict JSON;
  - a refused `plan_graph` call in the version strip.
- the `taskloop_plan` fixture regenerates through the strict emitter and is valid against the golden.
- the route serves the fixture (`until_seq` included) and refuses `..`, hidden names, encoded slashes and a symlink
  out of the runs folder.
- the page carries the panel.
- the `plan.js` helpers run in node.

`tests/unit/test_ui_harness.py` (CPU, harness): one `agent_prompt` per turn, before that turn's answer; turn 1 carries
the typed instruction verbatim and the tool list, turn 2 only the echoed reply + tool result (tool list unchanged);
contents cut to `events.max_prompt_chars`; schema-valid against the golden; every sort tool has a label in the project
wording; with an in-process fake launcher: idle page, start with the typed text (stripped, otherwise unchanged) and a
live stream of exactly the episode's lines, 400 / 409 / 503 refusals, Stop (closing events appended after a half-written
line, seq without gap, socket ends, a new run may start), a dead job gets `job_exited`, live routes follow the current
run; `JobLauncher` with a stub `run_job.sh`: GPUs in order (busy 8 -> 9), env `AH_ISOLATE=bwrap` / `AH_ROOT`, the
typed text as one argv element, no second GPU after a non-busy failure; every flag of the command is accepted by
`run_episode.py --help`; Stop kills a real process group and leaves another process alone.

`tests/unit/test_ui_live.py` (CPU, M9): a run folder that grows while a live socket is open is streamed in seq order,
exactly the file's lines, with its state rows (no `q`) and `end` after `task_complete`; `resume_from` / `state_from`;
pause holds and play releases; no events → `end` with `finished: false`; `/api/run` lists cameras and mp4s; the newest
complete frame is chosen (a half-written JPEG is skipped; a lagging `index.jsonl` is ignored); `/live/frame` (204 / 200 /
404 for a bad name) and the MJPEG stream's parts and end; an out-of-order seq is skipped; a replay of the finished
run sends exactly what the live socket sent.

`tests/unit/test_bringup_server.py` (CPU): the approval long poll is woken by the POST (not its timeout), answers at
once when already answered, refuses a bad id / another run / no header; `ApprovalGate.ask_async` against a real
uvicorn server answers via the server, and via the file when nothing listens; the log route serves the five log
names only and refuses `..`, encoded slashes, hidden names and a symlink out of the runs folder; Soft stop is an async
route and sends nothing in a dry run; `python -m agentic_humanoids.ui --real --dry-run` exits within 6 s of SIGTERM
with `/real/camera.mjpg` open (0.2 s measured on the Legion; the code before this fix was still running 15 s later).

`tests/unit/test_robot_home.py` (CPU): Home's command sequence is read-only checks -> ONE always-asked card ->
`sonic_planner.py release && idle` -> hands open; a rejection or a stopped controller sends nothing (the chat says
"press Init first"); a hand that does not open fails its card with the angles; Init ends with an approved hands-open
step; `open_hands` fails only the silent hand; `ui_run --home` asks even with approval mode off; `POST /api/home`
needs the header, starts `--home` and answers 409 while a run is active.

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
- `server` (host 127.0.0.1, port 8200, poll_s, video_order, frame_jpeg_quality 85 and frame_max_age_s 3600 for
  `/api/frame`, shutdown_grace_s 3: SIGTERM ends open streams, then cancels what is left after it);
- `real` (the real-robot page; `real.bringup`: every timeout, pattern and ssh setting of the Init / Stand / Soft stop
  path, validated by `real.bringup_config.BringupConfig`);
- `replay` (speed, min_gap_s, max_gap_s, speeds menu, frame_grab_timeout_ms 8000: a stage picture cut from the video in
  the browser);
- `live` (poll_s, frame_poll_s, max_frame_hz, frame_recent, wait_for_run_s, end_idle_s, camera_order);
- `canvas` (x/y range, hand_offset_m, footprint_m per class);
- `sim3d` (enabled, three_url, addons_url, poll_s, max_frames_per_fetch, mesh_max_age_s, follow_live, camera_eye_m,
  camera_target_m, hand_model `auto` | `inspire` | `dex3`, mesh_cell_m, mesh_simplify_min_faces; `measured` (real runs'
  measured rows, `real.measured_state`): enabled, hz 10, own_stream_kinds `[home, stand]`, stream_hz 25, hands; `scene_view`: enabled, table_size_m, table_front_from_object_m, default_extents_m, cylinder_words,
  standing_pelvis_height_m, pelvis_body, palm_bodies, palm_offset_m, fallback_palm_rb, camera_eye_m / camera_target_m
  (no state rows), history_max, history_opacity, marker_radius_m, label_height_m, colors);
- `sensor_calls` (read by `orchestrator.sensor_calls`: enabled, subdir `sensors`, camera_sensor `head_rgbd`,
  jpeg_quality, max_image_px 960, max_objects, box_half_m, colors per object colour);
- `harness` (gpus `[8, 9]`, task `t200_sort`, layouts, default_layout, agent `claude_cli`, python, script, run_job,
  runs_subdir `runs/ui/harness`, isolate `bwrap`, run_timeout_s, extra_args, max_instruction_chars, start_timeout_s,
  stop_grace_s, job_poll_s, example);
- `plan` (max_events 20000 plan events kept per run, max_gate_rows 5000, cache_runs 8 run folders whose parsed files
  are kept, refresh_ms 400: the page refetches the plan at most this often while events arrive);
- `skills` (`kinds`: label + what does the work; `tools`: kinds per tool and one detail line). `return_to_ready` is a
  joint blend to the ready posture, which is neither a DC-SONIC nor an IK motion; it is labelled `ready-pose motion`.

The `video` block belongs to `sim.cameras` and the `events` block to `common.events` (its `stage_series_max`,
`stage_candidates_max`, `stage_reasons_max` and `stage_numbers_max` cap what a `skill_stage` carries).

## Not done here (later tickets)

Harness limits (review of the M9 + harness merge, 2026-12-10): the routes always follow the harness's *current* run, so
a second tab that reconnects after another tab stopped run 1 and started run 2 joins run 2 (the single-page flow resets
correctly); the running job lives only in the server's memory, so after a server restart the page shows idle while the
GPU job continues (the `harness.gpus` list and `run_job.sh`'s idle check still cap concurrent runs). Fixed in that
merge: a harness run's `rows.jsonl` is written in its own run folder (`--run-name`), the shared `runs/ui/harness/rows.jsonl`
is no longer truncated by each start; start / stop no longer hold the harness lock while `run_job.sh` / the process-group
kill run, and polls skip instead of waiting (no event-loop stall); the typed task is one `--instruction=<text>` argument
and control characters are a 400; a live server follows a rerun into the same folder (`EventTail.restarts`).

- **Steering a running run** (inject a message, pause the robot): not done. The harness starts and stops a run; the
  page's pause holds only the browser's stream, not the robot. One run at a time per server.
- `render/scene.py` (quat) and `render/core.py` (key aliases), in the M9 file list for a MuJoCo-rendered live view, were
  not needed: the live view streams the Isaac RTX frames the run video already writes.
- `scripts/ui/render_run_video.py` (in the M8 file list, a demo video from a UI replay) is not written. It needs a run
  with `state.jsonl` from Isaac (M9/M11).

## Extending this module

- A new event kind: add a `case` in `handle()` in `static/app.js`; the server forwards any valid event unchanged.
- A new Plan stage: emit it with `taskloop.trace.emit_stage(em, node, attempt, "<name>", status, numbers=...)` (any
  name works; add it to `plan_view.PLAN_STAGES` for a label and default uses chips, and to `_auto_sub` to word its
  numbers). A new kind the plan should read: handle it in `plan_view._Build.event`, then add it to `PLAN_EVENT_KINDS`
  and to `PLAN_KINDS` in `static/plan.js` (a node test keeps the two lists equal).
- A new detail on cards: return a numeric `skill_result.metrics` key matching the `DETAIL_KEY` pattern in `app.js`, or
  extend `errorDetails` (pure, node-tested).
- A new live data stream: tail its file in `LiveRun.refresh()` and send it from the live loop in `create_app` as a new
  message `type` (the page ignores types it does not know).

**LLM selector (real page header).** Provider + model dropdowns ("Other..." takes any model id) and **Verify**
(which model actually answered). `POST /api/llm` / `POST /api/llm/verify` (`server.py`), `RealLauncher.set_llm`
(`<runs>/llm_choice.json`, applied as `AH_LLM_PROVIDER` / `AH_LLM_MODEL`; see `agent/llm/README.md`). Disabled
during a run.

