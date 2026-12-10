# Agent UI: per-step pipeline view (CaP-X style)

Status: **built** on `wave6/ui-pipeline-design` (stage events, live emit, back-fill, page). The camera perception
pictures and the camera completion check come from `wave6/perception-loop`. The real finger grasp numbers come from
`wave6/real-grasp`. Until those branches land, the page shows those slots as **placeholders**, and each slot says so.

Architecture terms used here: Claude (the agent) calls one skill per tool call. Skills are perception skills, DC-SONIC
motions (DreamControl generates, SONIC tracks) and IK motions (IK computes, SONIC tracks; fine grasp, place). A
"sort run" is one agent episode of the colour sort.

## 1. What CaP-X shows (sources opened)

Sources:
- Repo `github.com/capgym/cap-x` at `acac62f` (2026-11-23): `web-ui/README.md`, `web-ui/src/types/messages.ts`,
  `web-ui/src/components/{ChatMessage,ExecutionDetailDropdown,VisualizationPanel}.tsx`,
  `capx/web/async_trial_runner.py`, `capx/integrations/franka/{control,control_reduced}.py`,
  `capx/envs/simulators/franka_real.py`.
- Paper arXiv 2603.22435 (HTML): appendix B.1 "User Interface", figures 9-10, section 3.2 (Visual Differencing
  Module).
- Project page `capgym.github.io` (source repo `capgym/capgym.github.io`). I extracted frames from two of its demo
  videos: `AgiBot Pyramid.mp4` (the web UI is inset in the corner) and `sim_put_bowl_in_drawer_w_retry.mp4`.

What the UI is:
- **Layout.** A React chat panel takes 50 % of the width. The other 50 % is a Viser 3D view in an iframe. A config
  and model picker sits at the top. A chat box at the bottom lets the user inject text between turns, and a "pause
  each turn" option waits for that input. Paper figure 9: "select the task and model at the top, view the model's
  responses and execution details in the middle, and provide instructions at the bottom".
- **One turn.**
  - A "Thinking..." / "Reasoning" block, collapsible.
  - The model's answer, with its Python code blocks.
  - One "Block N" card per code block: Running / Completed / Failed, then stdout / stderr.
  - The reward or completion flag.
- **Per API call inside a block: the "Execution Details" dropdown.** Every perception or control API the generated
  code calls logs a step with `_log_step(tool_name, text, images)`, sent live as an `execution_step` WebSocket event.
  Seen in the code and the demo video:
  - `get_observation`: camera RGB.
  - "SAM3 Segmentation": the RGB with the masks overlaid, plus "Best detection score: 0.87".
  - "OWL-ViT Detection" / "Molmo Point Prompt": the image with the point or box drawn.
  - "Point Cloud + OBB": text "Position: [x y z] (1.2s)". There is no picture; the point cloud and box go to the
    Viser view.
  - "Contact GraspNet": "N candidates, best score=..., Grasp position: [...]".
  - "IK Solver": "IK converged".
  - "Go to Pose": "Moving to pose [x y z] and quaternion [...] with right arm", then the head and wrist camera
    images when the pose is reached.
  - "Close Gripper" / "Open Gripper": text only.
  - "Query VLM": the prompt, the response and the image it looked at.
  - "Robot Says": a status line.
- **Verification.**
  - A VLM pass called the Visual Differencing Module (M3 in the paper). It takes the task and the previous and
    current images, describes what changed and says whether the task is complete. It shows as a "State Comparison"
    card (`image_analysis` event).
  - The agent's own checks inside its code, for example comparing object heights to confirm a stack.
  - The environment reward on the block result.
- **3D.**
  - A Viser iframe with the robot URDF, the depth point cloud, the segmented object's points, the oriented box frame,
    the best grasp frame and the camera frustum with the camera image.
  - Paper appendix B.1: "live robot URDF, trajectories, and a depth pointcloud".
- **Live vs replay.**
  - Everything is live over a WebSocket: `model_streaming_delta`, `code_execution_start/result`, `execution_step`,
    `visual_feedback`, `image_analysis`, `trial_complete`.
  - I found no replay mode in the web UI. The demo videos are screen recordings.

## 2. What our page had, and the gap

| | before this branch |
|---|---|
| agent turn | `agent_prompt` card (what Claude is sent), Claude's text, "why?" toggle with the handling path |
| tool call | one card: signature, OK/FAILED chip, error code, failure mode, a few `_mm` metrics, detector chips |
| camera | the Isaac RTX cameras: live MJPEG (M9) or the recorded mp4s, seeked to the card's event |
| inside a call | **nothing**: no perception picture, no 3D target computation, no motion source, no IK numbers, no tracking error, no grasp detail, no completion picture |

## 3. Design: a stage strip on every tool-call card

Each tool-call card shows a row of stage buttons in pipeline order:

`camera · segment · 3D position · approach · plan · DreamControl · IK refine · SONIC track · grasp · release · verify · result`

- Colour: blue (spinning) while the stage runs, green when ok, red when failed, grey dashed when skipped.
- Clicking a stage opens its detail:
  - the title and status;
  - a **source badge** that says where the numbers come from:
    - `camera` (green);
    - `simulator (privileged)` (amber);
    - `DreamControl bank / live / cache` (violet);
    - `ik`, `sonic`, `detector ...`;
  - a one-line summary;
  - the pictures;
  - a small plot when the stage has a series;
  - a numbers table;
  - a "video frame a–b" link that seeks the run video to the stage.
- The newest finished stage opens on its own until the user picks one.

### 3.1 Per stage: what it shows and where it comes from

All of it is one event kind, `skill_stage`. Section 4 has the fields.

| stage | shows | data source (emit point) | real today | placeholder today |
|---|---|---|---|---|
| perceive | backend, object count, camera intrinsics; picture: camera RGB | `perception_result` fields + perceiver `last_stage_info` (`orchestrator.agent_env.SkillToolEnv.perceive`) | observer `world` camera frame at that moment; backend name and numbers | robot head-camera RGB (needs camera perception) |
| segment | per-object mask pixels, confidence; pictures: mask overlay, depth with mask outline | `last_stage_info.images.mask/depth`, `objects[id].mask_px` | none with `gt` perception (status `skipped`, says why) | mask overlay |
| localize (3D position) | per object: `pixel_uv` -> `depth_m` -> `p_cam` -> `p_world` -> `robot_base` position, error vs simulator; picture: estimated centre (cross) vs simulator (ring) | `last_stage_info.objects[id]` + scene graph | scene-graph positions in `robot_base` (labelled simulator, privileged) | pixel/depth/camera-frame rows and the picture |
| approach | walks, object in band, object and band target in robot_base, yaw error | pick `extra.approach_final`, `approach_walks` | yes | - |
| plan | object id, planned centre vs simulator centre (mm), stance, grasp / pre / lift waypoints, hand yaw | pick `extra.grasp_plan`, `planned_center_w`, `true_center_w`, `target_error_mm` | yes | - |
| generate (DreamControl) | source (bank / cache / live), profile, target in robot_base, bank distance, candidates (index, valid, score, ee_error_mm, rejection) and the chosen one, generation time, retreat retry, error (e.g. `bank_miss`) | pick `extra.api1` (+ `candidates`, `selected_index`, `stage_timings`, added here); a `running` marker before the API-1 call | yes; bank runs have no candidate list (the bank returns one clip) | - |
| refine (IK) | pick: reach mode, IK error max, transit IK error, phase frame counts, table penetration, clearance re-plans, waypoints in the pelvis frame. place: release checks, measured error per check (plot), joint step per correction, stop reason | pick `extra.pick_block`, `clearance`; place `extra.release_corrections` | yes | - |
| track (SONIC) | per control step: arm joint tracking error (RMS of measured minus reference over the hand's 7 joints, deg), whole-body RMS, palm height (plot); servo re-solve error per update (plot); duration, drift, fall | `telemetry.npz` (`q`, `q_ref`, `palm`, `step`, `time_s`): only the call's own rows (the file is cumulative since reset; rows after the call's `skill_start` time, the pick from `extra.pick_segment`) + `extra.servo`; a `running` marker before `sim.execute` | yes (needs `q_ref` in the telemetry; Isaac runs have it) | - |
| grasp | grasp mode, attached, attach distance and centre (mm), snap (mm / deg), palm-object minimum, refusals; picture: hand camera at the attach step; later finger joint closure and contacts | pick `metrics.attach_*`, `extra.grasp_events`; `extra.finger_q` / `extra.contacts` once `wave6/real-grasp` writes them | yes; today's grasp is the attachment abstraction, and the stage title says "attach" | finger close / contact rows (empty until real-grasp) |
| release | released, xy error from the planned point, palm error, planned vs measured object; picture: hand camera at release | place `metrics.release_*`, `extra.release` | yes | - |
| verify | detector verdict and readings (lift, hold, inside container, final xy error); picture: close-up camera when the detector decided; camera completion check | `extra.pick_detector` / `container_detector` | simulator detector verdict (labelled privileged) | camera completion check (head camera + VLM verdict), until `wave6/perception-loop` emits it |
| result (execute) | any other skill (`shift_stance`, `return_to_ready`, press, ...): status and scalar metrics, plus SONIC tracking when it has telemetry | `ExecutionResult` | yes | - |

The stage pictures are not new files. Each picture is a **frame of a run camera** at the stage's video frame. The
server serves it from the live frame files or decodes it from the mp4 (`GET /api/frame/<cam>/<k>`). If the server
cannot, the page grabs the frame from the mp4 in the browser. Perception pictures are files in the run folder
(`GET /api/file/<path>`).

### 3.2 Live vs replay

- **Live.**
  - `generate` and `track` light up (`running`) when they start. `generate` turns ok/failed as soon as API-1
    returns, so it does not keep spinning while SONIC tracks.
  - When the API-2 call returns, `execute_skill` emits the finished stages. They are built from the result and its
    `telemetry.npz`, and they come before the detector verdicts and `skill_result`.
  - The perception stages follow each `perception_result`.
  - Camera frames come from `video/frames/<cam>/` while recording, and from the mp4 afterwards.
- **Replay.** The same events, from `events.jsonl`. A run recorded before this branch gets its stages from
  `scripts/ui/add_stages.py`, which uses the same builders on the run's `calls/<request>/` files. That script writes a
  new folder and leaves the recorded run unchanged.

### 3.3 Claude's prompt and response per turn

This part is unchanged and already live:
- `agent_prompt`: the transcript sent, the tool list and the instruction highlighted;
- "Claude is thinking" with a timer;
- `agent_text`: the answer;
- the tool-call card: "chosen by <model>".

The stage strip sits inside the tool-call card, so one turn reads top to bottom: prompt, answer, call, stages, verdict.

## 4. Events and artifacts

### New: `skill_stage` (`src/agentic_humanoids/schemas/ui_events.py`, golden `schemas/json/ui_events.json`)

| field | type | meaning |
|---|---|---|
| envelope | `run_id, seq, t_wall, t_sim, video_frame, call_id` | as every event; `call_id` puts it on the tool-call card |
| `request_id` | str or None | the API-2 call (same as `skill_start` / `skill_result`) |
| `skill` | str | skill id (`perceive` for perception stages) |
| `stage` | one of `perceive, segment, localize, approach, plan, generate, refine, track, grasp, release, verify, execute` | |
| `status` | `running / ok / failed / skipped` | |
| `title`, `summary` | str | |
| `numbers` | dict | scalars or short lists / dicts |
| `series` | dict of lists or None | plot data, <= `events.stage_series_max` (120) points; x = `t_s` or `check`; `servo_*` pairs with `servo_t_s` |
| `images` | list of `StageImage` | `{path}` (run file) or `{camera, video_frame}`; `caption`; `placeholder: true` = empty slot |
| `frame_start`, `frame_end` | int or None | run video frames the stage covers |
| `source` | str | `camera`, `sim_privileged`, `bank`/`cache`/`live`, `ik`, `sonic`, `detector (sim privileged ...)` |
| `duration_s` | float or None | |

### Emit points

| where | what |
|---|---|
| `orchestrator/stages.py` (new) | pure builders: `pick_stages`, `place_stages`, `generic_stages`, `perception_stages`, `stages_for_result`, `result_stages`, `track_numbers`, `FrameIndex` |
| `orchestrator/execute_skill.py` `_emit_skill_end` | `emit_stages(result_stages(res, sim))` before the detectors and `skill_result` |
| `orchestrator/pick/execute.py` `_running` | `running` markers before the API-1 call (`generate`) and before `sim.execute` (`track`); `extra.api1` now records `candidates`, `selected_index`, `stage_timings` |
| `orchestrator/agent_env.py` `SkillToolEnv.perceive` | `perception_stages(fields, perceiver.last_stage_info)` after `perception_result` |
| `ui/backfill.py` + `scripts/ui/add_stages.py` (new) | stages for a recorded run, from `calls/<request>/result.json`, `telemetry.npz`, `video/index.jsonl` |
| `ui/server.py` | `GET /api/frame/<cam>/<k>`, `GET /api/file/<path>` |

### Contracts for the parallel branches (nothing else to change in the UI)

- **`wave6/perception-loop`** (camera perception and the camera completion check):
  - Set `perceiver.last_stage_info` after each perceive:
    - `camera`;
    - `K: [fx, fy, cx, cy]`;
    - `images: {rgb, mask, depth, target}`, as paths relative to the run folder (e.g.
      `perception/<n>/01_rgb.png` from `perception.steps.save_steps`);
    - `objects: {id: {pixel_uv, depth_m, p_cam, p_world, p_robot_base, mask_px, points, confidence, err_mm_vs_sim}}`.
  - The camera completion check (built in the UI, coded against this contract and tested with a fixture): put
    `extra["camera_check"] = {verdict, success, confidence, backend, object_id, container_id, frame_path, mask_path,
    overlay_path (or camera + video_frame), detector_success, agrees_with_detector, numbers}` in the pick / place
    result (paths relative to the run folder). The verify stage then shows the frame, mask and overlay, the numbers
    (prefixed `camera_`) and "agrees" / "DISAGREES with the detector"; without the key a placeholder says the check
    did not run. `stages.camera_check_stage` builds a stand-alone verify stage for a separate check call.
  - The perception wording follows the backend: `gt` privileged scene graph, `oracle` privileged (renderer
    segmentation ids), any other backend `camera (<backend>)`; layout fixtures (buckets) say `sim_privileged (layout
    fixture)`.
- **`wave6/real-grasp`** (finger grasp in place of the attachment; coded against its telemetry keys, not merged here):
  - `grasp_mode` starting with `physics`, or `finger_closure` in the telemetry, gives the stage "Grasp: fingers
    (physics)": close / held step, lost events, closure max, contact force max / final, finger q at held, and the
    closure and contact-force series (keys `finger_closure` (N,2), `finger_q` (N,2,7), `finger_contact_n` (N),
    `hand_body_pos` / `hand_body_quat` / `hand_body_names`; grasp events `close` / `held` / `lost` / `open`).
  - The place release then shows the fingers opening (`open` event, closure series). The attach path is unchanged.

## 5. "UI version of the simulation"

- **(a) Isaac camera streams in the page: done.**
  - Live: MJPEG of `world` / `closeup` / `hand` (M9).
  - After the run: the mp4s.
  - Per stage: the camera frame at the stage (this branch).
  - Cost to add the robot's own head camera as a fourth stream: one more camera in `configs/sim/cameras` (the head
    D435 preset exists in P1). It renders about 0.1 s per capture at 848x480, so the sim slows by about the same as
    one existing camera (M9 measured about 0.09 s per render).
- **(b) A browser 3D view (three.js, rotatable), rebuilt from `state.jsonl`: built** (`ui/sim3d.py`,
  `static/sim3d.js`; module README "3D simulation view").
  - The `state.jsonl` rows needed nothing new: they already carry `root_pos`, `root_quat_wxyz`, `q[29]` and
    `objects{id: [x, y, z, qw, qx, qy, qz]}` at 10 Hz (660 B per row on disk, measured on the recorded sort run
    below), so old runs replay unchanged.
  - Forward kinematics runs on the server, not in JS: MuJoCo `mj_kinematics` on the render module's model
    (`configs/render.yaml`: G1 MJCF + Dex3 meshes), about 6 us per row, giving 30 body poses per row. It matches
    `render.scene.fk_body_positions` to < 1e-5 m (test). The browser never sees joint angles or file paths.
  - Meshes come from the compiled model, quantized (uint16 vertices, `AHM1`): 49 meshes, 5.67 MB in all, sent
    once each, by mesh id (only drawn meshes: the allow-list). No mesh conversion step and no binary in git.
  - The scene: `<run>/scene.json` (written by `run_episode.py` and the backfill), else the task layout of the run
    name.
  - three.js 0.160 from a configurable URL (CDN default; offline: a local copy, documented); a load failure shows a
    message in the panel.
  - Measured (cluster, CPU only; the recorded sort run `t200_sort_L0_s0`, 1041 state rows):
    - state row on disk 644-660 B (unchanged schema); `/api/sim3d/frames` JSON 1.90 MB for the 1041 rows (about
      1.8 kB per row: 30 body poses + object poses); meshes 5.67 MB once (49 of 49);
    - replay in headless Chromium (software GL): first frame drawn 6.0-8.8 s after load;
    - live (a feeder re-writing the rows at 10 Hz into a `--live` run; no Isaac, no GPU was free): row written ->
      received over `/api/sim3d/frames` polled every 0.2 s: p50 105 ms, p90 185 ms, max 207 ms (1000 rows; the poll
      interval dominates). Row written -> the page has it, in headless Chromium with software GL on a CPU shared with
      other jobs: p50 605 ms, p90 4.8 s, max 9.5 s; all 1041 rows arrived once, in order.
    - Fixed by this measurement: the live poll asked again while a request was in flight (rows doubled, lag
      inflated) and the view redrew 315k vertices every animation frame (now only when a pose, the camera, a mesh or
      the size changes: 225 redraws in the 110 s run).

## 6. Built, measured, shown

The page has been built (the static mock planned in the first draft was not needed). The module docs are the ui
README section "Pipeline stages" and `docs/modules/ui.md`.

**Replay of a recorded Claude sort** (`live_sort_r2`, Claude haiku, Isaac, `gt` perception; recorded before
`skill_stage` existed). The stages were added by `scripts/ui/add_stages.py`:
- 75 stages on 10 calls with a `calls/` folder;
- 4 `shift_stance` calls without a folder: result stage only;
- 8 perception calls;
- 190 events, stream invariants hold.

Measured on the page (screenshots under the run's `replay_r2_stages_shots3/`):

| call | stage | shows |
|---|---|---|
| T3 `pick_side_table(cube_green)` | DreamControl | bank clip 5.6 cm from the target, 0.559 s |
| T3 `pick_side_table(cube_green)` | SONIC track | frames 748-1164; 833 control steps (16.66 s); arm tracking error 14.6 deg mean, 36.9 deg max; 7 servo re-solves (24.3 -> 22.0 mm); pelvis drift 21 mm |
| T3 `pick_side_table(cube_green)` | grasp | attach at frame 986, 70 mm from the palm point, snap 15.8 mm / 6.67 deg; hand camera picture |
| T2 `place(bucket_red)` | IK refine | one check, 14.2 mm, stop `gate_ok` |
| T2 `place(bucket_red)` | release | 14.2 mm xy from the planned point, 0.031 m above the rim, frame 612 |
| T2 `place(bucket_red)` | verify | inside, 6.2 mm final xy error; camera completion check shown as a placeholder |
| T11 `pick_side_table(cube_blue)` | DreamControl | failed `GENERATION_FAILED bank_miss` (nearest bank clip 0.209 m away); the strip stops there |

What the numbers say:
- The arm tracking error is real, not a joint-order artefact: shifting `q` against `q_ref` by up to 40 steps does
  not reduce it.
- It is dominated by the wrist. In call 0 the right wrist pitch has a 25 deg mean error. At t = 18 s its reference
  asks for 90 deg and SONIC reaches 30.

**Fixed during the build.** A call's `telemetry.npz` holds every row since reset, and its `segment` column is a
counter. The first version therefore:
- started every track window at frame 0;
- mixed earlier calls into the tracking error;
- showed the run's first attach (frame 311) for every grasp.

`stages.call_rows` and `stages.pick_start_step` now cut the rows to the call. The test is
`test_pick_stages_use_only_the_calls_rows_of_a_cumulative_telemetry`.

**Live Isaac sort** (2026-12-10; `run_episode.py --isaac --agent claude_cli`, layout 0, one GPU job, `gt`
perception, Claude haiku). Run summary:
- 99 events, all schema-valid, stream invariants hold, 0 emit errors;
- 33 stage chips on 8 tool calls plus the perception cards;
- the page showed `running` chips for DreamControl and SONIC while the call ran, then the finished stages.

Episode, as the strips show it:

| turn | call | outcome | stages |
|---|---|---|---|
| T1 | `pick(cube_red)` | ok | approach frames 22-55; bank clip 7.9 cm; track frames 55-487 (864 steps, arm 9.9 deg mean, 10 servo re-solves); attach frame 309; lift 0.31 m |
| T2 | `place(bucket_red)` | ok | release corrections 78.5 -> 39.8 -> 10.8 mm; release frame 717; inside, 15.9 mm |
| T3 | `pick(cube_blue)` | failed `drift` | left hand; arm error 38.4 deg mean, rising to an 86 deg plateau; palm-object minimum 82.5 mm; no attach |
| T4 | `pick(cube_blue, hand=right)` | ok | attach frame 1653, lift 0.32 m |
| T5-T7 | `place(bucket_blue)` ×3 (default, `toward_hand`, `near_edge`) | `ik` error | plan stage failed: no release pose |
| T8 | `shift_stance(dy 0.08)` | failed | "empty walk bank": the walk-clip bank was not present in this branch's cluster worktree (`runs/` is per worktree). This is an environment gap, not a skill result |

The episode ended on `agent:max_consecutive_failures` with 1 of 3 cubes correct.

Screenshots are under the run's `live_sort_stages_shots/` (finished run) and `live_sort_stages_shots_midrun/` (running
chips). This run loaded the code before two refinements: the early DreamControl result and the failed-grasp frame.

## 7. What is next (build plan)

1. Perception-loop lands: `last_stage_info` + camera `verify` stage; then the page shows the camera, mask, 3D chain
   and camera check with no UI change.
2. Real-grasp lands: `finger_q` / `contacts` in the grasp stage; add `q_hand` to the telemetry for a closure plot.
3. three.js view (section 5b): built. Next: overlays (the stage's target point, grasp waypoints) and, once
   real-grasp lands, the Dex3 finger joints in `state.jsonl` (the view draws fixed fingers until then).
4. A per-turn "Visual Differencing" style picture pair (before / after, from the `world` camera at `skill_start` and
   `skill_result`). It is cheap: two `/api/frame` URLs, no new event.
