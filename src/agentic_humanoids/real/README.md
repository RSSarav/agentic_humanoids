# real: language instruction -> real Unitree G1 (rubber hands, gantry), planned offline

**Gate limitation verified December 6, 2026.** The evaluator counts rows after the first playback edge even if playback immediately stops. An offline test with one active tick, missing pelvis-height samples and 696 subsequent reference-aligned rows returned a pass. Until the evaluator checks continuous playback and required telemetry, inspect the raw playback interval, joint telemetry and pelvis-height coverage before interpreting any pass. Preserve failed attempts in the trial record.


Env: the planning machine (a GPU server over ssh, or `AH_SERVER=local`): Python 3.10+ with numpy, scipy, pydantic,
pyyaml, jsonschema, pillow (CPU only). The sim
gate additionally uses the gear_sonic MuJoCo sim and the x86 build of the deploy binary (one GPU, ~0.2 GB).
Guide for running it on the robot: [docs/real_robot.md](../../../docs/real_robot.md).

## What it does
One head-camera capture and one instruction ("touch the orange box") become a **checked SONIC reference folder** that
the user plays on the robot with the stock `gear_sonic_deploy` controller. The module is glue: every step is an
existing API or module, run on real data instead of simulator state.

```
robot (read-only)          GPU server (this module)                                          robot (user runs it)
D435i RGB-D + lowstate --> real.capture: pelvis pose from feet + IMU, camera pose (URDF mount)
                           -> API-3 execute_instruction(instruction, runtime=real):
                                perceive  RealTabletopPerceiver = perception.localize_tabletop + HSV grounder
                                decide    agent.AgentDriver + MockProvider (keyword; no live LLM), one skill enabled
                                ground    agent.grounding (scene object -> robot_base target)
                                execute   RealPressExecutor: press point -> API-1 generate_motion(mode=bank_only)
                                          (bank = DreamControl's released real-G1 stand presses + repo arm IK;
                                          executor.generation_mode: live = DreamControl generates it on the
                                          API-1 GPU service, with the agent's motion_prompt if agent.motion_prompt)
                                          -> real.export (slow-down, 50 Hz, return to frame 0, FK, SONIC CSVs
                                             via the deploy's own convert_motions.py) + gantry safety checks
                           -> scripts/real/sim_gate.sh: MuJoCo sim2sim with the same deploy binary  --> run_real.sh
```

## Files
| File | Contents |
|---|---|
| `config.py` | `configs/real/g1_real.yaml` models (`load_real_config`) and the git-ignored host file (`load_hosts`) |
| `capture.py` | `Capture`, `load_capture`, `pelvis_pose_from_state`, `frame_from_capture` -> `PerceptionFrame`, `synthetic_capture` (rendered test scene) |
| `runtime.py` | `RealTabletopPerceiver`, `RealRobot` (pose only), `agent_registry` / `driver_factory`, `rewrite_instruction` |
| `claude_agent.py` | `ClaudeCodeProvider`: the agent's LLM through headless `claude -p` (the planning machine's Claude Code login, no API key; no tools/MCP/settings), keyword `MockProvider` fallback; optional `read_sensor` rounds over `perception.sensors` (`attach_sensors`); `agent.provider` in `configs/real/g1_real.yaml` |
| `executor.py` | `press_point`, `hand_target`, `press_geometry` (an object on a stand, `GraspTarget.support_z`: its measured height replaces `box_extents_m[2]`), `table_check_args`, `export_checked`, `RealPressExecutor` (API-3's executor slot; never drives the robot; a `walk_to` step writes `walk.json`) |
| `motion_prompt.py` | `with_motion_prompt`: lets the real agent write `motion_prompt` (`agent.motion_prompt: true`); the press forwards it to API-1 `options.prompt` in `live` mode |
| `subtask_runner.py` | live subtask chain on the robot: `RealSensorSource` (lowstate + FK, IMU, Inspire FORCE_ACT, head camera; logged with evidence), `RealSubtaskBackend`, `attach_subtask_chain` / `execute_real_chain` (orchestrator README "Subtask chain") |
| `export.py` | `sonic_arrays`, `safety_check`, `load_writer`, `write_reference_folder` |
| `pick.py` | pick with an Inspire hand, pure functions: `grasp_geometry`, `with_retreat`, `with_dwell`, `export_pick`, `hand_schedule` |
| `pick_step.py` | `plan_pick_step` (called by `RealPressExecutor` for `pick.skill_id`), `bank_pick_motion`, `agent_registry` / `driver_factory` with the pick skill |
| `pick_bimanual.py`, `pick_bimanual_config.py` | two-hand variant of the pick for a box too wide for one hand, pure functions: `two_hands_wanted`, `clamp_geometry`, `pose_ik`, `clamp_motion`, `squeeze_estimate`, `with_set_down`, `export_bimanual`, `clamp_checks`, `clamp_schedule`; config model `PickBimanualCfg` |
| `pick_bimanual_step.py` | `plan_bimanual_step` (called by `plan_pick_step` when `two_hands_wanted`) |
| `pick_top.py` | grasp from above for `pick_stand` (`configs/real/pick_top.yaml`): `top_variant`, `top_grasp_geometry`, `top_margins`, `top_grasp_type`, `top_config`, `check_top_grasp` |
| `pick_top_motion.py` | arm motion of a top grasp: `top_pick_ik` (`early_arrival`, `approach_offsets`, `descent_offsets`, `approach_raise`, `hold_pose_shift`) |
| `grasp_library.py` | scripted grasp types for the Inspire hands (`configs/real/hand_grasps.yaml`): `load_grasp_library`, `select_grasp`, JSON for the robot |
| `hand_skill_plan.py` | the agent skills `close_hand` / `open_hand`: `hand_skills`, `build_hand_step`, `add_to_schedule` |
| `hand_step.py` | the two hand skills in a plan: `agent_registry` / `driver_factory` with them, `plan_hand_step` (called by `RealPressExecutor`), `summarize` (`hand_steps` in `summary.json`) |
| `dc_policy.py`, `dc_policy_sim.py` | DreamControl's shipped task policies (`configs/real/dc_policies.yaml`): observation, target frame, step record, MuJoCo runner (`docs/dc_policy_skills.md`) |
| `dc_policy_step.py` | a shipped policy as a planned-only step of a plan (`gripper.dc_policy_skills`, off by default): `plan_dc_policy_step`, `dc_policy_steps` in `summary.json` |
| `hand_steps.py` | the `now` hand steps of a plan for `g1_task.sh`: `plan_hands`, `robot_steps` (the robot's `hand_steps.json`), `review_steps`; CLI `kind`, `export`, `describe`, `review` |
| `hand_review.py` | `review_hands`: the hand tool's result against a pick's `hand_schedule.json` (fired, on time, held, grasp type; pre-shapes, two-hand grasps and a tool error are reported); `describe_schedule` |
| `plan.py` | `check_robot_state`, `plan_instruction` (API-3 on the real runtime + `summary.json`; `events=` a `RealRunEvents` streams every step to the live UI) |
| `live_events.py` | live real-robot UI (`python -m agentic_humanoids.ui --real`): `RealRunEvents` wraps the perceiver (capture card, `sensor_call` for the head camera with HSV masks / boxes / projected points via `camera_card` + `grounder_masks`, and for `rt/lowstate` via `lowstate_card`; perceive / segment / localize stages), the provider (`agent_prompt`, `agent_text` with the plan, `read_sensor` readings as `sensor_call`) and the executor (per step: optional approval (the live UI does not use it: only the motion's execution waits), `skill_start`, `generation_status`, `step_stages` plan / generate / refine, the advisory sim check `gate_stage` (never fails the step), `skill_result`); `execute_card`, `finish` |
| `approval.py` | approval mode, ONE rule: a step whose `details["moves_robot"]` is true (or `always=True`, which sets it: an executed motion with `--execute stream`, Stand, the Init bring-up steps, every task-loop motion) always shows its card and waits for an explicit Approve, even with approval mode off; other steps are skipped when the mode is off. In the live UI the ONLY blocking step is before a motion goes to the robot. `ApprovalGate.ask_async` writes `approval_request`, then waits without polling: it long-polls the UI server (`GET /api/approval/<id>/wait`, `AH_UI_URL`), which answers the moment Approve / Reject is posted; without a reachable server it watches `<run>/approval/<id>.json`; writes `approval_result` (cancellation: `by: run stopped`). `ApprovalGate.ask` is the synchronous wrapper; `write_answer`, `set_mode`, `read_mode` |
| `head_camera.py` | the head camera for the live UI: `RsStreamHeadCamera` (client of `rs_stream_server.py` on PC2: header + `>II` JPEG / 16-bit depth PNG frames), `grab_rs_rgbd` (one RGB-D frame for perception from the same stream), `StreamHeadCamera` (`cam_stream.py` `/color.jpg`), `ReplayHeadCamera` (dry run: recorded or synthetic frames), `SwitchableHeadCamera` (follows the page's Dry run / Real robot switch), `head_camera` |
| `ask.py` | perception questions in the live UI: `Primitives` (`detect`, `segment`, `deproject`, `colour_of`, `locate` on one head-camera frame; the tools Claude sees come from the skill library, `library/perception.yaml` via `library.tools.ask_tool_specs`; `Primitives.call` goes through `library.registry.call_entry`, results carry `_provenance`; Claude may send bounded threshold `overrides` per step: `detect.min_score`, `segment.min_mask_box_frac`, `deproject.mad_k`), `real_colour_grounder` (the g1_real.yaml colour grounder for colour retries), `models_of`, `PerceptionService` (models loaded once in the UI server; `/api/perception/*`), `HttpPerception` / `LocalPerception`, `ClaudeAsker` (`claude -p` with the image, one tool per turn) / `KeywordAsker` (dry run), `answer_question` (events: one card per call, the answer) |
| `init_check.py` | read-only bring-up checklist of the UI's Real robot mode, **async and concurrent** (`asyncio.gather`, per-check timeout `real.bringup.check_timeouts`, each card as its check finishes, summary in fixed order): network (`ping_async` per host, concurrent; plus one receive-only LiDAR read, `CheckSources.lidar_card`, when the LiDAR answers), head camera (`port_open_async`, `rs_start_command` on PC2), lowstate / hand cards, models, controller status, built-in locomotion mode (read only); `CheckSources`, `run_init` |
| `robot_init.py` | the UI's **Init** button after the checklist (async, over the run's `RobotLink`): release Unitree built-in locomotion (SDK `MotionSwitcherClient`, approval card: the robot goes limp); start `WALK=1 bash run_real.sh` in tmux `ah_sonic` with the pane mirrored to `$AH_ROBOT_DIR/logs/ah_sonic/controller_<run>.log` (`pipe-pane`, attached before the controller starts), streamed back with `tail -F`: wait for the `Type 'yes'` prompt, `send-keys yes` (after the approval card), wait for `Init Done`, fail at once on `real.bringup.fail_patterns`; copy the log tail to `<run>/controller.log`; `stand` (the checks and robot command of `g1_task.sh start`: `pgrep -x g1_deploy_onnx_`, walk mode, `sonic_planner.py start`; no `yes` piped anywhere; also the Stand quick action); every card asked with `always=True` + `details["moves_robot"]` (the one approval rule); failure cards name the step, the failing command and the cause line, link the logs and carry the last output lines (`step_card`, `StepFailed`); `soft_stop` (async one-shot ssh, Ctrl-C into the tmux session) for the **Soft stop** button; last step `hands` (approval card, then `ctx.open_hands`: both Inspire hands open, measured angles on the card); `check_controller` (read-only controller + walk-mode check), `run_step` (one step's chat card); `run_bringup_steps`, `BringupContext` |
| `robot_home.py` | the UI's **Home** button (`ui_run.py --home`): read-only `check_controller` (none running: "press Init first", nothing sent), ONE always-asked approval card "Home: stand straight + open both hands", then `home_stand_command` = `sonic_planner.py release && sonic_planner.py idle` (planner IDLE at the default height `real.bringup.standing_height_m`), the measured pelvis height (`pelvis_height_from_lowstate`: one `rt/lowstate` capture, foot-sole FK), then both hands open; `run_home_steps` |
| `hand_open.py` | open both Inspire hands over Modbus TCP for Home / Init: `open_hands` (configure, all six joints to `real.bringup.hand_open_angles`, wait until within `hand_open_tol`; hands concurrent on daemon threads, a silent hand fails only its side), `open_one_hand`, `hands_summary` (measured angles per hand, 1000 = open), `hand_sides` (an empty or serial `AH_HAND_*` leaves that hand out) |
| `robot_link.py` | `RobotLink`: async ssh to one robot computer, **one multiplexed OpenSSH connection per run** (master `ControlMaster=yes -N -f` on `<short tmp>/%C`, started once under an `asyncio.Lock`, commands as mux clients, short `ControlPersist`, `close()` = `ssh -O exit`); `run` (stdin `/dev/null`, own process group, timeout; the group is killed on timeout or cancellation), `stream_lines` (remote reader killed when the block is left, unterminated prompt lines seen, escape codes stripped), `wait_for_line` / `LineStream.wait_for` (`FailPatternSeen`, `LineTimeout`, `StreamClosed` with the last lines); `CommandResult`; `run_local` (the same for local commands); `in_daemon_thread` (blocking reads that cannot be cancelled); `FAKE_SSH_SCRIPT` for tests |
| `lowstate_stream.py` | `LowstateStream`: read-only streaming `rt/lowstate` over the run's `RobotLink` (robot side `scripts/real/robot/lowstate_stream.py`, `AH_LS {json}` lines at ~25 Hz, `stream_lines(keep_all=False)`); newest sample stamped on arrival; `read()` refuses a missing, stale (> `max_age_s`) or ended stream with the cause; the task loop's state source for perception and the runtime monitors; `stream_command(hosts)` |
| `run_log.py` | per-run logging: `RunLogs` opens `bringup.log` (DEBUG, ISO-8601 times, `[run= step= cmd=]` from contextvars that follow asyncio tasks) and `commands.jsonl` (`CommandLog`: every command with full stdout / stderr, capped per field with an explicit truncation marker); `step_scope`, `next_cmd_id`, `cap_text`, `log_url` |
| `bringup_config.py` | `BringupConfig`: the `real.bringup` block of `configs/ui.yaml` (timeouts, prompt / Init Done / fail patterns, tmux session, ssh connect / keep-alive / persist, check timeouts, approval long poll, log caps, Home / hands-open settings: `home_stand_timeout_s`, `standing_height_m`, `hand_open_*`, `hand_connect_timeout_s`) |
| `quick_actions.py` | page buttons (`configs/real/quick_actions.yaml`): `load_quick_actions`, `joint_motion` (stance -> joint targets, min-jerk, hold), `QuickMotionExecutor` (export + checks like a press), `write_summary` (for `g1_task.sh push` / `stream`) |
| `library_backends.py` | real backends of the skill library's perception entries (`@register(entry_id, backend="real")`): `capture_frame` (rs_stream), `detect`, `segment`, `deproject`, `colour_of` (wrap `ask.Primitives`), `locate` with the retry knobs `method` {auto, detect_segment, colour (the real robot's thresholds)} and `depth_source` {sensor, mono}; reports the models that ran (`_models`) |
| `sim_gate.py` | `evaluate_gate` (deploy CSV logs vs plan; used for the sim gate and for `g1_task.sh review` of a real run), `evaluate_walk` (commanded vs measured walk in the sim gate) |
| `check_image.py` | `check_image` / `save_check_image`: box outline, press point and hand target on the head-camera picture (`perception_check.png` of every plan) |
| `gripper.py` | Inspire hands (Modbus TCP, port 6000) as parallel jaws: `InspireHand` (`configure`, `set_width(w)` -> finger angles sent, `angles()` / `forces()` = measured `angle_act` / `force_act` registers, `width()` = measured jaw opening in [0, 1], `wait(w)` -> (width, s)), `jaw_angles`, `width_of`, `ModbusTCP` (`read(addr, n)` function 0x03, `write(addr, values)` function 0x10), `FakeModbus` (in-memory registers for tests; setpoints reached at once), `load_cfg`; CLI `main` = `python3 gripper.py status|open|close|width W --hand left|right|both` (stdlib only, runs on the robot; returns 1 if a hand did not answer); `g1_task.sh gripper` |
| `planted.py` | `plant_feet` (a whole-body clip with its steps removed: stand, crouch, grasp held, stand; legs re-solved so both feet stay fixed), `solve_legs` |
| `balance.py` | `com_positions` (numpy FK + `g1_mass.py`, optional Inspire mass per wrist), `support_polygon`, `support_margin` (CoM inside the feet) |
| `g1_mass.py` | GENERATED body masses / centres of mass (SONIC MJCF; `scripts/tools/gen_g1_mass.py`) |
| `ground_pick.py` | `planted_clip`, `plan_ground_pick` (SONIC planner walk to the clip's grasp spot, planted DreamControl top-grasp clip, arm IK, whole-body export and checks); CLI `scripts/real/plan_ground_pick.py`, robot path `g1_task.sh ground setup/plan/run` |
| `measured_state.py` | `MeasuredStateWriter`: the UI 3D view's MEASURED robot. A real run (`scripts/real/ui_run.py start_measured_view`) appends `<run>/state.jsonl` rows at `sim3d.measured.hz` from the newest sample of the run's read-only `LowstateStream` (the task loop's own, shared by `attach_reader`; `home` / `stand` runs open one): `q[29]`, IMU attitude with yaw since the start (`measured_pose`: pelvis height from the feet, xy by `LegOdometry`), `source: "rt/lowstate"`, Inspire `hand_q` from the loop's own finger-angle reads (`closing_to_radians`; no extra reads). Never sends anything to the robot; a failing row is skipped |
| `leg_odometry.py` | `LegOdometry`: pelvis displacement from leg joint angles + IMU (rt/lowstate), used by `sonic_planner.py walk --odom-iface` to stop walks at the target (numpy only, runs on the robot) |
| `viewer.py`, `viewer_data.py`, `viewer_media.py` | `build_viewer`: one self-contained `viewer.html` per run (agent, perception + segmentation, DreamControl motion videos, sim gate and real run vs reference); `scripts/real/make_viewer.py`, `g1_task.sh view` |

Scripts: `scripts/real/g1_task.sh` (workstation orchestrator: check, setup, capture, plan, push, go, synthetic, review, view, stream, start, run, gripper, hand; its hand part is `g1_hands.sh`), `plan_task.py` (server entry), `sim_gate.sh` +
`sim_gate_eval.py`, `build_dc_stand_bank.py` (bank), `build_dc_pick_bank.py` (pick clips of the bank), `measure_dc_bimanual.py` (FK numbers of DreamControl's two-hand clips), `sweep_pick_bimanual.py` (two-hand pick over box widths and positions), `sim/headless_sim.py`, `robot/` (read-only capture, camera
server, `run_real.sh` (`WALK=1`: zmq_manager input), `stream_motion.py` (`--hands`: with `hand_run.py`, the hand tool starts at the send), `hand_run.py`, `hand_skill.py`, `sonic_planner.py` (walk commands)), `deploy_patches/` (gear_sonic_deploy patches, applied to deploy copies only with `apply_all.sh`: soft stop on
Ctrl-C, optional init pose, and the history-pad patch: the stock deploy zero-pads the policy's 10-frame history for 0.2 s after "]", a zero gravity vector the policy
never saw in training, and the legs jolt; the patch repeats the oldest real entry, as Isaac Lab does).

## Robot bring-up (Init, Stand, Soft stop): async, one ssh link, logged

`scripts/real/ui_run.py --init | --bringup | --action stand` run under `asyncio.run` (`ui_run.amain`):

* **One ssh connection per run.** `RobotLink` starts an OpenSSH master once (an `asyncio.Lock` serialises the start,
  so concurrent checks share it), runs every robot command as a mux client and ends the master in `close()`
  (`ssh -O exit`); `ControlPersist` (`real.bringup.control_persist_s`) bounds how long a crashed run's master lives.
  The control socket is `<short tmp>/ah-ssh-*/%C` (unix sockets are limited to 104 bytes).
* **Timeouts and cancellation.** Every command has a timeout (`real.bringup.*_timeout_s`); on timeout or cancellation
  the remote command is killed (`remote_wrapper`'s watchdog sees its ssh stdin close), then the local process group,
  reaped before the exception moves on (`asyncio.shield`). Output is collected with stdout, stderr and the exit
  gathered, never `Process.communicate()` (on Python 3.12+ it closes stdin, which would fire the watchdog at once).
  Streams drain stderr in the background, so a noisy reader cannot stall stdout. `ui_run.amain` supervises the run's
  work as a child task: SIGTERM / SIGINT (the page's Stop) cancel it, the clean-up gets `real.bringup.cancel_cleanup_s`
  (validated to be below `real.stop_grace_s`, Stop's SIGKILL deadline) and is abandoned after it; then
  `session_state stopped` + `task_complete` status `cancelled` close the chat and the link is closed (master ended,
  any command still running killed). Signals during that closing are ignored.
* **A started controller is never left unwatched.** If the controller step fails or is stopped after the tmux session
  may have started (prompt timeout, a fail pattern after `yes`, `Init Done` timeout, stream lost, Stop), a soft stop
  (Ctrl-C into the session) is sent at once, first in the clean-up budget, and the card says whether it was sent. A
  controller that was already running before Init is never stopped by it. The start command itself re-checks
  `pgrep -x g1_deploy_onnx_` on the robot right before `tmux kill-session` and refuses (exit 3, nothing touched) if a
  controller appeared while the approval card waited.
* **No polling.** The controller's output is streamed (`tmux pipe-pane` -> robot log file -> `tail -F` over the link)
  and matched as it arrives: `Type 'yes'` (answered with `tmux send-keys` only after the approval card), `Init Done`,
  or a fail pattern (the step fails at once, with that line as the cause). `real.bringup.fail_patterns` are run_real.sh's
  exact fatal messages and its exit lines, never bare words (`Error`, `lacks`) that non-fatal lines also hold;
  `ignore_patterns` (`WARNING:`) are never failures. Approvals long-poll the UI server and fail closed: only the exact
  decision `approved` approves, any other value is a rejection.
  Checks with no async API (Modbus hand reads, the rs_stream frame, the perception status) run on daemon threads.
* **Logs** (`runs/real/<run>/`, also `GET /api/run/<run>/log/<file>` in the UI): `bringup.log` (DEBUG,
  `<ISO time> <LEVEL> [run= step= cmd=] <logger>: <message>`; command output lines are in it too), `commands.jsonl`
  (one object per command: `id`, `step`, `target`, `remote`, `argv`, `start`, `end`, `duration_s`, `rc`,
  `timed_out`, `cancelled`, `stdout`, `stderr`, full output up to `real.bringup.max_field_bytes` per field, then an
  explicit `[... truncated N bytes ...]` marker; the Soft stop button's record is added by the UI server with
  `by: ui_server`), `controller.log` (tail of the robot-side controller log, on success
  and failure), `steps.log` (local scripts), `job.log` (the run's stdout / stderr). A failure card's summary is
  `FAIL: <step>: <cause> | command <id> `<remote command>` | logs: ...`; to see why, open `commands.jsonl` at that id.

Request to the UI module (done in this branch): the server serves those logs, the approval long poll and an async
Soft stop (`ui/README.md`).

## Walking (`walk.enabled`, off by default)
An out-of-reach object gets a `walk_to` step (SONIC planner) before the press, then the robot re-captures and re-plans.
`perceive()` marks each object `reachable` with API-1's workspace check (`press_reachability`). See
[docs/real_robot.md](../../../docs/real_robot.md) "Walking up to an out-of-reach object".

## Whole-body clips (ground pick)
`export.sonic_arrays(..., whole_body=True)` keeps a clip that steps or crouches as it is (no pelvis slide back to the
start, continuous root orientation, the final blend to standing with the feet planted where the clip ends) and
`safety_check` then applies `safety.whole_body` instead of "legs and pelvis still". See docs/real_robot.md "Ground pick".
Balance: DreamControl's top-grasp clip is not balanced at its grasp (it stands on one foot), so `plant_feet` moves the
pelvis until the centre of mass is over the feet (`ground_pick.plant.balance`), and `safety_check` refuses any whole-body
clip whose centre of mass leaves the feet's support polygon (`safety.whole_body.min_com_support_margin_m`); docs/real_robot.md
"Balance".

## Grippers and the table check
`gripper.enabled` (hands mounted): the press aims the closed Inspire hand and the hand is closed before streaming.
Every export runs `export.hand_table_clearance` over all frames against the measured table plane (`safety` failure if
any hand point over the table is within `gripper.table_clearance_m`). See docs/real_robot.md "Inspire hands".

Inspire hands (separate from the press pipeline): `scripts/real/hand_task.sh` + `robot/inspire_hand.py` find, read, move
and calibrate the G1's Inspire RH56 hands over their registers (Ethernet or RS-485), close them on an object until contact (`grasp`)
and fire timed hand actions from the start of a reference playback (`track`); `robot/inspire_hand_sim.py` is a fake
hand for dry runs. Guide: [docs/inspire_hands.md](../../../docs/inspire_hands.md). Run on the lab G1's two RH56DFTP hands (December 7, 2026): all 12 joints moved (wiggle), `calibrate` zeroed idle force, `grasp` reported `HELD` on a handle with either hand and `EMPTY` with empty hands.

Hands in a run (`g1_task.sh`; guide: docs/real_robot.md "A pick run" and "Hand skills"):

| Command | Pick (`hand_schedule.json`) | `now` hand steps (`summary.json` `hand_steps`) |
|---|---|---|
| `push <run>` | schedule -> `<AH_ROBOT_DIR>/logs/ah_hand/<run>/` | `hand_steps.json` there; a plan without a motion copies no reference |
| `stream <run>`, `run <run>` | sets the `before` hand state, then `stream_motion.py --hands`: `inspire_hand.py track` fires the timed actions from the send | asks for `yes`; steps before the motion, the motion, steps after it once it has ended (send time + duration + 1 s); a plan without a motion runs the steps only |
| `review <run>` | `hand_review.json`, `HAND REVIEW PASS` / `FAIL` | `hand_steps_review.json`, `HAND STEPS PASS` / `FAIL` |
| `hand <args>` | | `hand_skill.py` on the robot by hand: `list`, `grasp --type T --hand H`, `release --hand H` |

A press without hand steps runs as before. Nothing of this has run on the robot.

## Inspire hand weight (`real.hand_weight`)

The model `real.balance` sums (SONIC's MuJoCo G1, `real.g1_mass`) has 0.17 kg rubber hands; the Inspire RH56DFTP is
0.878 kg (Unitree's URDF via `configs/real/inspire_hand_model.yaml`, not weighed). `safety.whole_body.wrist_extra_mass_kg`
is 0.708 (was a 0.5 estimate) at `wrist_extra_offset_m` 0.145 m along the hand (was 0.08 implicitly):
`added_load(side)` derives both (0.140 right / 0.150 left, closed fingers). The CoM support check (export), the planted
ground pick's balance offset and its cache key use them. Optional compensation, OFF until a run shows sag
(`export.hand_weight`): `gravity_bias` raises the arm joints' references by `gain x tau / kp` (`tau` = the torque holding
the extra mass at that pose, finite-difference FK; `kp` = SONIC's G1 arm stiffness 14.25 / 16.78 N m/rad), applied in
`export.sonic_arrays`; `reach_offset` adds `reach_offset_m` to every aim point (`executor.aim_point`). SONIC is a policy,
not a PD on the reference, so the bias's effective gain is unknown until measured on the robot.
Hand geometry from the same model: `gripper.press_contact_offset_m` 0.169 m ahead of the rubber-hand origin with
`press_contact_side_m` [0.033, 0] (closed fist front; was 0.09, which aimed the hand ~8 cm too deep), and the table-check
envelopes `points_open` / `points_closed` now reach 0.30 / 0.22 m (were 0.20 / 0.13, shorter than the hand).

## The start ("]") and the gantry
The reference starts and ends in the controller's standing pose (`export.start_pose: controller_default`), so "]" asks
for no pose change. The sim gate follows the operator procedure: rope carrying the robot through INIT and "]", 3 cm of
slack added once the policy holds it, then "t". Peak joint speed in the first second after "]" (sim): stock deploy,
rope slack 8.1-13.5 rad/s (6 runs); patched deploy, rope carrying 5.3-6.6 rad/s (7 runs). Details:
[docs/real_robot.md](../../../docs/real_robot.md), section 6.

## Frames
* **Motion frame** = feet-anchored world: pelvis over the origin in DreamControl's stance, x = pelvis heading, z = 0 at
  the soles. The bank clips are written in it, the hand target is computed in it, and API-1 gets it as a
  `robot_base` target with an identity frame pose. With the gantry rope slack the feet carry the robot and stay
  planted, so box-relative-to-feet is what stays fixed between capture and execution.
* Pelvis pose at capture: xy from the measured foot positions (forward kinematics), height from the lowest sole,
  roll/pitch from the IMU (yaw removed).
* SONIC tracks joints, not the pelvis position, so the hand lands relative to the real pelvis. Measured on the robot
  (one standing touch, 2026-12-09, controller joint log): pelvis 22 mm behind the stance at capture and 41-50 mm behind
  while the arm was out; the hand ended 60 mm short of the plan, 41-50 mm of it from the pelvis, 7-19 mm from arm and
  waist tracking; legs moved up to 0.19 rad, pelvis tilt stayed under 1.2 deg. `executor.aim_from_measured_pelvis`
  aims the clip by minus the capture offset (`aim_point`; not after a walk step), `executor.target_bias_m` adds a
  measured residual. `plan.json` records `hand_target` (where the hand should end) and `aim` (what the clip is solved to).
* Camera: `perception.camera.camera_pose_world` with the real head D435 mount
  (`perception.interop.extrinsics.hse_mount_override`, 47.6 deg down) + `perception.pitch_correction_deg`.

## Pick (`pick_stand`)
Planned when the instruction asks for it ("pick up", "grab", "grasp", "take", "lift", "hold": `pick.aliases`) and both
`pick.enabled` and `gripper.enabled` are true; "touch / press" still plans the press, and `walk_to` goes in front of
either. The skill is not in `configs/skills.yaml`: `real.pick_step` adds it to the real agent's registry and plans it
from the bank directly, so `motiongen.api.generate_motion` and `real.runtime` (reach check, walk target) do not know
it; a walk before a pick aims the press hand target.

* **Bank**: 300 clips of DreamControl's released `Pick_real2`, stored next to the presses under `pick_stand`
  (`g1_task.sh setup` does not build them):
  ```bash
  <dc_python> scripts/real/build_dc_pick_bank.py dump  --dc-dir <DreamControl> --out runs/real/dc_pick_real2_npz
  <ah_python> scripts/real/build_dc_pick_bank.py build --npz-dir runs/real/dc_pick_real2_npz
  ```
  The contact frame is the first frame at which the hand rests after the released `grab_idx` (frame 36 of 195 in 253
  clips, 35 in 18, 33 in 29); the hand is then at x 0.27..0.39, y -0.40..-0.03, z 1.04..1.05 m and the wrist within
  2.5 deg of the pelvis axes: a side grasp, hand along +x, right palm toward +y. It rests 0.3 s, lifts about 6 cm and
  stays lifted to the end of the clip.
* **Grasp**: grasp point = object centre, raised until the hand envelope is `gripper.table_clearance_m` +
  `pick.table_margin_m` above the table. The hand target puts `gripper.grasp_center_offset_m` on it with the wrist
  orientation the clip has at its contact frame (FK). The plan is repeated (`pick.refine_iters`) while the grasp
  centre of the planned motion is more than `pick.grasp_tol_m` off, or, with the grasp raised by the shortfall, when
  the hand dips closer to the table than allowed on its way in. Refused with `INVALID_REQUEST`: an object wider than
  `gripper.max_grasp_width_m` along the closing axis, or one whose top is less than `pick.top_margin_m` above the
  lowest grasp height. With the config values that height is 0.104 m above the table, so objects shorter than
  0.114 m are refused, the configured 0.10 m box included.
* **Motion**: slow-down and 50 Hz as for a press; the arm holds still for `pick.dwell_s` at the contact frame (speed
  eased in and out over `pick.dwell_ease_s`); after the lift and `pick.hold_lifted_s` the hand goes back along the
  approach, played backwards, so the blend to the start pose does not cross the table. The object stays in the hand.
* **Checks**: those of a press, with the picking arm's open and closed hand envelopes (`pick.hand_points_open` added
  to the press's points) and the held object's bottom (`pick.object_clearance_m`) in the table check.
* **Files**: the step folder of a pick also holds `hand_schedule.json`, times and frames in the exported motion:
  ```json
  {"version": 1, "motion": "pick_stand", "fps": 50, "frames": 1352, "duration_s": 27.04, "arm": "right",
   "before": [{"hand": "right", "action": "open"}],
   "actions": [{"t_s": 8.08, "frame": 404, "hand": "right", "action": "grasp"}]}
  ```
  `grasp` is at the first frame of the dwell. `pick.release: true` adds a `release` near the end; a press writes no
  schedule. `summary.json` gains `skill_id` and `hand_schedule` (path in the run folder, or null); `press_step` stays
  the step whose reference is gated and pushed. In `plan.json`, `export.grasp_frame` is the start of the dwell and
  `export.press_frame` its middle, the frame the sim gate checks the hand around.

* **Two hands**: an object at least `pick_bimanual.min_width_m` wide across the robot is planned with both hands
  (`real.pick_bimanual`, `"variant": "two_hand"` in the plan, `"arm": "both"` in the schedule): open hands pressed on
  the two side faces, lifted, set back down and released. Same step folder and summary keys; no bank entries needed.
  Geometry, the squeeze and what is not verified: `docs/hand_skills.md`, "Two-hand pick".

### Top grasp (`real.pick_top`, `real.pick_top_motion`, `configs/real/pick_top.yaml`)
The agent asks for `pick_stand` as before. When the side grasp refuses the object as too low or too wide
(`pick_top.after_side_refusals`) the planner tries a grasp from above: palm down, fingers forward, the straight thumb
at the object's near face, the index and middle fingertips coming down behind its far face. `plan.json`
`grasp.variant` is `side` or `top` (null when both refuse) and `grasp.variant_why` says why; a top plan adds
`grasp.side_refusal` and `grasp.top` (`margins`, `margins_at_grasp`, `grasp_type`, `ik`). Step folder, `summary.json`
keys, `export` keys and the schedule's shape are the side pick's; the grasp action carries the grasp type:
`{"t_s": 6.84, "frame": 342, "hand": "right", "action": "grasp", "grasp": "tripod"}`.

* **Bank**: 300 of the 301 clips of DreamControl's released `Pick_Top_real1`, under `pick_top_stand` (commands and
  measurements: `scripts/real/build_dc_pick_bank.py`). At the contact frame the wrist is within 2.6 deg of palm
  down and the hand rests 0.87-0.89 m above the floor, so over a 0.90 m table the clip is moved up about 0.15 m
  (`pick_top.bank_max_distance_m`).
* **Hand geometry** (Unitree's URDF, not measured): with the thumb across the palm its tip is 0.112 m below the
  wrist axis, the lowest point. The fingertips start 0.013 m below it and come down and back as they close, to at
  most 0.080 m. The hand closes along its own length, so the object's size along the hand is what must fit.
* **Where the hand stops** (`top_grasp_geometry`): the thumb tip `gripper.table_clearance_m` + `pick.table_margin_m`
  above the table, so the wrist is 0.137 m above it; the object the same distance from the thumb and from where the
  fingertips pass its top edge. Refused: `object_too_low` (the fingertips do not get `min_finger_below_top_m` below
  the top edge: cubes under about 0.065 m on a table), `object_too_wide` (less than `min_x_tolerance_m` on each
  side: over about 0.105 m), `wrist_not_palm_down`. For a 0.10 m cube the margins are 0.005 m on each side and the
  fingertips 0.009 m below the top edge.
* **Grasp type** (`top_grasp_type`): `select_grasp`'s choice when its pre-shape has the thumb across the palm
  (`pick_top.grasp_types`), else `tripod`. For the 0.10 m cube `select_grasp` gives the two-hand clamp, and for
  0.08 m `power`, which closes the fingers with the thumb out to the side; both become `tripod`, whose guessed
  width range (0.02-0.06 m) does not cover them. The plan is for a hand that travels pre-shaped, thumb across the
  palm, which is what `inspire_hand.py track --grasps` does with a typed grasp; without `--grasps` the tracker
  closes the fingers with the thumb out to the side, which is not this grasp.
* **Motion** (`top_pick_ik`, in place of API-1's arm IK for this grasp): the clip's hand path is moved onto the hand
  target with the clip's wrist orientation kept in every frame; the way down is straight from where the thumb tip
  is 0.03 m above the object's top and ends at rest two clip frames before the contact frame (the clips stop from
  0.5 m/s within one frame); the approach is raised where a hand point, or on the way back the held object's
  bottom, would be over the table lower than allowed. A hand pose the arm cannot hold fails with
  `TARGET_UNREACHABLE` (`pose_shift_residual`).
* **Checks**: those of the side pick with the top grasp's envelope (fingertips of the open, thumb-across and closed
  poses, the closing paths, the palm), plus `check_top_grasp`: the margins of the exported pose the hand closes in
  and the thumb's distance from the near face on the way down.

Not verified:
* The sim gate has not been run on a pick. Its arithmetic passes on a perfect log of a pick reference (unit test);
  it checks the arm only (no fingers, no object) and its messages say "fist" and "face".
* Nothing has been run on the robot: not the motion, not the schedule with `inspire_hand.py track`.
* `grasp_center_offset_m`, `max_grasp_width_m` and `pick.hand_points_open` come from Unitree's URDF via HD-05, not
  from measurements on our hands.
* The Claude provider has not been asked for a pick; the keyword fallback has (unit tests).
* Top grasp: not run in simulation or on the robot. The `tripod` type is a guess in `hand_grasps.yaml` and has not
  closed on a real object; a 0.07-0.10 m cube is outside its guessed width range. The margins are 0.003-0.008 m
  (fingertips 0.006-0.010 m below the top edge) against a sim-gate aim tolerance of 0.05 m; the hand numbers are
  link-frame origins from the URDF, finger thickness not included. A `close_hand` step after the pick replaces the
  pick's grasp action, type included (`real.hand_step`).

## Sensors for the planner (`library/sensors.yaml` `agent_real`)

`real.plan.plan_instruction` gives a `ClaudeCodeProvider` the robot's sensors (`claude_agent.attach_sensors`,
registry `perception.sensors`): before its plan Claude may reply `{"tool_name": "read_sensor", "sensor": "imu"}` (at
most `max_reads`), gets a `<sensor_reading>` back, then plans. Sources: the capture (lowstate + D435i), live DDS with
`iface`, the Inspire hands over Modbus with `connect_hands` (only from a machine on the robot network). The LiDAR and
battery are not connected yet and return `SENSOR_NOT_CONNECTED`. Every read is a `sensor_call` in `summary.json`
`sensor_calls` (LiDAR plot under `<run>/sensors/`); the mock provider gets no sensors and the prompt is unchanged.

## Scope and limits (stated plainly)
* One skill: `press_button_stand` used as "touch/press/tap an object" with the right fist (left if the object is left
  of the pelvis: API-1 mirrors). Picking and walking are reported as infeasible by the agent: the G1 has rubber hands
  and is in a gantry. With the Inspire hands mounted (`gripper.enabled`) and `pick.enabled`, the agent may also
  choose `pick_stand` (section above).
* Reach: the bank covers hand targets x 0.26-0.37 m, y -0.29..-0.04 m, z 0.87-1.03 m (mirrored for y > 0); API-1
  accepts targets within 0.15 m of a clip and checks arm reachability (`TARGET_UNREACHABLE` otherwise).
* Perception is a colour threshold (HSV) on one RGB-D frame plus the tabletop rules; the box size comes from config.
* Nothing is executed by this module. A `SUCCEEDED` step means "a checked folder is ready"
  (`provenance.extra.executed_on_robot = False`).

## Example

```bash
scripts/real/g1_task.sh check                    # workstation readiness for the standing press
scripts/real/hand_task.sh status                 # read-only Inspire hand state (docs/inspire_hands.md)
```

## Tests
```bash
.envs/sonic/bin/python -m pytest -m "not sim and not gpu" tests/unit/test_real_pipeline.py tests/unit/test_inspire_hand.py --doctest-modules src/agentic_humanoids/real
.envs/sonic/bin/python -m pytest tests/unit/test_real_pick.py    # the pick; bank tests skip without the pick clips
.envs/sonic/bin/python -m pytest tests/unit/test_hand_run.py     # the hands in g1_task.sh (fake ssh / scp, stub tools)
.envs/sonic/bin/python -m pytest tests/unit/test_hand_chain.py   # planner -> g1_task.sh -> robot tools on fake hands (241 s on a laptop)
.envs/sonic/bin/python -m pytest tests/unit/test_real_pick_bimanual.py    # the two-hand variant; needs no bank
.envs/sonic/bin/python -m pytest tests/unit/test_robot_link.py tests/unit/test_robot_init.py tests/unit/test_bringup_server.py  # bring-up: fake ssh / fake robot link, ~5 s
```
The two end-to-end tests need the bank (`runs/motiongen/bank/dc_real_v1`, built by `g1_task.sh setup`).
