# Running a language instruction on the real G1: "touch the orange box"

**Gate limitation verified December 6, 2026.** The evaluator counts rows after the first playback edge even if playback immediately stops. An offline test with one active tick, missing pelvis-height samples and 696 subsequent reference-aligned rows returned a pass. Until the evaluator checks continuous playback and required telemetry, inspect the raw playback interval, joint telemetry and pelvis-height coverage before interpreting any pass. Preserve failed attempts in the trial record.


This page walks through one task end to end on the real Unitree G1 (fist press, hanging in the lab gantry). The press
pipeline treats the hands as rigid fists; the lab G1's Inspire RH56 hands are driven separately with
`scripts/real/hand_task.sh` (bring-up, calibration and a staged grasp): see [inspire_hands.md](inspire_hands.md).

```
"touch the orange box"  ->  API-3 execute_instruction  ->  API-1 generate_motion (DreamControl)  ->  SONIC on the robot
```

Three machines take part:

| Machine | In this lab | Does |
|---|---|---|
| **workstation** | your Mac | where you type every command; runs only `ssh` / `scp` / `rsync` |
| **planning machine** | the lab GPU server (or your own Linux computer with an NVIDIA GPU: section 3a) | capture processing, perception, agent, API-1, export (CPU) and the sim gate (one NVIDIA GPU) |
| **robot** | the G1's Orin | camera + joint-state capture (read-only), and the controller you start yourself |

Everything up to the last arrow runs **offline** on the planning machine and produces a checked reference folder. The robot is commanded only by the stock `gear_sonic_deploy` controller, which **you** start on the robot,
in a terminal, with the E-stop in your hand. No script in this repository starts it.

## 1. Why this task

| Option | Verdict |
|---|---|
| Pick up the orange box | Not possible: rubber hands (no fingers), and the robot hangs in a gantry. The agent reports "pick" as infeasible. |
| Walk to the table, then press | Not in a gantry. |
| **Touch/press the box face with the fist, standing still** | **Chosen.** It is the one skill with released real-robot data: DreamControl published 501 real-G1 stand-press trajectories (`TrajGen/sample/Button_Press_real2`). In all of them the legs, pelvis and left arm stay fixed, so they suit a gantry. |

So "touch the orange box" maps to the existing skill `press_button_stand`, executed with an object instead of a button.

How each stage is served (all existing code; the new `real` module only connects them):

| Stage | What runs | Code |
|---|---|---|
| Capture | head D435i RGB-D frame + averaged `rt/lowstate` (joints, IMU), read-only | `scripts/real/robot/capture.sh` |
| Robot and camera pose | pelvis pose from the feet (forward kinematics) and the IMU; camera from the URDF head mount | `real/capture.py` |
| Perception | HSV colour grounder + RGB-D lifting + tabletop rules (table plane, box centre, yaw, top) | `perception.localize_tabletop`, `perception.interop` |
| Agent | `AgentDriver` with the keyword provider (no live LLM); only `press_button_stand` enabled | `agent`, `real/runtime.py` |
| Grounding | scene object -> numeric target | `agent.grounding` |
| API-3 | state machine PERCEIVE -> DECIDE -> GROUND -> VALIDATE -> EXECUTE_SKILL | `orchestrator.execute_instruction` |
| API-1 | `generate_motion(mode="bank_only")`: nearest released DreamControl real-G1 clip + arm IK onto the exact target | `motiongen.api`, `motiongen.cache`, `motiongen.ik` |
| Export | 2x slow-down, 50 Hz; starts and ends in the controller's standing pose (1 s hold + 2 s blend each side), arm returned to rest after the press; 14-body FK, Isaac Lab joint order; CSVs written by the deploy's own `convert_motions.py` | `real/export.py`, `adapter` |
| Gates | joint speed, legs and pelvis still, last frame = first frame, joint limits; MuJoCo sim2sim with the same deploy binary | `real/export.py`, `scripts/real/sim_gate.sh` |

Live diffusion sampling is not used: it needs the trajgen environment, which is not installed on the lab server. The bank
holds DreamControl's own diffusion + retarget outputs for the real robot; the arm IK adapts the nearest one.

## 2. Set up the scene

**The robot**
* In the gantry, **feet flat on the floor and the rope still carrying the robot** (lowered just until the soles touch).
  It keeps carrying it through the start (`yes`, INIT, `]`); only once the policy holds the robot do you give the rope
  its ~3 cm of slack (stages R1-R3 in section 4). Reason: during the 3 s INIT ramp the controller only PD-holds a pose, and with the
  weight on the feet the robot sags into the knees and ankles (sim: ankles -0.52 to -0.68 rad against -0.36), which the
  policy then corrects sharply at `]`. The sim gate runs exactly this procedure.
* Facing the table squarely. The plan uses the robot heading as the press direction.
* Built-in locomotion released to low-level control (the lab's usual procedure); nothing else commanding the motors.

**The box** (the orange box on the table)
* Measure it and put the size in `configs/real/g1_real.yaml`, `perception.box_extents_m: [depth, width, height]`
  (default 0.10 m cube).
* Place it so that the **face toward the robot** is:
  * **0.28 to 0.36 m in front of the pelvis** (roughly a forearm's length from the chest; the fist travels to about
    0.30 m),
  * **0.10 to 0.25 m to the robot's right** of its centre line (the right fist presses; left of centre works too,
    the motion is mirrored to the left arm),
  * with the face's upper part at **0.90 to 1.00 m above the floor**. The press point is 3 cm below the box's top
    edge, so a 10 cm box needs a table top at about 0.85 to 0.95 m. A lower table: raise the box on a stand.
    Perception sees an object on a stand as itself (`tabletop.raised_support=true` in `configs/real/g1_real.yaml`): its
    height is measured from its own bottom, not from the table, and an object under 6 cm tall (the orange spirit
    level, about 4 cm) is pressed at its middle. The stand itself is not seen (it is not orange): keep it behind the
    object's near face, out of the hand's path.
  * Square to the robot (the yaw is measured and handled, but square is the tested case).
* Light enough to slide if pushed, and not fixed to the table: the plan aims the fist 2 cm into the face, and in the
  sim gate SONIC leans into the reach and carries the fist 3.5-7.2 cm past the planned point.

**The camera view**
* Nothing else strongly red/orange in view of the head camera. The grounder searches `perception.objects` in
  `configs/real/g1_real.yaml`: `red+orange` masks both hue bins (the lab's orange spirit level has median hue 15 deg,
  the red/orange border). The whole object, including its near edge, must be inside the image (not cut by its border). The wooden table is hue ~24 deg with low saturation and is ignored (`hsv.min_sat=0.40`).
* The box's top face must be visible (the head camera looks 47.6 deg down; at these distances it is).
* Optional: start the camera viewer to check the view: `python3 <AH_ROBOT_DIR>/ah_tools/cam_stream.py --host <robot
  address>` on the robot, then open `http://<robot address>:8090/`. The capture uses its snapshot when it runs.

## 3. One-time setup

### 3a. Workstation and hosts file

The workstation is the computer you type the commands on (in this lab: **your Mac**). It needs only `bash`, `ssh`,
`scp` and `rsync`, plus `ssh` access without a password prompt (keys) to the robot and to the planning machine. Copy
the template and fill it in:
```bash
cp configs/real/hosts.example.env configs/real/hosts.env
```
`configs/real/hosts.env` is git-ignored. It holds the robot login and folders, the planning machine (`AH_SERVER`) and
the paths of what section 3b sets up there. For the planning machine, choose one:

* **A GPU server reached over ssh** (this lab: the lab server, which already has everything of section 3b):
  `AH_SERVER=user@server-address`, `AH_SERVER_REPO=<folder on the server for this repository's copy>`.
* **Your own computer has an NVIDIA GPU** (Linux, x86): `AH_SERVER=local`. The "server" steps then run on the
  workstation itself, in `AH_SERVER_REPO` (default: this checkout). A Mac cannot be the planning machine: the sim gate
  needs an NVIDIA GPU with TensorRT.

Then:
```bash
scripts/real/g1_task.sh check
```
```bash
scripts/real/g1_task.sh setup
```
`check` lists what each machine has (section 4, stage 1). `setup` copies this repository to the planning machine
(skipped when it is this checkout), builds the bank `runs/motiongen/bank/dc_real_v1` there if it is missing (about
1 min: 501 clips, press frame 39, hand x 0.26-0.37 m, y -0.29..-0.04 m, z 0.87-1.03 m), copies the read-only capture
tools and the deploy patches to `<AH_ROBOT_DIR>/ah_tools/` on the robot, and installs `run_real.sh` there if it is not
already present. Nothing else on the robot is touched.

Dry run without the robot (a rendered scene with a 10 cm box 0.32 m ahead). It runs the whole of stage 4 and should
print what stage 4 shows, ending in `GATE PASS`; the check image is `runs/real/synthetic/perception_check.png`:
```bash
scripts/real/g1_task.sh synthetic "touch the orange box"
```
With the Inspire hands mounted (`gripper.enabled: true`, the lab default since 2026-12-08) that default scene is
refused (`right hand -0.056 m above the table`): the press aims the closed hand, and the button clip's retreat after the
press takes the closed hand's fingertips below the top of a table 7 cm under the press point. Measured on the rendered
scene (bank planning, no gate): a 10 cm box is refused at every face distance from 0.30 to 0.36 m; a box 12 cm or taller
with its face 0.34-0.35 m ahead plans (clearance 0.025-0.078 m). Dry run with the hands:
```bash
scripts/real/g1_task.sh synthetic "touch the orange box" --synthetic-face 0.34,-0.15,0.95 --synthetic-size 0.10,0.10,0.12
```
(2026-12-10, from the Legion with the planning machine over ssh: `GATE PASS`, aim error 0.86 cm, but the peak joint
speed after `]` was 10.8 rad/s, above the 8 rad/s guide in stage 4.) On the robot this means: a taller object, or one
raised on a stand, with its face about 0.34 m ahead.

### 3b. The planning machine: what it needs

Only the sim gate needs the GPU (about 0.2 GB on one NVIDIA GPU, and a few CPU cores); everything else in planning
(perception, agent, API-1 `bank_only`, export, checks) runs on the CPU. On the lab server all of this exists already
and `hosts.env` points at it. On a new machine, set up each item and put its path in `hosts.env`:

| What | `hosts.env` | How |
|---|---|---|
| this repository | `AH_SERVER_REPO` | `setup` copies it (or the checkout itself with `AH_SERVER=local`) |
| planning Python (CPU) | `AH_PY` | Python 3.10 or newer with six packages; tested in a fresh environment: `uv venv -p 3.10 <dir>` then `VIRTUAL_ENV=<dir> uv pip install numpy scipy pydantic pyyaml jsonschema pillow` (108 MB); `AH_PY=<dir>/bin/python` |
| motion bank | (in the repo copy) | either copy the built bank from the lab server (6.2 MB): `rsync -a <lab server>:<its repo copy>/runs/motiongen/bank/dc_real_v1 <AH_SERVER_REPO>/runs/motiongen/bank/`, or let `setup` build it, which needs the next row |
| DreamControl checkout + its Python (bank build only) | `AH_DC_DIR`, `AH_DC_PYTHON` | a DreamControl checkout with `TrajGen/sample/Button_Press_real2/*.pkl`, and a Python with JAX, jaxlie and torch that can load them (lab server: `environments/envs/dreamcontrol_retarget`) |
| NVIDIA GPU + driver | `AH_SIM_GPU` (optional) | any GPU with ~0.2 GB free; the gate picks one under 5 % load if unset |
| GR00T-WholeBodyControl checkout + its MuJoCo sim Python | `AH_GR00T_WBC_DIR`, `AH_SIM_PY` | upstream checkout; Python 3.10 with `gear_sonic[sim]`, MuJoCo and `unitree_sdk2py` (lab server: `environments/setup.sh sonic_sim`, then `sonic_models` for the policy files) |
| x86 deploy build with the three patches | `AH_SONIC_DEPLOY_DIR`, `AH_DEPLOY_ENV_SH` | a **copy** of `gear_sonic_deploy` (with the models in `policy/release/` and `planner/target_vel/V2/`), patched and built as below; it needs TensorRT 10.13 (GR00T requires exactly this version), ONNX Runtime 1.16.3 and CUDA 12; `AH_DEPLOY_ENV_SH` is a script that puts them on the paths (lab server: `environments/setup.sh deploy` makes `environments/deploy_env.sh`) |
| CPU cores for the gate | `AH_SIM_CORES` | e.g. `0-11`: the sim on the first core, the deploy on the rest |
| tools | | `tmux`, `rsync`, `ssh` |

Patch and build the x86 deploy copy (the same three patches as the robot, section 3c):
```bash
bash scripts/real/deploy_patches/apply_all.sh <AH_SONIC_DEPLOY_DIR>
```
```bash
source <AH_DEPLOY_ENV_SH> && cd <AH_SONIC_DEPLOY_DIR> && mkdir -p build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && cmake --build . -j8
```
`apply_all.sh` ends with `ALL PATCHES PRESENT`; patching an upstream copy this way gives exactly the sources of the
binary the sim gate numbers in this guide come from. Then `g1_task.sh check` must show every planning-machine line
`ok`, and the dry run above must end in `GATE PASS` (investigate a failure and retain its logs).

### 3c. The robot's deploy binary: three local patches

`run_real.sh` needs the robot's `g1_deploy_onnx_ref` built with these patches (all in `scripts/real/deploy_patches/`,
each changes only the deploy's own sources, never a submodule):

| Patch | What it does | Needed |
|---|---|---|
| `apply_softstop_patch.py` | `Ctrl-C` ramps the gains to damping over 3 s instead of killing the process with the motors on their last command | yes (`run_real.sh` refuses without it) |
| `apply_history_pad_patch.py` | see below: no leg jolt at `]` | yes (`run_real.sh` warns without it) |
| `apply_initpose_patch.py` | optional `--init-pose-from-reference` (`INIT_FROM_REF=1`); not used by this guide | harmless when unused |

Why the history-pad patch: the stock deploy fills the policy's 10-frame observation history with **zero entries** for
the first 10 ticks after `]` (it starts logging state only then). A zero entry has the quaternion (0, 0, 0, 0), so the
policy sees a zero gravity vector, which it never saw in training (Isaac Lab repeats the first sample instead).
Measured in the sim: a 0.2 s leg jolt at `]`, up to 18 rad/s at an ankle. The patch makes the deploy repeat the oldest
real entry, as in training (3 lines in `state_logger.cpp`; nothing else changes).

`setup` copies the patches and `apply_all.sh` to `<AH_ROBOT_DIR>/ah_tools/`. On the robot (no motors move; nothing
else may be using the deploy binary):
```bash
ssh <AH_ROBOT>
```
```bash
bash <AH_ROBOT_DIR>/ah_tools/apply_all.sh <AH_ROBOT_DEPLOY_DIR>
```
It prints `patched` or `already patched` (file left alone) per patch, then `ALL PATCHES PRESENT`. Then rebuild with
the deploy's own build (the same `source scripts/setup_env.sh` + `just build` that upstream `deploy.sh` runs; a few
minutes on the Orin; `setup_env.sh` may ask for your sudo password for `jetson_clocks`, and carries on with a warning
without it):
```bash
cd <AH_ROBOT_DEPLOY_DIR> && source scripts/setup_env.sh && just build
```
Check that the new binary has both required patches (each prints a count above 0):
```bash
grep -ac HistoryPad <AH_ROBOT_DEPLOY_DIR>/target/release/g1_deploy_onnx_ref; grep -ac SoftStop <AH_ROBOT_DEPLOY_DIR>/target/release/g1_deploy_onnx_ref
```
`g1_task.sh check` also reports `deploy binary with soft stop ok` and `history-pad patch ok`. `setup` leaves an
existing `run_real.sh` on the robot alone; to get the current one (it warns when the patch is missing), copy it once
from the workstation:
```bash
scp scripts/real/robot/run_real.sh <AH_ROBOT>:<AH_ROBOT_DIR>/run_real.sh
```
On the robot, SONIC (policy, encoder and planner) runs on the Orin's GPU through TensorRT; the CPU runs the 50 Hz
control loop around it.

## Live UI: chat with the robot from the Legion (one command)

Typed actions in the live UI run the generic task loop, not the press pipeline below: see
[real_task_loop.md](real_task_loop.md) for the flow, the Plan panel and the open integration work.

The same pipeline as stages 3-5, driven from a browser chat on the planning laptop (the Legion, `AH_SERVER=local`,
cabled to the robot network). Start it with one command from the repository root:

```bash
.envs/sonic/bin/python -m agentic_humanoids.ui --real            # the real robot
.envs/sonic/bin/python -m agentic_humanoids.ui --real --dry-run  # no robot: synthetic (or recorded) frames, nothing sent
```
Then open http://localhost:8200 (another machine: `ssh -N -L 8200:localhost:8200 <legion>`). What the page does:

* **Mode switch + init (header)**: **Mode: DRY RUN / REAL ROBOT** switches the next runs and the camera panel
  between the dry run and the robot. Switching to the robot (and **Re-init**) runs a read-only checklist in the chat
  (`real.init_check`), one PASS / FAIL / SKIPPED card per step: (1) ping the motion PC, PC2, the hands
  (`configs/real/hosts.env`) and the LiDAR (`library/sensors.yaml`; when it answers, one receive-only read adds its
  point count, points/s and floor height, `perception.sensors.livox`); (2) head camera: if `rs_stream_server.py` is
  not listening on `AH_ROBOT_RS_HOST:AH_ROBOT_RS_PORT`, start it on PC2 over ssh (`AH_ROBOT_PC2`, key auth;
  `setsid nohup python3 rs_stream_server.py ... &` in `AH_ROBOT_RS_DIR`), then show one frame; (3) one
  `g1_task.sh capture-lowstate` -> IMU + joint cards; (4) Inspire hand angles + forces (Modbus reads only);
  (5) the perception models the server preloaded (detector + SAM 2.1 on the GPU); (6) whether the SONIC deploy
  controller is running (reported, never started); (7) Unitree's built-in locomotion mode (`CheckMode`, read only).
  The checks run **concurrently** (each with its own timeout, `configs/ui.yaml` `real.bringup.check_timeouts`); each
  card fills in as its check finishes and the closing summary lists them in the order above. Nothing in init moves
  the robot or writes a hand register.
* **Init (header button, real mode only): bring the robot up.** Robot on the gantry, E-stop in hand. Init runs the
  checklist above, then three steps, each behind an **approval card that is asked even when approval mode is off**:
  1. release Unitree's built-in locomotion if it is active (`MotionSwitcherClient.ReleaseMode`: the robot goes limp);
  2. start the SONIC controller: `WALK=1 bash run_real.sh` in the tmux session `ah_sonic` on the robot. The pane is
     mirrored (`tmux pipe-pane`) to `$AH_ROBOT_DIR/logs/ah_sonic/controller_<run>.log` before the controller starts,
     and that file is streamed back over ssh (`tail -F`). run_real.sh's `Type 'yes'` prompt is answered
     (`tmux send-keys yes Enter`) only because you approved the card; then the step waits for `Init Done` (the 3 s ramp
     to the standing pose). A line matching `real.bringup.fail_patterns` (run_real.sh's fatal messages: `refusing to
     start`, `Binary lacks the Ctrl-C soft-stop patch`, `Motion folder ... not found`, `is the robot network up?`,
     `Not started.`, or the controller exiting) fails the step **at once** with that line as the cause; `WARNING:` lines
     (`ignore_patterns`, e.g. no history-pad patch) never do. No prompt within `prompt_timeout_s` (30 s) or no
     `Init Done` within `init_done_timeout_s` (90 s) fails it too. If the step fails or is stopped after the session
     may have started, Init sends a **soft stop** (Ctrl-C into `ah_sonic`) at once so run_real.sh holds and ramps to
     damping instead of going on unwatched; the card says whether it was sent. If a controller appeared while the
     card waited, the start refuses on the robot (nothing killed) and the step fails;
  3. stand: the checks of `g1_task.sh start` (a `g1_deploy_onnx_` process runs, in walk mode: `--input-type
     zmq_manager`), then `sonic_planner.py start` on the robot (control over ZMQ; the robot stands under the policy,
     planner IDLE). Nothing is typed into a prompt: the approval card is the confirmation.
  A rejection or failure stops Init there; nothing after it is sent to the robot.

  **How it runs.** The run is asyncio code (`scripts/real/ui_run.py --bringup`, `real.robot_init`,
  `real.robot_link`): one multiplexed ssh connection to the robot for the whole run (OpenSSH `ControlMaster`, ended when
  the run ends), a timeout on every robot command, approvals answered by a long poll to the UI server (no file
  polling). **Stop** during Init (SIGTERM) cancels it: the robot command or stream in flight is killed; if Init had
  started the controller, it is soft-stopped first; nothing else is sent; the chat shows the run as stopped
  (`task_complete` status `cancelled`), all within `real.bringup.cancel_cleanup_s` (5 s, below the 10 s SIGKILL of
  `real.stop_grace_s`). A cancelled Init never stops a controller that was already running before it: use **Soft
  stop** for that.

  **Why did Init fail?** The failed card's summary names the step, the cause line and the failing command (`c0012
  `tail -n +1 -F ...``), shows the last ~12 output lines, and has **Logs** links (served by
  `GET /api/run/<run>/log/<file>`). In `runs/real/<run>/`: `bringup.log` (every step and command with ISO times and
  `[run= step= cmd=]` ids, plus every controller output line), `commands.jsonl` (one JSON object per robot command:
  id, step, remote command, start / end, duration, exit code, complete stdout and stderr), `controller.log` (the tail
  of the controller's own output, copied on success and failure), `steps.log` (local scripts such as
  `capture-lowstate`), `job.log` (the run process). Look up the card's command id in `commands.jsonl`:
  `grep '"id": "c0012"' runs/real/<run>/commands.jsonl`.
* **Soft stop (header button)**: Ctrl-C into the controller's tmux session (run_real.sh soft stop: hold, ramp to
  damping over `SOFT_STOP_S`, exit). It works while a run is active, uses its own short ssh (bounded by
  `real.bringup.soft_stop_timeout_s`) and never waits on the run. It is logged like every robot command: in the
  active run's `commands.jsonl` (`step: soft_stop`, `by: ui_server`), else in `runs/real/soft_stop.jsonl`.
* **Stand (quick-action button)**: its approval card is shown even when approval mode is off (no `yes` is piped
  into `g1_task.sh start` any more, so the card is the only confirmation before the robot stands).
* **Questions about the scene** ("can you see the bottle?", "where is the cup?", "what is on the table?"): Claude
  looks at the current head-camera frame and calls perception **primitives** on it, one per turn, until it answers
  (`real.ask`; the tools are skill-library entries, texts / arguments / defaults in `library/perception.yaml`, see
  `library/README.md`): `detect(phrase)` (OWLv2 or Grounding DINO boxes + scores), `segment(det_id | box)` (SAM 2.1 mask
  from the detection's box, or from a given `[x0, y0, x1, y1]` box), `deproject(mask_id)` (3D point from the D435i's aligned depth, camera frame: x right, y down, z
  forward), `colour_of(mask_id)`, and `locate(phrase, method, depth_source)` (the four composed; after a failed call
  Claude may retry with `method` `colour` or `detect_segment` and `depth_source` `mono`). Each call is a card with the frame, its boxes / masks / 3D labels and scores; then Claude's answer,
  then IMU + joint cards (`real.ask.sensor_cards`). A question moves nothing: no approval, no plan, no sim gate.
  When the line is an action, Claude says so and the run continues as below. The models are loaded once, when the
  server starts (`real.ask.preload`; `hf_offline: false` downloads them into the Hugging Face cache the first time),
  in the server process; runs call them over `/api/perception/*`.
* **Chat (left)**: type a command ("touch the orange box") and press Send (Enter). Each command is one run in
  `runs/real/ui_<YYYYmmdd_HHMMSS>/` (a normal plan folder: `g1_task.sh push|stream|review` work on it), and the chat
  keeps every earlier command above it. In order, the chat shows: the capture; the **perceive** card with the
  **sensor cards** (head camera frame with the HSV masks, mask boxes, projected centres and the 3D position each
  object got; the `rt/lowstate` reading: pelvis height, tilt, feet, IMU quaternion, 29 joint angles); the prompt sent
  to Claude and Claude's plan and reasoning; one card per plan step with its stages (plan geometry -> DreamControl
  API-1 with the text it sampled -> export + gantry checks -> the optional advisory **sim check**) and its result; the
  **execute** card
  (push / stream, or why nothing was sent); the verdict. Sensor reads Claude makes itself (`read_sensor`, the
  `perception.sensors` registry) appear as the same `sensor_call` cards.
* **Approval mode** (header button, ON by default: `configs/ui.yaml` `real.approval_default`) is the **only blocking
  step**: the run stops before a motion is sent to the robot, and the chat shows an approval card (Claude's plan
  text, the DreamControl text, the export checks, the advisory sim-check result and numbers when it ran, the command
  that will run). Sensors, perception and planning never wait: they move nothing. **Approve** continues; **Reject**
  (with an optional note) is returned to Claude as a structured "user rejected" result and it re-plans with the note
  (at most 2 times). The wait is in the run process (`real.approval`), not in the browser: a run waits even with no
  page open; it long-polls the UI server (`GET /api/approval/<id>/wait`) and falls back to the answer file. Switching the mode OFF lets a waiting step through, EXCEPT a step that moves the robot
  (`real.execute: stream`, Stand on the real robot): that card always waits for an explicit Approve.
* **Sim check** (header button, OFF by default: `configs/ui.yaml` `real.sim_gate`, `configs/real/g1_real.yaml`
  `sim_gate.enabled`): opts the next runs in to the MuJoCo sim2sim check of each planned motion (`--sim-gate`,
  ~1-2 min per step on a GPU). It is **advisory**: its PASS / FAIL and numbers go on the step card and the approval
  card, it never refuses a plan (`g1_task.sh push` gets `AH_SKIP_GATE=1`); a crashed check or an unreadable
  `gate.json` is a note on the card, never a failed run. The page toggle is passed explicitly (`--sim-gate` /
  `--no-gate`), so it wins over `sim_gate.enabled`. The instant joint-limit / speed / gantry
  export checks (`real.executor.export_checked`) are not a sim gate and still refuse a motion that fails them.
* **Quick actions** (above the chat box; `configs/real/quick_actions.yaml`): **Stand** runs Init's stand step (the
  checks and robot command of `g1_task.sh start`, over the run's one ssh connection, nothing piped into a prompt;
  WALK=1 controller: the robot goes to the policy's standing pose): approval only, an explicit
  Approve even with approval mode off, and only with `real.execute: stream` (with `push` / `none` it is not started). **Raise right
  arm** builds a short joint-space reference from the bank stance to the configured right-arm targets (min-jerk ramp,
  hold), exported and checked like a press (joint limits, speed, gantry), then approved and pushed / streamed like any
  plan. The arm targets are a first guess. In a dry run there is no deploy writer, so no reference folder is written;
  the verdict says so and reports the export checks (dry run 2026-12-10: checks PASS, 0 joint-limit violations, peak
  joint speed 1.66 rad/s against the 3.0 rad/s limit).
* **Robot head camera (right)**: the D435i colour image, continuously (MJPEG at `real.camera_fps`, default 5 fps).
* **Stop run** kills the run process (its process group only).

After a ready plan the run does `real.execute` (`configs/ui.yaml` ships `stream`: push and play it in the running
controller, the robot MOVES; a WALK=1 controller started by Init gets the motion through `stream_motion.py --manager`,
a STREAM=1 one directly; `push`: copy to the robot and print the stream command). The execute card always waits for
an explicit Approve with `stream`, even with approval mode off; hold the E-stop.

**One RealSense user.** The head camera comes from `rs_stream_server.py` on the robot PC2 (D435i colour JPEG + aligned
16-bit depth PNG over TCP; many clients): set `AH_ROBOT_RS_HOST` / `AH_ROBOT_RS_PORT` in `configs/real/hosts.env`.
The page's panel and each run's perception frame are two clients of that stream (`real.head_camera`), so nothing
else opens the camera; the joint state comes from `g1_task.sh capture-lowstate` (ssh, read-only). Without
`AH_ROBOT_RS_HOST`, the panel polls `cam_stream.py` (`AH_ROBOT_CAM_URL`, new `/color.jpg` route) and the capture is
`g1_task.sh capture` (which uses cam_stream's snapshot when it runs).

**Dry run first.** `--real --dry-run` needs nothing but this checkout: the frame is the synthetic scene, or
`--set real.dry_run_frames=runs/real/<an earlier capture>` for a recorded `rgbd.npz` (+ `lowstate.npz`); no deploy
writer, no sim check, nothing is sent. Approval cards (shown when the export checks pass), sensor cards and the event
stream are the same as for real.

## 4. Step by step, with a check after each stage

Do the stages in order. Each one says what to run, what it should print, and what must be true before you go on. If
a check fails, stop and use section 5. Stages 1-6 run from the workstation and never move the robot; stages R1-R3 are
on the robot, done by you, with the E-stop in your hand.

Before you start: robot in the gantry with the rope carrying it (soles just touching the floor), E-stop in hand,
robot network up, no other controller running, box placed as in section 2. **Mark the box's position on the table with
tape** (two corners): stage R2 takes it away and R3 puts it back exactly there.

### Stage 1. Machines and tools

```bash
scripts/real/g1_task.sh check
```
Pass: the planning machine and the robot are reachable, and every line says `ok`, except that `cam_stream not running` and the
`NOTE` line are only information. In particular:
* `deploy binary with soft stop ok` and `history-pad patch ok` (robot), `x86 deploy history-pad patch ok` (server);
* `bank dc_real_v1 ok`; `capture tools ok`; `interface <AH_ROBOT_IFACE> ok`.

A `MISSING` or `UNREACHABLE` line names what to fix (section 3: 3b for the planning machine, 3c for the robot).

### Stage 2. Camera view (optional, recommended the first time)

On the robot:
```bash
python3 <AH_ROBOT_DIR>/ah_tools/cam_stream.py --host <robot address>
```
Open `http://<robot address>:8090/` on the workstation. Pass: the whole box, **including its top face**, is in view, and
nothing else strongly red or orange is. Leave it running (the capture then uses its snapshot), or stop it with `Ctrl-C`.

### The agent: an LLM through Claude Code

`agent.provider: claude_code` (default in `configs/real/g1_real.yaml`) makes the agent an LLM: the planning machine runs
headless `claude -p` with its existing Claude Code login (no API key), given the instruction, the scene graph and the
enabled skill, and returns one tool call that `AgentDriver` validates. If `claude` is missing, fails or times out, the
keyword parser decides instead. The `go`/`plan` printout, `summary.json` (`agent`) and `viewer.html` say which one
decided, with its reasoning. Measured on the synthetic scene: 7.5 s, 0.021 USD per plan; "pick up the box and walk away"
is refused as infeasible. On a new planning machine: install Claude Code and log in once (`claude`), or set
`provider: mock`.

### Plan while standing, play from the stand (recommended)

The controller can receive the planned motion while it runs (the deploy's ZMQ input), so the robot stands first, is
captured and planned while it stands, and plays the press from that stand: no restart. Tested in the sim gate
(`AH_SIM_STREAM=1`, now the default of `g1_task.sh plan`): stood 10 s, streamed, GATE PASS (aim error 2.3 cm, fist 7.1 cm
past the plan, arm tracking 0.073 rad, lowest pelvis 0.74 m).

1. Once: `scripts/real/g1_task.sh push synthetic` (the stand-mode controller loads it; its frame 0 is the standing pose).
2. Robot: `STREAM=1 bash <AH_ROBOT_DIR>/run_real.sh`, `yes`, `]`, wait 3-4 s, ~3 cm of rope slack. It stands.
   **Do not press `T` in this mode** (it would play the loaded synthetic press).
3. Workstation: `scripts/real/g1_task.sh go "<instruction>"`: capture while standing, plan, gate, copy. Must end with
   "READY on the robot".
4. Robot terminal: press **Enter**. It prints `ZMQ STREAMING MODE: ENABLED`; the robot keeps standing.
5. Workstation: `scripts/real/g1_task.sh stream <run>`. The press starts within ~2 s and ends holding the standing pose.
6. Raise the rope, `Ctrl-C`. Then `scripts/real/g1_task.sh review <run>`.

If the press is not in reach (`TARGET_UNREACHABLE`), move the object and repeat step 3; the robot can keep standing.

### Stage 3. Capture (camera + robot state, read-only)

**Recommended: capture while the robot stands.** Hanging in the rope the robot leans forward (measured: pelvis
0.17-0.21 m in front of the feet, tilt 8-14 deg), so the head camera sees the object closer than it will be once the
robot stands. Stand it first, then capture; the capture only reads sensors, so it can run while the controller holds it:

1. On the robot, start the controller in stand-only mode (no `MOTION_DIR`; never press `T` in this mode, the default
   motions kick, jump and walk): `bash <AH_ROBOT_DIR>/run_real.sh`, then `yes`, `]`, wait 3-4 s, give the rope ~3 cm of
   slack, wait until still.
2. On the workstation: `scripts/real/g1_task.sh go "<instruction>"` (capture + plan + gate + copy). `robot:` in the
   printout should now show a small tilt, and the press point is what the standing robot will reach.
3. Raise the rope until it carries the robot, `Ctrl-C` (the deploy loads its motions at start), then start it again
   with the printed `MOTION_DIR=...` command: `yes`, `]`, wait, slack, `T`. The feet stay where they were, and the plan
   is anchored to the feet.


```bash
scripts/real/g1_task.sh capture
```
Expected format (the values depend on your setup; this stage has not been run on the robot yet):
```
rgbd: 640x480, fx <focal px>, depth valid <N> %, centre depth <d> m -> .../rgbd.npz
lowstate: <N> samples over <t> s; knees L <q> R <q> rad; IMU roll <deg> pitch <deg> deg -> .../lowstate.npz
CAPTURED <AH_ROBOT_DIR>/logs/ah_capture/<run>
RUN <run>
```
Pass:
* `depth valid` above about 70 % and `centre depth` between 0.4 and 1.2 m (the table in front of the robot);
* `lowstate` received samples and printed **no** `joints moved` warning (the robot must be still);
* IMU roll and pitch within a few degrees (the robot hangs upright).

Note the `RUN` id; the next stages use it as `<run>`.

### Stage 4. Plan (perception -> agent -> grounding -> API-1 -> export -> [sim gate])

The sim gate below runs only when `sim_gate.enabled` is true in `configs/real/g1_real.yaml` (default **false**), and
it is advisory: `GATE FAIL` is printed with the numbers, it no longer refuses the plan or the push.

```bash
scripts/real/g1_task.sh plan <run> "touch the orange box"
```
It prints one line per pipeline stage (measured on the rendered test scene):
```
status SUCCEEDED  ready True
robot: pelvis height 0.778 m, tilt 0.0 deg
perception: table z 0.9 m, objects [('box_1', [0.37, -0.15, 0.95])]
check image runs/real/<run>/perception_check.png (box outline must sit on the real box)
agent: skill press_button_stand on box_1
box box_1 centre [0.37, -0.15, 0.95]; press point [0.32, -0.15, 0.97]; hand target [0.305, -0.15, 0.97] (motion frame...)
API-1 SUCCEEDED: bank entry press_button_stand_312_-147_958 (0.014 m), IK {"status": "corrected", ... "residual_m": 4.5e-08}
export: 28.4 s at 50.0 Hz, press at 6.8 s, hand at press [0.305, -0.15, 0.97]; checks PASS {'max_joint_speed_rad_s': 2.30,
        'leg_motion_rad': 0.0, 'root_motion_m': 0.0, 'start_end_diff_rad': 0.0, 'pose_blend_max_leg_speed_rad_s': 0.24,
        'joint_limit_violations': 0}
REFERENCE runs/real/<run>/step0/reference
check image (here): runs/real/<run>/perception_check.png
== sim gate (MuJoCo sim2sim with the deploy binary, ~1-2 min)
right arm err mean 0.068 rad; fist furthest point -0.0352 m short of the plan (negative = past it) at 0.96 s; face reached
  at -0.18 s, aim err 0.0042 m; legs drift 0.198 rad; min pelvis z 0.752 m
after ]: max |dq| 5.35 rad/s, max |tau| 50.0 Nm in the first 1 s
GATE PASS
```
Check each line, in this order. Coordinates are metres from the robot: x forward, y left (right is negative), z up
from the floor.

| Line | Stage it checks | Pass |
|---|---|---|
| `robot:` | robot state (feet kinematics + IMU) | pelvis height 0.70-0.80 m, tilt under 3 deg, no `PROBLEMS` |
| `perception:` | perception (HSV colour + depth + table rules) | exactly one object, `box_1`; its centre within 3 cm of a tape measurement (from the floor point straight below the pelvis, about midway between the ankles); `table z` within 2 cm of the measured table height |
| `perception_check.png` | perception, by eye | open it: the **green outline sits on the real box**, the yellow `press` cross is on the face toward the robot, near its top, and the blue `hand` cross just in front of it. An outline beside or above the box means the camera angle is off (section 5) |
| `agent:` | agent (instruction -> skill) | `press_button_stand on box_1` |
| `box ... press point ... hand target` | grounding and press geometry | press point x = box centre x - half the box depth; hand target 1.5 cm closer to the robot; same y; z 3 cm below the box top |
| `API-1` | DreamControl motion (bank clip + arm IK) | `SUCCEEDED`, bank distance under 0.15 m, IK `residual_m` below 0.001 |
| `export:` | SONIC reference + gantry safety checks | `checks PASS`, `leg_motion_rad 0.0`, `max_joint_speed_rad_s` under 3 |
| sim gate | the same deploy binary in MuJoCo, gantry procedure of stage R3 | `GATE PASS`; `after ]` peak under about 8 rad/s |

To skip the gate for one command (a press you have already watched work), prefix it: `AH_SKIP_GATE=1
scripts/real/g1_task.sh go "..."`; `plan` then skips the gate and `push` does not ask for `gate.json`. To skip it
always, set `sim_gate.enabled: false` in `configs/real/g1_real.yaml`.

If the gate says `GATE FAIL` once, run the same `plan` command again (sim runs vary); if it fails twice, move the box
1-2 cm and start again at stage 3.

### Run viewer (`viewer.html`)

`plan` and `review` also write `runs/real/<run>/viewer.html` and copy it to the workstation (rebuild any time with
`scripts/real/g1_task.sh view <run>`). It is one self-contained file (about 1 MB, opens offline in any browser) with a
status strip and one section per stage:

1. **Agent**: the instruction as typed and as read, the skill and object chosen, and the colour the detector searched
   (set in `configs/real/g1_real.yaml` `perception.objects`, not by the agent).
2. **Perception**: camera image, depth, the HSV segmentation mask with its components, and the 3D result (box outline,
   press point, hand target).
3. **DreamControl motion**: the clip used, the distance to the target, the arm IK correction, a MuJoCo video of the
   API-1 output and of the exported SONIC reference, and plots of joints and hand position.
4. **Sim gate** and 5. **Real robot**: video of the measured joints with the reference as a green ghost, the verdict,
   and plots of tracking, joint speed and torque. Pelvis *position* is not logged, so it is drawn where the plan has it.

Videos need mujoco, imageio-ffmpeg and an idle NVIDIA GPU on the planning machine (EGL). Without them the page is
written without videos.

### Watching on the workstation screen

When the workstation is also the planning machine (`AH_SERVER=local`, a Linux computer with an NVIDIA GPU and both
envs built), the operator sitting at it watches a real run like this. Run from the repository root in a terminal of the
desktop session (or prefix `DISPLAY=:0` from ssh):

```bash
run=$(date +%Y%m%d_%H%M%S); scripts/real/g1_task.sh capture "$run" && scripts/real/g1_task.sh plan "$run" "touch the orange box" \
  && xdg-open "runs/real/$run/viewer.html" && scripts/real/g1_task.sh push "$run"
```

This is `g1_task.sh go` split so the run name is known: the terminal shows each stage as it finishes (agent decision and
its reasoning, perception, API-1, export checks, sim gate), and `viewer.html` opens in the desktop browser before the
folder is copied to the robot. After the robot has played it, `scripts/real/g1_task.sh review "$run"` rebuilds the
viewer with the measured joints; reload the page.

**What the agent UI (`agentic_humanoids.ui`) can and cannot show here.** The UI follows a run folder's `events.jsonl`
(`--live <run>`) or starts a simulated sort run itself (`--harness`). The real path (`real/plan.py`, API-3
`execute_instruction`) does not write `events.jsonl` yet, so `--live runs/real/<run>` shows an empty page and ends after
`live.wait_for_run_s`. Streaming the real path into the UI needs an `EventEmitter` (`common.events`) in
`real/plan.py` / `orchestrator.execute_instruction`; until then use `viewer.html`. The UI does work on the
workstation for a simulated run (one GPU, no `bwrap`):

```bash
PATH="<dir of the claude CLI>:$PATH" .envs/sonic/bin/python scripts/ui/serve.py --harness \
  --set harness.gpus=[0] "harness.isolate=''" &
sleep 5; xdg-open http://127.0.0.1:8200          # type the task, press Start
.envs/sonic/bin/python scripts/ui/serve.py --replay tests/fixtures/ui/sort3_out_of_reach --port 8201   # smoke test, no GPU
```

### Stage 5. Copy to the robot

```bash
scripts/real/g1_task.sh push <run>
```
It refuses unless the plan is `ready` and the gate passed. Pass: it prints
`READY on the robot: <AH_ROBOT_DEPLOY_DIR>/reference/ah_<run>/press_stand` and the run command.

(`scripts/real/g1_task.sh go "touch the orange box"` does stages 3-5 in one go and stops at the first failure; use it
once the stages above have passed for your setup.)

### Stage R1. Start and stand, no motion (robot)

This tests the start procedure alone. In a terminal on the robot:
```bash
ssh <AH_ROBOT>
```
```bash
MOTION_DIR=reference/ah_<run>/ bash <AH_ROBOT_DIR>/run_real.sh
```
1. Pass before anything moves: no `WARNING` about the history-pad patch, and it asks for `yes`.
2. Type `yes`. **The robot moves at once**: a 3 s ramp to the standing pose. Wait for `Init Done`. Pass: a smooth ramp.
3. Press `]`. Pass: a short settle (about 0.3 s), then still. A hard jolt: stop (`O` or E-stop) and check stage 1.
4. Wait 3-4 s, lower the rope about 3 cm (the feet now carry the robot; the rope only catches). Pass: it stands still
   on its own for 10 s.
5. Raise the rope until it carries the robot again, then `Ctrl-C` (3 s soft stop). Do **not** press `T` in this stage.

### Stage R2. The motion with the box removed (robot)

Take the box off the table (the tape marks stay). This shows where the fist goes without anything to hit. Same
command as R1, then `yes`, `]`, wait 3-4 s, lower the rope, wait until still, and press `T` once:
* 0-3 s: holds the standing pose, then blends to the clip's stance (slow leg motion, under 0.3 rad/s);
* about 3-7 s: the right arm rises; **at about 6.8 s the fist is at its furthest point**. Pass: that is where the box face
  was (the tape marks), give or take 3 cm;
* then the arm returns to rest; from about 25.4 s the legs blend back; the motion ends at about 28.4 s (the plan output
  gives the exact times when the planner raised the slow-down). Pass: the robot ends standing still, legs barely moved.

Raise the rope, `Ctrl-C`. Then check the run from its logs (workstation):
```bash
scripts/real/g1_task.sh review <run>
```
It copies the newest `<AH_ROBOT_DIR>/logs/real_*` folder and checks it the same way as the sim gate:
```
right arm err mean 0.070 rad; fist furthest point -0.0555 m short of the plan (negative = past it) at 0.7 s; face reached
  at -0.34 s, aim err 0.0301 m; legs drift 0.224 rad; min pelvis z None m
after ]: max |dq| 5.50 rad/s, max |tau| 61.2 Nm in the first 1 s
REAL RUN PASS
```
(This example output comes from a sim run's logs, as the format is the same. The pelvis height is not logged on the
robot, hence `None`.) Pass: `REAL RUN PASS`, meaning the fist got to the face position, aim error under 5 cm, legs
steady, `]` peak under about 8 rad/s. A fist that stops short of the face: section 5, "fist stops short".

### Stage R3. Touch the box (robot)

Put the box back on its tape marks. Same command, then `yes`, `]`, wait 3-4 s, lower the rope, wait until still, `T`.
Pass: at about 6.8 s the fist touches the box face (the box may slide a few cm). When it stands still: raise the rope,
`Ctrl-C`. Then `scripts/real/g1_task.sh review <run>` once more.

If the box was moved or the robot repositioned since stage 3, the plan no longer matches: start again at stage 3.

Stop at any time with `Ctrl-C` (soft stop), `O` (instant damping) or the E-stop. Logs go to
`<AH_ROBOT_DIR>/logs/real_<time>/`.

### Walking up to an out-of-reach object (`walk_to`, off by default)

Status: implemented and CPU-tested; **not yet run in the sim gate or on the robot**. The stationary gantry profile above
stays the default (`walk.enabled: false` in `configs/real/g1_real.yaml`).

How it works:
* Planning with `AH_WALK=1 scripts/real/g1_task.sh go "<instruction>"` (or `plan_task.py --walk`) asks API-1's workspace
  check whether the press is reachable from where the robot stands (`summary.json` `reachability`). If it is not, the
  agent's plan gets a `walk_to` step before the press (the LLM is told to add it; the validator inserts it if the LLM
  did not, `auto_approach` in `configs/agent/agent.yaml`).
* `walk_to` is not generated by DreamControl: SONIC's own kinematic planner (gear_sonic_deploy
  `planner/target_vel/V2`) walks from locomotion commands. `orchestrator.walk.plan_walk` turns the object position into
  "walk this far forward/sideways at `speed_m_s`, same heading, then settle" (`configs/walk.yaml`); it is written to
  `step0/walk.json` and the press goes to `step1/`.
* On the robot the controller must take ZMQ commands: `WALK=1 bash run_real.sh` (`--input-type zmq_manager`; stdin `]`
  no longer starts it). Start it with `scripts/real/g1_task.sh start` (sends the ZMQ start; the robot stands).
* `scripts/real/g1_task.sh run <run>` asks for confirmation, sends the walk (`robot/sonic_planner.py walk`), then by
  default captures and plans again from the new stance (`AH_REPLAN_AFTER_WALK=1`; at most 2 re-plans) and streams the
  press (`stream_motion.py --manager`, which switches the controller from planner to streamed motion). With
  `AH_REPLAN_AFTER_WALK=0` it streams the press planned from the predicted stance instead.
* The sim gate runs the same chain in MuJoCo: stand, release the elastic band, walk, then stream the press; it reports
  the commanded vs measured walk (`gate.json` `walk`) and fails on a fall or a heading change above
  `sim_gate.max_walk_heading_deg`. `AH_SIM_WALK=0` skips the walk part.

Safety: the robot leaves the spot. The gantry must follow it (or a spotter on the harness), the path must be clear, the
E-stop in hand. Walks are limited to `max_distance_m` (1.5 m) and `max_lateral_m` (0.5 m); the walk is open loop, so
the distance actually walked differs from the command (calibrate `distance_gain` from the sim gate's `walk` numbers).

### Inspire hands as parallel-jaw grippers (`gripper:`, off by default)

Two Inspire hands sit on the robot network (measured read-only on 2026-12-08): 192.168.123.210 and .211, Modbus TCP
port 6000, unit 1, hand id 1. `src/agentic_humanoids/real/gripper.py` (standard library only; `setup` copies it to the
robot) drives each one like a parallel jaw. One `width` from 0 (closed) to 1 (open) sets every finger between the
`closed` and `open` presets, and `force_limit` makes a close stop on the object.

```bash
bash scripts/real/g1_task.sh gripper both status      # read-only: angles, width, forces
```
```bash
bash scripts/real/g1_task.sh gripper right close      # also: open, width 0.4 (moves the fingers)
```
The first move also swings the thumb across the palm: the presets use thumb rotation 0 (opposed), and the hands rest at
about 990. Which IP is on which wrist is the usual Unitree assignment: check it with `gripper right close`.

With the hands **mounted**, set `gripper.enabled: true`. Then:
* the press aims the **closed** hand's front (`press_contact_offset_m`, an estimate of about 0.13 m from the wrist:
  please measure it) instead of the rubber fist, and `g1_task.sh run` / `stream` close the pressing hand before the
  motion (and refuse to press if it does not close);
* the table check uses the hand's shape (below).

**Table check (every plan, cheap).** Every exported motion is checked frame by frame, from approach through retreat
and the blends to the standing pose: no hand point may come within `table_clearance_m` (0.02 m) of the measured table
plane where it is over the table. "Over the table" starts `table_edge_margin_m` (0.02 m) in front of the box's near
face, because perception measures the table height but not its footprint, so keep the box at the table's near edge.
A press checks the closed hand; a grasp (opens and closes) checks both shapes. Hand shapes are approximate boxes in
`gripper.points_open` / `points_closed`. On the 2026-12-08 walk plan the closed hand cleared the table by 0.10 m;
with the hand open it would have passed 0.007 m above it at the end of the motion.

Not done yet: a real grasp skill (approach, close, lift, release) using these hands. When it comes, it runs the cheap
checks on every grasp; the full MuJoCo sim gate stays opt-in (`AH_SKIP_GATE=1` already skips it per command).

### Ground pick: DreamControl's top grasp with the feet planted (`g1_task.sh ground`, experimental)

DreamControl released a top-grasp ground pick (sim only in their paper): walk in about 0.65 m, crouch (pelvis 0.52 m),
grasp the top of an object about 0.3 m tall, step back. Played as released in the MuJoCo sim gate (2026-12-09) SONIC
tracked its steps without falling, but the robot ended 0.22-0.37 m to the side and turned 13-15 deg, so the hand missed
the grasp point by about 0.3 m (SONIC does not track where the pelvis ends up). So the robot walks with SONIC's planner
(leg odometry stops it), and then plays the clip **with its steps removed** (`src/agentic_humanoids/real/planted.py`):
stand -> crouch -> grasp (held) -> stand, both feet fixed, the arm IK-corrected onto the grasp point
(`src/agentic_humanoids/real/ground_pick.py`). Grasp points 0.30-0.35 m high plan; 0.25 m high misses by 38 mm and is
refused. **Not yet verified in the sim gate or on the robot**, and the fingers are not closed at the grasp frame by the
plan (opt-in timed close below; the contact-stop grasp is HD-02/HD-07).

**Balance (found and fixed 2026-12-09).** The first planted crouch passed every check but its centre of mass (CoM) at
the bottom was 0.166 m ahead of the ankles, about 5 cm past the toes (the foot contact points end 0.12 m ahead of the
ankle), for about 9 s: standing still, that tips forward. The cause is DreamControl's clip, not where the robot starts
(the start stance already matches: feet side by side, 0.237 m apart, against our 0.238 m). From frame 30 to 80 the
clip stands on its left foot with the right foot lifted (ankle 0.11-0.15 m up, turned 27 deg), with the CoM outside the
support, 0.11 m ahead of the standing foot at the grasp (frame 60). DreamControl's per-task RL policy turns that
reference into something balanced in their sim; SONIC tracks the pose it is given, so copying the clip's pelvis pose and
forward lean (hip pitch -1.94 rad; waist pitch is locked at 0 in the 27-DoF clip) kept the imbalance. Fix:
`ground_pick.plant.balance` moves the pelvis at the grasp frame (search over shift, height and pitch) until the CoM is
`com_target_x_m` (0.035 m) ahead of the ankles, never lower than `min_pelvis_z_m` (0.50 m), and every whole-body plan
is now refused unless its CoM stays `safety.whole_body.min_com_support_margin_m` (0.02 m) inside the feet in every frame
(`real/balance.py`; masses from SONIC's MJCF plus an estimated 0.5 kg per Inspire hand, not weighed). Result on the top
grasp: pelvis 16 cm further back and down to 0.50 m (0.53 m before), CoM +0.030..+0.054 m ahead of the ankles over the
whole motion (checked again with the deploy's own `g1/g1_29dof.xml`, 35.1 kg), ankle pitch 0.35 rad from its limit (0.07
before). The hand reaches the same height (0.32 m) but 0.14 m closer to the feet, about 0.20 m ahead of the knees, so
the object should be at most about 0.25 m deep. `grasp_hold_s` is now robot time (it was clip time: a 4 s hold lasted
about 9 s). `ground run` refuses plans made before this fix. Static balance only: the sim gate and the robot have not
run the balanced crouch yet.

```bash
scripts/real/g1_task.sh ground setup                         # once: dump DreamControl's clips on the planning machine
```
First test, crouch only (no walk, nothing to pick; hold 4 s at the bottom):
```bash
scripts/real/g1_task.sh ground plan --in-place --hold 4
```
Pick: the grasp point is the top centre of the object, robot frame (x forward, y left, z up from the floor), measured
by hand for now (no floor-object perception yet):
```bash
scripts/real/g1_task.sh ground plan --grasp 1.0 -0.15 0.30
```
Run (WALK=1 controller started with `scripts/real/g1_task.sh start`, robot standing, E-stop in hand, **rope giving at
least 25 cm**: the pelvis drops from about 0.76 m to 0.53 m):
```bash
scripts/real/g1_task.sh ground run <run>
```
`run` asks before the walk and before the crouch. After a walk it takes the walk measured by leg odometry off the grasp
point and re-plans from where the robot stopped without walking again (the arm IK absorbs up to
`ground_pick.max_ik_correction_m`, 0.10 m; more and it stops with the robot standing; `AH_GROUND_REPLAN=0` skips this).
With `gripper.enabled` it opens the hand first. `AH_GROUND_CLOSE_WIDTH=0.3` also closes the hand to that width about
`AH_GROUND_CLOSE_LEAD` (0.2 s) before the grasp time (timing approximate: it starts when the motion is sent; force limit
only, which does not cap the squeeze). `AH_GROUND_GATE=1` runs the full MuJoCo sim gate in `plan` (needs an idle GPU).
Checks on every plan (`safety.whole_body`): pelvis speed, turn rate, travel, crouch depth (>= 0.45 m), and every body
but the feet at least 5 cm above the floor.

### A pick run: the hands during the motion

A pick step has a hand schedule next to its motion, `runs/real/<run>/<step>/hand_schedule.json`: the hand state to set
before the motion (`before`: `open` or `close`) and timed `open` / `grasp` / `release` actions, in seconds from the
start of the streamed motion. A press has no schedule and runs as before. A two-hand pick
([hand_skills.md](hand_skills.md) "Two-hand pick") is a schedule with `"arm": "both"`: both hands opened before the
motion, `"grasp": "clamp"` on both at the same time, `release` on both later; the steps below are the same.

1. Once: `scripts/real/g1_task.sh setup` (installs `inspire_hand.py`, `hand_run.py` and `hand_skill.py` in the
   robot's tools folder).
2. `scripts/real/g1_task.sh go "<instruction>"` (or `push <run>`): the schedule goes to
   `<AH_ROBOT_DIR>/logs/ah_hand/<run>/hand_schedule.json`, and after "READY on the robot" a `HANDS:` block lists what
   the hands will do and when.
3. Robot standing in a `STREAM=1` controller with streaming on (Enter), or in a `WALK=1` controller:
   `scripts/real/g1_task.sh stream <run>` (or `run <run>`). It sets each `before` state (`gripper <hand> open|close`)
   and does not stream if a hand fails to move. Then `stream_motion.py --hands` sends the motion and starts
   `inspire_hand.py track` with the moment of the send as time zero; each hand action prints a line as it fires.
   A hand whose first action is a typed grasp is moved to that grasp's pre-shape as soon as the tool starts. When the
   tool ends, `hand_run.py` prints what its result says: each pre-shape (reached, idle-force check), each action with
   its lateness, each grasp with its type, `together with <hand>` for a two-hand grasp, and `HELD`, `NOT HELD (why)`
   or `REFUSED: why`.
4. `scripts/real/g1_task.sh review <run>`: also copies `hand_log.jsonl` and `hand_result.json` from the robot to
   `runs/real/<run>/<step>/robot_logs/hand/`, writes `<step>/hand_review.json` and prints `HAND REVIEW PASS` or
   `HAND REVIEW FAIL: <why>`. `review` fails if the motion check or the hand review fails.

* The hand review (`src/agentic_humanoids/real/hand_review.py`) passes when every scheduled action fired, none more
  than 0.5 s late (`--max-late-s`), every grasp was reported held, a grasp with a type (`"grasp": "tripod"`) ran as
  that type, and the hand tool did not stop early or with an error. No result file is a failed review.
  `hand_review.json` also has the pre-shapes (`preshapes`), per grasp `together_with`, `idle_check`,
  `idle_check_why` and `refused`, and for a tool that gave up its `error` and `held_at` (the angles each hand was
  commanded to hold). A pre-shape that was not reached, or whose idle-force check failed, is reported and does not
  fail the review by itself: the grasp checks again when it fires, and the review fails when that grasp was refused
  or did not hold. A two-hand grasp holds on both hands or on neither.
* `stream_motion.py --hands` exits 3 without sending anything when the schedule cannot be read, does not fit the
  motion (frame count, an action after its end), has actions and no hand tool, or names a grasp type that
  `hand_grasps.json` in the tools folder cannot run (see the next subsection); it exits 4 when the hand tool
  failed after the motion was sent (the motion keeps playing; stop it in the controller terminal if needed).
* Whether a plan has a schedule is what its `summary.json` says (`hand_schedule`); `push` stops if the file it names
  is not `<step>/hand_schedule.json` or is missing.
* Time zero is the send, not the first played frame. `stream_motion.py --hand-t0-offset <seconds>` shifts it;
  `g1_task.sh` does not pass it yet.
* With `run_real.sh` and `T` nothing moves the hands; the `HANDS:` block prints the `track` command to start in a
  second terminal on the robot before pressing `T` (time zero from `motion_playing.csv`, `docs/inspire_hands.md`
  section 6).

On the fake hands (`tests/unit/test_hand_chain.py`), seconds after the send: a `power` pre-shape was reached at 3.5 s
and the grasp planned at 8.08 s closed the hand from 8.17 s; in the two-hand pick the left hand was a paddle at 3.5 s
and the right at 6.5 s (one after the other), the clamp planned at 11.04 s was held at 11.67 s, and the releases
planned at 20.50 s fired 0.00 s (left) and 0.32 s (right) late: the tool opens one hand after the other. With every
hand test file running on the same machine the right release was 0.53 s and 0.56 s late, over the review's limit,
and the review failed on it. When one hand feels nothing the clamp waits its `hold_wait_s` (10 s), longer than the
9.46 s to the planned release: both grasps are `NOT HELD`, the releases fired 1.30 s and 1.63 s late, and the
review fails on all four.

Not verified:
* anything on the robot or on real hands. `tests/unit/test_hand_chain.py` runs planner, `push`, `run` / `stream` and
  `review` with the robot tools (`stream_motion.py`, `hand_run.py`, `inspire_hand.py track`, `gripper.py`) on two
  fake hands; `ssh` / `scp`, the controller and its logs are stand-ins, and the pick is planned without the
  deploy's CSV writer (the test writes a reference folder with the planned number of frames);
* that an object pressed on a paddle reads on the fingertip force sensors (the fake hands of the two-hand test get
  a force on four fingers 1 s before the planned grasp);
* the delay between the send and the controller's first played frame (not measured, so no offset is applied);
* the `run_real.sh` + `T` path with `track --start-on '<logs>/real_*/motion_playing.csv'`;
* the motion check of `review` on a pick step (`sim_gate_eval.py --real-logs` checks a press);
* `run` with a walk and a re-plan before a pick.

### Hand skills: close_hand / open_hand

The scripted hand skill (`scripts/real/robot/hand_skill.py`, grasp types and results in
[hand_skills.md](hand_skills.md)) closes or opens a hand on its own; the body does not move. `setup` installs it.
Every use first refreshes two files in the robot's tools folder from the planning machine: `hand_grasps.json`
(`configs/real/hand_grasps.yaml`) and `gripper.json` (the hand addresses).

By hand, zeroed force sensors and the object in place:
```bash
scripts/real/g1_task.sh hand list
```
```bash
scripts/real/g1_task.sh hand grasp --type pinch --hand right
```
```bash
scripts/real/g1_task.sh hand release --hand both
```
`grasp`, `release` and `preshape` ask for `yes` here, then run with `--yes`; other arguments go to `hand_skill.py`
as typed.

In a plan (the planner's rules: [hand_skills.md](hand_skills.md) "In a plan"), `runs/real/<run>/summary.json` lists
the hand steps under `hand_steps`. A step with `when: "at_contact"` is already in the motion's hand schedule and
runs as the previous subsection says; a step with `when: "now"` is a `hand_skill.py` command:

| Plan | What `run` / `stream` do |
|---|---|
| `close_hand` or `open_hand` alone | no motion: the hand step only |
| `pick_stand`, then `close_hand` | the pick, with the chosen grasp type fired by the schedule at the contact |
| `pick_stand`, then `open_hand` | the pick with its own grasp, then `release` after the motion |
| `press_button_stand`, then `open_hand` | the press as every press (the pressing hand is closed first), then `release` after the motion |

* A plan with hand steps and no motion (`press_step: null`): `plan` skips the sim gate, `push <run>` copies no
  reference and lists the steps, `run <run>` (or `stream <run>`) asks for `yes` and runs them in order, with no
  controller needed, and `review <run>` checks the results only.
* A plan with a motion: `push` lists the steps under `HAND STEPS:`. `run` / `stream` ask for `yes` once, run the
  steps listed before the motion step, set the motion's own hand state (the schedule's `before`, or the closed hand
  of a press), stream the motion, wait until it has ended, then run the steps listed after it. The end is the
  motion's duration (its frame count at 50 Hz) plus a margin of 1 s (`hand_run.py steps --margin-s`; `g1_task.sh`
  uses the default) after the send. With a hand schedule the send time is the one `stream_motion.py --hands` wrote
  to `motion_sent.json` in the run's hand folder; a press has none, and the wait is counted from the return of
  `stream_motion.py`, about 1 s after the send. A send time that is missing, of another motion or in the future is
  not used. On the fake hands the release after a 27.04 s pick started 28.3 s after the send, the one after a
  28.40 s press 30.7 s after it.
* A step that does not succeed stops the ones after it, and a failed step before the motion stops the motion.
* Results: `<AH_ROBOT_DIR>/logs/ah_hand/<run>/<step>_result.json`. `review` copies them next to the hand log
  (`robot_logs/hand/`), writes `runs/real/<run>/hand_steps_review.json` and prints `HAND STEPS PASS` or
  `HAND STEPS FAIL: <why>`: a `close_hand` must end `HELD` and an `open_hand` `OPEN` on every hand, and a step with
  no result fails.
* A timed grasp with a type (`"grasp": "pinch"` in the schedule): `stream_motion.py --hands` passes
  `--grasps hand_grasps.json` to `inspire_hand.py track`, and sends nothing (exit 3) when that file or `hand_skill.py`
  is not in the tools folder, the file does not have the type, or a two-hand type (one without closing stages:
  `clamp`) is not scheduled for both hands at the same time.

Not verified:
* anything on the robot or on real hands. `tests/unit/test_hand_chain.py` runs the four plans of the table and the
  two-hand pick from the planner through `push`, `run` / `stream` and `review` with the robot tools on two fake
  hands (stand-ins as in the previous subsection; the plans with two steps and the two-hand pick come from a
  fixed-reply stand-in for `claude`);
* that the 1 s margin after the motion is long enough on the robot (the controller's start delay is not measured);
* a press followed by `open_hand` with the left arm: the press closes the hand named first in
  `gripper.table_check_arms`, the step opens the hand of the motion's arm.

## 5. What can go wrong, and what to change

| Symptom | Cause | Fix |
|---|---|---|
| capture: `no rt/lowstate received` | robot off, wrong interface, or robot network down | check `AH_ROBOT_IFACE` / cable; stage 1 |
| capture: `joints moved by more than 0.05 rad` | robot swinging in the gantry | let it settle, capture again |
| capture: `depth valid` low or `centre depth` 0 | camera blocked, too close, or very dark / shiny surface | clear the view; better light |
| `perception: objects []` / `PERCEPTION_FAILED` | box not red enough in the image, or too small | check the view (cam_stream); lower `hsv.min_sat` (0.40) or `localize.min_pixels`; better light |
| two boxes / the table detected | other red things in view | remove them; raise `hsv.min_sat` |
| box centre off by > 3 cm (tape), or the green outline in `perception_check.png` is above/below the box | camera pitch differs from the URDF mount | set `perception.pitch_correction_deg` (+ looks further down) and re-plan |
| green outline the wrong size | `perception.box_extents_m` does not match the box | measure the box, set the extents, re-plan |
| `TARGET_UNREACHABLE` | face too far or high | move the box closer (face 0.28-0.36 m) or lower |
| `GENERATION_FAILED ... bank_miss` | target more than 0.15 m from every clip | place the face inside the ranges above |
| `exported motion failed the gantry checks: joint speed` | a fast clip even at 3x | rare; move the box a few cm |
| `robot_problems: one sole ... higher` | a foot off the floor | lower the gantry until both feet are flat |
| agent says infeasible | instruction has no touch word or no object word | say "touch/press/tap/poke the box" (words: `agent.aliases`, `perception.object_words`) |
| legs jolt at `]` | deploy binary without the history-pad patch, or rope slack during INIT (robot sagged) | section 3c; keep the rope carrying the robot until after `]` |
| `GATE FAIL` | the sim2sim run tracked badly | inspect the failure and retain the run; record any repeat as a separate trial |
| R1: hard jolt at `]` | binary without the history-pad patch, or the rope was slack during INIT | section 3c; keep the rope carrying the robot until after `]` |
| R2: `review` says the fist stopped short / `REAL RUN FAIL` | SONIC tracks the real arm less well than the sim | raise `executor.press_depth_m` by 1-2 cm, re-plan from stage 3, repeat R2 |
| fist stops short of the box | SONIC tracking error, box further than measured, or camera pitch | check the box position against a tape; move the box 1-2 cm closer, or raise `executor.press_depth_m` (0.02) |

## 6. Safety notes

* The planner never commands the robot. `run_real.sh` refuses to start without the soft-stop build, with another
  `g1_deploy` running, or without the robot network, and asks for `yes`.
* Every exported motion has been checked: legs and pelvis do not move in the reference (0.000 rad / m), peak joint
  speed under 3 rad/s (slow-down raised up to 3x when needed), joint limits respected, last frame = first frame (the
  deploy wraps to frame 0 when a motion ends, so nothing jumps).
* The reference starts in the controller's own standing pose, so `]` asks for no pose change. What remains at `]` is
  the policy taking over from the INIT PD hold. Peak joint speed / torque in the first second after `]`, sim gate:

  | deploy binary | rope at `]` | runs | peak speed | peak torque |
  |---|---|---|---|---|
  | stock | slack | 6 | 8.1-13.5 rad/s | 63-94 Nm |
  | stock | carrying | 3 | 6.9-18.5 rad/s | 70-74 Nm |
  | history-pad patch | slack | 4 | 6.5-11.2 rad/s | 50-55 Nm |
  | **history-pad patch** | **carrying** (this guide) | 7 | **5.3-6.6 rad/s** | 50-61 Nm |
* The fist aims 2 cm into the box face and can travel a few cm further (balance lean); the box must be free to slide.

## 7. What was verified, and what was not

Verified (measured on the lab GPU server, rendered captures, see `tests/unit/test_real_pipeline.py`):
* the whole chain from instruction text to SONIC CSVs: API-3 `SUCCEEDED`, hand at the press frame 0 mm from the target
  in the plan, gantry checks pass; 5 box placements (4 succeed, the 0.45 m one is correctly `TARGET_UNREACHABLE`);
* perception on rendered captures: box centre and table height within 1 cm; the check image draws the box outline on
  the rendered box;
* `review` (the real-run check) on a sim run's deploy logs, which have the format of the robot's logs;
* both planning-machine layouts: `AH_SERVER=user@host` from the Mac, and `AH_SERVER=local` on the lab server (run from
  the planning copy itself, and from a second checkout with results copied back); planning in a fresh Python 3.10
  environment with only the six packages of section 3b; `apply_all.sh` on fresh upstream sources reproduces the
  sources of the tested x86 binary exactly;
* MuJoCo sim2sim of the exported folder with the x86 build of the same deploy binary (soft-stop + history-pad
  patches), run with the procedure of stage R3: 6 of 7 runs passed (fist reaches the face, aim error 0.4-3.6 cm,
  legs drift 0.20-0.44 rad, pelvis above 0.74 m); the seventh missed the 5 cm aim limit by 0.2 mm (5.02 cm) and passed
  when re-run. Start transition as in section 6. The fist goes 3.5-7.2 cm past the
  planned point (SONIC leans into the reach), which is why the box must be free to slide. With the rope slack
  before `]` it passed 3 of 6 runs (stock binary) and 2 of 4 (patched), the failures mostly on the 5 cm aim limit
  (5.2-7.8 cm). Report first-attempt failures separately from retries.

Not verified:
* setting up a planning machine from nothing (the sim Python and the deploy toolchain of section 3b were reused from
  the lab server, not reinstalled);
* anything on the physical robot: the robot was not reachable from the workstation while this was written, so the
  capture scripts (`scripts/real/robot/`), the history-pad patch build on the Orin and stages R1-R3 have not been run
  there yet, and the real camera pitch, colour thresholds and box size are unconfirmed. The stages of section 4 are
  ordered so that each of these is checked before the robot moves the arm.
