# `scripts/real/sim/`

`headless_sim.py`: a headless gear_sonic MuJoCo simulation loop for sim-to-sim checks of an exported SONIC folder
before it goes to the robot, without modifying upstream code. It provides what the upstream viewer's keys normally do.
Used by `scripts/real/sim_gate.sh`; see `docs/real_robot.md`.

## Sim robot behind the real UI

The real-robot UI (`python -m agentic_humanoids.ui --real`, `scripts/real/ui_run.py`, the task loop) drives a
simulated G1 instead of the robot, unchanged: the same Init (controller in tmux, `yes` prompt, `Init Done`, stand), the
same head-camera panel and perception, the same plan, approval cards, DreamControl motions over ZMQ and Inspire hand
registers over Modbus. Everything runs on one computer.

```
scripts/real/sim/sim_ui.sh up        # then open http://127.0.0.1:8202 (ssh -L 8202:127.0.0.1:8202 <host> from a laptop)
scripts/real/sim/sim_ui.sh status
scripts/real/sim/sim_ui.sh down
```

| File | Role |
|---|---|
| `sim_ui.sh` | writes the sim hosts profile `configs/real/hosts.sim.env` (planning keys of the real `hosts.env`, every robot key replaced, `AH_SERVER=local`), the sim robot folder `.tmp/sim_robot/robot` (what `g1_task.sh setup` installs on a robot: `ah_tools/`, `run_real.sh`, `gear_sonic_deploy/` linked to the x86 build), builds the scene, then starts `sim_robot.py` and the UI (port 8202) in tmux session `ah_simui`, each pinned to its own cores |
| `sim_robot.py` | the robot: MuJoCo physics at real time (SONIC's PD, 0.005 s control step); DDS `rt/lowstate` / `rt/lowcmd` on `lo` (gear_sonic's bridge); both Inspire hands as Modbus TCP servers on the real register map (finger contact physics, no weld); the head D435 as an `rs_stream_server.py` (JPEG + aligned depth) rendered in its own process; a gantry (gear_sonic's elastic band on the pelvis, plus a torso-upright hold) released after the planner's `start` and re-attached on a soft stop or a fall; a standing hold (gear_sonic's `MOTOR_KP`) while no `rt/lowcmd` is live; qpos recording and on-demand ground-truth renders |
| `run_real_sim.sh` | installed as the sim robot's `run_real.sh`: the same prompt and Ctrl-C soft stop as `scripts/real/robot/run_real.sh`, running the x86 `g1_deploy_onnx_ref` on `lo` (WALK=1: zmq_manager) |
| `local_ssh.sh` | `AH_ROBOT_SSH` of the profile: the robot link's commands run on this computer (`bash -c`), with the sim interpreter as the robot's `python3` |
| `sim_shots.py` | headless-Chromium screenshots of the UI (click Init, type a command), each paired with a MuJoCo render of the same moment; `--video x.mp4` records the page at real time |
| `scene_camera.py` | the UI's "Scene camera (sim)": a tracking three-quarter view of the robot and the box (focus between pelvis and box, camera `side_deg` off the robot-to-box line at a fixed height, first-order lag in sim time; turning in place does not swing it). `sim_robot.py --scene-cam-port 45106` renders it in its OWN process (960x540 @ 12 Hz, `configs/real/sim_robot.yaml` `scene_camera`) and serves it with the rs_stream protocol (JPEG, empty depth); `python scripts/real/sim/scene_camera.py --scene <scene.xml> --out x.png [--set side_deg=45]` previews the framing offline |
| `record_video.py` | the MuJoCo side of a run as an mp4 (third-person view beside the head camera, marks overlaid) from `sim_robot.py --record` |

The scene (`python -m agentic_humanoids.sim.sim_robot_scene`, cached under `assets/sim_robot/<hash>/`) is SONIC's
sim2sim G1 with the Dex3 hands replaced by the Inspire RH56 hands, a `head_d435` camera at the mount the perception
assumes, and a box on the floor in front of the robot (`SceneConfig`).

Switches in the shared code, all keyed on the profile (a real `hosts.env` never sets them):

* `AH_HOSTS_FILE` (`real.config.load_hosts`, `g1_task.sh`, `hand_task.sh`): read this profile instead of `configs/real/hosts.env`.
* `AH_ROBOT_SSH` (the run's `RobotLink`, the server's soft stop, `g1_task.sh robot`): the ssh program for robot commands.
* `AH_ROBOT_KIND=sim`: no Unitree built-in locomotion to read or release (Init's locomotion step), no LiDAR (init
  checklist, task-loop `lidar` tool), robot files copied locally (`g1_task.sh capture-lowstate`).
* `AH_SIM_AUTO_APPROVE=1` (set by `sim_ui.sh`): the run approves its own cards after 1.5 s (`by: sim auto-approve`), only
  when `real.approval.sim_auto_approve` also finds `AH_ROBOT_KIND=sim`, the robot at `127.0.0.1` on `lo` and loopback
  hands. A real robot profile can never pass it.

Free standing (what made SONIC's policy stand on this robot, each measured; gear_sonic's stock Dex3 sim with the same
deploy was the reference that stood):

* the head camera renders in a **separate process**: as a thread, MuJoCo rendering + JPEG / PNG encoding under the GIL
  stalled the 200 Hz physics loop and the robot fell ~1 s after release (at 1 Hz, or in its own process, it stands;
  rtf 1.00);
* the robot is never limp: before the deploy's first `rt/lowcmd` it holds its standing pose, and until `start` the
  gantry holds the torso upright: the deploy's INIT waist gains (kp 28.5) cannot lift the torso once it folds onto the
  waist limit (stock SONIC MJCF too), and a policy started folded over thrashes;
* the band holds the pelvis (gear_sonic's choice with the waist enabled), not `torso_link`;
* release as gear_sonic's key 9: 3 s after `start`, at once (`AH_SIM_RELEASE_DELAY` / `AH_SIM_RELEASE_RAMP`);
* no contacts between a hand and the robot's own legs / pelvis / torso (the Inspire thumbs brushed the hip-roll links);
* `AH_SIM_GANTRY_SLACK` (m) keeps a slack rope on instead of releasing; `AH_SIM_HAND_MASS` scales the Inspire hands.

The UI's `claude_cli` backend needs a Claude CLI that knows `--output-format`: `sim_ui.sh` puts `AH_SIM_CLAUDE_DIR`
(default `~/.local/claude-code/node_modules/.bin`) first on the UI's PATH when it holds one.

Ports (127.0.0.1): UI 8202, deploy ZMQ 45756, head camera 45105, scene camera 45106, hands 46010 (left) / 46011 (right).

Measured on the Legion (RTX 5060 laptop, 24 cores; sim on cores 2-5, deploy 6-9, UI 10-13): with the scene camera
(960x540 @ 12 Hz) and the head camera (640x480 @ 15 Hz) each in its own render process (~10 % / ~15 % of a core), the
sim runs at rtf 1.00 (mean per minute 0.995-1.000 over 5 min of sim time: on the gantry, standing under the policy, and
through a whole typed task with a page recording); the UI measures 11.5-12.0 fps scene / 14-15 fps head. It fell to
0.87-0.92 (per-minute means) while an UNPINNED page recorder (headless Chromium ~250 % CPU + its ffmpeg ~100 %) ran
beside DreamControl generation (`motiongen_server`, ~94 %, also unpinned): `sim_shots.py --cpus 14-23` keeps the
recorder off the sim's cores.


### Setting up a new machine

x86_64 Linux with one NVIDIA GPU (measured on an RTX 5060 Laptop GPU, Blackwell sm_120, driver 580, Ubuntu 22.04,
24 cores), no sudo. Needs `uv`, `curl`, `rsync`, `tmux`, `cmake` and `g++` on the system, and internet for PyPI,
conda-forge, `developer.download.nvidia.com`, GitHub releases and Hugging Face. The UI's `.envs/sonic` must exist
already (`scripts/env/install_sonic_env.sh`; `AH_TORCH_CUDA=cu128` on Blackwell).

1. The GR00T-WholeBodyControl checkout at its pin (`scripts/remote/clifford/submodules.pins`), contents untouched:
   ```bash
   git -C submodules/GR00T-WholeBodyControl log --oneline -1     # 1e1ec4f
   ```
2. The sim interpreter, the deploy toolchain and the patched x86 deploy, all under `.envs/` (about 15 minutes; 11 GB of
   it is TensorRT):
   ```bash
   scripts/env/install_sim_robot_env.sh > logs/install_sim_robot_env.log 2>&1   # or one step: sim_py | toolchain | deploy
   ```
   | Step | Builds | Check |
   |---|---|---|
   | `sim_py` | `.envs/sonic_sim`: Python 3.10, MuJoCo 3.16.0 (the version the free standing above was measured with), cyclonedds 0.10.2, `unitree_sdk2py` (a path entry to the checkout), pyzmq, OpenCV, CPU torch | prints `sonic_sim ok` |
   | `toolchain` | `.envs/deploy_toolchain`: TensorRT 10.13.3.9 (CUDA 12.9 build: has sm_120 kernels), ONNX Runtime 1.16.3, conda-forge CUDA 12.9 runtime + build deps (micromamba), `deploy_env.sh` | `toolchain ok` |
   | `deploy` | `.envs/gear_sonic_deploy`: a copy of the checkout's `gear_sonic_deploy`, the SONIC models from Hugging Face (`download_from_hf.py --output-dir`), the three patches (`scripts/real/deploy_patches/apply_all.sh`), `target/release/g1_deploy_onnx_ref` | `deploy ok: ... (SoftStop 2, HistoryPad 2)` |

   Measured: TensorRT 10.13 builds and runs SONIC's decoder on sm_120 (`trtexec`: 0.15 ms median).
3. No `configs/real/hosts.env` is needed: `sim_ui.sh` falls back to these paths (`default_key`; cores `2-13`, not core 0,
   which the deploy pins its control loop to; the only GPU when there is one, even when it drives the display). A
   `hosts.env` key (`AH_SIM_PY`, `AH_SONIC_DEPLOY_DIR`, `AH_DEPLOY_ENV_SH`, `AH_GR00T_WBC_DIR`, `AH_SIM_CORES`, `AH_PY`,
   `AH_DC_*`) overrides one.
4. `scripts/real/sim/sim_ui.sh up`, then Init in the UI (or headless: `scripts/real/sim/sim_shots.py`); the sim status
   line (`sim_ui.sh status`) shows `band=off cmd=policy rtf=1.00 pelvis_z=0.79` once the robot stands free.

A second checkout of the repository on the same machine (a worktree) can share one build by linking `.envs`,
`assets` and `submodules` to the first checkout's. One sim at a time per machine: every sim uses the same ports and
DDS on `lo`.

### Contact settings (SONIC's pyramidal / impratio 1 vs MuJoCo's grasping elliptic / impratio 10)

`scripts/real/sim/contacts_probe.sh <label> [cone impratio]` (Legion, 2026-12-18): Init in the UI (controller,
`yes`, stand, gantry released 3 s after `start`), then the same open-loop planner commands every run: stand 60 s,
walk 1.0 m forward (SLOW_WALK 0.3 m/s, 3.33 s), turn +90 deg (three 30 deg facing steps), squat (IDEL_SQUAT 0.40 m)
6 s, stand up. Ground truth from the MuJoCo record (`contacts_report.py`); no gantry catch in any run; rtf min
0.95-0.98, mean 1.00 in every phase.

| run | stand z mean / min (m) | stand xy drift (mm) | stand yaw drift (deg) | walk fwd / lat (m) | walk yaw (deg) | turn (deg) | turn xy drift (m) | squat z min (m) | z after stand-up (m) |
|---|---|---|---|---|---|---|---|---|---|
| stock a | 0.7874 / 0.7873 | 0.7 | 0.00 | 0.848 / +0.029 | +1.8 | 80.8 | 0.080 | 0.477 | 0.786 |
| stock b | 0.7874 / 0.7873 | 0.3 | +0.03 | 0.844 / -0.047 | +0.0 | 81.8 | 0.094 | 0.470 | 0.785 |
| stock c | 0.7873 / 0.7873 | 0.3 | -0.02 | 0.814 / -0.028 | -0.8 | 82.9 | 0.077 | 0.470 | 0.785 |
| elliptic/10 a | 0.7860 / 0.7851 | 10.4 | -1.59 | 0.826 / -0.024 | -0.4 | 81.7 | 0.129 | 0.468 | 0.786 |
| elliptic/10 b | 0.7860 / 0.7851 | 9.7 | -1.66 | 0.767 / +0.022 | +0.2 | 79.9 | 0.097 | 0.479 | 0.782 |

Verdict: walking, turning and squatting are within run-to-run noise (stock spread: walk 0.814-0.848 m, turn
80.8-82.9 deg, squat 0.470-0.477 m; elliptic 0.767-0.826 m, 79.9-81.7 deg, 0.468-0.479 m). **Free standing is
not**: under elliptic / 10 the standing robot creeps about 1 cm and turns about -1.6 deg per minute (both runs), and
stands 1.4 mm lower, where stock stays within 0.7 mm and 0.03 deg. Video (stock above, elliptic below, from the walk):
`logs/sim_robot/contacts/video/cmp_side.mp4`.

**Decision (user, 2026-12-18): the sim and the demo use elliptic / impratio 10** (`SceneConfig` default; grasps hold:
29 of 32 in the grasp rig with the demo box slipping 0.3-1.6 mm, against 3 of 32 with stock). Disclosed cost: the
standing robot creeps about 1 cm and turns about -1.6 deg per minute (table above). `AH_SIM_CONE=pyramidal
AH_SIM_IMPRATIO=1 scripts/real/sim/sim_ui.sh up` gives SONIC's own setting back.

### Short walks (why the task loop's short planner walks did not move the robot, and the fix)

Measured on the Legion sim (MuJoCo ground truth = pelvis xy in the heading at the walk's start; `contacts_probe.sh`,
`AH_PROBE_SWEEP=1` / `AH_PROBE_TRACK=1`; `odometry_replay.py` replays the robot's leg odometry on a record):

1. **No step below ~0.2 m/s from standstill.** Walks under `odom_commit_below_m` (0.35 m) were one committed command
   at `odom_speed_min_m_s` 0.12 m/s: 0.15 / 0.30 / 0.20-left walks moved 0.000-0.003 m (both contact settings, and
   the 0.12 / 0.14 / 0.25 m walks of the thirdcam pick run). Open-loop sweep from standstill: 0.12 m/s 2.5 s and
   0.15 m/s 2.0 s: 0.000 m; 0.2 m/s 0.8 s: 0.000 m; 0.3 m/s 0.4 s: 0.001 m. SONIC's own keyboard and gamepad clamp
   SLOW_WALK to >= 0.2 m/s (`keyboard_handler.hpp`, `gamepad.hpp`); `zmq_manager.hpp` passes our speed through
   unclamped. Once walking, it does keep stepping at 0.12 m/s (0.3 m/s 0.5 s then 0.12 m/s 1.5 s: 0.142 m).
2. **Short commands move in step-sized, unrepeatable quanta.** 0.3 m/s for 0.5 / 0.6 / 0.8 / 1.0 s: 0.05-0.07 /
   0.05-0.07 / 0.29 / 0.29 m; 0.2 m/s 1.2 s: 0.256 m forward, and backward once -0.111 m, once +0.013 m. A timed
   "pulse library" fed back on odometry was tried and failed (sideways pulses first move the wrong way).
3. **Leg odometry missed stance changes** of short and backward steps (1 cm switch hysteresis): replayed on the record,
   0.203 m read for 0.070 m walked, -0.112 m for -0.331 m; with no hysteresis 0.066 / -0.324 m (within 2 cm), forward
   drives stay exact (0.498 for 0.500 m). **Sideways it is wrong at any margin** (0.08 m read for 0.485 m walked).

Fix (`scripts/real/robot/sonic_planner.py`, `configs/walk.yaml`, `orchestrator/walk.py`): no committed step; every
walk and every correction is a closed-loop drive whose first `odom_kick_s` (0.5 s) go at the walk speed (sideways
`odom_drive_speed_side_m_s` 0.35 m/s), then the slow-down radius as before; corrections while farther than
`odom_correct_tol_m` (0.03 m), at most `odom_max_corrections` (3); stance switch margin 0.

Proof after the fix (`AH_PROBE_TRACK=1 contacts_probe.sh walk_fixed_c`, elliptic / 10, the task loop's own walk
command; ground truth vs the robot's odometry; no fall, no gantry catch; video
`logs/sim_robot/contacts/video/walk_fixed_c.mp4`). Before the fix, the same 0.15 / 0.30 m walks moved 0.000 m:

| asked | truth (fwd, left m / yaw deg) | odometry (m) | corrections | time (s) |
|---|---|---|---|---|
| 0.15 m forward | +0.201, +0.019 | +0.199, +0.018 | 2 | 11.2 |
| 0.30 m forward | +0.297, -0.012 | +0.247, -0.046 | 3 | 13.5 |
| 0.50 m forward | +0.470, +0.056 | +0.469, +0.057 | 2 | 11.6 |
| 0.20 m back | -0.186, +0.048 | -0.179, +0.051 | 2 | 11.4 |
| 0.10 m forward | +0.129, +0.003 | +0.130, +0.003 | 3 | 11.9 |
| 0.20 m left | -0.102, +0.324 | +0.014, -0.017 | 3 | 13.4 |
| 0.20 m right | -0.075, -0.187 | -0.032, -0.098 | 3 | 13.2 |
| turn +15 deg | 14.2 deg | (IMU) | | 8.4 |
| turn -30 deg | -31.6 deg | (IMU) | | 9.1 |

Forward / backward: odometry now agrees with truth within 1 cm, except the 0.30 m walk (5 cm). Final error from the
target is 0.3-5.1 cm: the 3 cm tolerance is not always met, because a correction moves in step quanta. **Sideways is
not solved**: leg odometry does not see side steps, so the loop cannot correct them. Use turns, forward walks or a
sideways reach instead, and close the final approach on perception.
