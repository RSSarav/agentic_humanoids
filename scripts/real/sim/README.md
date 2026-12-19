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
