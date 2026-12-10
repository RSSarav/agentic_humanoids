# deploy: reference stream to SONIC's deployment binary, and a recorder of its state

`src/agentic_humanoids/deploy/`. **Env:** any, CPU. `pip install -e '.[deploy]'` adds `pyzmq` for the socket,
`scipy` for 50 Hz resampling, and `msgpack` for the onboard command format.

**Status:** the stream is tested against upstream's Python packer and a port of the binary's merge logic, the
recorder against a stand-in for the binary's state socket. Neither has been run against the deployment binary
itself, in MuJoCo or on a robot.

## Purpose

SONIC ships a C++ deployment binary (`g1_deploy_onnx_ref`) that runs the policy outside Isaac Lab, against
MuJoCo or a real G1. With `--input-type zmq` it tracks joint references streamed to it over ZMQ. This module is
the sending side: it turns 50 Hz joint references into that stream. It is the first piece of a runtime that
does not depend on Isaac Sim; it does not implement `SimRuntime`. Separately, the module records the state the
binary publishes ([Recording a run](#recording-a-run)); the publisher does not use it.

## How the binary uses the stream

Read from GR00T-WholeBodyControl at the pinned commit (`zmq_endpoint_interface.hpp`,
`streamed_motion_merger.hpp`, `g1_deploy_onnx_ref.cpp`, `policy/release/observation_config.yaml`):

* A message is `[topic][1280-byte JSON header][fields]`. Protocol v1 fields are `joint_pos` and `joint_vel`
  `[N, 29]` in Isaac Lab order, `body_quat` `[N, 4]` (pelvis, wxyz) and `frame_index` `[N]`. There is no root
  position.
* Frames are identified by `frame_index`. The binary plays them at 50 Hz on its own clock.
* The policy's `g1` encoder reads the reference at 0, 5, .., 45 frames ahead of playback. Past the last frame
  it has, the binary repeats that frame.
* Only the newest unread message is kept. It is merged over the stored frames: frames from its first index on
  are replaced, earlier ones are kept.
* A message that starts at or before the stored window's start, does not end later than it, or leaves a gap
  after it, resets playback to that message's first frame and re-zeroes the heading.

## What the publisher does about it

* Each 50 Hz tick sends frames `now .. now + lookahead_frames` (60 by default: the 45 the policy reads plus
  0.3 s of margin). A lost message is repaired by the next one.
* The frame index follows the wall clock, so a late tick skips indices instead of falling behind the robot.
* The same window is never sent twice, because that would reset playback.
* `play()` splices a motion in at the next frame. Since every window overwrites the binary's future frames, a
  re-plan in the middle of a motion needs nothing more.
* After a motion's last frame the last pose is streamed with zero velocity.
* `joint_vel` is the forward difference of the streamed positions, the scheme SONIC's motion loader uses
  (`velocity_source: loader` in `configs/tracking.yaml`), taken across splices.

## Public interface (`from agentic_humanoids.deploy import ...`)

| Name | Purpose |
|---|---|
| `ReferenceTimeline(q, root_quat, start=0)` | frames on the global frame index: `splice(at, q, root_quat)`, `window(start, count) -> fields`, `drop_before(index)`, `first`, `last` |
| `ReferencePublisher(timeline, cfg=None, *, send=None, clock=time.monotonic)` | `start()`, `stop()` (also a context manager), `play(q, root_quat) -> (first, last)`, `now()`, `tick()`, counters `sent`, `skipped` |
| `pack(fields, *, topic="pose", version=1) -> bytes`, `unpack(message, *, topic="pose") -> (version, fields)` | the wire format |
| `wire.pack_onboard_command(fields, *, topic="command") -> bytes` | onboard MessagePack command (not re-exported; needs `msgpack`) |
| `load_stream_config(overrides=None, *, onboard=False) -> StreamConfig` | `configs/deploy.yaml`, or `configs/deploy_onboard.yaml` with `onboard=True` |
| `StateRecorder(path, cfg=None, *, recv=None, clock=time.monotonic, wall_ns=time.time_ns)` | `start()`, `stop()` (also a context manager), `poll(timeout_s) -> bool`, counters `state_messages`, `config_messages` |
| `RawLog(path)`, `read_raw(path) -> [(t_mono, t_wall_ns, message)]` | the raw log of received messages |
| `decode_state(records, *, topic="g1_debug") -> {key: array}`, `decode_config(records) -> dict \| None`, `summarize(state) -> dict` | arrays, the binary's configuration, counts and timing |
| `session_name(started_utc, unit, routine, condition, repeat) -> str` | directory name of one recording |
| `load_recorder_config(overrides=None) -> RecorderConfig` | `configs/deploy_recorder.yaml` |
| `STREAM_FPS`, `HEADER_SIZE`, `MIN_LOOKAHEAD_FRAMES` | 50.0, 1280, 45 |

Inputs are in this project's conventions: `q` is `(N, 29)` in MuJoCo/SDK order at 50 Hz, `root_quat` is wxyz.

```python
import numpy as np
from agentic_humanoids.deploy import ReferencePublisher, ReferenceTimeline
from agentic_humanoids.tracking.reference import DEFAULT_STAND_Q

with ReferencePublisher(ReferenceTimeline(DEFAULT_STAND_Q, [1.0, 0, 0, 0])) as pub:   # hold the standing pose
    q = np.tile(DEFAULT_STAND_Q, (100, 1)); q[:, 18] += np.linspace(0, 0.3, 100)       # bend the left elbow over 2 s
    first, last = pub.play(q, np.tile([1.0, 0, 0, 0], (100, 1)))
    # (first, last) == (pub.now() + 1 at the call, first + 99); the motion has played once pub.now() >= last
```

`scripts/deploy/publish_reference.py [--motion <CanonicalMotion .npz>] [--onboard] [key=value ...]` does the same from the
command line: it holds a pose, and with `--motion` plays the motion once when Enter is pressed.

## Bring-up on an Ubuntu machine

Three scripts in `scripts/deploy/` wrap upstream's install and its `deploy.sh`. They were written from
upstream's scripts, docs and `g1_deploy_onnx_ref.cpp` at the pinned commit and exercised only against stand-ins
for the Ubuntu tools and for the SONIC repository. They have not been run on Ubuntu, with the binary, or with a
robot.

The machine needs an NVIDIA GPU with its driver, internet and sudo. TensorRT is the one manual download: the
TAR package of TensorRT 10.13 for x86_64 from NVIDIA (account needed), left in `~/Downloads`. Upstream says
other versions give wrong inference.

```bash
scripts/deploy/setup_sonic.sh      # once; re-run after a failure, finished steps are skipped
scripts/deploy/run_sonic.sh warmup # once, nothing connected: the first launch converts the models for this GPU
scripts/deploy/run_sonic.sh sim    # optional rehearsal; start run_sim_loop.py first, as the script prints
scripts/deploy/run_sonic.sh real   # the G1
```

* `setup_sonic.sh [--no-sim] [--tensorrt-tar <file>]` unpacks TensorRT to `~/TensorRT`, clones SONIC at the
  pin into `submodules/`, runs upstream's `install_deps.sh` (apt, `just`, ONNX Runtime, CUDA; sudo), pulls the
  LFS files, builds the binary, creates `.envs/deploy`, downloads the released checkpoint and, without
  `--no-sim`, installs the MuJoCo simulator environment. Log: `logs/deploy_setup.log`.
* `preflight.sh build|sim|real [--stream]` is read-only and prints one `[OK  ]`/`[WARN]`/`[FAIL]` line per check:
  checkout at the pin, model files, example motions, TensorRT version, GPU, build tools, binary, cached
  engines; for `real`, no simulator or second binary running, port 5557 free, exactly one interface on
  `192.168.123.x`, ping to the G1. `run_sonic.sh` runs it first and does not start on a `FAIL`.
* `run_sonic.sh warmup|sim|real [--stream [--zmq-host <publisher address>]]` starts `deploy.sh`. Without
  `--stream` the binary plays upstream's example motions from the keyboard: `]` starts the policy, `T` plays
  the current motion, `N` and `P` select the next and previous one, `R` returns to its first frame, `O` stops.
  In `sim`, `9` in the MuJoCo window drops the robot to the ground after `]`. With `--stream`, Enter in that
  terminal switches the binary to the stream, and Enter in the terminal of
  `.envs/deploy/bin/python scripts/deploy/publish_reference.py --motion <CanonicalMotion .npz>` plays the motion.

Robot: cable a wired interface to the G1 and give it a static address, `sudo ip addr add 192.168.123.222/24
dev <interface>` (the address upstream uses; `preflight.sh real` lists the interfaces). `run_sonic.sh real` asks
for the word `hoist` before it starts, because of the first point below.

* The binary moves the robot before any key is pressed: once it receives robot state it releases Unitree's
  motion service and ramps every joint to the default standing angles over 3 s. `O` (and any error) ends in a
  damping-only command, so the robot does not hold itself up afterwards. Have it on the hoist for both.
* `deploy.sh real` takes the interface that holds a `192.168.123.x` address and, finding none, any other
  interface with only a warning. `preflight.sh real` fails in that case.
* `deploy.sh` forwards `--zmq-host` but not `--zmq-port` or `--zmq-topic`, so `port` and `topic` must stay at
  their defaults when the binary is started through it.
* Publisher and binary on different machines: `bind_host=<publisher address>` for the publisher,
  `run_sonic.sh real --stream --zmq-host <publisher address>` for the binary.

## Recording a run

The binary publishes its view of the robot on a second socket, a ZMQ PUB on port 5557, whatever its input type
(`zmq_output_handler.hpp`; `deploy.sh` starts it with `--output-type all`). `scripts/deploy/record_state.py`
subscribes to it and stores what arrives. It is a separate process and changes nothing in how the binary is
started: its socket is a SUB socket, which cannot send, and the binary sends without blocking from a queue of
10 messages, so a recorder that is slow, stopped or never started costs the control loop nothing.

```bash
# in its own terminal, before or after run_sonic.sh; Ctrl-C stops it
.envs/deploy/bin/python scripts/deploy/record_state.py --robot real --unit <robot> --routine <what is run> \
    --condition cold --repeat 1
```

Other flags: `--repeat N` (default 1), `--condition` (default `na`), `--notes`, `--seconds S` (stop after S
seconds instead of Ctrl-C), `--decode <directory>`, and `key=value` overrides of `configs/deploy_recorder.yaml`.
`--unit`, `--routine` and `--condition` are free labels (letters, digits, `.`, `-`); use the same words for the
same thing so recordings can be grouped by unit, by routine, and cold against warm. `host=<address>` records a
binary on another machine. One recording is one directory, `runs/deploy_logs/<UTC start>_<unit>_<routine>_<condition>_r<repeat>/`:

| File | Contents |
|---|---|
| `session.json` | the labels, `--notes`, this repository's commit, the SONIC commit, the binary's configuration (model, encoder and planner paths, rates, precision), SHA-256 of those model files when the SONIC checkout is on this machine, and the summary below |
| `state.raw` | every message as received, with its arrival time (monotonic s and wall-clock ns); written as it arrives, about 10 MB per minute |
| `state.npz` | the same decoded, one array per key of the binary's message, written on stop. `--decode <directory>` rebuilds it from `state.raw`, on any machine with numpy |

In `state.npz`, per 50 Hz control tick: `body_q` and `body_dq` (measured joint positions and velocities),
`last_action` (the joint position targets the policy output) and `body_q_target` (the reference frame being
tracked), all `(N, 29)` in MuJoCo order, rad and rad/s; `motor_temperature` `(N, 58)`, two values per motor in
motor order; `base_quat`, `base_ang_vel`, `body_torso_quat`, `body_torso_ang_vel` from the two IMUs (wxyz);
the hands; `index`, the binary's tick counter; `t_mono` and `t_wall_ns`, the arrival times. The summary gives
the message count, duration, rate, the spacing of arrivals (median, 99th percentile, max), ticks missing from
`index`, restarts of the binary, and the highest motor temperature.

What it does not record:

* Nothing before the policy runs: the binary publishes state only in its control state, after `]`. Until then
  the recorder prints that the binary is up but silent.
* No joint torque, motor error code or accelerometer. The binary reads them but puts them only in its own CSV
  logs (`--enable-csv-logs`), a flag `deploy.sh` does not forward.
* Nothing at the motor rate. This is one sample per control tick; the 500 Hz `rt/lowstate` and `rt/lowcmd` are
  not captured, and neither are the gains sent with each command.
* No clock of the binary's: `ros_timestamp` is 0 without ROS 2. Timing is arrival time on the recording
  machine, which adds that machine's and the socket's jitter.
* Only a robot driven by this binary. A G1 running anything else publishes nothing on this socket.
* The unit is what was typed in `--unit`; the stream carries no serial number.

## Limits

* No safety checks. Whatever is spliced in is streamed, and the binary moves straight to it: the caller must
  make a motion start near the pose being held, and nothing here checks speed, joint limits or collisions.
* The binary's clock and this one are not synchronised. They are aligned when the binary resets onto the first
  window and then both count at 50 Hz. Playback position is not read back.
* The socket has no authentication. It binds to `127.0.0.1` unless `bind_host` is changed.

## Configs read

`configs/deploy.yaml`: `bind_host`, `port`, `topic`, `lookahead_frames` (at least 45), `send_queue_messages`;
`wire_format` (`pose` default, or `onboard_command`) is a `StreamConfig` field set by `configs/deploy_onboard.yaml`
(`extends: deploy`, `wire_format: onboard_command`, `topic: command`), which `--onboard` loads.
`configs/deploy_recorder.yaml`: `host`, `port`, `topic`, `config_topic`, `out_dir`, `receive_queue_messages`,
`status_every_s`.

## Tests

```bash
.envs/sonic/bin/python -m pytest -q tests/unit/test_deploy_stream.py tests/unit/test_deploy_recorder.py \
    --doctest-modules src/agentic_humanoids/deploy
```

`test_pack_is_byte_identical_to_upstream_packer` compares against `pack_pose_message` from the SONIC submodule
and is skipped when the submodule is not cloned. The `BinaryPlayback` class in the test file is a port of the
binary's merge and playback rules; the tests drive the publisher against it and check that playback never
resets after the first window, stays on the publisher's frame, and always has 45 frames ahead of it, with
messages lost, ticks late, and a re-plan mid-motion. `test_stream_over_a_real_socket` needs `pyzmq`.

`test_deploy_recorder.py` runs the recorder against `StandInBinary`, a PUB socket with the binary's socket
options that sends maps with the keys, order and sizes of `ZMQOutputHandler::pack_combined_state` (written from
the source, not captured from the binary), and checks a whole recording: no tick missing, 50 Hz, the arrays,
the session file, the message printed when the policy is not running, and that a recorder which never reads
does not slow the sender. The msgpack reader is compared with the `msgpack` package when that is installed.
The socket tests need `pyzmq`.

### Onboard G1 command input

For the onboard dsami controller at revision 27bf235, add `--onboard` to
`scripts/deploy/publish_reference.py`. The publisher sends a MessagePack map
prefixed by the configured topic (default `command`) over the same ZMQ PUB
socket. It selects the g1 encoder and sends ten consecutive reference frames
per tick, the onboard input capacity. This gives nine future frames at 50 Hz.
The 45-frame lookahead of the upstream policy requires a compatible receiver
or a separately validated policy configuration. Check tracking in simulation
before using this shorter horizon on hardware. The publisher leaves start,
stop and planner flags false. A receiver or decoder test can run with motors idle. `test_onboard_reference_matches_timeline` checks the message
against the timeline window (skipped without `msgpack`).
