# deploy: reference stream to SONIC's deployment binary

`src/agentic_humanoids/deploy/`. **Env:** any, CPU. `pip install -e '.[deploy]'` adds `pyzmq` for the socket and
`scipy`, which the entry script needs to resample a motion to 50 Hz; the module itself is numpy.

**Status:** tested against upstream's Python packer and a port of the binary's merge logic. It has not been run
against the deployment binary itself, in MuJoCo or on a robot.

## Purpose

SONIC ships a C++ deployment binary (`g1_deploy_onnx_ref`) that runs the policy outside Isaac Lab, against
MuJoCo or a real G1. With `--input-type zmq` it tracks joint references streamed to it over ZMQ. This module is
the sending side: it turns 50 Hz joint references into that stream. It is the first piece of a runtime that
does not depend on Isaac Sim; it does not read state back and does not implement `SimRuntime`.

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
| `load_stream_config(overrides=None) -> StreamConfig` | `configs/deploy.yaml` |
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

`scripts/deploy/publish_reference.py [--motion <CanonicalMotion .npz>] [key=value ...]` does the same from the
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

## Limits

* No safety checks. Whatever is spliced in is streamed, and the binary moves straight to it: the caller must
  make a motion start near the pose being held, and nothing here checks speed, joint limits or collisions.
* The binary's clock and this one are not synchronised. They are aligned when the binary resets onto the first
  window and then both count at 50 Hz. Playback position is not read back.
* The socket has no authentication. It binds to `127.0.0.1` unless `bind_host` is changed.

## Configs read

`configs/deploy.yaml`: `bind_host`, `port`, `topic`, `lookahead_frames` (at least 45), `send_queue_messages`.

## Tests

```bash
.envs/sonic/bin/python -m pytest -q tests/unit/test_deploy_stream.py --doctest-modules src/agentic_humanoids/deploy
```

`test_pack_is_byte_identical_to_upstream_packer` compares against `pack_pose_message` from the SONIC submodule
and is skipped when the submodule is not cloned. The `BinaryPlayback` class in the test file is a port of the
binary's merge and playback rules; the tests drive the publisher against it and check that playback never
resets after the first window, stays on the publisher's frame, and always has 45 frames ahead of it, with
messages lost, ticks late, and a re-plan mid-motion. `test_stream_over_a_real_socket` needs `pyzmq`.
