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

Taken from upstream's deployment docs and `g1_deploy_onnx_ref.cpp` at the pinned commit. None of it has been
run here. The binary needs an NVIDIA GPU, CUDA and TensorRT 10.13 on x86_64; upstream says other versions give
wrong inference.

Once, from the repository root (TensorRT is a manual download from NVIDIA: the TAR package, unpacked to
`~/TensorRT`, with `export TensorRT_ROOT=$HOME/TensorRT` in `~/.bashrc`):

```bash
git clone https://github.com/NVlabs/GR00T-WholeBodyControl.git submodules/GR00T-WholeBodyControl
cd submodules/GR00T-WholeBodyControl
git checkout "$(awk '$1 == "GR00T-WholeBodyControl" {print $3}' ../../scripts/remote/clifford/submodules.pins)"
(cd gear_sonic_deploy && bash scripts/install_deps.sh)   # apt packages incl. git-lfs, just, ONNX Runtime (sudo)
git lfs pull                                          # example motions and meshes
bash install_scripts/install_mujoco_sim.sh            # .venv_sim for the MuJoCo simulator; installs uv if missing
cd ../..
uv venv .envs/deploy --python 3.11                    # uv not found: open a new shell
uv pip install --python .envs/deploy/bin/python -e '.[deploy]' huggingface_hub
(cd submodules/GR00T-WholeBodyControl && ../../.envs/deploy/bin/python download_from_hf.py)   # policy and planner ONNX
scripts/deploy/preflight.sh sim
```

The released checkpoint on upstream's example motions, without the stream, two terminals:

```bash
(cd submodules/GR00T-WholeBodyControl && source .venv_sim/bin/activate && python gear_sonic/scripts/run_sim_loop.py)
(cd submodules/GR00T-WholeBodyControl/gear_sonic_deploy && bash deploy.sh sim)
```

In the `deploy.sh` terminal `]` starts the policy; `9` in the MuJoCo window drops the robot to the ground; `T`
plays the current example motion, `N` and `P` select the next and previous one, `R` returns to its first frame;
`O` stops.

With the stream: `bash deploy.sh --input-type zmq sim` as the second command, and in a third terminal

```bash
.envs/deploy/bin/python scripts/deploy/publish_reference.py --motion <CanonicalMotion .npz>
```

After `]` and `9`, Enter in the `deploy.sh` terminal switches it to the stream and Enter in the publisher
terminal plays the motion.

Robot: connect the wired interface to the G1 and give it a static address on `192.168.123.0/24` (upstream uses
`192.168.123.222`), stop the simulator, run `scripts/deploy/preflight.sh real`, then the same `deploy.sh`
commands with `real` in place of `sim`.

* The binary moves the robot before any key is pressed: once it receives robot state it releases Unitree's
  motion service and ramps every joint to the default standing angles over 3 s. `O` (and any error) ends in a
  damping-only command, so the robot does not hold itself up afterwards. Have it on the hoist for both.
* `deploy.sh real` takes the interface that holds a `192.168.123.x` address and, finding none, any other
  interface with only a warning.
* `deploy.sh` forwards `--zmq-host` but not `--zmq-port` or `--zmq-topic`, so `port` and `topic` must stay at
  their defaults when the binary is started through it.
* Publisher and binary on different machines: `bind_host=<publisher address>` here, `--zmq-host <publisher
  address>` on `deploy.sh`.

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
