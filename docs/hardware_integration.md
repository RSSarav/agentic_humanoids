# Hardware integration: gaps

Scoping only. Nothing here is implemented or has run on a robot. Read against this repository at `f932144` and
upstream SONIC's deployment docs and sources at the pinned commit.

`execute_skill` reaches the simulator only through the `SimRuntime` protocol
(`src/agentic_humanoids/orchestrator/runtime.py`), and SONIC's deployment binary already accepts streamed joint
references over ZMQ. So a robot is a third `SimRuntime`, plus replacements for what the simulator hands over for
free.

| # | Gap | Simulation today | A robot needs |
|---|---|---|---|
| 1 | Robot runtime | `IsaacButtonRuntime` wraps `SonicTracker`, which launches Isaac Sim | a `SimRuntime` that publishes SONIC's ZMQ stream protocol v1 (`joint_pos`, `joint_vel` `[N, 29]` in Isaac Lab order, `body_quat`, `frame_index`, 50 Hz) and subscribes to the binary's state output (`body_q_measured`, `base_quat_measured`) |
| 2 | Pelvis position | re-grounding reads the simulator's pelvis pose; without it the walk-up press is 0/18 | an estimate from the camera. SONIC's state output has no measured position. `src/agentic_humanoids/perception/pelvis_pose.py` (C3p) is the starting point, but has only been run on oracle sensing |
| 3 | Camera | ideal pinhole on the torso, pitched 5 degrees down, exact depth (`configs/perception.yaml`) | a RealSense frame source, calibration, and the `hybrid` backend measured on real frames. See the check below |
| 4 | Hand position | world wrist poses from the simulator feed the arm servo | forward kinematics of measured joints, which misses calibration offsets. The servo removes a 50 to 120 mm arm tracking error in simulation; that error on the robot is unknown |
| 5 | Success signal | `ButtonDetector` reads simulated cap travel | an instrumented button, a contact estimate from joint torque, or an operator label |
| 6 | Real-time loop | about 15 control steps per second of wall time, IK re-solves inside step callbacks | 50 Hz of wall-clock time, with planning off the streaming thread |
| 7 | Sim-to-sim stage | results use the PyTorch checkpoint inside Isaac Lab | SONIC's deployment binary (ONNX, TensorRT, its own observation code) driving MuJoCo, with gap 1 on the other end. No robot needed, and this repository has no deployment toolchain |
| 8 | Safety | guards stop the reference on a fall, joint limit or NaN (`src/agentic_humanoids/tracking/guards.py`) | an operator stop, and checks on every reference before it is sent: joint speed, self-collision, wall clearance, and the jump at a hot-swap (SONIC moves at once to whatever the stream holds) |

## Check first

The real G1 head camera is pitched 47.6 degrees down, 42.6 degrees more than the simulated one. By calculation,
not measurement: with about 42 degrees of vertical field of view from 1.25 m up, it sees nothing above roughly
1.05 m at 0.4 m range, and nothing above roughly 0.5 m at 1.5 m range. The tested buttons are 0.9 to 1.3 m high.
If that holds on the robot, gaps 2 and 3 need a different camera or mount, so it should be checked before either
is built.

## Order

Gaps 1, 6 and 7 need no robot and can start now. Gaps 2 to 5 need the robot powered but not moving. Gap 8 comes
before any motion.
