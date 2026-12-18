# Agentic Humanoids

You type "press the elevator button", and a Unitree G1 humanoid presses it.

This is our final project for EECS C106A at UC Berkeley (Fall 2026, Team 18). Our goal was to not have to
train any new robot policy. Instead, an LLM picks from a set of perception and action skills we wrote, a
pretrained generative motion model (DreamControl) makes the reaching motion, and a pretrained whole-body
controller (GEAR-SONIC) keeps the robot balanced while it plays that motion. Most of this work is about
building the architecture to fuse these together: perception, inverse kinematics, re-planning from where
the robot actually is, and a small visual servo at the end. This allows us to deploy safe trajectories on
the real robot for one-shot tasks.

**Project page and video:** https://shamakg.github.io/agentic-humanoids/

On the real robot, 7 out of 10 presses on a real elevator button worked. In simulation, the median miss
is 2.7 cm.

## How it works

1. **See.** The Unitree's head camera (RealSense D435i) takes one RGB-D frame. Our perception skills find
   the button: circle detection, then depth to get its real size and 3D position, then a plane fit to the
   wall. The first time, Claude chose how to combine these skills. After that we froze the pipeline, so
   finding the button is the same geometry every time.
2. **Decide.** After perception is finalized, Claude is called once with the typed command, the objects
   perception found, and the list of skills. It answers with one plan our code can read (for example
   `press_button_stand` on `elevator_button`). It never outputs coordinates, and it isn't used again during
   the motion.
3. **Make the motion.** Next, DreamControl generates a reach toward the button. We retarget it to the G1's
   29 joints and correct the hand position with our own IK.
4. **Track it.** SONIC tracks the motion on the robot. It doesn't track the root position, so we plan the
   reach in the pelvis frame the robot actually measured, not the one we hoped for.
5. **Correct at the end.** But SONIC tracking isn't perfect. The hand stops 5 cm short, the camera looks
   again, and a visual servo moves it the rest of the way.

We test motions in Isaac Lab with the same controller before running them on the robot.

## What's in the repo

| Path | What's there |
|---|---|
| `src/agentic_humanoids/` | the Python package, one folder per module (list below) |
| `scripts/real/` | everything for the real G1: capture, plan, sim check, run (`g1_task.sh`) |
| `services/motiongen_server/` | DreamControl as a small local HTTP job server |
| `configs/` | every tunable number lives here as YAML, not in the code |
| `tests/` | pytest: unit tests run on a CPU, `sim` and `gpu` tests need Isaac |
| `docs/` | setup, APIs, per-module docs and measured results |
| `library/` | the skill catalogue Claude chooses from |

The upstream projects (DreamControl and GR00T-WholeBodyControl) are cloned into `submodules/` at pinned
commits and are never modified. Checkpoints, virtual environments and run outputs aren't in git.

## Running it

There are two Python environments, and they're kept separate on purpose: `trajgen` (Python 3.10, for
DreamControl, retargeting and IK) and `sonic` (Python 3.11, for Isaac Lab, SONIC and everything else).
They only pass motions to each other as `.npz` + JSON files.

```bash
# build both environments (needs a Linux machine with an NVIDIA GPU)
UV_PYTHON_PREFERENCE=only-managed scripts/remote/clifford/02_setup_envs.sh all

# check the setup, then run the CPU tests
scripts/setup/check_setup.sh
.envs/sonic/bin/python -m pytest -m "not sim and not gpu" tests/unit
```

To go further:

- [docs/getting_started.md](docs/getting_started.md): full setup, assets and running on a GPU
- [docs/real_robot.md](docs/real_robot.md): the real-robot workflow, step by step with a check after each stage
- [docs/apis.md](docs/apis.md): the three APIs (generate a motion, run a skill, run an instruction)
- [docs/results.md](docs/results.md): everything we measured
- [docs/developer_guide.md](docs/developer_guide.md): the long technical overview, environments and milestones

Please read `docs/real_robot.md` before running anything on hardware.

## What doesn't work yet

- The press works about 7 times out of 10. In simulation the median miss is 2.7 cm, which is still more
  than the 1.5 cm we wanted.
- We still help with the walk. For the elevator we give the robot the distance to the elevator and tell it
  which door opened.
- Picking things up uses an attachment grasp in simulation, because SONIC's G1 model has fixed fingers.
  On the real robot we added Inspire hands, but grasping with them is still experimental.

## Team

Shamak Gowda, Raj Saravanan and Justin Stoica.

We thank Dvij Kalaria, first author of DreamControl, for advising us.

This project builds on [DreamControl](https://github.com/GenRobo/DreamControl) for motion
generation and GEAR-SONIC from NVIDIA's
[GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) for whole-body tracking. Their licenses apply to their code and checkpoints.

## Modules

Each module has its own README with its inputs, outputs and how to extend it:
[adapter](src/agentic_humanoids/adapter/README.md) ·
[agent](src/agentic_humanoids/agent/README.md) ·
[common](src/agentic_humanoids/common/README.md) ·
[deploy](src/agentic_humanoids/deploy/README.md) ·
[eval](src/agentic_humanoids/eval/README.md) ·
[frames](src/agentic_humanoids/frames/README.md) ·
[library](src/agentic_humanoids/library/README.md) ·
[motiongen](src/agentic_humanoids/motiongen/README.md) ·
[orchestrator](src/agentic_humanoids/orchestrator/README.md) ·
[perception](src/agentic_humanoids/perception/README.md) ·
[real](src/agentic_humanoids/real/README.md) ·
[render](src/agentic_humanoids/render/README.md) ·
[schemas](src/agentic_humanoids/schemas/README.md) ·
[sim](src/agentic_humanoids/sim/README.md) ·
[skills](src/agentic_humanoids/skills/README.md) ·
[taskloop](src/agentic_humanoids/taskloop/README.md) ·
[tracking](src/agentic_humanoids/tracking/README.md) ·
[ui](src/agentic_humanoids/ui/README.md) ·
[motiongen_server](services/motiongen_server/README.md)
