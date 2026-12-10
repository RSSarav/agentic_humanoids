# DreamControl RL training with object variety (HD-12)

DreamControl trains one PPO policy per task in its fork of Isaac Lab (`Training/` in the DreamControl repository),
tracking reference trajectories that already ship in `TrajGen/sample/`. This page covers our install of that stack on
a GPU host, the three pick tasks we added (object size, mass and friction vary per environment) and how to run them.
All numbers below were measured on December 9, 2026 on a host with RTX 6000 Ada GPUs (driver 595.91), headless,
physics only (no cameras, no `--video`).

Files: `scripts/training/dreamcontrol/` (scripts and the task overlay), `configs/training/dc_object_variety.yaml`
(the ranges).

## 1. Install

Everything goes under one directory on the host, `DC_TRAIN_ROOT`; nothing is written outside it.

```bash
# development machine: copy our files to the host (and, later, the task overlay into its DreamControl copy)
DC_TRAIN_SSH=<user@host> DC_TRAIN_SSH_KEY=<key file> DC_TRAIN_REMOTE_ROOT=<abs dir on host> \
  scripts/training/dreamcontrol/sync.sh push
# host: DC_SOURCE is a DreamControl checkout with real git-lfs files; it is copied, never changed
DC_TRAIN_ROOT=<abs dir> DC_SOURCE=<DreamControl checkout> UV=<uv binary> \
  <abs dir>/repo/scripts/training/dreamcontrol/install.sh
```

Result (9 minutes): `venv/` 17 GB (Python 3.10.22, Isaac Sim 4.5.0.0, isaaclab 0.40.0, isaaclab_tasks 0.10.33,
rsl-rl-lib 2.3.1, torch 2.5.1+cu121, numpy 1.26.4, jax 0.6.2), `DreamControl/` 1.1 GB (commit `ec28b50`, without
`.git`), `cache/` 2.3 GB, `pip-freeze.txt`. `pip check` reports no conflicts.

Deviations from DreamControl's README:

| README | Here | Why |
|---|---|---|
| conda env | `uv venv --seed`, uv-managed Python 3.10 | no conda on the host; the managed interpreter has the C headers |
| torch 2.7.0 + cu128, torchvision 0.22.0 | torch 2.5.1 + cu121, torchvision 0.20.1 | `isaaclab`, `isaaclab_rl` and `isaaclab_tasks` pin `torch==2.5.1` in their `setup.py`, so `isaaclab.sh --install` replaces 2.7.0 anyway and leaves torchvision mismatched |
| unpinned `requirements.txt` | `numpy<2`, `setuptools<70`, `jax<0.7` | numpy 2 breaks Isaac Sim 4.5; `flatdict` 4.0.1 (an Isaac Lab dependency) needs `pkg_resources` and is built without build isolation |
| `./isaaclab.sh --install` | `./isaaclab.sh --install rsl_rl` | only rsl_rl is used; the other frameworks add build risk |
| `sudo apt install cmake build-essential git-lfs` | not run | no sudo; the script checks that `cmake`, `gcc`, `g++`, `git-lfs` exist |
| `git clone` + `git lfs pull` | copy of an existing checkout (or `DC_GIT_URL`) | the host has no GitHub credentials; the script refuses a checkout whose lfs files are pointers |
| `./isaaclab.sh -p train.py ... --device cuda:1` | `python train.py ...` on one pinned GPU | `-p` only runs the environment's python; see GPU pinning below |

Two things the launcher does that the README does not mention, both found the hard way:

* **GPU pinning.** With only `CUDA_VISIBLE_DEVICES` set, Isaac Sim also opened a 6 MiB graphics context on GPU 0.
  `launch.sh` therefore runs the job in a `bwrap` mount namespace that contains only its own GPU's device node.
* **CPU limit.** The trajectory loader starts one thread per core. Four jobs loading at once put a 104-core host at a
  load of 150 and loading went from 2 s to minutes. `launch.sh` confines each job to 8 cores (`DC_CPUS_PER_JOB`).

## 2. Measured speed

Released task `Isaac-Motion-Tracking-Pick-UB-Real-v0`:

| Run | Result |
|---|---|
| Smoke: 64 envs, 5 iterations | exit 0 after 40 s; 0.97 k steps/s |
| 8192 envs (task default), 30 iterations, alone, no CPU limit | 51.9 k steps/s, 3.81 s per iteration (mean of iterations 6 to 30) |
| 8192 envs, as `launch.sh` runs it (8 cores, other jobs on the host) | 40 to 43 k steps/s, 4.6 to 4.8 s per iteration |
| same with 16 cores, 20 iterations | 46.7 k steps/s (mean of iterations 6 to 20) |

`train.py` defaults to 5000 iterations (its `--max_iterations` default overrides the 1500 in `rsl_rl_ppo_cfg.py`),
24 steps per environment per iteration, a checkpoint every 50 iterations. At the measured 4.7 s per iteration a full
run takes about 6.5 hours. Start-up before the first iteration: about 1 minute for a released task, about 3.5 minutes
for ours (physics replication is off, see section 4).

## 3. Baseline: shipped policies in Isaac Lab

`play_eval.py` cannot give this: it only stops when it records a video, and it loads rsl_rl training checkpoints. The
shipped `Sim2Real/deploy/policies/*.pt` are TorchScript exports (normaliser + actor only). `ah_eval.py` (in the
overlay) loads either kind, runs one episode without video and reports DreamControl's own success count (object above
the lift threshold while the reference hand is closed, on at least one step). 1000 environments, seed 0, no
observation noise:

| Shipped policy | Released task | Success |
|---|---|---|
| `Pick_UB.pt` | `Pick-UB-Real` | 762 / 1000 |
| `Pick_Top_UB.pt` | `Pick-Top-UB-Real` | 0 / 1000 |
| `Pick.pt` | `Pick-Real` | 362 / 1000 |
| `Bimanual_Pick.pt` | `Bimanual-Pick-Real` | 1000 / 1000 |

Read these with care:

* The two upper-body policies take 57 observations; the released upper-body tasks produce 61 (object position plus a
  constant identity quaternion). They were evaluated with the quaternion dropped (`--object-pos-only`), which is also
  what `deploy_mujoco_Pick_UB.py` feeds them.
* `deploy_mujoco_Pick_Top_UB.py` feeds `Pick_Top_UB.pt` a smooth hand-phase signal that the released task does not
  produce (it gives 0/1 flags). The 0 / 1000 most likely measures that mismatch, not the policy.
* The shipped files have no critic and no optimiser state, so `train.py --resume` cannot start from them. Seeding only
  the actor would need a converter; not done.

## 4. The new tasks

Each task subclasses one released task and changes the object only. Rewards and their weights, actions (joint targets
plus one open/close action per hand), reference sets and PPO settings are the released ones.

| Task id | Derived from | Object, drawn per environment | Observations / actions |
|---|---|---|---|
| `Isaac-Motion-Tracking-AH-Cube-Top-Pick-UB-Real-v0` | `Pick-Top-UB-Real` (box 5 x 15 x 8 cm, 0.1 kg) | cube, edge 4 to 7 cm; mass 0.03 to 0.30 kg; friction 0.5 to 1.2 | 57 / 17 |
| `Isaac-Motion-Tracking-AH-Side-Pick-UB-Real-v0` | `Pick-UB-Real` (5 x 5 x 20 cm) | width 3 to 6 cm (x and y independent), height 18 to 30 cm; mass 0.1 to 1.0 kg (released) | 57 / 17 |
| `Isaac-Motion-Tracking-AH-Bimanual-Box-Pick-Real-v0` | `Bimanual-Pick-Real` (15 x 37 x 20 cm) | depth 12 to 20 cm, width between the hands 30 to 42 cm, height 15 to 25 cm; mass 0.1 to 1.0 kg (released) | 96 / 29 |

* **Mechanism.** `mdp.randomize_rigid_body_scale` in event mode `prestartup`: it writes a per-environment
  `xformOp:scale` on the object prim before the simulation starts. This Isaac Lab version requires
  `scene.replicate_physics = False` for it (the event manager raises otherwise), which costs start-up time, not step
  speed. Scale cannot change at reset. Checked with `ah_check_objects.py` (64 environments per task): sizes span the
  configured ranges and every object settles within 5 mm of "surface + half its own height", so the collision shapes
  are scaled, not only the visuals.
* **Reset height and lift threshold.** The released tasks use absolute heights that fit one object. Ours use the same
  numbers relative to the object's resting height (`variety.make_lift_relative` derives them from the released
  configuration), so at the released size they are identical: drop 11 / 5 / 3 cm at reset and lift 11 / 5 / 5 cm for
  success (cube / side / box).
* **Observations.** The policy never sees the object's size. The two upper-body tasks observe the object position
  without the identity quaternion: that is the 57-number layout of DreamControl's deploy scripts and shipped
  policies, so the trained policy drops into `deploy_*_Pick_UB.py` / `deploy_*_Pick_Top_UB.py`. A policy trained on
  the released 61-number task would not. The bimanual task keeps the released 96.
* **Side pick is the upper-body Pick** (fixed base), not the whole-body `Pick-Real`: same deploy base as the cube
  task, and legs stay with our own lower-body controller.
* **Cube range, assumptions.** The simulated hand is the G1's three-finger hand, not an Inspire. The released top
  grasp closes across a 5 cm side; the open simulated hand measures 12.4 cm between the thumb-tip link and index-tip
  link origins. 4 cm is 80 % of the released width; 7 cm is an assumed limit for an Inspire RH56 thumb-to-finger
  grasp and was not measured on the hand. The table and reference grasp height stay as released, so the policy has to
  reach 1 to 4 cm lower than for the released 8 cm box.

## 5. Run, watch, stop

On the host, with `DC_TRAIN_ROOT` set (`L=$DC_TRAIN_ROOT/repo/scripts/training/dreamcontrol`):

```bash
nvidia-smi                                  # pick an idle GPU; launch.sh refuses a busy or reserved one
DC_RESERVED_GPUS="0 1" $L/launch.sh <run> <gpu> <task id>        # training, released hyper-parameters
$L/status.sh                                # iteration, mean reward, lift term, speed, elapsed, remaining
$L/stop.sh <run>                            # stops that job's process group only
DC_SCRIPT=ah_eval.py $L/launch.sh <run> <gpu> <task id> --num_envs 1000 \
  --checkpoint logs/rsl_rl/g1/<run dir>/model_<n>.pt --export-dir <dir>   # success rate + deployable policy.pt
```

Logs: `logs/<run>.log` (ends with `[dc-train] EXIT_CODE=<n>`), `.pid`, `.meta` under `DC_TRAIN_ROOT`; checkpoints in
`DreamControl/Training/logs/rsl_rl/g1/<time>-<task>-a/`. The `lift` column of `status.sh` is the logged
`Episode_Reward/object_above_threshold*`: 0.1 x the fraction of the episode with the object lifted and the hand
closed. It is the only success signal in the training log; the success count needs `ah_eval.py`.

## 6. Not verified

* No run had finished when this was written; no trained checkpoint of the new tasks has been evaluated.
* Shipped policies were not evaluated on the new tasks, and nothing was deployed (MuJoCo or robot).
* One evaluation job hung during Isaac Sim start-up (it was one of three started within a second of each other); the
  same command passed when started alone. Start jobs a minute apart and check `status.sh` for a first iteration.
* The speed difference between 3.8 s and 4.7 s per iteration was not separated into CPU limit and host load.
* `scripts/training/dreamcontrol/` has no automated tests; ruff and shellcheck were not run on it.
