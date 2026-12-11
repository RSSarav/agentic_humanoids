# taskloop/motion — track M: live DreamControl, own IK, export checks, approval-then-SONIC streaming, monitors

Implements three Protocols of `taskloop/interfaces.py`:

| Protocol | Class | What it does |
|---|---|---|
| `MotionGenerator` | `generator.DreamControlGenerator` | `feasibility` (R7) before anything is generated; `generate`: every motion LIVE by DreamControl through API-1 (reach / place with a target, explore moves, postures, walks, any text); `ik_correct` (R4 HERO): arm-only IK at the Inspire palm point inside the HERO window |
| `Executor` | `executor.SonicExecutor` | refusals without a card (failed export checks, changed folder, wrong start pose) -> approval card ALWAYS asked (`moves_robot=True`, `always=True`) -> controller in walk mode -> verified copy -> `stream_motion.py --manager` (or `sonic_planner.py walk`) -> monitors -> soft stop on a breach |
| `Monitor` | `monitor.SonicMonitor` | R8: IMU tilt, unexpected Inspire force, joint tracking vs the exported reference, over the run's `StateReader` |

`export.PoseTracker` is shared by the generator and the executor: it is the pose the controller HOLDS (the last
streamed frame; the controller's standing pose after Init, a soft stop or a planner walk). Every motion starts there.

## Data flow

```
DCMotionSpec ─► feasibility (R7: stance band C1, API-1 workspace gate on the aim point, static palm IK, explore / walk caps)
   ─► request.plan_request: skill (skills.reach[grasp] | place | free_motion), palm goal = target + HERO shift - approach x standoff,
      DreamControl aim = palm goal - approach x (Inspire palm_x - rubber tip_x), end_effector <hand>_rubber_hand, options.prompt = text
   ─► backends: API-1 job service (local trajgen server on this GPU, started if absent and >= min_free_gpu_gb free | ssh tunnel to
      an idle remote GPU) ─► CanonicalMotion .npz
   ─► whole-body clips: measured displacement / turn / drop vs the request, else next seed (R12; whole_body.max_seed_tries)
   ─► export: slow-down 2x, 50 Hz, min-jerk lead-in from the held pose (feet planted), clip, hold the last frame
      ─► real.export.sonic_arrays + safety_check (joint limits, speed, standing or whole-body limits, balance with the Inspire
         wrist mass) ─► runs/taskloop/motions/<id>/{reference/<id>/*.csv, motion.npz, reference_q.npz, meta.json}
   ─► GeneratedMotion(checks)
SonicExecutor.approve_and_stream ─► [refuse: checks / digest / start pose] ─► ApprovalGate.ask_async(moves_robot=True, always=True)
   ─► pgrep + walk mode ─► copy (tar.gz, base64 chunks over RobotLink, sha256 per file) to <AH_ROBOT_DEPLOY_DIR>/reference/ah_taskloop/<id>
   ─► python3 $AH_ROBOT_DIR/ah_tools/stream_motion.py <dir> --port <AH_ROBOT_ZMQ_PORT> --manager
   ─► SonicMonitor.poll at monitors.poll_hz until the end ─► breach: Ctrl-C into the controller's tmux (soft stop), held pose reset
   ─► completed: the tracker holds the last frame
```

## Decisions and why

- **API-1 job service, not a subprocess per motion**: the server keeps OmniControl and the JAX retargeter warm, so a
  request costs one generation. Local (default) = `.envs/trajgen` on this computer's GPU, started by
  `backends.LocalServer` only when `nvidia-smi` shows `generation.min_free_gpu_gb` free (the laptop GPU is shared with
  the UI's perception) and stopped by it again; ssh = `backends.SshServer`: an `ssh -L` tunnel and, if nothing answers,
  a server on an idle GPU (`api1.ssh_gpu_max_used_mb`, `api1.ssh_gpu_max_util_pct`).
- **Inspire palm point**: DreamControl's reach skills aim the rubber-hand origin (0.0415 m along the wrist x); the
  Inspire palm centre is at 0.1611 m. The aim is moved back along the approach by the difference, so the PALM stops
  `standoff_m` before the object. The IK correction and the R7 IK use the palm point directly (`palm_centre_m`).
- **Hold at the end, start at the held pose**: streamed motions do not wrap; a reach must leave the hand at the object
  for the grasp. So the export replaces the old press's lead-in / blend-back with a lead-in from the held pose and a
  final hold, and the executor refuses a motion that does not start at the held pose (a jump).
- **Own IK** = `motiongen.ik.arm_chain.ArmChain.ik_position` (numpy damped least squares on the SONIC MJCF chain;
  the arm IK under motiongen's target correction) with the Inspire palm tip; runs in-process in either env, no GPU.
  Note: it is not PyRoki (PyRoki/JAX is DreamControl's retargeter inside API-1).
- **Walks**: `walk.backend: dreamcontrol` (default, user decision: generated live) or `planner`
  (`orchestrator.walk.plan_walk` -> `sonic_planner.py walk`, closed loop on leg odometry; cannot turn).
- **Explore moves on the SONIC planner** (defaults `walk.explore_translate / explore_turn / explore_posture: planner`;
  `dreamcontrol` generates them as clips instead):
  - steps (back / forward / sidestep): the planner walk (`explore_step_walk`), whatever `walk.backend` says;
  - turns: `sonic_planner.py` plan `kind: turn` (`explore_planner_plan`): IDLE, the facing jumps in steps of at most
    30 deg (as SONIC's keyboard does), each held until the IMU yaw is still; one correction above 6 deg (`walk.turn`);
  - look lower: plan `kind: posture` = SONIC's squat mode (`IDEL_SQUAT`) at 0.789 m minus the drop (never below
    0.5 m), kept by a detached `sonic_planner.py hold` process on the robot (the zmq manager returns to IDLE 1 s after
    the last planner message; the holder stops itself after `walk.squat.hold_max_s`); stand tall = IDLE again;
  - the robot keeps its facing in `ah_tools/planner_state.json` (reset by `start`): every later walk / idle rotates its
    directions by it; every command (soft stop `idle` included) stops a holder before taking the port, and a streamed
    motion first runs `sonic_planner.py release` (stand up; no-op without a squat).

Measured in the MuJoCo sim2sim probe (`scripts/real/sim_planner_probe.sh`, same deploy binary and planner model as
the robot, closed loop on the sim's rt/lowstate; 2026-12-11, one run): turns asked +30 / -60 / +90 / -90 / +45 deg
came out +34.1 / -65.6 / +90.9 / -92.7 / +45.4 deg (sim ground truth), each with one correction (the first facing step
stops 10-16 deg short) and no fall; a 0.3 m walk after them went along the new heading (0.42 m forward, 0.008 m
sideways; the walk's usual overshoot); squat to 0.60 m held the pelvis at 0.622 m (leg FK said 0.588 m) for 8 s and
release stood it back to 0.787 m. An earlier controller that ramped the facing continuously (a replan every message)
made the robot fall in 4 of 5 turns: keep the discrete steps. Not yet checked on the robot.
- **Soft stop on a breach**: `stream.stop_on_breach: ctrl_c` (spec: the controller's Ctrl-C path: hold, ramp to
  damping, exit; Init again) or `planner_idle` (back to planner standing, the robot stays powered).
- **Copy over the run's RobotLink** (no scp, no second ssh connection): gzip tar, base64 chunks below the 128 KB
  argument limit, sha256 per file checked on the robot.

## Research patterns (harness report `internal/reports/Reliable humanoid agent harness.md`)

| | Pattern | Here |
|---|---|---|
| R4 | HERO error estimation, goal shift `-1.6 x error` | `ik.ik_correction_motion`, `DreamControlGenerator.ik_correct` (window `hero.pass_m`..`hero.ik_max_m`; above: refused with "regenerate") |
| R7 | Text2Motion / AutoTAMP pre-execution feasibility | `feasibility.check_feasibility` |
| R8 | DoReMi / Code-as-Monitor runtime monitors | `monitor.SonicMonitor`, `monitor.evaluate_sample`, executor poll loop + soft stop |
| R11 | cheapest correct sensor decides | monitors use IMU / Inspire force / joint encoders, never images |
| R12 | retry must change something | whole-body clips re-sampled with a new seed; `ik_correct` sets `attempt_of` and a new goal shift |

## Files

| file | purpose |
|---|---|
| `config.py` + `configs/taskloop_motion.yaml` | `MotionTrackConfig` (api1, skills, reach, texts, whole_body, walk, export, ik, feasibility, stream, monitors, warmup) |
| `request.py` | `plan_request` (spec -> MotionRequest, palm goal, aim), `explore_spec`, `walk_spec`, `expected_displacement` |
| `backends.py` | `ServiceBackend` (+ `LocalServer`, `SshServer`), `InprocBackend`, `make_backend`, nvidia-smi parsing |
| `export.py` | `PoseTracker`, `with_lead_in`, `export_motion` (arrays, hard checks, reference folder, meta), `write_builtin` |
| `ik.py` | `ik_correction_motion`, `static_palm_ik`, `palm_point_pelvis` |
| `feasibility.py` | `check_feasibility` (R7) |
| `generator.py` | `DreamControlGenerator`, `clip_displacement` |
| `transport.py` | `RobotTransport`: copy / controller check / stream / planner walk / soft stop over `RobotLink` |
| `monitor.py` | `SonicMonitor`, `evaluate_sample` |
| `executor.py` | `SonicExecutor`, `card_details` |
| `warm.py` | `warm_generation`: Init's `generation` check (`real.init_check`): API-1 up (started on the local GPU if needed) and one throwaway reach submitted, not awaited, once per server process, so the one-time JAX compile is done before the first task (`warmup` in `configs/taskloop_motion.yaml`) |

Entry point: `scripts/taskloop/gen_motion.py` generates and exports one motion (no robot).

## Wiring (for the loop track)

```python
from agentic_humanoids.taskloop.motion import DreamControlGenerator, SonicExecutor, SonicMonitor, PoseTracker
tracker = PoseTracker.controller_default()             # after Init: the controller stands at its default pose
gen = DreamControlGenerator(cfg, tracker=tracker)      # generation.host local (default) or ssh
ex = SonicExecutor(link, gate, tracker=tracker)        # the run's RobotLink + ApprovalGate
mon = SonicMonitor(state_reader, cfg)                  # the robot-I/O track's StateReader (LowstateReader)
f = await gen.feasibility(spec, state)                 # R7 first
m = await gen.generate(spec)
r = await ex.approve_and_stream(m, "reach the bottle", {"expect_contact": False}, monitor=mon)
```

## Measured (Legion laptop, RTX 5060 8 GB, local API-1 server, 2026-12-10; no robot)

- Server start: models loaded in 25.8 s (first run also downloaded CLIP, 354 MB, to `~/.cache/clip`); GPU use while
  generating about 0.8 GB on top of the UI's.
- Reach "the bottle at (0.35, -0.15, 0.85) robot_base, right hand, power grasp, standoff 0.06 m"
  (`pick_side_table` stand, K = 4): first request 137.5 s end to end including the server start (API-1 run 109.8 s:
  sample 15.5, retarget 86.4 = JAX compile, IK 7.5); with the server warm 41.0 s. Export checks passed: peak joint
  speed 1.48 / 3.0 rad/s, 0 joint-limit violations, legs and pelvis still, CoM support margin 0.064 m with the hand
  mass; 1204 frames (24.1 s at 50 Hz, slowed 2x). Palm goal (0.29, -0.15, 0.85), DreamControl aim (0.17, -0.15, 0.85).
- Known problems found live: (1) `look_lower` through `free_motion` ("bends the knees ... holds still", two prompts,
  3 + 1 seeds x K = 4): every candidate rejected by API-1 validation `PENETRATION`, so no look-lower posture can be
  generated yet; (2) `turn 30 deg` through `free_motion`: clips SUCCEED but turn only 2-4 deg (3 seeds), so the
  whole-body check refuses them (as designed: never streamed). Both need prompt / generator work in motiongen
  before DreamControl explore turns and look-lower work; that is why `walk.explore_turn / explore_posture` default to `planner`.

## How to test

```bash
PYTHONPATH=src .envs/sonic/bin/python -m pytest -q tests/unit/test_taskloop_motion.py --doctest-modules src/agentic_humanoids/taskloop/motion
```
CPU only: API-1 runs in-process with `FakeGenerator`; the executor runs against a fake robot (a stand-in `ssh` that
runs commands locally, fake `pgrep` / `ps` / `tmux` / `stream_motion.py`).

## Extending this module

- A new motion kind / skill: map it in `skills` of `configs/taskloop_motion.yaml` (the API-1 skill must be generatable).
- A new monitor: add a check to `monitor.evaluate_sample` with its threshold in `configs/taskloop.yaml` `monitors`.
- A new transport (another controller input): a method of `transport.RobotTransport`, called from `SonicExecutor._play`.
