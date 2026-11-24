# orchestrator: closed-loop re-grounding, API-2 and API-3

> Interface as of this snapshot. This module is still being extended; the docstrings carry runnable examples.

`src/agentic_humanoids/orchestrator/`. **Env:** `.envs/sonic`. The simulator runtime (`isaac_runtime.py`) needs
one GPU. Planning, IK, the state machine, the fakes and the tests are CPU/numpy.

## Purpose

SONIC (mode 0) reads no root position, so an open-loop reference drifts in the world. In the first open-loop sim,
**1 of 6** buttons were pressed, and every miss was root drift (world hand error 55-694 mm vs 12-37 mm
pelvis-relative, measured). The orchestrator closes the loop **outside** SONIC: it measures where the robot
actually is and re-plans the reach there. It also implements API-2 (`execute_skill`) and API-3
(`execute_instruction`).

## How it works (one press request)

1. **Validate and resolve:** registry alias -> skill id; target frame -> world button face; the press direction is
   `-approach_normal` (else the robot heading).
2. **Workspace check:** classify the target with the reachable set (`motiongen.ik`). Outside it, return
   `TARGET_UNREACHABLE` with `reason: out_of_workspace` before anything moves (reported separately, never counted
   as a failure).
3. **Approach** (walk-up skill only): pick a DreamControl walk-up clip prefix that matches the needed
   displacement, execute it, re-measure, and repeat up to 4 times until the button is at the standoff. The arms
   follow the clip only until it starts raising an arm, then blend to the standing arm pose and stay there
   (`approach.arm_pose: walking`; `reach_freeze` = the earlier freeze at the stop frame, which could hold a
   half-raised arm through the standstill). If the reach plan later misses the 30 mm contact gate by at most 30 mm,
   the robot takes a short corrective step toward the standoff and re-plans, at most twice
   (`approach.corrective`); beyond that margin the request is still refused.
4. **Re-ground:** hold, measure the pelvis (`pose_source`: `gt` = simulator, `perception` = estimator, `nominal` =
   open loop), and express the contact point (button face + 15-20 mm penetration) in that frame. Take a
   stand-in-place press clip (`auto`: the DreamControl `Button_Press_real2` bank, nearest contact first; `api1`;
   `ik` = IK-only reference). If needed, escalate the reach: a 0.25 m IK radius, then 0.30 m, then API-1. A
   posture gate rejects plans whose IK moves an arm joint more than 1.7 rad.
5. **Press clip:** arm IK to a pre-press point 6 cm in front of the button, a 0.9 s hold, a straight IK stroke at
   0.15 m/s, a 0.3-0.5 s dwell, then retract. A predicted contact error above 30 mm gives `TARGET_UNREACHABLE`.
   Before the pre-press point the hand's front stays at least `press.clearance_m` (30 mm) behind the button's face
   plane (arm IK pulls violating frames back), so the stroke along the press normal is the only motion toward the cap.
6. **Execute:** hot-swap into `tracking.SonicTracker` (no reset), with `sim.ButtonDetector` in the loop. The
   default **C3+S2** adds an **arm servo** during the pre-press hold: every 0.3 s it compares the measured hand
   tip with the reference and re-solves the press so that command + SONIC's arm bias lands on the target. The
   reach's arms start at the measured arm joints and blend into the clip during its pre-reach hold
   (`execution.reach_arm_blend_s`, 1.0 s; 0 = off).
   After a walk, the reach starts with a **whole-body lead-in** (`execution.reach_leadin: whole_body`): the hold after
   a walk keeps the walk clip's last pelvis pitch, while the reach clip is upright, and SONIC follows pelvis
   orientation but not position, so the pelvis used to swing 15-40 mm along the press axis after the reach was
   planned. Now a pre-pose segment blends every joint and the pelvis height and tilt from the measured state to the
   reach clip's first frame (1.0 s) and holds it (1.0 s); then the pelvis is measured again and the same clip is
   re-fitted there (`regrounding.late_reground`), so the approach to the pre-press point and the stroke use the
   post-lead-in pelvis. `execution.reach_leadin=arms regrounding.late_reground=false press.clearance_m=0
   approach.corrective.enabled=false` restores the previous behaviour.
7. **Result:** metrics, an error split (generation / tracking / drift), a run directory and an `ExecutionResult`.
   It never raises.

Conditions (`condition=` argument, `SkillRequest.options["condition"]`, or `--condition`; presets in
`configs/orchestrator.yaml: conditions`):

| condition | what it is |
|---|---|
| **C3+S2** (default) | re-ground on the simulator pelvis + arm IK + online arm servo |
| C3 | re-ground + arm IK, plan once (the pre-registered condition) |
| C1 / C1b | open loop, walk-up / stand-in-place |
| C2, C3+152 | drift warp of the remaining reference (no re-grounding / after re-grounding) |
| C3p, C3p+S2 | C3 / C3+S2 on perception's pelvis estimate |
| C4 | C3 without the IK post-pass |
| C5, C5+S2 | C3 with an IK-only reach reference instead of DreamControl |

API-3 is a state machine: OBSERVE -> PERCEIVE -> DECIDE (replayed agent) -> GROUND -> VALIDATE -> EXECUTE_SKILL ->
VERIFY -> (GROUND for the next plan step) -> DONE. Any state can end in ABORTED (cancel, fall), ERROR (timeout,
system error) or NEEDS_CLARIFICATION. It has per-state timeouts and the retry policy.

## Public interface

Signatures, fields and examples are in [apis.md](../apis.md#api-2-execute_skill). In short:

```python
from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime, execute_skill          # API-2
from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime, execute_instruction  # API-3
orch = OrchestratorRuntime.from_config(tracker_overrides={"gpu": 0})   # or orchestrator.fakes.make_fake_runtime() on CPU
res = execute_skill(req, orch, condition="C3")                         # ExecutionResult
task = execute_instruction("Press the elevator button", None, InstructionRuntime.from_orchestrator(orch), {"case_id": "direct_001"})
```

CLI (`scripts/orchestrator/ah.sh` = `python -m agentic_humanoids.orchestrator.cli`): `run-skill --skill S --target
X Y Z [--frame robot_base] [--condition C] [--open-loop] [--dry-run] [--out DIR] [--gpu N] [--set a.b=v]` and
`run-instruction "TEXT" [--case-id ID] [--button X Y Z] [--condition C]`. It prints exactly one JSON line. Exit
codes: 0 SUCCEEDED, 1 TASK_FAILED, 2 validation, 3 ERROR, 4 ABORTED, 5 NEEDS_CLARIFICATION, 6 unavailable.

Run directory: `result.json`, `plan.json`, `approach.json`, `motion_reach.npz`, `telemetry.npz`; for API-3 also
`scene_graph.json`, `observation.npz`, `state_log.jsonl`, `llm_transcript.jsonl` (redacted); and
`manifest.json` (git SHA, submodule SHAs, config hash, seeds), which is written last.
`reporting.load_run(dir)` reads it back.

## Configs read

`configs/orchestrator.yaml` (condition presets, approach, re-grounding, press clip, servo, drift warp, `banks`,
`api1` source, `state_timeouts_s`, CLI ranges, `tracker_overrides`), `configs/orchestrator_retry.yaml` (retry
policy, `benchmark_mode`), and through the tracker `configs/tracking.yaml` and `configs/scenes/button.yaml`.
Banks: `runs/orchestrator/bank/press_stand` (built by `scripts/orchestrator/build_press_bank.py`) and
`runs/import_dc/Button_Press` (adapter import), see
[getting_started](../getting_started.md#3-local-data-some-modules-read-built-from-the-submodules).

## Tests and runs

```bash
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest tests/unit/test_orchestrator_*.py \
  --doctest-modules src/agentic_humanoids/orchestrator -q -p no:cacheprovider          # CPU, 1-2 min
OMP_NUM_THREADS=4 services/motiongen_server/run_gpu.sh <gpu> logs/orch_test_sim.log .envs/sonic/bin/python -m pytest \
  tests/sim/test_orchestrator_sim.py -m sim -q -p no:cacheprovider                    # Isaac + SONIC
```

Experiment scripts: `scripts/orchestrator/run_m2e_m3d.sh` (re-grounding grids, hold check, drift warp),
`run_nl_button.py` (API-3 benchmark), `summarize_runs.py`, `render_press_clip.py`. Always cap BLAS threads
(`OMP_NUM_THREADS`).

## Limitations

* Right-arm presses only (`allow_left_mirror: false`). Buttons to the left are put on the right by the approach.
* The approach reuses DreamControl walk-up clips, which only walk forward. A button far to the side (about 0.4 m
  lateral after the first walk) is not recovered.
* Above about 1.25 m the press is marginal: SONIC's raised-arm tracking error is 110-220 mm, and the servo removes
  most but not all of it (stand z 1.30 pressed, z 1.33 missed; measured).
* The default clip source is the shipped stand-in-place bank plus IK, because live API-1 generation takes minutes
  per request. `provenance.extra.motion_source` records the source of each run.
* Measured success rates use n = 10-18 per arm, below the protocol's n >= 50 for task claims. See
  [results.md](../results.md).
* After the whole-body lead-in, 3 of 20 walk-up strokes ended shallow (< 5 mm cap travel) because the pelvis drifted
  7-19 mm away from the wall during the reach; those presses activated only after the planned stroke. A corrective
  step from a short walk-clip stop moves about 5 cm and can be undone when the pelvis straightens.
* The fake runtime is a kinematic model for control-flow tests, not a physics claim.
