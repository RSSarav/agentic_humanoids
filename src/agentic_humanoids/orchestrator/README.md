# orchestrator: closed-loop re-grounding, API-2 `execute_skill`, API-3 `execute_instruction`

Issues: 139 (closed-loop re-grounding), 152 (drift warp), 140 (approach), 060.2 (API-2), 077 (CLI), 078 (state machine),
079 (retry policy), 080 (run reporting), 081 (NL button press, API-3). Env: **sonic** (`.envs/sonic`, py3.11); the
simulator part needs one GPU; everything else (planning, IK, fakes, state machine, tests) is CPU/numpy.

## Why it exists
SONIC (mode 0) reads no root position, so an open-loop reference drifts in the world: the first open-loop sim pressed
**1 of 6** buttons, and every miss was root drift (world hand error 55-694 mm vs 12-37 mm pelvis-relative).
The orchestrator closes the loop *outside* SONIC: it measures where the robot actually is and re-plans the reach there.

## How it works (one `press_button` request)
1. **Validate + resolve** (`execute_skill.validate_request`, `resolve_target`): registry alias -> skill id; target frame
   (`world` | `robot_base` | `pelvis`) -> world button face; press direction = `-approach_normal` (else the robot heading).
2. **Workspace (037)**: the target is classified with the 037 reachable set (`button_reachability`, from the request
   stance; walk-up: from the standoff stance). Outside it -> `TARGET_UNREACHABLE` with `reason: out_of_workspace`
   before anything moves (reported separately, never a failure). `provenance.extra.workspace` records the verdict.
3. **Approach** (140, `approach.py`, walk-up skill only): measure the pelvis -> button in the `robot_base` frame -> if
   outside the reach box, pick a DreamControl walk-up clip (bank `runs/import_dc/Button_Press`) and a *double-support*
   stop frame whose pelvis displacement matches the need (divided by the measured walk gain, floored at
   `approach.gain_min` 0.67: at most 1.5x the need), keep the arms at a walking/standing pose (below), blend the legs
   to standing, execute (the tracker re-anchors it on the measured pose), repeat up to `approach.max_iterations` (4). A walk whose best clip matches the
   need worse than `max_match_cost_m` (0.45 m: backward / sideways needs; the bank only walks forward) is skipped.
   Standoff = button at (0.45, -0.20) m (SONIC stops 5-15 cm short of the aim). Optional `aim_short_m` (off) shortens
   later walks but never cancels a needed one.
   **Approach arm pose** (`approach.arm_pose`, default `walking`): DreamControl walk-up clips start raising the pressing
   arm inside their labelled `approach` phase (86_n: onset frame 24, the `reach` label only at 79). The arms follow the
   clip until the arm-raise onset (`motion_ops.arm_raise_onset`: a wrist rises `arm_rise_m` 5 cm above its frame-0
   height; the onset is the local minimum before that), then blend over `arm_blend_s` (0.5 s) to the clip's frame-0
   standing arm pose, which is every reach clip's frame 0, and stay there through settle and generation. (5_n, 25_n,
   76_n raise both wrists 12-37 cm from the start of the walk: onset frame 10, so those walks run with standing arms.)
   `reach_freeze` = the pre-fix behaviour (arms frozen at the stop frame: with 86_n stopped at 36 the right wrist was held
   +0.156 m above the pelvis for ~6 s, and the reach lead-in then dropped it 0.19 m and the pelvis lurched 30 mm along
   the press axis, see the demo run 20261123T193008Z).
   **Corrective step** (`approach.corrective`, default on): a reach plan that misses the 30 mm contact gate by at most
   `margin_m` (30 mm; bp_12: 32.4 mm after the first walk overshot) is not refused: the robot takes a short step toward
   the standoff (`plan_approach(force=True)`: walks even inside the reach box, the walk-clip stop may be any
   double-support frame, i.e. the clip's first steps (`min_frac: 0`), command clipped to `max_step_m` 0.25 m), stands
   `settle_s`, and re-plans; at most `max_retries` (2) steps. Beyond the margin, after the retries, for the stand skill
   or open loop it is still `TARGET_UNREACHABLE`. Policy = `approach.corrective_step_decision` (`provenance.extra.
   corrective_decision` / `corrective_steps`, metric `corrective_steps`). `enabled: false` = refuse as before.
4. **Re-ground** (139, `regrounding.py`): hold while "generation" runs, measure the pelvis (`pose_source`: `gt` = sim
   state, `perception` = injected estimator, `nominal` = open loop), express the commanded contact point (button face +
   15-20 mm penetration) in that frame (`plan_frame: yaw_only`, SONIC keeps the clip's pelvis upright), take a
   stand-in-place press clip (`regrounding.motion_source`: `auto` = the DreamControl `Button_Press_real2` bank, nearest
   contact first; `api1`; `ik` = the IK-only reference of issue 147, condition C5). **Reach escalation** (`reach:`;
   `auto` only): when every bank candidate needs more than the 25 cm IK radius (or fails the posture gate), retry with
   the 0.30 m radius that passed G2A, then API-1 (`api1:` block; default in-process library, `bank_only` = the 135
   bank over the 037 reachable set; `transport: http` + `mode: live` = on-demand diffusion, best-of-K). Every step is
   in `provenance.extra.escalation`. **Posture gate**: a plan whose IK moves an arm joint more than 1.7 rad is
   rejected (`contorted_ik`).
5. **Press clip** (`press_clip.py`): DreamControl's `grab_idx` is not where the fingers are deepest (they are 4-6 cm
   further forward ~17 frames earlier and jam on the wall), so the press frame = deepest hand front along the press
   direction. Target-correcting arm IK (issue 130 `motiongen.ik.correct_motion`, tip = hand contact patch from the
   Dex3 collision mesh) moves that frame to a **pre-press point** 6 cm in front of the button; a hold (0.9 s) lets
   SONIC's arm settle; a straight IK **stroke** along the press direction (0.15 m/s) goes to the target; dwell
   0.3-0.5 s; retract. **Gate**: predicted contact error (FK at the measured pelvis) > 30 mm -> `TARGET_UNREACHABLE`.
   **Clearance** (`press.clearance_m`, default 0.03 m; 0 = off; `clearance.py`): on the way to the pre-press point the
   hand's front-most collision vertex stays >= 30 mm behind the button face plane (capped at the pre-press point's own
   clearance, ~38 mm); violating frames are pulled back along the press normal with per-frame arm IK (cosine envelope),
   so the stroke is the only motion toward the cap and it runs along the normal (`ik.clearance` in `plan.json`, with
   `stroke_lateral_max_m`). Planned paths measured so far keep 38-44 mm (walk-up and a 48-target stand grid), so it is
   a guard; a path that cannot be fixed rejects the candidate (`reason: clearance`).
6. **Execute** (`isaac_runtime.py`): hot-swap into `tracking.SonicTracker` (no reset; public tracker API:
   `body_poses()`, `isaac_scene`, `origin`), step at 50 Hz with the `sim.ButtonDetector` in the loop (cap travel >= 5 mm
   for 3 steps by a hand link). **Default = C3+S2** (user decision): the plan plus the online arm servo. The
   pre-registered C3 (plan executed once) is `condition="C3"` / `servo.enabled=false`.
   **Reach arm lead-in** (`execution.reach_arm_blend_s`, default 1.0 s; 0 = pre-fix): the reach's arms start at the
   last *measured* arm joints and the offset decays with a cosine into the clip within its pre-reach hold
   (`motion_ops.blend_arms_from`; never past the `reach` phase start; `provenance.extra.reach_arm_lead_in`), instead of
   relying on the tracker's 0.5 s lead-in alone. Pre-fix behaviour in full = `approach.arm_pose=reach_freeze` +
   `execution.reach_arm_blend_s=0`.
   **Whole-body reach lead-in + late re-grounding** (reach lead-in fix, `internal/results/phase2_M2E_reach_leadin_fix.md`;
   `execution.reach_leadin: whole_body`, default, closed loop, after an approach / corrective walk):
   *cause*: the hold after a walk keeps the walk clip's stop-frame **pelvis pitch** (86_n@36 -3.2 deg, 25_n@70 -1.6,
   76_n@65 +8.5), the reach clip is upright (0.0 deg), and SONIC tracks pelvis orientation (anchor orientation is a g1
   encoder input) but not root xy, so when the reach lead-in commands the pitch change the body rotates over the planted
   feet and the pelvis moves 10-13 mm per commanded degree along the press axis (13 runs: r = 0.91; legs, height and
   pelvis-over-feet offset predict it worse) *after* the plan was made. *Fix*: (1) a pre-pose segment `reach_leadin`
   (`motion_ops.body_leadin_motion` = `adapter.blend.blend_from_state`: every joint + pelvis height/tilt from the measured
   state to the reach clip's frame 0 over `reach_body_blend_s` 1.0 s, then `reach_leadin_settle_s` 1.0 s holding it, no
   tracker lead-in); (2) late re-grounding (`regrounding.late_reground: true`): re-measure the pelvis and re-fit the *same*
   clip there (`regrounding.refit_plan` / `ReGrounder.replan`; full plan if the re-fit fails; no new API-1 request), so
   the approach to the pre-press point and the stroke use the post-lead-in pelvis (the servo then works from that plan);
   (3) hand-over: when the re-fitted clip's frame 0 equals the pre-pose's last frame (same clip: so far always), the reach
   continues that reference with no tracker lead-in and no blend (`reach_arm_lead_in.mode: reference_continuous`,
   segment `n_lead_in` 0); restarting it from the *measured* state (first fix run) re-commanded SONIC's ~1 deg standing
   pitch error and swung the pelvis ~15 mm after the re-plan. Otherwise the reach starts at the measured state for all
   joints + pelvis tilt/height (`motion_ops.blend_body_from` over `reach_arm_blend_s`). Option `approach.stand_tilt`
   (default false): straighten the pelvis already in the post-walk hold (`truncate_for_approach(stand_tilt=True)`);
   measured (21 runs), it moves the lurch into the approach, but the approach's walk sequence changes: more stops at the
   far edge of the reach box (contact point > 0.57 m ahead: 5/21 vs 2/21), one too close (0.31 m), 19/21 success with
   1 refusal and a miss at the demo target, so it stays off. `provenance.extra`: `reach_leadin` (mode that ran), `reach_body_leadin` (segment, pelvis
   displacement along the press axis, end speed), `late_reground` (pelvis shift since the first plan, predicted errors,
   `refit_ok`); `plan_initial.json` = the first plan. `reach_leadin_after: always` also applies it without a walk
   (stand skill: SONIC's standing pose is upright, no pitch step). Previous default (arm fix only):
   `execution.reach_leadin=arms regrounding.late_reground=false press.clearance_m=0 approach.corrective.enabled=false`.
   Online corrections (`drift_warp.py`, at most one per run):
   **arm servo** (`servo.enabled`, condition **C3+S2**, the API default; the S2 closed-loop-arm variant): during the
   pre-press hold, every 0.3 s compare the hand tip from the *measured* joints with the reference tip and re-measure
   the pelvis; re-solve the press block so that `command + SONIC's arm bias` lands on the target.
   **Drift warp** (152, `drift_warp.enabled=true`, condition **C2**): the reach is planned once at the request pose (no
   re-grounding, no approach loop) and the remaining arm frames (`arm_reik`) or the reference heading (`heading`) are
   re-solved every 0.5 s from the measured pelvis; `drift_warp.regrounding=true` gives C3+152. Enabling the warp turns
   the servo off (recorded in `provenance.extra.notes`).
7. **Result**: metrics + error decomposition (`metrics.py` / `execute_skill`): **generation** = predicted contact error
   of the plan (kinematic), **tracking** = `tracking_err_mm` (hand tip from the measured joints vs from the reference
   joints at contact, pelvis frame: SONIC's joint tracking only), **drift** = pelvis at contact vs the pelvis the plan
   assumed; `provenance.extra.error_split_mm`. Run directory (`reporting.py`), `ExecutionResult` (never raises).

Conditions (H1 labels, `provenance.extra.condition`, `config.condition_label`). Select by name with
`execute_skill(..., condition="C3")`, `SkillRequest.options["condition"]`, the config's `condition:` field or the CLI's
`--condition`; the presets (`conditions:` in `configs/orchestrator.yaml`) set every switch they depend on, and a name
whose effective label differs (e.g. `C1` on the stand skill) is `INVALID_REQUEST` (`condition_mismatch`).

| condition | switches | what it is |
|---|---|---|
| **C3+S2** | **default** (`servo.enabled: true`) | re-ground on the simulator pelvis + arm IK + online arm servo during the pre-press hold |
| C3 | `servo.enabled=false` | pre-registered 139 condition: re-ground + arm IK, plan once (approach loop for walk-up) |
| C1 / C1b | `closed_loop=False` | open loop, walk-up / stand-in-place (one approach from the request pose, nominal pelvis) |
| C2 | `drift_warp.enabled=true` | open-loop plan + drift warp 152 (no re-grounding) |
| C3+152 | `drift_warp.enabled=true drift_warp.regrounding=true` | re-ground, then the drift warp |
| C3p / C3p+S2 | `regrounding.pose_source=perception` + `OrchestratorRuntime.perception_pose` | C3 / C3+S2 on perception's pelvis estimate (`live_perception.make_c3p_runtime`) |
| C4 | `regrounding.ik_postpass=false` (preset also relaxes the 30 mm gate) | C3 without the IK post-pass |
| C5 / C5+S2 | `regrounding.motion_source=ik` | C3 with the IK-only reach reference (issue 147, E3 arm G) instead of DreamControl |

Experiment switches (`SkillRequest.options`): `condition`; `motion_source` (`auto`/`fresh`, `bank`, `api1`/`cache`,
`ik`); `candidate_index` (E2: plan + execute exactly candidate i of `num_candidates`; metrics `candidate_index`,
`cand_feasible`, `score_s1` (API-1's 131 score, None for bank clips), `score_s2` (-pre-IK contact error, m; higher =
better)); `eval_target_robot_base` + `target_noise` `{sigma_m, axis: iso|x|y|z|depth, seed}` (E4: the robot plans for
the noisy target, the button sits at the true one, `ee_err_true_mm_at_contact` is measured against it);
`target_source: perception` (planned target from `OrchestratorRuntime.target_perceiver`).

API-3 (`execute_instruction.py` + `state_machine.py`): OBSERVE -> PERCEIVE (gt perceiver or any backend) -> DECIDE
(**replayed** agent, pre-built tool calls) -> GROUND (scene graph -> numeric target) -> VALIDATE -> EXECUTE_SKILL (API-2)
-> VERIFY -> DONE, with per-state timeouts, cancellation, the 079 retry policy and a logged timeline.

```mermaid
stateDiagram-v2
    [*] --> OBSERVE
    OBSERVE --> PERCEIVE
    PERCEIVE --> DECIDE
    DECIDE --> GROUND
    DECIDE --> NEEDS_CLARIFICATION
    GROUND --> VALIDATE
    VALIDATE --> EXECUTE_SKILL
    EXECUTE_SKILL --> VERIFY
    VERIFY --> GROUND: more plan steps
    VERIFY --> DONE
    OBSERVE --> ABORTED
    OBSERVE --> ERROR
    note right of ERROR: every non-terminal state -> ABORTED (cancel / fall) or ERROR (timeout / system error)
```

## Public interface
```python
from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime, execute_skill          # API-2
from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime, execute_instruction  # API-3
from agentic_humanoids.schemas import SkillRequest

orch = OrchestratorRuntime.from_config(tracker_overrides={"gpu": 4})        # Isaac + SONIC + button wall (~40 s)
orch.sim.reset(seed=0); orch.sim.hold(1.0)
res = execute_skill(SkillRequest(skill_id="press_button", target={"position": [1.6, 0.1, 1.0], "frame": "robot_base",
                    "frame_pose_world": {"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}}, slow_down_factor=1.0, seed=42), orch)
res.status.value, res.metrics["success"], res.provenance.extra["condition"]             # e.g. ('SUCCEEDED', True, 'C3+S2')
execute_skill(req, orch, condition="C3")                                                   # the pre-registered C3

rt = InstructionRuntime.from_orchestrator(orch)
task = execute_instruction("Press the elevator button", None, rt, {"case_id": "direct_001"})
task.status.value, [d.skill_id for d in task.decisions]                                   # ('SUCCEEDED', ['press_button'])
```
`ExecutionResult.metrics`: `success, mpjpe_l_mm, mpjpe_g_mm, ee_err_world_mm_at_contact, ee_err_pelvis_mm,
min_ee_target_dist_mm, fell, duration_s` (+ `tracking_err_mm, depth_err_mm, lateral_err_mm, drift_mm, predicted_error_mm,
pre_ik_error_mm, max_travel_mm, approach_iterations, warp_swaps, ee_err_true_mm_at_contact, depth_err_true_mm,
lateral_err_true_mm`; E2 runs: `candidate_index, num_candidates, cand_feasible, score_s1, score_s2`).
`ee_err_world_mm_at_contact` is measured against the PLANNED contact point (the request, after any injected noise);
`ee_err_true_mm_at_contact` against the TRUE one (equal without noise / perception). "At contact" = the step closest to the commanded
contact point within [planned contact, +dwell +`regrounding.contact_window_s` (0.3 s)] (SONIC lags ~0.1-0.15 s).
`ee_err_pelvis_mm` = hand vs the planned target in the measured pelvis frame (plan convention `yaw_only`); it includes
the servo's / warp's deliberate shift, so the tracking term is `tracking_err_mm`. `provenance.extra`: `condition`,
`condition_requested`, `online_correction` (what actually ran), `notes`, `generation_hold`, `gate_rejections`, `workspace`
(037 verdict), `escalation`, `candidate`, `target_noise`, `true_target`, `perceived_target`, `approach_final`
(stop-pose residual vs the intended standoff after the last walk, and whether the button was in reach), `reach_leadin`,
`reach_arm_lead_in`, `reach_body_leadin`, `late_reground`, `corrective_steps`, `corrective_decision` (reach lead-in fix).
Status: SUCCEEDED (detector success) | TASK_FAILED (executed, no press) | ABORTED (`ROBOT_FELL`) | ERROR (could not execute).

CLI (077): `python -m agentic_humanoids.orchestrator.cli run-skill --skill press_button --target 1.6 0.1 1.0 --out runs/...`
and `... run-instruction "Press the elevator button" --case-id direct_001`; exactly one JSON line on stdout (while the
simulator runs, fd 1 goes to `<out>/sim_stdout.log`: SONIC's motion library prints progress bars); exit codes
0 SUCCEEDED, 1 TASK_FAILED, 2 validation (no simulator started), 3 ERROR (incl. a simulator crash: `SIM_ERROR` line,
never a traceback on stdout), 4 ABORTED, 5 NEEDS_CLARIFICATION, 6 unavailable. Offline-check ranges: `cli` block of
`configs/orchestrator.yaml`.

## Run directory (080)
`result.json` (ExecutionResult/TaskResult), `plan.json`, `approach.json`, `motion_reach.npz` / `motion_approach<k>.npz`
(CanonicalMotion), `telemetry.npz` (per step: pelvis pose, q, tracker `q_ref`, hand press tips, wrist poses, cap
travel/force, detector flag), API-3: `scene_graph.json`, `observation.npz` (perceived objects as arrays; `rgb`/`depth`
when a live camera perceiver kept its frame; the `gt` tier has no sensor frame), `state_log.jsonl` (transitions and
retry events with their attempt index), `llm_transcript.jsonl` (redacted), `manifest.json` (git sha, submodule shas,
config hash of the effective config (API-3: orchestrator + retry + agent config), seeds, file list incl. telemetry;
written last). `reporting.load_run(dir)` reads it back. A run dir that cannot be created is recorded in
`provenance.extra.notes`; the APIs still return a result.

## Retry policy (079, `configs/orchestrator_retry.yaml`)
| code | action |
|---|---|
| GENERATION_FAILED, NO_FEASIBLE_CANDIDATE | regenerate with a new seed, 3 attempts |
| TIMEOUT | 1 retry | 
| SERVICE_UNAVAILABLE | backoff 1 s / 2 s, 3 attempts |
| PERCEPTION_FAILED | recapture once after a 0.5 s settle |
| AGENT_INVALID_OUTPUT | ask the agent again once |
| ROBOT_FELL, TRACKING_FAULT | abort (no retry: it would hide failures) |
| INVALID_REQUEST, UNKNOWN_SKILL, TARGET_UNREACHABLE, SIM_ERROR, INTERNAL | terminal |
| AMBIGUOUS_INSTRUCTION | NEEDS_CLARIFICATION |
`benchmark_mode: true` disables all retries; every retried error is kept in `TaskResult.errors` with `detail.attempt`,
and every retry is a `{"event": "retry", "attempt": k}` row in the state log. Per-state timeouts (078):
`state_timeouts_s` in `configs/orchestrator.yaml`, loaded by `InstructionRuntime.from_orchestrator`.

## Files
| file | purpose |
|---|---|
| `config.py` | `OrchestratorConfig` (`configs/orchestrator.yaml`) |
| `geometry.py` | pelvis / robot_base frames, world<->pelvis, hand contact patch |
| `motion_ops.py` | dwell, approach truncation (+stand blend, arm-raise onset, walking arm pose), reach arm lead-in from the measured arms, whole-body lead-in (`body_leadin_motion` pre-pose, `blend_body_from`), `pelvis_pitch_deg`, re-anchoring, tracker arguments |
| `clearance.py` | hand clearance from the button face plane before the pre-press point (`enforce_clearance`), stroke on the press normal |
| `press_clip.py` | press-frame selection, pre-press + straight IK stroke, `restroke` (servo) |
| `motion_bank.py` | stand-in-place press bank reader + contact index |
| `sources.py` | API-1 source (`press_button_stand`; library or HTTP transport, modes, all-candidates for E2), fallback chain |
| `regrounding.py` | 139: plan in the measured pelvis frame, IK, contact + posture gates, reach escalation, 037 verdict, E2 candidate |
| `ik_reach.py` | 147: IK-only reach reference (min-jerk to an arm IK solution, fingers along the press) = condition C5 |
| `drift_warp.py` | 152: arm re-IK / heading warp of the remaining reference; `ArmServo` (pre-press hand feedback); `on_step` callbacks |
| `approach.py` | 140: standoff state, walk bank (double-support stops), approach selection, corrective-step policy |
| `runtime.py` | `SimRuntime` protocol, step recorder, segment result |
| `isaac_runtime.py` | SONIC + button wall + in-loop detector (GPU) |
| `live_perception.py` | API-3 perceiver on live Isaac RTX torso-camera frames (perception backends; bwrap); `make_c3p_runtime` (C3p) |
| `fakes.py` | kinematic test double + synthetic press clip (CPU) |
| `metrics.py` | press metrics, error decomposition, Wilson CI |
| `execute_skill.py` | API-2 |
| `state_machine.py`, `retry.py`, `reporting.py`, `execute_instruction.py`, `cli.py` | 078 / 079 / 080 / 081 / 077 |

Scripts: `scripts/orchestrator/{build_press_bank.py (trajgen), run_button_experiment.py, run_nl_button.py, run_m2e_m3d.sh,
run_checks_gpu.sh, render_press_clip.py, summarize_runs.py, smoke_execute_skill.py, smoke_stream1.py, ah.sh, probe_runtime.py,
analyze_approach_arm.py (walk-up press diagnostics: press events by phase, pre-stroke pushes, lead-in pelvis displacement,
stance at the hand-over; `--summary`)}`.

## Tests
```bash
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest tests/unit/test_orchestrator_*.py \
    --doctest-modules src/agentic_humanoids/orchestrator -q -p no:cacheprovider          # CPU, ~1-2 min
OMP_NUM_THREADS=4 scripts/remote/clifford/run_job.sh 6 logs/orch_test_sim.log .envs/sonic/bin/python -m pytest \
    tests/sim/test_orchestrator_sim.py -m sim -q -p no:cacheprovider                    # GPU, Isaac + SONIC
```
Always cap BLAS threads (`OMP_NUM_THREADS`): on a loaded host the IK's small solves otherwise spin dozens of threads.
One-time bank build (trajgen env): `JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/orchestrator/build_press_bank.py`.
Reach lead-in fix: `tests/unit/test_orchestrator_reach_leadin.py` (whole-body blend continuity, pre-pose, stand tilt,
clearance, re-fit / late re-plan on the fake's pitch-lurch model, corrective-step policy and execution).

## Known limits
- Right arm only (`allow_left_mirror: false`); buttons to the robot's left are reached by the approach placing them right.
- The approach is the walking prefix of DreamControl walk-up clips; SONIC walks short and short truncated walks move
  little, so far targets can need 2-3 iterations (and the reach then works near the edge of the IK range).
- Clip source in the M2E runs is the DreamControl `Button_Press_real2` bank + IK (API-1 generation takes minutes per
  request); `provenance.extra.motion_source` records it per run.
- Results (measured, fix pass 2, DR off, before the stream-1 approach changes): walk-up 6 targets x 3 seeds: C1 0/18, C3 15/18, C3+S2 16/18 (060.1 baseline 1/6);
  stand 5 x 3: C1b 3/15, C3 5/15, C3+S2 15/15; API-3 at z 1.0-1.3 m: C3+S2 6/10, C3 1/10
  (`internal/results/phase2_M2E_completed.md`, `phase3_M3D_completed.md`). Standing, the limit is SONIC's arm tracking error
  (50-120 mm at z >= 1.0 m), not drift; the servo (S2) is what removes it.
- Bank + 25 cm IK radius reach buttons up to about 1.2-1.25 m; above that the reach escalates (0.30 m radius, then API-1) and the
  press is executed; targets outside the 037 reachable set are answered `out_of_workspace` and never executed. Measured (stream 1,
  one run each): stand z 1.30 pressed, z 1.33 missed (SONIC arm tracking at height, 110-220 mm); API-3 z 1.25 / 1.30 pressed.
- Approach failure modes seen in v4 (a fall during a second walk with a 2x command, a stop out of reach after 3 walks, a stop with the
  button too close) are addressed by the 140 fixes above (those cases now press; API-3 10 seeds 9/10, `phase2_M2E_stream1_switches.md`);
  left: a button far to the side (~0.4 m lateral after the first walk) because the walk clips only walk forward.
- Approach-arm fix (`internal/results/phase2_M2E_approach_arm_fix.md`, 7 targets x seed 0): no raised-arm hold and no arm
  drop at the reach start any more. The remaining 30-40 mm pelvis sway at the reach start (pelvis-pitch step) is handled by
  the reach lead-in fix (`internal/results/phase2_M2E_reach_leadin_fix.md`, 7 targets x 3 seeds): first activations before
  the planned stroke 4/20 -> 0/20, post-plan pelvis sway median 19 -> 7 mm, success 20/21 both. Left: 3/20 strokes end
  shallow (< 5 mm) after a 7-19 mm backward drift and activate only in the clip's motion after the press block; a corrective
  step from a short walk-clip stop moves ~5 cm and is undone by straightening (bp_12 s0 still refused).
- The fake runtime is a kinematic model for control-flow tests, not a physics claim.
