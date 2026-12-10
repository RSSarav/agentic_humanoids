# New task: make every DreamControl task and SONIC example motion an agent-callable, simulated skill

For the physical walk-up demo and follow-on hardware tickets, see [Press table](PRESS_TABLE.md).

This document is self-contained. Read it fully before writing code, then read `CLAUDE.md` (repository rules) and the
module READMEs it points to. Every path is relative to the repository root. `internal/` (private plans and the
original backlog) is git-ignored and may be absent in your clone; nothing here depends on it.

## 1. Goal

The pipeline already runs end to end in simulation for button pressing:
instruction → replayed agent → perception → DreamControl generation (API-1) → adapter → pretrained SONIC tracking in
Isaac Lab (API-2) → detectors / evaluation, with the language entry point API-3.

**Goal of this task:** every skill that the upstream examples make possible becomes a registered skill that the replayed
agent can select, that generates (or plays) a reference, executes through SONIC in a scene, and is judged by a
simulator success detector. "Upstream examples" means:

1. **DreamControl's target-conditioned tasks** (`submodules/DreamControl/TrajGen/`): button press, reach, pick (side,
   top, ground), pick-and-place, kick, sit, punch, squat, jump, bimanual pick, open drawer, open door.
2. **SONIC's example robot motions** (`submodules/GR00T-WholeBodyControl/gear_sonic_deploy/reference/example/`):
   dance_in_da_party, forward_lunge_R, macarena, neutral_kick_R, squat, tired_forward_lunge_R,
   tired_one_leg_jumping_R, walking_quip_360_R (each with a mirrored `_M` copy). These are ready-made G1 clips with no
   spatial target.

Out of scope: hardware, sim-to-real, live LLMs (the agent is a replay provider), retraining SONIC or DreamControl.

## 2. Working rules (binding)

- **Ticket driven.** Work is organised as the tickets in §6. One ticket per change set; each ticket's acceptance
  criteria must be met and evidenced before it is reported done. Number new tickets from 155 upward.
- **Per module:** keep `src/agentic_humanoids/<module>/README.md` current (how it works, interface, example I/O, env,
  how to test). Every public function/class has a docstring with a runnable sample input and output. Tests pass.
- **Approval:** present each finished module change to the user with a one-line explanation of every changed file and
  the decisions made, and wait for explicit approval before calling it accepted.
- **Ask, don't assume:** when a decision is needed, ask the user and give your best suggestion with it.
- **Results:** measured numbers go in `docs/results.md` (with a re-run command). Every demonstrable milestone also
  produces a small clip `{phase}_{milestone}_completed.mp4` (MuJoCo replay, see `src/agentic_humanoids/render/`) plus a
  sibling `.md` with the re-run command and numbers, under `internal/results/` (local) — link the clip from the results
  doc if it is committed.
- **After each milestone:** tell the user and give a short re-run snippet.
- **No dates or effort estimates** in plans. Everything is as soon as possible.
- **Compute etiquette:** headless only; one idle GPU per process (check `nvidia-smi` first; never touch other users' or
  other projects' processes); long output to `logs/`; never open large files in an editor. Use the job runner in
  `scripts/remote/clifford/run_job.sh` or `services/motiongen_server/run_gpu.sh`.
- **Honesty:** never report a number you did not measure. Attachment grasps, oracle perception and replayed agent
  outputs must be disclosed wherever they apply.

## 3. Where things stand (per skill)

| Skill (registry id) | Upstream source | Generation (API-1) | Execution (API-2) | Scene + detector | Agent (`agent_enabled`) | What is missing |
|---|---|---|---|---|---|---|
| `press_button` (walk-up) | DreamControl `wrist_press_button` | yes (`motiongen/pipelines/button.py`) | yes, closed loop + arm servo | button wall, `ButtonDetector` | yes | — |
| `press_button_stand` | DreamControl `wrist_press_button_real` | yes | yes | yes | yes | — |
| `reach` | none upstream; press pipeline with a hold | yes (experimental) | not in `EXECUTABLE_SKILLS` | needs a reach/touch detector | no | executable path, detector, validation runs, enable |
| `pick_side_table` | DreamControl `wrist_text_hold` (pick) | yes (`motiongen/pick/`) | yes (`orchestrator/pick/`, attachment grasp) | tabletop, `PickDetector` | no (experimental) | benchmark-size runs, registry promotion, enable |
| `pick_top_table` | no upstream generator (our hint + palm-down IK fallback) | kinematic only (10/10 via IK fallback) | **not in `PICK_SKILLS`** | tabletop | no | execution path, runs, enable |
| `pick_ground` | no upstream generator (our hint) | yes (6/10; fails for x ≥ 0.9 m) | yes (`orchestrator/pick/`) | ball on low stand | no | generation success rate, runs, enable |
| `place` | none (engineering: IK carry + release) | n/a | yes (in-process; `place_search.py`) | `BasketDetector` | planned only | registry entry, agent enablement, ball-to-basket runs |
| `kick_ball` | DreamControl `foot_kick` (generator exists upstream) | **no pipeline** | no | kick scene + `KickDetector` exist | no | pipeline; upstream kicks are high (foot 0.24–0.82 m up), so a ground ball needs re-targeted hints (research) |
| `sit` | DreamControl `pelvis_sit_on_chair` (commented out upstream); 1 shipped clip | no pipeline | no | sit scene (proxy seat) + detector exist | no | our copy of the hint fn, pipeline, real seat contact |
| punch | DreamControl `wrist_boxing` (generator exists) | — | — | — | — | registry entry, pipeline, target/detector ("hit" a pad) |
| squat | DreamControl `squat` branch (generator exists) | — | — | — | — | registry entry, pipeline (pelvis height target), detector |
| jump | DreamControl `jumping` (commented out); 1 shipped clip | — | — | — | — | hint fn, pipeline, safety; SONIC risk on flight phase |
| bimanual pick | 1 shipped clip, no hint fn | — | — | — | — | hint fn (both wrists), two-hand attachment, scene |
| open drawer / open door | IK-generated upstream (`Open_Drawer_sim/generate_motions_*.py`), 602 shipped clips | — | — | — | — | articulated drawer/door scenes, IK generator copy, detectors |
| SONIC example motions | `gear_sonic_deploy/reference/example/*` (G1 clips) | n/a (play as is) | the tracker plays them (all shipped example clips tracked without falls in the original evaluation; see `docs/results.md` → Tracking) | ground only | — | a `play_motion(name)` skill: registry, executable path, "completed without fall" detector |

Upstream generator facts: `collate_all` in `submodules/DreamControl/TrajGen/utils/text_control_example.py` has live
branches for `pick`, `squat`, `punch`, `kick`, `button_press`, `punch_real`, `pick_real`, `button_press_real`;
`foot_kick_real`, `wrist_boxing`, `pelvis_sit_on_chair`, `jumping` exist as hint functions but are commented out.
Shipped references (one or more clips per task) are under `submodules/DreamControl/TrajGen/sample/*_sim2` and
`*_real2`. Never edit the submodule: copy what you need into `src/agentic_humanoids/motiongen/upstream_adapted/` with a
header naming the source file and commit.

## 4. How a skill is added end to end (the touch points)

1. **Registry** — `configs/skills.yaml` (owned by motiongen): id, `status` (supported / experimental / unsupported +
   `status_reason`), `text_prompt` (verbatim upstream string; a test greps the upstream file), `variant(s)`,
   `controlled_joints`, `hint_template`, `pipeline`, `effector`, `contact_semantics`, `target_kind`,
   `required_inputs`, `hint_box_hml`, `workspace`, `slow_down` fields, `success_detector`, `aliases`, `agent` block.
   Loaded by `src/agentic_humanoids/motiongen/registry.py`.
2. **Generation (API-1)** — hint template in `motiongen/hints.py` / `motiongen/hint_frame.py` (robot-frame target →
   HumanML3D hint, human scale), a pipeline module (`motiongen/pipelines/button.py` is the model; picks live in
   `motiongen/pick/`), retarget/refine copies in `motiongen/upstream_adapted/`, candidate ranking `motiongen/ranking.py`,
   IK correction `motiongen/ik/`. Exposed through `motiongen/api.py` and the HTTP service
   (`services/motiongen_server/`, client `motiongen/service/client.py`).
3. **Adapter** — `src/agentic_humanoids/adapter/` converts DreamControl 27-DoF output to G1-29 `CanonicalMotion`
   (zeros at waist roll/pitch, +0.035 m ground fix, validation). Non-targeted SONIC clips enter via the SONIC
   converter (`gear_sonic/data_process/convert_soma_csv_to_motion_lib.py`) or the tracker's reference loader.
4. **Execution (API-2)** — `src/agentic_humanoids/orchestrator/execute_skill.py`: add the id to `EXECUTABLE_SKILLS`
   or dispatch to a sub-package as picks do (`PICK_SKILLS` → `orchestrator/pick/execute.py`). Closed-loop
   re-grounding (`regrounding.py`) and the arm servo apply to any reach-type skill; whole-body skills (squat, jump,
   play_motion) run open loop with fall guards.
5. **Scene + detector** — `src/agentic_humanoids/sim/scenes/` (`tabletop.py`, `ball_basket.py`, `kick.py`, `sit.py`,
   `base.py`) and `sim/detectors/` (`pick.py`, `basket.py`, `kick_sit.py`); button detector in `sim/detector.py`.
   Success always comes from simulator state, never from tracking error.
6. **Agent** — `configs/skills.yaml` `semantics` / `agent` (since G1; formerly `configs/skill_semantics.yaml`, owned by the agent module: `agent_enabled`, `accepts_classes`,
   `requires`/`effects` predicates); golden cases in `tests/data/agent_golden/cases/` (one JSON per case, expected
   output separate from the replayed response), scenes in `tests/data/agent_golden/scenes/`; demo
   `scripts/agent/run_demo.py`. The validator executes plans symbolically; the LLM never authors preconditions.
7. **Evaluation** — metrics and sweeps in `src/agentic_humanoids/eval/`; experiment configs in `configs/experiments/`;
   results rendered into `docs/results.md`.

## 5. Facts to rely on (measured; see `docs/results.md`)

- SONIC tracks DreamControl references at about 21 mm local joint error; it has **no root-position input**, so world
  drift is the main failure mode for walking clips. Re-grounding in the measured pelvis frame fixes it (button: open
  loop 0/70 vs closed loop + servo 60/70).
- Without the +0.035 m ground fix every clip falls.
- The robot's reachable button set is heights 0.9–1.3 m; out-of-workspace targets are reported separately, never as
  failures.
- Generation takes 76–133 s per request (K = 8) plus ~2.5 min of JAX compile per process; keep the API-1 server warm.
- SONIC's G1 asset has fixed Dex3 fingers: picks use the attachment grasp (`sim/grasp.py`, `orchestrator/pick/README.md`).
- Isaac RTX cameras work only where the NVIDIA driver supports Isaac Sim 5.1's renderer (the perception results were
  captured on a 570-series driver; 595.91 crashes in the renderer). MuJoCo EGL replay always works for clips.

## 6. Tickets for this task

Format for each ticket (copy it when you expand one): Objective · Background · Scope · Implementation steps · Paths ·
Inputs → Outputs · Assumptions & decisions · Exclusions · Tests · Acceptance criteria (measurable) · Evidence ·
Definition of Done (README, docstrings with sample I/O, tests, results entry, clip if demonstrable, user approval).

| ID | Title | Depends on | Acceptance criteria (summary) |
|---|---|---|---|
| 155 | `play_motion(name)` skill for SONIC example clips | — | All 13 example clips (+ mirrors) registered; API-2 plays a named clip from a standing start and reports success = completed without fall; ≥ 3 seeds per clip; agent golden cases for "dance", "do a squat", "do a lunge"; clip `phase2_M155_completed.mp4` |
| 156 | Promote `reach` to executable | — | `reach` in `EXECUTABLE_SKILLS`; touch detector (fingertip within r of target for ≥ 0.3 s); ≥ 50 runs on the reachable grid with Wilson CI; agent-enabled with golden cases |
| 157 | Promote picks (`pick_side_table`, `pick_ground`) | — | ≥ 50 runs each with PickDetector success + Wilson CI; registry status `supported` if success CI lower bound ≥ 0.5 (threshold to confirm with the user); agent-enabled |
| 158 | `pick_top_table` execution | 157 | added to `PICK_SKILLS` with a top-approach grasp plan; ≥ 20 runs measured; agent golden case |
| 159 | `place` as a registered skill + ball-to-basket end to end | 157 | `place` in `configs/skills.yaml`; API-3 "put the red ball in the basket" runs pick → place with BasketDetector; ≥ 20 runs; clip |
| 160 | Punch skill | — | upstream `wrist_boxing` hint copied; pipeline; pad target + hit detector (pad displacement/contact); ≥ 20 runs |
| 161 | Squat skill | — | upstream `squat` branch; pelvis-height target; detector (pelvis below target height and recovers standing); ≥ 20 runs |
| 162 | Kick-ball generation for ground balls | — | research: re-targeted foot hints so the foot passes through a ground-level ball; measured foot-ball gap at the kick frame ≤ 3 cm on ≥ 80 % of K = 8 candidates; then KickDetector runs (≥ 20) |
| 163 | Sit skill | — | our copy of `pelvis_sit_on_chair`; pipeline; chair scene with measured seat contact force; ≥ 20 runs, falls reported |
| 164 | Open drawer / open door | — | articulated drawer and door scenes; IK generator copied from upstream; detectors (joint opening ≥ threshold); ≥ 20 runs each |
| 165 | Jump skill (stretch) | 161 | hint fn; fall guards; report success and falls honestly even if poor |
| 166 | Bimanual pick (stretch) | 157 | both-wrist hint fn; two-hand attachment; scene; ≥ 20 runs |
| 167 | Agent coverage for all new skills | each skill ticket | every enabled skill has golden cases (direct, ambiguous, infeasible, multi-step where relevant); `scripts/agent/run_demo.py` 0 mismatches |
| 168 | Results + clips for the skill set | all above | `docs/results.md` section "Skill coverage" with per-skill success (Wilson CI), falls, latency; one clip per skill |

Recommended order (ask the user to confirm): 155 and 156 (fast), 157 → 158 → 159 (unblocks ball-to-basket), 160 and
161 (reuse live upstream generators), 162 and 163, 164, then 165 and 166, with 167 and 168 running alongside.

## 7. Open questions to ask the user before starting

1. Scope: all DreamControl tasks **and** the SONIC example clips as `play_motion`? (Suggested: both.)
2. Order: the recommended order in §6, or a different priority?
3. Promotion threshold: what success rate makes a skill `supported`? (Suggested: Wilson lower bound ≥ 0.5 on ≥ 50 runs.)
4. Kick: is a ground-ball kick required, or is a ball on a raised stand at the upstream kick height acceptable?
5. Sit: is a geometric "seated" verdict enough, or must seat contact force be measured?

## 8. Known open items outside this task (do not lose them)

- The pre-registered benchmark protocol (`configs/experiments/protocol_v1.yaml`) is a draft awaiting the user's
  approval; one naming mismatch in the E2 hypothesis text must be settled first.
- No module has the user's approval yet; present them for approval.
- Not yet run: E6 (SMPL-encoder path), the retarget-robustness study (R153), the drift-warp and no-IK arms, left-hand
  cells, DR-off for E2/E4.
- One IK study script calls an evaluation wrapper that is not in the repository (see `docs/results.md`, Reachability).
- A full CPU test-suite run was not completed during the last merge check (6 failures appeared early and were not
  diagnosed); run `scripts/ci/run_checks.sh` before relying on the suite.
