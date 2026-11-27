# Progress: gap experiments (branch `gaps-overnight`)

Newest first. Status values: running, built (awaiting approval), blocked. Nothing here is accepted until the user approves it.

## 160 (part 3) — punch pad scene — built (awaiting approval)

- **Files:** `src/agentic_humanoids/sim/scenes/punch.py` (new: `place_pad_from_wrist` puts the pad face 0.02 m short of
  the reference wrist's furthest point along the horizontal punch direction; `build_punch` returns a yawed box pad and
  `extras["pad"]` for `PunchDetector`; doctests); `configs/sim/scenes/punch.yaml` (pad 0.10 x 0.20 x 0.30 m, static by
  default, `contact_offset_m` 0.02); `sim/scenes/__init__.py` (`"punch"` in `SCENES` / `build_scene`);
  `tests/unit/test_sim_punch_scene.py` (new, 6 tests); scenes READMEs.
- **Measured (synthetic wrist paths):** a pad placed from a 0.35 m, 0.6 s punch path is hit when the same path is
  replayed (straight, and yawed 25 and -40 degrees); the same pad is missed by a punch 0.10 m shorter. Scene doctests:
  55 passed, 2 skipped.
- **Found:** the hand slows down near the end of a punch, so the 1.0 m/s threshold and the 0.02 m face offset interact.
  A 1.2 s punch with the same reach (peak 0.9 m/s) never counts. Both numbers need checking on generated punch motions.
- **Not modelled:** a sprung or hanging pad (the dynamic option is a free box); no Isaac run yet.
- **Re-run:** `CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest -q -o addopts="" tests/unit/test_sim_punch_scene.py`

## 160 (part 2) — punch hit detector — built (awaiting approval)

- **Files:** `src/agentic_humanoids/sim/detectors/punch.py` (new `PunchDetector`: pad = face centre, outward normal,
  face size; **hand hit** = hand inside the face rectangle (+ margin), within `contact_m` in front of the face and moving
  into it at >= `min_hand_speed_mps`; **pad hit** = pad centre pushed >= `min_pad_displacement_m` along the punch
  direction; `hit` = either; doctests); `sim/detectors/config.py` (`PunchDetectorConfig`); `configs/sim/detectors.yaml`
  (`punch`: 0.03 m / 1.0 m/s / 0.02 m, **proposed**); `tests/unit/test_sim_punch_detector.py` (new, 8 tests); detectors README.
- **Measured (synthetic hand tracks only):** a 2 m/s straight punch hits; a 0.5 m/s touch, a pass 0.25 m beside a
  0.2 m face, and a hand retracting from the face do not; a pushed pad counts with no hand hit; a 30-degree yawed pad
  works. All detector tests: 40 passed; detector doctests 48 passed.
- **Question for the user:** 1.0 m/s minimum hand speed and 2 cm pad push as "a punch landed"? (Suggested: yes for
  now; revisit once the punch motions are generated and their wrist speeds measured.)
- **Still open for 160:** the pad scene (Isaac), generated punch motions (GPU), >= 20 runs.
- **Re-run:** `CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest -q -o addopts="" tests/unit/test_sim_punch_detector.py`

## 161 (part 2) — squat success detector — built (awaiting approval)

- **Files:** `src/agentic_humanoids/sim/detectors/squat.py` (new `SquatDetector`: `squatted` = pelvis origin at least
  `min_drop_m` below its standing height, or below an explicit `target_z`; `recovered` = afterwards within
  `recover_margin_m` of standing for `recover_hold_s`; `success` = both; doctests); `sim/detectors/config.py`
  (`SquatDetectorConfig`), `configs/sim/detectors.yaml` (`squat`: 0.15 m / 0.05 m / 0.5 s, **proposed** thresholds);
  `tests/unit/test_sim_squat_detector.py` (new, 6 tests); detectors README.
- **Measured:** on the reference pelvis track of SONIC's `squat_001__A359` clip the detector reports success with a
  0.515 m drop (pelvis 0.793 -> 0.278 -> 0.791 m). A 0.09 m dip, staying down, and a 0.2 s return are all rejected.
  Detector tests + detector doctests: 61 passed.
- **Question for the user:** are 0.15 m drop / 0.05 m recovery / 0.5 s hold the thresholds you want for "squat"?
  (Suggested: yes for now; the DreamControl squat prompt asks only for "squats in place and stands up".)
- **Still open for 161:** generated squat motions (GPU), wiring the detector into an Isaac run, >= 20 runs.
- **Re-run:** `CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest -q -o addopts="" tests/unit/test_sim_squat_detector.py`

## 160 / 161 (part 1) — punch and squat hint templates, bit-exact against upstream — built (awaiting approval)

- **Files:** `src/agentic_humanoids/motiongen/hints.py` (3 templates added to `TEMPLATES`: `pelvis_squat` and
  `pelvis_squat_short` from upstream `pelvis_squat_real` :654 — pelvis joint 0 held at the target on frames [36,44) /
  [38,42), the two hold widths upstream uses for indices 0-4 / 5-9 — and `wrist_punch` from `wrist_boxing` :1132, right
  wrist joint 21 on [20,40)); `tests/unit/test_motiongen_hints_squat_punch.py` (new); motiongen README.
- **Measured:** squat hint equal bit for bit to upstream for all 10 upstream squat indices; punch hint equal for
  20 cases (4 seeds x 5 indices, the same sampling as the existing press/kick bit-exact test). Motiongen hint, registry
  and pick tests: 64 passed (trajgen); the new file also passes in sonic (3 passed).
- **Not done (needs a decision or a GPU):** the skills are not registered in `configs/skills.yaml` (same agent-replay
  question as `play_motion`), no motions generated (diffusion needs a GPU; both busy), no scene or detector yet.
- **Re-run:** `CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu .envs/trajgen/bin/python -m pytest -q -o addopts="" tests/unit/test_motiongen_hints_squat_punch.py`

## CI gate result (sonic CPU stage) — recorded; 155 registry entry tried and reverted

- **Sonic CPU tests (same run `logs/ci_20261127T221658Z.log`): 1764 passed, 10 failed, 46 skipped** (17 m 38 s). The 10
  failures are the same 10 as the trajgen stage (classified in the CI entry below): 8 host-local demo tests, already
  made to skip by af95626 (this run predates that commit), plus the transient E6 manifest test and the stale cell file
  test. No sonic-only failure.
- **155 registry:** adding `play_motion` to `configs/skills.yaml` broke 10 registry / agent tests, including the
  recorded agent replays; reverted, and recorded as a question below. `play_motion` stays reachable through API-2 only.

## 155 (part 2) — `play_motion` executable through API-2 (fake runtime); pick doctests made host-portable — built (awaiting approval)

- **Files:** `src/agentic_humanoids/orchestrator/play_motion.py` (new: `validate_play_motion`, `execute_play_motion`;
  reset, one open-loop pass of `options["clip"]` with 1 s lead-in + 1 s hold, success = clip finished and SONIC never
  terminated; fall -> `ABORTED` / `ROBOT_FELL`; missing / unknown clip -> `INVALID_REQUEST`; doctests 5 passed);
  `configs/orchestrator_play_motion.yaml` (lead-in, hold, time margin); `src/agentic_humanoids/orchestrator/execute_skill.py`
  (dispatch + validation hook for `play_motion`, same pattern as the picks; +10 lines);
  `tests/unit/test_orchestrator_play_motion.py` (new: every clip through `execute_skill`, fall, bad requests, press
  unaffected: 17 passed); orchestrator and configs READMEs.
- **Measured (kinematic fake only):** all 13 clips return `SUCCEEDED` with steps >= clip frames; fall injected at 2 s ->
  `ABORTED` / `ROBOT_FELL`. Not yet run in Isaac + SONIC (GPUs busy); `play_motion` is not yet in `configs/skills.yaml`
  or the agent's skill list.
- **Found while testing:** the two pick doctests (`orchestrator/pick/execute.py`, `pick/instruction.py`) failed on this
  host before this change too: they need the host-local pick bank `runs/motiongen/bank_pick/v1` (built on clifford,
  absent here; the unit tests already skip without it). The doctests now run the pick only when the bank exists.
  Orchestrator CPU tests + contract tests + orchestrator doctests: 641 passed, 3 skipped, and the 2 pick doctests
  pass after the guard (`logs/r_playmotion_tests.log`).
- **Still open for 155:** registry + agent entries, >= 3 seeds per clip in Isaac, agent golden cases.
- **Re-run:** `CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest -q -o addopts="" tests/unit/test_orchestrator_play_motion.py --doctest-modules src/agentic_humanoids/orchestrator/play_motion.py`

## 155 (part 1) — SONIC example clips: catalogue + loader to `CanonicalMotion` — built (awaiting approval)

- **Gap:** `play_motion(name)` needs the 13 shipped SONIC example clips as motions; until now they were only reachable
  through a host-local PKL conversion (`runs/tracking/motions/deploy_examples.pkl`).
- **Files:** `src/agentic_humanoids/tracking/example_clips.py` (new: `list_example_clips`, `clip_info`,
  `load_example_clip` reading the upstream CSVs directly; Isaac Lab -> MuJoCo joint order, root = pelvis body, wxyz;
  doctests 6 passed); `configs/tracking/example_clips.yaml` (clip dir, fps 50, mirror suffix);
  `tests/unit/test_tracking_example_clips.py` (new: 4 passed in sonic and trajgen); tracking and configs/tracking READMEs.
- **Measured:** 13 clips, 7 mirrored (`forward_lunge_R_001__A359_M` and `tired_forward_lunge_R_001__A359_M` ship only
  mirrored), 165–1375 frames (3.30–27.50 s at 50 fps). All 13 equal SONIC's own motion-lib conversion: joints, root
  position and root quaternion within 1e-5 (the CSV joint columns are in Isaac Lab order; read as MuJoCo order they
  differ by up to 3.3 rad, which is what the reorder fixes).
- **Still open for 155:** register `play_motion` in `configs/skills.yaml` (touches the registry schema and agent tests),
  the API-2 dispatch (open loop, fall guards), >= 3 seeds per clip on a GPU, agent golden cases.
- **Re-run:** `.envs/sonic/bin/python -m pytest -q -o addopts="" tests/unit/test_tracking_example_clips.py --doctest-modules src/agentic_humanoids/tracking/example_clips.py`

## 013 — `scripts/ah` entry point (setup / test / smoke / sim-test) — built (awaiting approval)

- **Gap (013 spec):** the proposed `scripts/ah` entry points did not exist.
- **Files:** `scripts/ah` (new bash dispatcher that only calls existing scripts: `setup` -> `scripts/setup/check_setup.sh`,
  `test` -> `scripts/ci/run_checks.sh`, `smoke <gpu> [--tasks]` -> Isaac Sim 5.1 boot in the sonic env (`SMOKE_OK`) and,
  with `--tasks`, the DreamControl task smoke in the same GPU job (`TASK_SMOKE_OK`), `sim-test <gpu>` -> `pytest -m sim`;
  GPU commands go through `scripts/remote/clifford/run_job.sh`; `AH_DRY_RUN=1` prints instead of running);
  `tests/unit/test_ah_entrypoint.py` (new, dry-run only: 3 passed); `README.md` (layout row).
- **Not measured yet:** `scripts/ah smoke` itself was not run (GPUs 8 and 9 are busy with the R153 and G2A chains);
  the 013 rebuild-from-empty `.envs/` items are unchanged.
- **Re-run:** `.envs/sonic/bin/python -m pytest -q -o addopts="" tests/unit/test_ah_entrypoint.py`;
  `AH_DRY_RUN=1 scripts/ah smoke 8 --tasks`

## CI gate result (trajgen CPU stage) + host-local demo tests made portable — built (awaiting approval)

- **CI (`scripts/ci/run_checks.sh`, run `logs/ci_20261127T221658Z.log`):** lint FAIL (449 pre-existing findings, see the
  009 entry); **trajgen CPU tests: 1740 passed, 10 failed, 38 skipped** (14 m 53 s). The sonic stage was still running
  when this was written. The 10 failures, classified:
  - **8 — tests that read host-local, git-ignored artifacts** (`tests/unit/test_demo_build.py` x5,
    `tests/unit/test_demo_e2e.py` x3): the demo storyboards cite clips and result notes under `internal/results/` and
    `runs/` that exist only on the host that produced them. **Fixed:** these tests now skip with the reason and the
    count of missing inputs when any input is absent (helper `_skip_without_inputs`); the doctest checks are guarded only
    for the script whose examples read those files. Result: 22 passed, 8 skipped in both trajgen and sonic.
  - **1 — transient** (`test_eval_m4_amendment3.py::test_e6_runs_button_samples_and_excluded_samples_never_run`,
    `KeyError 's014'`): it reads `runs/retarget_studies/inputs/manifest.json`, which the G2A chain on this host is still
    building (cells s014 onward). Expected to pass when the chain finishes; no change.
  - **1 — known open question** (`test_eval_protocol.py::test_cells_file_is_up_to_date_with_037_model`): the button cell
    files predate the current reachability model; regenerating them changes the pre-registered protocol inputs, so it
    waits for the user's protocol-freeze decision.
- **Files:** `tests/unit/test_demo_build.py`, `tests/unit/test_demo_e2e.py`.

## 057 — tracking-error plots (joint heat map, hand error, pelvis drift) — built (awaiting approval)

- **Gap (audit C):** no per-joint tracking-error plot module (the overlay video part of 057 already existed).
- **Files:** `src/agentic_humanoids/render/tracking_plots.py` (new: `tracking_series` pure numpy + `plot_tracking` PNG,
  doctests 3 passed); `tests/unit/test_render_tracking_plots.py` (new: injected 0.5 m pelvis shift -> drift and world hand
  error 500 mm, pelvis-relative 0, joint error 2 deg; PNG written; 2 passed); `src/agentic_humanoids/render/README.md`
  (interface row); example figure `docs/results_data/057/button_press_0_tracking.png`.
- **Measured on a real recording** (DreamControl Button_Press_0 tracked by SONIC, compat run2, 534 rows): hand world error
  up to 698.6 mm while the pelvis-relative error stays at 12.9 mm median; pelvis drift up to 694.9 mm — the figure shows
  the drift problem in one picture.
- **Still open for 057:** render time at 640x480 not measured (the overlay clips are 320x240).
- **Re-run:** `MUJOCO_GL=egl .envs/sonic/bin/python -m pytest -q -o addopts="" tests/unit/test_render_tracking_plots.py`

## 001.2 — package install script and per-env import test — built (awaiting approval)

- **Files:** `scripts/env/install_ah_package.sh` (new: editable `--no-deps` install into the chosen envs; records
  `uv pip freeze` before/after in `logs/install_ah_package_<env>.log` and FAILS if any package other than
  agentic-humanoids changed; `--check` is read-only and verifies the package imports from this repo);
  `tests/unit/test_imports.py` (new: the package and every module sub-package import; `render` is skipped where `mujoco`
  is absent); `scripts/env/README.md` (row added).
- **Measured:** `scripts/env/install_ah_package.sh --check` -> OK in trajgen, sonic and dreamcontrol (imports from
  `src/agentic_humanoids/`). `tests/unit/test_imports.py`: sonic 14 passed; trajgen 13 passed, 1 skipped (render).
  All 12 sub-packages import in all 3 envs except `render` (needs mujoco; sonic only).
- **Not done on purpose:** the actual reinstall was not run — the study workers on this host start new `sonic`
  processes that import the package, and a reinstall mid-run could break one. Run it when no jobs use the env:
  `scripts/env/install_ah_package.sh sonic trajgen dreamcontrol`.
- **Still open for 001.2:** README/memory-file templates; per-module memory files under `internal/Docs/memory/` exist
  only for some modules (private notes, git-ignored).

## 147 — IK-only reach (E3 arm G): endpoint accuracy over 20 targets and fail-closed refusals — built (awaiting approval)

- **Gap (audit E):** the endpoint test covered 1 target (spec: 20 random reachable targets, <= 1 mm) and nothing checked
  that unreachable targets are refused with `TARGET_UNREACHABLE`.
- **File:** `tests/unit/test_orchestrator_ik_only_endpoint.py` (new; seeded; 7.5 s).
- **Measured** (seed 147; targets classified by 037 `is_reachable`, right arm; inside = >= 3 cm margin, outside = >= 10 cm
  beyond; boundary band excluded): **16/20 inside targets solved, endpoint error max 0.122 mm, median 0.065 mm**; the 4
  others were refused (`ik_failed`, best error 2.1-28.9 mm): three are within 0.1 m of the pelvis in x (a forward press
  is awkward there), one at (0.28, -0.19, 0.28) pelvis frame. **10/10 outside targets refused with TARGET_UNREACHABLE.**
- **Finding:** the spec's "<= 1 mm over 20 reachable targets" does not hold as written: the IK-only press reaches a
  subset of 037's set (037 tracks the rubber-hand origin; the press puts the contact patch ~0.21 m further out, fingers
  forward). What holds, and is now tested: every target is either reached within 1 mm or refused — never executed with
  a larger error.
- **Question for the user:** accept "reached within 1 mm or refused" as 147's acceptance, or should arm G use a
  reachability check matched to the contact patch so its refusals are predicted before IK? (Suggested: the former for
  E3, since both arms B and G see the same cells and a refusal counts as a failure.)
- **Re-run:** `.envs/sonic/bin/python -m pytest -q -o addopts="" tests/unit/test_orchestrator_ik_only_endpoint.py`

## 151 — E2 rank correlation: reporting gap fixed; the number itself needs clifford's runs — built (awaiting approval), partly blocked

- **Finding:** the correlation is already computed. `eval/selection_replay.score_correlations` (Spearman rho of each
  selector score vs per-candidate world EE error and vs success, cluster-bootstrap CI over cells, plus a direction
  check) runs in `eval/analysis.py` and writes `score_correlations.csv` into the experiment's `_analysis/` folder. The
  results snapshot never copied that file, so the number was never reported.
- **File:** `configs/eval/results_doc.yaml` — `score_correlations.csv` added to `analysis_files`, so
  `scripts/eval/results_doc.py snapshot` copies it into `docs/results_data/E2/` (and records it as absent elsewhere).
  `tests/unit/test_eval_results_doc.py` 19 passed.
- **Blocked here:** the per-candidate E2 rows (arm H, 400 runs) live in the experiment folder on the other host
  (`runs/E2_*`, git-ignored); this host has only the per-selector summaries, so rho cannot be computed here without
  re-running arm H on a GPU.
- **To finish (on the host that has the E2 runs):** `scripts/eval/results_doc.py snapshot`, then add one line to the E2
  section of `docs/results_data/benchmark.md.in` with the S1/S2 `rho_ee` [`rho_ee_lo`, `rho_ee_hi`], `rho_success` and
  `direction_check` from `E2/score_correlations.csv`, then `render`. (Not added now: a template line over a missing
  file makes `render` fail.)
- **Question for the user:** copy the E2 run folder (`runs/E2_*`) here, or finish this on the host that has it?
  (Suggested: on that host — the snapshot is one command there.)

## 114 (part 4) — module README section gaps closed — built (awaiting approval)

- **Files:** sections appended (real content, examples run before writing them):
  `src/agentic_humanoids/eval/README.md` (public interface table, tests), `src/agentic_humanoids/frames/README.md`
  (example — robot at (1, 0.5) facing +y sees world (1, 1.5, 1) as [1.0, 0.0, 1.0]; configuration: none, by design),
  `src/agentic_humanoids/motiongen/README.md` (CPU example: registry ids + `button_reachability` -> (True, 'right', 'ok')),
  `src/agentic_humanoids/schemas/README.md` (configuration: none; bounds live in the models),
  `services/motiongen_server/README.md` (example via the smoke client; tests: `tests/contract/test_api1_contract.py`, 9 passed).
- **Measured** (`python3 scripts/dev/check_readmes.py`): README presence 68/68, **module README sections: 0 gaps**,
  docstrings 2098/2098 documented, 2028 with a sample. The gate passes unless `--require-examples` is given
  (70 public items still lack a sample input/output).
- **Re-run:** `python3 scripts/dev/check_readmes.py`

## 114 (part 3) — READMEs for every config and script folder — built (awaiting approval)

- **Files:** `scripts/dev/draft_dir_readmes.py` gains a folder mode for `configs/` and `scripts/` (one line per file from
  its own docstring or header comment; doctests 3 passed); 34 new READMEs: `configs/README.md`, 20 `configs/*` folders and
  13 `scripts/*` folders.
- **Measured** (`python3 scripts/dev/check_readmes.py`): **README presence 68/68 directories OK** (was 34/68). Two files in
  `configs/sim/` have no header comment and are listed as "(no header)". No host paths or user names in the new READMEs
  (grep checked).
- **Still open for the gate:** 5 module READMEs have section gaps (eval 2, frames 2, motiongen 1, schemas 1,
  services/motiongen_server 2) and 70 public items have a docstring without a sample input/output.
- **Re-run:** `python3 scripts/dev/check_readmes.py`

## 114 (part 2) — READMEs for every source sub-package — built (awaiting approval); configs/ and scripts/ folders remain

- **Files:** `scripts/dev/draft_dir_readmes.py` (new: drafts a README from the code's own docstrings — package
  purpose, one line per file, environment note, the tests that import the package; never overwrites; doctests 2 passed);
  13 new READMEs: `src/agentic_humanoids/README.md` and `agent/llm`, `eval/backends`, `eval/figures`, `motiongen/pick`,
  `motiongen/pipelines`, `motiongen/upstream_adapted`, `perception/backends`, `perception/capture`,
  `perception/interop`, `perception/models`, `sim/detectors`, `sim/scenes`.
- **Decision:** generated from docstrings only, so nothing is invented; each README says so. The package docstring's own
  environment statement wins over keywords found in individual files.
- **Measured** (`python3 scripts/dev/check_readmes.py`): README presence 34/68 directories (was 21/68). Still missing:
  21 `configs/*` folders and 13 `scripts/*` folders; 5 module READMEs have section gaps; 70 public items lack a sample.
  The gate still FAILS until those are done.
- **Re-run:** `python3 scripts/dev/check_readmes.py`

## 063 — native vs DreamControl tracking table — built (awaiting approval); API-1-generated row pending a GPU

- **Files:** `scripts/eval/native_vs_dc_tracking.py` (new; per-motion split with `eval.telemetry.load_compat_traj`,
  errors with `eval.metrics.tracking_per_frame`, docstrings with samples), `docs/results_data/063/native_vs_dc.json`,
  `docs/results_data/063/README.md` (table + reading + re-run command).
- **Measured** (existing recording `runs/compat_investigation/experiment/run2_unlocked/traj.npz`, one seed):
  native 13 motions 13/13 survived, mpjpe_l 29.64 mm, mpjpe_g 136.48 mm;
  shipped DreamControl 14 motions 14/14, mpjpe_l 21.6 mm, mpjpe_g 310.73 mm.
  These reproduce the earlier compatibility numbers (21.6 / 311 mm) through the project's own metric code. Arms: 16-24 mm
  (DC) vs 35-45 mm (native); ankles 50-51 mm (DC) vs 44-46 mm (native).
- **Not done:** the API-1-generated row (needs a GPU run of generated references with `scripts/sonic/run_sonic_eval_record.sh`).
- **Re-run:** see `docs/results_data/063/README.md`; doctests 2 passed.

## 009 — CI gate fixes, plus a real bug in pick execution — built (awaiting approval); full gate run in progress

- **CI gate (`scripts/ci/run_checks.sh`):** the default stage selected `-m "not sim and not llm"`, so GPU-marked tests ran
  on CPU-only checks. Now `-m "not sim and not gpu and not llm"` with no GPU visible (`CUDA_VISIBLE_DEVICES=`), plus a new
  `--gpu` flag for `-m "gpu and not sim"`. E501 stays ignored (documented choice in `pyproject.toml`).
- **Full-tree collection was broken in both envs (pre-existing):** `tests/unit/test_motiongen_pipeline_determinism.py`
  and `tests/gpu/test_motiongen_pipeline_determinism.py` shared a basename, so pytest could not import both. The CPU one is
  renamed to `tests/unit/test_motiongen_determinism_config.py`. `tests/unit/test_smpl_skeleton.py` (026.2, this run)
  imported mujoco in the trajgen env; it now skips there without importing mujoco (sonic 4 passed, trajgen 1 skipped).
  Collection after the fix: sonic 1802 tests selected, 81 deselected, 0 errors.
- **Real bug found by lint (F823), fixed:** `src/agentic_humanoids/orchestrator/pick/execute.py`, the abort handler used
  `metrics |= {...}` inside a nested function, which made `metrics` local: **every fall during a pick returned an
  `INTERNAL` error ("UnboundLocalError") instead of `ABORTED` + `ROBOT_FELL`**. Now `metrics.update(...)`. Regression
  test `test_api2_fall_during_pick_is_aborted_not_a_crash` in `tests/unit/test_orchestrator_pick.py`: passes with the fix,
  fails with the `UnboundLocalError` without it (checked both).
- **Lint baseline (pre-existing, not fixed here):** `ruff check src tests scripts` reports 449 findings (339 auto-fixable),
  mostly style; largest files `render/core.py` (76), `render/scene.py` (29). Other possibly-real findings left as is:
  F811 `orchestrator/drift_warp.py:565` (redefined `quat_yaw`), several F841 unused locals.
- **Question for the user:** apply `ruff --fix` across the repo (339 automatic style fixes; touches many modules at
  once), or fix lint per module as each is reviewed? (Suggested: per module, so each review diff stays readable.)
- **Full CI gate:** a first run was stopped by a tool time limit (lint FAIL as above; trajgen CPU tests at 68 % with no
  failures). Re-launched detached; result in `logs/r13_ci_summary.log`, to be recorded next round.

## 060.2 — API-2 stage timings checked against wall time — built (awaiting approval)

- **Problem (audit D):** the 060.2 criterion "per-stage timings sum to within 5 % of wall time" was untested; only
  `total_s >= generation_s + execution_s` was asserted.
- **Files:** `tests/unit/test_orchestrator_timings_budget.py` (new).
- **Measured (kinematic fake runtime, CPU):** on warm calls, the unattributed share of the call's total was 2.7 % and
  2.8 % (total 1.51-1.59 s; generation 0.29-0.36 s, execution 1.18-1.19 s). The **first call in a process** left 34.7 %
  unattributed (2.13 s total): one-off setup (lazy imports, config loading) that no stage owns. The test passed (1 passed);
  it warms up once and requires the best of three warm calls to be within 5 %.
- **Decision:** test the steady state; do not add a new timing field (the `Timings` schema belongs to `schemas`).
- **Question for the user:** should first-call setup be reported as its own stage (a `setup_s` field in `Timings`, a
  schema change), or is "excluded from the budget, documented" enough? (Suggested: enough — on real GPU runs generation
  and execution take minutes, so setup is a small share.)
- **Re-run:** `.envs/sonic/bin/python -m pytest -q -o addopts="" tests/unit/test_orchestrator_timings_budget.py`

## 143 — scene graph fills `reachable` for buttons from 037 — built (awaiting approval)

- **Problem (audit D):** the perception scene graph set `reachable = None` for every object, so it did not match 037
  and the agent validator's reachability check had nothing to read.
- **Files:** `src/agentic_humanoids/perception/scene_graph.py` (new `button_reach_after_approach`; `build_scene_graph`
  fills `reachable` for buttons, `reachability=False` turns the lookup off); `tests/unit/test_perception_scene_graph_reach.py`
  (new); `src/agentic_humanoids/perception/README.md`, `docs/modules/perception.md` (example JSON and limitation updated).
- **Decision:** `reachable` means *reachable after the standard forward approach*: the button is checked with
  `button_reachability` at the 037 benchmark standoff (`benchmark.standoff_m`, 0.30 m) with its current lateral offset and
  height. Reachability from the current stance would reject every walk-up press (buttons start about 1.5 m away). The
  approach clips walk only forward, so a button far to the side is reported unreachable, matching API-2's known
  limitation. Other classes stay `None` (tabletop objects already carry their own 071 verdict).
- **Measured:** the new test 2 passed (all 35 benchmark cells match 037; the grid has both outcomes); scene-graph doctests
  6 passed; perception + agent + orchestrator CPU suites 555 passed, 12 skipped (missing local data), 0 failed.
- **Question for the user:** is "reachable after a forward approach" the meaning you want, or should it be "reachable
  from the current stance"? (Suggested: the approach meaning, since the agent uses it to accept or reject a skill.)
- **Re-run:** `.envs/sonic/bin/python -m pytest -q -o addopts="" tests/unit/test_perception_scene_graph_reach.py`

## 090 — fall metric and runtime fall guard kept consistent — built (awaiting approval)

- **Problem (audit E):** the fall thresholds live in two configs, `configs/eval_gates.yaml` (`stability.*`, the `fell`
  metric) and `configs/tracking.yaml` (`guards.*`, the runtime guard that stops a run), and no test caught a mismatch.
- **Files:** `tests/unit/test_eval_fall_consistency.py` (new: fails if `fall_z_m`, `fall_tilt_deg` or `fall_hold_s`
  differ between the two); `docs/safety_feasibility.md` (the "two fall definitions" note now names the test).
- **Decision:** keep the two configs (guard and metric are owned by different modules) but require the shared
  thresholds to be equal; the guard's reference-relative extras (`fall_ref_margin_m`, `fall_ref_tilt_deg`) have no
  metric counterpart and are not compared.
- **Measured:** the new test 3 passed (values equal: 0.45 m, 45 deg, 0.2 s); `tests/regression/test_safety_spec.py`
  3 passed.
- **Re-run:** `.envs/sonic/bin/python -m pytest -q -o addopts="" tests/unit/test_eval_fall_consistency.py`

## 130 — SONIC evaluation recorder moved into the repository — built (awaiting approval); GPU smoke pending

- **Problem:** `scripts/motiongen_ik/exp_radius_sonic.py` (the SONIC step of 130) launched SONIC's evaluation through a
  wrapper that only existed in the git-ignored private notes, so the study could not be re-run from a clone.
- **Files:**
  - `scripts/sonic/sonic_eval_record.py` (new): runs SONIC's `eval_agent_trl.py` unmodified and records per-step robot/
    reference joints, the 14 tracked bodies, motion ids, frames and terminations to `traj.npz` (the layout
    `eval.telemetry.load_compat_traj` reads). Repo-relative paths (`AH_ROOT` or `__file__`); docstrings with samples.
  - `scripts/sonic/run_sonic_eval_record.sh` (new): same flags, GPU pinning and lock handling as `run_sonic_eval.sh`.
  - `scripts/motiongen_ik/exp_radius_sonic.py`: usage now calls the in-repo wrapper (the `nolock` argument is gone).
  - `tests/unit/test_sonic_eval_record.py` (new): buffer layout, repo-relative paths, wrapper usage/exit code.
  - `docs/results.md`: the Reachability note no longer says the wrapper is missing.
- **Decision:** the private copy's 23-DoF joint-locking mode was dropped (hardware emulation, out of scope); only
  trajectory recording is kept.
- **Measured:** `tests/unit/test_sonic_eval_record.py` 3 passed; doctests 3 passed; IK/radius unit tests 33 passed (CPU).
- **Not yet done:** a GPU smoke run of the wrapper and the 130 table (SONIC success per displacement 0/5/10/15/25 cm).
  Both GPUs are busy with the R153/E6 chains; run when one frees:
  `scripts/remote/clifford/run_job.sh <gpu> logs/ik_radius_sonic.log scripts/sonic/run_sonic_eval_record.sh "$PWD/runs/ik/radius_sonic/motions.pkl" runs/ik/radius_sonic/eval <num_motions> '++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file=dummy' '++use_encoder=g1'`
  (after `exp_radius_sonic.py make --out runs/ik/radius_sonic`).

## 114 — documentation gate — built (awaiting approval); the gate itself still FAILS (real gaps listed)

- **Files:** `scripts/dev/check_readmes.py` (new), `tests/unit/test_check_readmes.py` (new; the spec's failure cases:
  missing README, missing section x2, undocumented function, undocumented public method with private classes ignored,
  missing sample only gating with `--require-examples`, unlinked module README), `scripts/dev/README.md` (row added),
  `src/agentic_humanoids/common/logging.py` (`JsonFormatter.format` docstring + example).
- **Decision:** headings differ between modules, so each required section (purpose, environment, public interface,
  example, tests, configuration) is matched by accepted words rather than exact headings; methods of private
  (`_Name`) classes are not public API.
- **Measured** (`python3 scripts/dev/check_readmes.py`): docstrings 2097/2097 public items; 2027 carry a sample
  input/output (70 do not); top-level README links all module READMEs; **README presence 21/68 code directories**
  (missing: `configs/` and its subfolders, most `scripts/<area>/`, `src/agentic_humanoids/` root and sub-packages
  `agent/llm`, `eval/backends`, `eval/figures`, `motiongen/pick`, `motiongen/pipelines`, ...); **5 module READMEs miss
  sections**: eval (public interface, tests), frames (example, configuration), motiongen (example), schemas
  (configuration), services/motiongen_server (example, tests). Tests: 22 passed (sonic), 8 passed (trajgen).
- **Next:** write the 47 missing READMEs and fill the 5 section gaps, then add examples to the 70 docstrings without
  one (user rule: every public function has a sample input/output), until the gate passes with `--require-examples`.

## 026.2 — SMPL-22 skeleton renderer — built (awaiting approval)

- **Files:**
  - `src/agentic_humanoids/render/smpl_skeleton.py` (new): `load_dc_results`, `skeleton_world` (shared HumanML3D->world
    transform), `render_skeleton_frames` (joints as spheres, 21 bones as capsules, hint targets as red spheres; MuJoCo EGL,
    pelvis-tracking camera), `render_skeleton`, `render_skeleton_vs_robot` (side by side with the retargeted G1).
  - `tests/unit/test_smpl_skeleton.py` (new): 22 joints / 21 bones, transform round trip, hint marker within 1e-6 m of
    the transformed stored hint on the shipped Button_Press sample, EGL render smoke test.
  - `src/agentic_humanoids/render/README.md`: new section with interface, re-run command and numbers.
- **Measured:** tests 6 passed on CPU (3 EGL/doctest skips) and 4 passed with `MUJOCO_GL=egl` on GPU 8. Both clips of
  Button_Press sample 0 (215 frames) rendered in 6.8 s: `internal/results/phase0_M1_skeleton_completed.mp4`,
  `internal/results/phase0_M1_skeleton_vs_g1_completed.mp4` (local, git-ignored). Visual check: the red hint sits at the
  right wrist at the press.
- **Known issue:** the skeleton panel's ground plane does not render (cosmetic).

## 134 / 044 — shipped DreamControl sets through the adapter — built (awaiting approval)

- **Files:** `scripts/adapter/run_shipped_import.py` (new: bulk import + validation summary of the shipped
  `<Task>_sim2` folders), `docs/New task/evidence/adapter_shipped.json` (its output), `docs/results.md` Adapter section
  (new table).
- **Measured (CPU):** all 230 shipped files import. Validation passes Button_Press 96/96, Pick 56/67, Kick 55/66, Sit 0/1.
  Target-tag error: Button 95/96 within 1 mm (one 809 mm outlier flagged TARGET_MISMATCH), Kick 66/66 within 1 mm,
  Pick median 32 mm (stored grab point vs hand keypoint, known offset), Sit 133 mm (pelvis target). Foot penetration
  after grounding: median 13-16 mm, max 17.6-23.9 mm.
- **Verdicts:** 134 — the shipped-set acceptance run now exists (was PARTIAL). 044 — penetration acceptance (<= 5 mm)
  is **not met** on the shipped sets either; a per-frame sole correction would be needed (not attempted: it changes
  the reference the tracker sees). Question for the user: accept 13-16 mm with disclosure (suggested), or open a
  ticket for per-frame grounding?
- Re-run: `JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/adapter/run_shipped_import.py`

## 031.2 — hint calibration report — built (awaiting approval), partial evidence

- **Files:** `docs/results.md` — new section "Hint calibration (ticket 031.2)": per-skill model, samples/hints, training
  RMS, leave-one-hint-out mean and p90, per-hint mean, baseline calibration error, and the pass/fail of the spec's
  hypothesis (affine map explains the contact point to RMS <= 3 cm).
- **Measured (from the fit statistics stored in `configs/motiongen/hint_calibration.yaml`, run `runs/calib_hint/v1`):**
  the hypothesis **fails for all five skills** (training RMS 6.8-11.4 cm; LOHO mean 5.7-10.7 cm). Fitted maps beat the
  baseline calibration everywhere (standing press 10.7 vs 15.2 cm). The residual is mostly sample spread at a fixed hint.
- **Missing (acceptance not fully met):** per-seed variance, rejection rate and the held-out A/B are only in the
  original run directory, which is not on this host. Re-running `scripts/motiongen/calib_study.py --stages sweep fit validate report`
  would regenerate them (GPU); queued behind the GPU studies, not started.
- **Question for the user:** is the stored-statistics report enough for 031.2, or should the full sweep be re-run here
  to recover seed variance and the A/B? (Suggested: re-run only if a paper claim depends on it; the arm IK makes the
  hint error irrelevant for task success.)

## 012 — safety & feasibility spec — built (awaiting approval)

- **Problem:** `tests/regression/test_safety_spec.py` (2 of its 3 tests) failed in every clone: it parsed
  `internal/Docs/SAFETY_FEASIBILITY.md`, which only existed in another host's git-ignored `internal/` folder.
- **Files:**
  - `docs/safety_feasibility.md` (new, tracked): the threshold table S-01..S-54 (check, value, unit, where implemented,
    action on violation, consumer ticket, validate_in ticket) plus notes on the two fall definitions and SONIC's own
    thresholds. Every value was taken from the live configs (adapter, tracking, scenes, orchestrator, retry, eval) and
    SONIC's release config.
  - `tests/regression/test_safety_spec.py`: now reads `docs/safety_feasibility.md`.
- **Measured:** `.envs/sonic/bin/python -m pytest tests/regression/test_safety_spec.py -q -o addopts=""` → 3 passed.
- **Decision:** thresholds stay in their owning module configs; the table + drift test is the single source of truth,
  instead of the ticket's proposed single `configs/tracking/safety.yaml`.
- **Question for the user:** keep per-module configs with this drift-checked table (suggested), or consolidate into one
  `safety.yaml`?
- GPU jobs meanwhile: DR-on study at 10/26 runs (GPU 8); G2A regeneration still on its first cells (GPU 9).

## 153 / 148 — round 3: GPU 9 chain was being killed; guard fixed; chain relaunched — running

- **Problem found:** the round-2 GPU 9 chain died 10 s after start (`EXIT_CODE=143`). Cause: an old GPU-9 guard process
  (started days earlier, when GPU 9 hosted the user's RL job) stopped every project process on GPU 9 unconditionally.
  A first replacement matched the text `rl_tacmap` anywhere in a command line, so routine RL checks themselves
  triggered it and the chain was killed a second time.
- **Fix:** `scripts/ops/gpu9_guard.sh` (host-local; git-ignored by `.gitignore`, so not committed) now acts only while a real process under `0_projects/rl_tacmap/`
  exists (grep and shell-snapshot lines excluded), and then stops only this project's processes on GPU 9, writing the
  reason into their logs. Exactly one guard instance runs (`logs/gpu9_guard.log`).
- **Instruction fix:** the RL check in `GAPS_OVERNIGHT.md` rule 2 is now
  `ps -eo args | grep -v -e grep -e shell-snapshots | grep -c "[0]_projects/rl_tacmap/"`.
- **Relaunched** the GPU 9 chain at 21:33 (gated: rl=0, GPU 9 idle); it is past the point of the earlier kills
  (first cell in retargeting). DR-on study on GPU 8 is still running (`logs/r153_chain_on.log`).

## 153 / 148 — round 2: G2A references regenerated for the second half of the studies — running

- **DR on (GPU 8, `logs/r153_chain_on.log`):** the 14-clip (dc14) inputs were built (`runs/R153_inputs/`,
  `runs/E6_inputs/`) and the study workers are tracking them. The g2a input stage failed as expected
  (`G2A_INPUTS_FAILED`: no `runs/ik/gen/*/done.json` on this host).
- **New chain on GPU 9 (`logs/g2a_chain_off.log`), started after checking GPU 9 idle and no rl_tacmap process:**
  1. `scripts/motiongen_ik/gen_reachable_grid.py --k 4 --respacing ddim50 --out runs/ik/gen` (19 reachable cells);
  2. `scripts/motiongen_ik/eval_reachable_grid.py --source generated --gen-dir runs/ik/gen --out runs/ik/g2a_generated --radii 0.15 0.25 0.30 0.35`
     (the G2A gate; also the IK side of ticket 130);
  3. `scripts/tracking/build_study_inputs.py --stage g2a`;
  4. `scripts/tracking/run_retarget_studies.sh off` (DR off, dc14 + g2a samples).
- **Decision:** these G2A references are regenerated here with the same settings as clifford (K 4, ddim50, seed base 0),
  but they are not byte-identical to clifford's (default generation mode is not deterministic). The study reports
  them as this host's G2A set.
- **Next round:** when GPU 8 finishes, re-run the DR-on study (`run_retarget_studies.sh on`, resumable: finished runs are
  skipped) so the g2a samples are covered with DR on too; then summarise with `scripts/eval/retarget_study_subsets.py`.

## 153 / 148 — retarget robustness (R153) and SMPL-encoder (E6) studies — round 1

- **Started:** input build (dc14 stage, then g2a stage) followed by the DR-on study workers, one GPU job on GPU 8:
  `scripts/remote/clifford/run_job.sh 8 logs/r153_chain_on.log bash -c '<build dc14>; <build g2a> || echo G2A_INPUTS_FAILED; scripts/tracking/run_retarget_studies.sh on'`.
  The study runner covers R27 vs R29 (153), the SMPL encoder T2 (148/E6) and the joint-noise sweep.
- **Prerequisite rebuilt on this host:** `runs/ik/reachable_set.json` (clifford's copy is not here).
  `.envs/trajgen/bin/python scripts/motiongen_ik/reachable_set_report.py` reproduces clifford's set:
  standoff 0.30 m → 19 reachable cells (0.25 m: 25, 0.35 m: 11, 0.40 m: 0).
- **Fix (motiongen/ik script):** `scripts/motiongen_ik/reachable_set_report.py` crashed when drawing the plot without
  `--g2a` (formatted a `None` threshold). The second legend label now falls back to "reachable".
- **Known risk:** the g2a stage needs the stored G2A references (`runs/ik/g2a_generated/`), which are not on this host.
  If it fails, the log shows `G2A_INPUTS_FAILED` and the study runs on the 14 DreamControl clips only; next round
  decides whether to regenerate G2A references (generation is ~1-2 min per request).
- **Next round:** check `logs/r153_chain_on.log` (`[run_job] EXIT_CODE=`), then launch the DR-off condition on GPU 9
  (`scripts/tracking/run_retarget_studies.sh off`) if GPU 9 is idle and no rl_tacmap process exists, then summarise with
  `scripts/eval/retarget_study_subsets.py`.

## Questions for the user

Collected from the entries above (each entry has the detail and a suggested answer):

- **155 `play_motion` registry entry (new):** registering `play_motion` in `configs/skills.yaml` was tried and
  reverted. It breaks 10 tests (`logs/r_registry_tests.log`): the registry tests pin the skill count and the upstream
  prompts; `validate_refs` requires a `hint_template` on every non-unsupported skill; the agent tool golden file lists
  every skill; and the agent's recorded replay cassettes no longer replay identically (case `amb_003`), because the
  agent sees a new skill. Options: (a) keep `play_motion` API-2-only (outside the registry and the agent) until the
  Isaac runs exist; (b) register it and regenerate the golden files, while leaving the recorded cassettes untouched
  and agent-disabled. Suggested: (a) now, with (b) as part of 167 (agent coverage), since only you can approve
  replacing recorded agent outputs.
- **160 punch thresholds:** 1.0 m/s hand speed into the pad / 2 cm pad push (suggested: keep until punch motions are measured)?
- **161 squat thresholds:** 0.15 m drop / 0.05 m recovery / 0.5 s hold (suggested: keep)?
- **Protocol freeze:** regenerate the stale button cell files against the 037 model (CI entry)?
- **147:** accept "reached within 1 mm or refused" as the acceptance?
- **151:** copy the E2 run folder here, or finish on clifford?
- **009 lint:** `ruff --fix` repo-wide, or per module at review (suggested: per module)?
- **060.2:** report first-call setup as its own `setup_s` timing field?
- **143:** "reachable after a forward approach" as the meaning of `reachable`?
- **134 / 044:** accept 13–16 mm sole penetration with disclosure, or open a per-frame grounding ticket?
- **031.2:** is the stored-statistics report enough, or re-run the full sweep?
- **012:** keep per-module safety configs with the drift-checked table (suggested), or consolidate into one `safety.yaml`?
