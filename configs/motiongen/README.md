# `configs/motiongen/`

Configuration files (YAML, validated by the owning module's pydantic models). Every tunable number lives in `configs/`; the owning module is named in each file's header comment.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `bench.yaml` | Generation benchmark (issue 049) target grids. Loaded by agentic_humanoids.motiongen.bench.load_bench_config(). |
| `calib_pick_ground.yaml` | Provisional hint -> hand calibration for pick profile ground (scripts/motiongen/pick_experiments.py calib, |
| `calib_pick_side_approach.yaml` | Provisional hint -> hand map for pick_side_table (walk-up side grasp): constant offset fitted on the 67 shipped |
| `calib_pick_side_stand.yaml` | Provisional hint -> hand calibration for pick profile side_stand (scripts/motiongen/pick_experiments.py calib, |
| `calib_pick_top_stand.yaml` | Provisional hint -> hand calibration for pick profile top_stand (scripts/motiongen/pick_experiments.py calib, |
| `calib_press_button_stand.yaml` | Provisional hint->hand calibration for press_button_stand (scripts/motiongen/calibrate_hint.py --model height_affine; NOT the |
| `example.yaml` | Sample config for group 'motiongen' (stub: modules define their own pydantic models and files). |
| `free_motion_probe.yaml` | M0e probe: free-text (no spatial hint) OmniControl quality. Loaded by |
| `hint_calibration.yaml` | 031.2 hint -> robot-hand calibration set (scripts/motiongen/calib_study.py --stages fit --write; fit code |
| `ik.yaml` | motiongen/ik: reachability map (issue 037) + target-correcting arm IK (issue 130). Loaded by |
| `latency_study.yaml` | Issue 033.2 full latency-reduction study (EXPERIMENT config; generate_motion never reads this file, library |
| `motiongen.yaml` | motiongen module configuration (every tunable number lives here, not in code). `fake_generator` (M2): the CPU `FakeGenerator`'s contact window. |
| `constraint_presets.yaml` | M1 constraint presets: the OmniControl spatial hint of every generated skill as data (joint, frame window, position in robot axes fwd/left/up, contact-frame rule), built by `motiongen.constraints.build_control`; bit-identical to the `hints.TEMPLATES` functions (parity test). `preset_impl: constraints` (default) or `legacy`. Skills name a preset in `configs/skills.yaml`. |
| `pick.yaml` | Pick generation (issues 038 side grasp, 039 top grasp, 040 ground pick): every tunable number of |
| `pick_bench.yaml` | Pick benchmark grid (issues 038/039/040) for scripts/motiongen/pick_experiments.py. robot_base targets (x forward, |
| `profiles.yaml` | M2 generation profiles: `pipelines` (catalogue pipeline id -> reach profile + `variant -> bundle`), `bundles` (generator, contact rule + `rule_params`, refine, IK, importer, hint map, sampling, extra gates, config, bank: one named profile per step), `not_generated`, `generator_impl` (`legacy` until `tests/gpu/test_generator_parity.py` passes). Loaded and validated by `motiongen.profiles.load_profiles`; the press freeze windows and retarget filters live here (moved from `motiongen.yaml retarget`). |
| `ranking.yaml` | Candidate filtering & ranking (issue 131). Loaded by agentic_humanoids.motiongen.ranking.load_ranking_config(). |
| `refine_equivalence.yaml` | 032.3 stand-refine upstream equivalence (src/agentic_humanoids/motiongen/refine_equivalence.py, |
| `sampling.yaml` | Recommended default sampling for generate_motion (issue 033.2), merged first into every request |
