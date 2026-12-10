# motiongen: target-conditioned DreamControl generation (API-1 core)

> Interface as of this snapshot. This module is still being extended; the docstrings carry runnable examples.

`src/agentic_humanoids/motiongen/`. **Env:** `.envs/trajgen` (py3.10, torch, JAX, PyRoki) plus one GPU for live
generation. The pure-Python parts import in every env: `registry`, `hint_frame`, `hints`, `sampling`, `config`,
`mirror`, `convert`, `ranking`, `cache`, `bench`, `latency`, `profiles`, `profile_impls`, `generators` (+ the
`FakeGenerator`), and the request-checking, cache and bank paths of `api`. `retarget` (the neutral Retargeter and the
contact rules) needs the trajgen env. The upstream tree `submodules/DreamControl/TrajGen` is read but never edited.

Sub-pages: [motiongen/ik](motiongen_ik.md) (reachability + arm IK) and
[motiongen/service](motiongen_service.md) (HTTP service and client).

## Purpose

This module turns "press the button at (x, y, z)" into one validated, SONIC-ready G1-29 `CanonicalMotion`, plus
K ranked candidates.

## How it works

```
MotionRequest -> catalogue lookup (configs/skills.yaml: skill -> motion.pipeline)
  -> api.route: profiles.yaml pipelines.<pipeline> -> its reach profile picks the variant -> variants.<variant> = BUNDLE
  -> resolve target to robot_base + choose arm (right y <= 0 | left y > 0: generate mirrored target)
  -> reachability gate (the bundle's reach profile, ms) -> TARGET_UNREACHABLE without sampling
  -> mode: cache_first (exact key, incl. the skill's spec hash) | bank_only (bank profile: nearest motion + IK) | live:
     the bundle's generator (generators/: dreamcontrol | fake | registered plug-ins) -> K candidate dicts
       dreamcontrol: hint_map profile (robot target -> HumanML3D hint) -> constraint preset -> OmniControl sampler
       -> Retargeter (PyRoki, 27 DoF) + contact_rule profile (contact frame, freeze, filters) -> refine profile
     -> import_task profile (adapter importer: 27->29, +0.035 m, phases) -> mirror (left arm) -> ik profile (arm IK)
     -> adapter validation -> extra profile (gates) -> ranking (best of K) -> place in world
     -> runs/motiongen/requests/<id>/{motion.npz,result.json}
```

**One path for every skill (M2).** Nothing in `motiongen` branches on a skill id. What differs between skills is data:
the catalogue entry (prompt, constraint preset, pipeline id) and a *profile bundle* in
`configs/motiongen/profiles.yaml` that names one implementation per step:

| profile kind | names in use | what it decides |
|---|---|---|
| `generator` | `dreamcontrol`, `fake` (`kimodo` is registered as a stub, named by no bundle) | who makes the K candidates (`generators.register_generator` adds one) |
| `contact_rule` (+ `rule_params`) | `max_forward_reach` (press), `nearest_to_constraint` (picks), `none` | contact frame, freeze window, retarget-stage filters (`retarget.py`) |
| `refine` | `press_approach`, `press_stand`, `prepend_blend`, `none` | refinement after the retarget |
| `reach` (per pipeline) | `press_depth`, `stance_search`, `none` | variant selection + the 037 gate |
| `ik` | `arm_target`, `arm_carry`, `none` | target-correcting arm IK after import |
| `import_task` | `Button_Press`, `Pick` | the adapter importer |
| `hint_map`, `sampling` | `skill`, `pick_profile` | robot -> hint-frame map and sampling-option layering |
| `extra` | `none`, `pick_grasp` | extra metrics and gates after IK |
| `config`, `bank` | `motiongen` / `motiongen_pick`; `button` / `pick` | the config the request runs with (and hashes); the `bank_only` source |

A new behaviour is a function registered with `profiles.register_<kind>(name, fn)` and named in a bundle; `api.py` does
not change. A new skill that reuses existing behaviour is YAML only (a catalogue entry + a pipeline entry), which
`tests/contract/test_generate_motion_generic.py` demonstrates with the `FakeGenerator`.
`tests/unit/test_no_legacy_routing.py` fails if a routing table (`SKILL_VARIANT`, `VARIANT_SKILL`, `PIPELINE_IDS`,
`PICK_SKILLS`, ...) comes back under `src/`.

**Generator implementations.** `profiles.yaml generator_impl` selects how `DreamControlGenerator` runs: `legacy` (the
default) calls the pre-refactor engines (`pipelines/button.ButtonEngine`, `pick/pipeline.PickEngine`), so generation is
unchanged; `generic` runs the profile-driven path (hint map -> sampler -> `Retargeter` + contact rule -> refine profile).
On CPU, with a stored sampler output and stored retarget solves, `generic` equals `legacy` exactly for all six bundles
(`tests/unit/test_motiongen_generator_equivalence.py`). The GPU gate (`tests/gpu/test_generator_parity.py`: K = 8, fixed
seeds, max |dq| = 0, and the same accepted count on the 81-request press grid) has been written but NOT run yet; switch
to `generic`, and delete the engines, only after it passes.

* **Main press mode:** `press_button_stand`, a stand-in-place reach with the pelvis held, followed by arm IK.
  `press_button` (walk up, then press) is the root-drift ablation.
* The generator alone misses the target by centimetres to decimetres. The arm IK post-pass removes the miss
  when the correction is at most `ik.max_correction_m` (0.30 m).
* Ranking (`ranking.py`, `configs/motiongen/ranking.yaml`): hard gates plus weighted, saturating score terms.
  Lower is better.

## Public interface

```python
from agentic_humanoids.motiongen.api import generate_motion, load_models
models = load_models()           # load_models(cfg: dict | None = None, *, eager: bool = True) -> LoadedModels; once per process
res = generate_motion({"skill_id": "press_button_stand", "seed": 0, "num_candidates": 8,
                       "target": {"position": [0.30, -0.15, 1.0], "frame": "robot_base",
                                  "frame_pose_world": {"pos": [0, 0, 0]}}}, models=models)
res.state.value, res.selected_index, res.motion_path   # 'SUCCEEDED', i, 'runs/motiongen/requests/<id>/motion.npz'
res.candidates[res.selected_index].ee_error_mm         # FK contact error after IK (mm)
```

`generate_motion(req, *, models=None, cfg=None) -> MotionResult` never raises for request or generation errors.
It returns `FAILED` with INVALID_REQUEST, UNKNOWN_SKILL, TARGET_UNREACHABLE (`detail.reason` out_of_reach |
near_limit | below_floor), GENERATION_FAILED or NO_FEASIBLE_CANDIDATE. Request and response fields are in
[apis.md](../apis.md#api-1-generate_motion). It handles one request at a time per process.

`expected_config_hash(req, cfg=None) -> str` returns the hash of the configuration `generate_motion` runs a request with
(its `provenance.config_hash` when the result records one; it covers the bundle's config (pick bundles: with
`pick.yaml` attached) plus the ranking, IK, sampling, profiles and skill-catalogue files), and
`hint_files_sha16(req, cfg=None) -> str | None` a digest of the bytes of the hint-calibration files (the bundle's
hint map: `skill` = the skill's map file; `pick_profile` = every file named in `pick.yaml`; the hash only names them). Both run without a model in either environment; the benchmark's candidate cache
uses them to refuse stored candidate sets made with another configuration.

Target-free requests (M3, `free_motion`): `MotionRequest.target` is optional and `MotionRequest.text` carries the
prompt of a `text_mode: free` skill. `api.check_text_and_target(req, catalogue_spec, cfg)` refuses `missing_target`,
`target_not_accepted`, `missing_text`, `text_too_long` and `text_not_accepted` (INVALID_REQUEST); `api.resolve_target`
returns a `ResolvedTarget` with `target_free=True` (robot pose only); the job reaching the generator has
`target_gen_rb=None`. `DreamControlGenerator._free` is the text-only path (OmniControl `hints=None` -> retarget with
contact rule `none` -> refine profile), used for every target-free job whatever `generator_impl` is;
`FakeGenerator` serves target-free jobs on the CPU. New profiles: `import_task: Free`
(`convert.free_candidate_to_motion`, adapter task `Free`) and `hint_map: none`. `_post` skips the target, contact
metrics and IK for such requests; ranking then uses validation and smoothness terms only.

Routing and generators (M2): `api.route(req) -> Route` (skill, pipeline, variant, bundle, resolved target, reach
verdict, effective config; no model), `profiles.{load_profiles, bundle_for, pipeline_for, generation_status,
generatable_skills, bundle_skills, register_profile, resolve, rule_params}`, `generators.{get_generator,
register_generator, GenerationJob, MotionGenerator, check_run}` (a generator returns `{"candidates", "timings", "meta"}`;
candidate keys in `generators.base.CANDIDATE_KEYS`), `generators.fake.FakeGenerator` (CPU),
`generators.kimodo.{KimodoGenerator, NEEDED, NOT_IMPLEMENTED, not_implemented_error}` (M12 stub; see
[Kimodo generator (M12)](#kimodo-generator-m12)), `retarget.{Retargeter,
make_postprocess}` (trajgen). `LoadedModels.generators` (name -> instance) overrides the registry, e.g. to run API-1 on
the `FakeGenerator` in CPU tests.

Lower-level entry points: `constraints.build_control(preset, target)` / `constraints.load_presets()` (M1 hint builder), `pipelines.button.generate_button_candidates(target, frame, variant, seed, K,
params=...)` (raw 27-DoF candidates, no IK or ranking), `ranking.rank(list[RankCandidate]) -> RankedResult`,
`cache.MotionBank`, `mirror.mirror_motion`, `registry` (skill lookup and aliases), `api.request_reachability(req)`
(model-free 037 pre-flight), `api.resolve_target(req)`, `calibration.{calibration_cfg, calibration_overrides, with_calibration}`.

### Skills (`configs/skills.yaml`)

`configs/skills.yaml` is the version-2 skill catalogue (M1, [skills](skills.md)); `registry.load_registry()` returns its
legacy view, unchanged for every skill. Hints come from the skill's constraint preset in
`configs/motiongen/constraint_presets.yaml`, built by `constraints.build_control` (bit-identical to the old template
functions, which stay as the parity oracle).


| skill_id | status | agent | note |
|---|---|---|---|
| `press_button` | supported | yes | walk up, press, retract (upstream Button_Press_sim) |
| `press_button_stand` | supported | yes | pelvis held, stand in place (upstream Button_Press_real) |
| `reach` | experimental | no | press schedule without the retract |
| `pick_side_table` | experimental | no | `options.variant`: `stand` (main table mode), `approach` (walk up), `auto` |
| `pick_top_table` | experimental | no | top approach, palm-down IK fallback |
| `pick_ground` | experimental | no | walk + crouch; grasp points at least about 0.25 m above the floor |
| `kick_ball`, `sit` | unsupported | no | scene and detector only, no generator |
| `play_motion` | experimental | yes | plays a shipped SONIC example clip by name through API-2 (`target_kind: named_clip`); nothing is generated |
| `rotate_wrist` | experimental | no (agent loop tool) | `pipeline: mechanical`: the orchestrator turns one wrist joint from the current pose (`orchestrator/wrist.py`); nothing is generated |
| `free_motion` | experimental | no (agent loop tool) | M3: `target.kind: none`, `motion.text_mode: free`; text-only DreamControl (`pipeline: free`), executor `orchestrator/executors/free_motion.py`, detector `fall_guard` |

`api.generatable_skills()` lists what `generate_motion` actually runs (skills whose pipeline has a `profiles.yaml`
entry): `press_button`, `press_button_stand`, the three pick skills and `free_motion`. `reach` is listed under `not_generated` in
`profiles.yaml` (no press-hold refine yet), so it answers INVALID_REQUEST `no_pipeline` with that reason (the API-1
service validator, `service/validation.skill_variant`, answers the same case with `skill_not_generatable`).

`options.variant` is checked by the pipeline's reach profile for every skill. Since M2 this includes the presses: a
variant the pipeline does not have (e.g. `press_button` with `variant: "stand"`) answers INVALID_REQUEST
`unknown_variant`, and `auto` or no variant lets the reach profile decide. Before M2 the press path ignored
`options.variant`; no caller in `src/`, `scripts/` or the services passes one for a press.

| skill | pipeline | variant -> bundle |
|---|---|---|
| `press_button` | `button_approach` (reach `press_depth`) | `approach` -> `press_approach` |
| `press_button_stand` | `button_stand` (reach `press_depth`) | `stand` -> `press_stand` |
| `pick_side_table` | `pick_side` (reach `stance_search`) | `stand` -> `pick_side_stand`, `approach` -> `pick_side_approach` |
| `pick_top_table` | `pick_top` (reach `stance_search`) | `stand` -> `pick_top_stand` |
| `pick_ground` | `pick_ground` (reach `stance_search`) | `approach` -> `pick_ground` |
| `free_motion` | `free` (reach `none`) | `free` -> `free` (text-only, contact rule `none`, import task `Free`) |

`provenance.extra` records `variant` and `bundle` (pick bundles also `profile`, `kind`, `grasp_mode = "attach"`) and,
for live results, `generator` (`{name, impl}`). TARGET_UNREACHABLE carries `detail = {reason, margin_m, arm, variant,
bundle}` (+ `profile` for picks).

Picks use the **attachment grasp**: the palm point reaches the grasp point, and the simulator welds the object.

### Sampling parameters (`MotionRequest.options.sampling`)

`seed` (0), `num_candidates` K 1..32 (8), `respacing` (`ddimN` or a list; the default is `ddim100` from
`configs/motiongen/sampling.yaml`), `guidance_scale` (0, 10] (the stand skill uses 0.5), `guide_steps` (the stand
skill uses the short final burst `{steps: 10, final_steps: 100, final_t_below: 1}`, about 30 % faster per request; the
walk-up keeps the upstream schedule), `cfg_scale` (2.5). A skill's `guide_steps` schedule
(`generation.skill_sampling`) is tied to the respacing it was validated with (`ddim100` for the stand): a request whose
`options.sampling.respacing` differs from it and that sets no `guide_steps` drops the stand's short burst and gets the
shared `sampling.yaml` schedule (10 / 500 / 10; `ddim50` with the burst was rated infeasible in 033.2); an explicit
`{respacing: ddim100}` keeps the burst. Pass `guide_steps` to choose a schedule explicitly.

### Modes

`live` (the default; every headline number), `cache_first` (exact-match replay of an earlier live request;
same skill and bundle, mm-rounded target, seed, K, config and model, and the same `skills.spec_hash` of the skill:
editing another skill in the catalogue keeps the entry, editing this one misses), and `bank_only` (nearest precomputed
motion, re-targeted by IK, gated like a live candidate; for interactive demos only). Bank entries are keyed
`<skill>:<bundle>`; the pre-M2 keys (`<skill>`, `<skill>:<pick_profile>`) are still read, and
`scripts/tools/rekey_bank.py` rewrites an index to the new keys (cache entries made before M2 miss once). Every result records
`provenance.extra.source`, which is `live | cache | bank | none`. Build a bank from a benchmark run:
`.envs/sonic/bin/python scripts/motiongen/build_bank.py --from-bench runs/bench/generation/v1 --version v1`.

`options.prompt` (press skills, `live` / `cache_first`) replaces the skill's text in the sampler; the target still sets
the spatial hint. It is part of the cache key and recorded in `provenance.prompt`; limits in
`configs/motiongen/prompt.yaml`.

### Determinism

`generation.deterministic` in `configs/motiongen/motiongen.yaml` defaults to off. With `xla: true`, two identical
requests give byte-identical joints, at the cost of a retarget about 4.6x slower (measured). Without it, only the
PyRoki/JAX retarget is non-deterministic (about 1e-4 rad), and the refine amplifies that to about 0.04 rad.
Call `load_models` before any other GPU code in the process.

## Kimodo generator (M12)

`generators/kimodo.py` registers `kimodo` in the generator registry as a **stub**. No Kimodo repo or API has been
handed to this project, so the stub calls nothing and guesses no API. `KimodoGenerator.generate` and `.load` raise
`AHError` with `GENERATION_FAILED`, `retryable = false`, `stage = generate` and
`detail = {reason: "not_implemented", generator: "kimodo", needed: {...}, skill_id, bundle, doc}`. A bundle with
`generator: kimodo` therefore makes `generate_motion` return `FAILED` with that error before `api._post` runs.
`caps()` reports nothing: 0 frames, 0 fps, `text_only = false`, `spatial_constraints = false`, `joints = unknown`.
The 14 canonical error codes have no `NOT_IMPLEMENTED`, and adding one would change `common` (ADR-10). So "not
implemented" is `GENERATION_FAILED` with `detail.reason = "not_implemented"`. No bundle in `profiles.yaml` names
`kimodo` yet.

What is needed from Kimodo before the stub can become a generator. The table matches `kimodo.NEEDED` and the error's
`detail.needed`, and `tests/unit/test_generator_registry.py` keeps the two equal:

| key | needed |
|---|---|
| `repo_or_api` | Which Kimodo to integrate: the repo and commit (or a service URL), and the call that turns a text prompt (and constraints, if any) into a motion |
| `output_layout` | What that call returns: G1 robot joints (joint count and order, root position, root quaternion order, fps, clip length), or a human skeleton (which skeleton, joint order, units, fps) |
| `retarget` | Whether the PyRoki human-to-G1 retarget is needed. Only a human-skeleton output needs it; robot joints go straight to the importer |

`docs/motion_generation_options.md` section 2 has notes from reading one Kimodo checkout. The code was not run here.
Those notes say the G1 checkpoints write 29 G1 joints in MuJoCo order plus root xyz and a wxyz root quaternion, at
30 Hz, at most 10 s per prompt. If that output is confirmed, no retarget is needed, and two places in API-1 still
differ:
* candidates are 27-DoF DreamControl dicts (`generators.base.CANDIDATE_KEYS`, `q27`). A 29-DoF output either goes
  through `adapter.joint_map.map_29_to_27`, which is exact only when waist roll and pitch are 0 (the adapter rejects
  non-zero values unless `arm_reik` is configured), or needs a 29-DoF importer profile;
* the importers' phase schedules assume 20 fps and a DreamControl-length clip, so a 30 Hz clip needs resampling or
  its own `import_task` profile.

Neither change is made here. It depends on the answers above. Once the stub becomes a real generator, it is a
registered factory plus bundles naming it (`generator: kimodo`), and `api._post` does not change. A second generator
already plugs in this way in `tests/unit/test_generator_registry.py`. Its own environment would come from
`scripts/env/install_kimodo_env.sh`, which is planned and not written yet.

## Configs read

`configs/motiongen/motiongen.yaml` (paths, sampler, hint frame, refine, IK post-pass, cache/bank dirs),
`configs/motiongen/profiles.yaml` (pipelines, profile bundles, `generator_impl`; the press freeze windows and
retarget filters moved here from `motiongen.yaml retarget`),
`configs/skills.yaml`, `configs/motiongen/constraint_presets.yaml`, `configs/motiongen/{sampling,ranking,ik,pick,bench}.yaml`, `configs/motiongen/{latency_study,refine_equivalence,pick_bench,free_motion_probe}.yaml`
(experiments and probes only),
`configs/motiongen/calib_*.yaml` (provisional hint calibrations, the defaults), `configs/motiongen/hint_calibration.yaml`
(031.2 calibration set; the walk-up skill `press_button` uses its map by default (its `hint_frame.per_skill` entry names
it with `calibration_key`; `motiongen.calibration.default_keys()` lists the keys the default configs read, and re-fitting
one of them changes live generation at once); other keys are read only when switched on with
`motiongen.calibration.calibration_overrides` / `with_calibration` (pass `generate_motion(..., cfg=calibration_cfg())`
as well, so switched results get their own config hash and cache keys)), `configs/adapter/adapter.yaml`. The OmniControl
checkpoint path is `paths.checkpoint` (`assets/dreamcontrol/omnicontrol_ckpt/model_humanml3d.pt`).

## Scripts

`scripts/motiongen/run_generate.py` (one request from the command line), `bench_generation.py` (benchmark grid),
`build_bank.py` / `bank_eval.py`, `exp_latency_sweep.py`, `calibrate_hint.py`, `determinism_probe.py`,
`render_m2a.py` (clip, sonic env), `m2a_report.py`, `calib_study.py` + `calib_report.py` (031.2 hint -> hand calibration study),
`latency_study.py` / `latency_sonic.py` (033.2), `run_button_pipeline.py` / `render_candidates.py` (raw candidates),
`pick_experiments.py` / `pick_report.py` / `render_pick_clip.py`, `refine_equivalence_probe.py`, `probe_free_motion.py`
(M0e free-text probe), `ref_generate.py`,
`smoke_retarget.py`; `scripts/tools/rekey_bank.py` (M2: bank index keys -> `<skill>:<bundle>`). `run_generate.py` flags: `--skill`, `--target X Y Z` (repeatable), `--seed`, `--k`, `--respacing`,
`--mode`, `--no-ik`, `--save-candidates`, `--prefix`.

```bash
services/motiongen_server/run_gpu.sh <gpu> logs/motiongen_demo.log .envs/trajgen/bin/python \
  scripts/motiongen/run_generate.py --skill press_button_stand --target 0.30 0.20 1.1
```

## Tests

```bash
# CPU (sonic or trajgen; about 1.5 min) + doctests of the pure modules
PYTHONDONTWRITEBYTECODE=1 .envs/sonic/bin/python -m pytest -p no:cacheprovider -o addopts='' -q tests/unit/test_motiongen_*.py \
  tests/unit/test_run_button_pipeline_cli.py tests/unit/test_no_legacy_routing.py tests/contract/test_generate_motion_generic.py \
  tests/unit/test_generator_registry.py
# CPU, trajgen only (JAX): contact rules == the pre-M2 post-processes on stored solves; generic == legacy generator
.envs/trajgen/bin/python -m pytest -q tests/unit/test_motiongen_postprocess_parity.py tests/unit/test_motiongen_generator_equivalence.py
# GPU (trajgen, minutes): sampler == upstream CLI, pipeline regressions, determinism
services/motiongen_server/run_gpu.sh <gpu> logs/motiongen_gpu_tests.log .envs/trajgen/bin/python -m pytest -p no:cacheprovider \
  -o addopts='' -q -rA tests/gpu/test_motiongen_sampler.py tests/gpu/test_motiongen_pipeline.py tests/gpu/test_motiongen_pipeline_determinism.py -m gpu
# GPU, M2 gate (not run yet): generic == legacy DreamControlGenerator, K = 8, fixed seeds; see the file for the
# pre-refactor capture
scripts/remote/clifford/run_job.sh <gpu> logs/m2_parity.log env PYTHONPATH=src .envs/trajgen/bin/python -m pytest \
  -p no:cacheprovider -m gpu tests/gpu/test_generator_parity.py -s
```

The sampler equivalence test needs a reference made on the same machine by the unmodified upstream CLI
(`scripts/motiongen/ref_generate.py`), because different GPUs give different diffusion numerics.

## Limitations

* Latency: a live K=8 request took 133 s (median, stand) and 76 s (walk-up) on an RTX 3090 under host load
  (measured). The stand figure was measured with the upstream guide schedule, before the stand skill switched to the
  short final burst; in the 033.2 study the timed stand requests took 79 s with the burst vs 121 s with the upstream
  schedule (medians of 4 requests per setting; about 30 to 50 s saved per request). The first retarget in a process
  compiles JAX for 2-3 min, and the persistent cache cannot store it (host callbacks), so keep one warm process (the
  API-1 server).
* The stand refine differs from the shipped upstream file by up to 0.060 rad, above the proposed 0.036 rad bound
  (on this pytorch_kinematics 0.10.0 stack; it reproduces bit-exactly on the 0.7.x stack it was made with, and the
  test uses bounds measured over 20 float environments). The walk-up refine reproduces its file (0.014 rad).
* Hint calibrations (`calib_*.yaml`) are provisional fits. Targets outside the upstream hint boxes are
  extrapolated and corrected by the IK. The 031.2 study (`scripts/motiongen/calib_study.py`) measures the hint -> hand map
  per skill; its maps clip hints to the measured range (`clipped` in `provenance.extra.hint`). The walk-up skill uses
  its map by default (held-out A/B: pre-IK error 8.6 -> 4.4 cm); the stand and pick skills keep their files (no gain
  from the fitted maps).
* `pick_top_table` needs the palm-down IK fallback (0/10 from diffusion alone, measured). `pick_ground` fails for
  grasp points 0.9 m or more ahead. Table clearance is not modelled.
* Default mode is not bitwise deterministic (see above).
* Free text without a hint (M0e probe, 20 prompts x K = 4, one seed): 51/80 samples adapter-valid; 36/40 tracked runs
  survived in SONIC (GO by the 70 % rule; 30/30 for adapter-valid samples). Survival is not prompt fidelity, which is
  not measured; "turn around" fails (a single-frame yaw step, not yet diagnosed) and squat / march / jumping jacks fail the adapter
  (sole penetration). Details: `src/agentic_humanoids/motiongen/README.md`, section "Free-text probe".
