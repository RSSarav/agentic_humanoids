# motiongen — target-conditioned DreamControl generation (library, API-1 core)

Turns "press the button at (x, y, z)" into one validated, SONIC-ready G1-29 `CanonicalMotion` (and K ranked
candidates): skill registry -> frames -> arm rule (left hand by mirroring for y > 0) -> reachability gate (037) ->
OmniControl hint -> diffusion sampler (K candidates in one batch) -> PyRoki retarget -> task filters -> refinement ->
adapter importer (27->29, +0.035 m ground fix, phases, 043/044 report) -> target-correcting arm IK (130, `motiongen/ik`)
-> validation -> best-of-K ranking (131) -> `motion.npz`. Cache and precomputed-bank fallbacks (135). Simulation only.
The HTTP job service (API-1, `services/motiongen_server`, WS-api1) wraps `generate_motion` from this package.

**Main mode** (user decision): `press_button_stand` = stand-in-place reach + arm IK. `press_button` (walk up, then press)
is the root-drift ablation.

**Pick skills (038/039/040, `motiongen/pick/`)**: `pick_side_table` (variant `stand` = stand-in-place side grasp + arm
IK, the main table mode; `approach` = walk-up, upstream Pick_sim; `auto` = stand when reachable standing),
`pick_top_table` (039, top approach), `pick_ground` (040, walk + crouch). Same pipeline and API-1 entry point; the grasp
is the ATTACHMENT abstraction (SONIC's G1 has fixed Dex3 fingers: the palm point reaches the grasp point and the sim
welds the object). Section "Pick skills" below.

**Env:** `.envs/trajgen` (py3.10, torch, jax, pyroki) for live generation, one GPU (through
`scripts/remote/clifford/run_job.sh`, which sets `CUDA_VISIBLE_DEVICES`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`).
Pure-python/numpy parts (`registry`, `hint_frame`, `hints`, `sampling`, `config`, `mirror`, `convert`, `ranking`,
`cache`, `bench`, `latency`, `blas`, and the request-checking / cache / bank paths of `api`) import in every env.
The upstream tree `submodules/DreamControl/TrajGen` is only read (never edited, no `.pyc`).

## Data flow

```
MotionRequest ──api.route──► catalogue pipeline ─► profiles.yaml: reach profile picks the variant ─► profile BUNDLE
   │ api.resolve_target: target in robot_base + arm (right y<=0 | left y>0: mirrored target)
   │ reach profile (press_depth | stance_search | none, ~ms) ──► TARGET_UNREACHABLE (no sampling)
   │ mode: cache_first ─► cache.cache_get (key incl. the skill's spec hash) | bank_only ─► bank profile + IK
   ▼ live: generators.get_generator(bundle.generator).generate(GenerationJob)
DreamControlGenerator: hint_map profile ─► hints.build_hint (constraint preset) ─► sampler.OmniControlSampler (K)
   ─► retarget.Retargeter.solve (PyRoki) + contact_rule profile (contact frame, freeze, filters) ─► refine profile
   ─► import_task profile (adapter importer 134) ─► mirror.mirror_motion (left arm)
   ─► ik profile (130 correct_motion | pick carry) ─► adapter.validate (043/044) ─► extra profile ─► ranking.rank (131)
   ─► convert.place_motion (robot_base -> world) ─► runs/motiongen/requests/<id>/{motion.npz,result.json}
```

**Routing is data (M2).** `configs/motiongen/profiles.yaml` maps each catalogue `pipeline` id to a reach profile and
`variant -> bundle`; a bundle names one implementation per step (generator, contact rule + `rule_params`, refine, IK,
importer, hint map, sampling, extra gates, config, bank). `profiles.py` holds the registries
(`register_<kind>(name, fn)`, `resolve(kind, name)`), validates the file (every name registered, filters implemented
by the rule, one config / hint map per pipeline) and answers `bundle_for`, `generation_status`, `generatable_skills`.
No code in this module branches on a skill id (`tests/unit/test_no_legacy_routing.py`). `generator_impl: legacy`
(default) keeps the pre-refactor engines behind `DreamControlGenerator`; `generic` is the profile-driven path, equal
on CPU (`tests/unit/test_motiongen_generator_equivalence.py`) and switched on only after the GPU gate
`tests/gpu/test_generator_parity.py` (written, not yet run) passes.

**Target-free requests (M3, `free_motion`).** `MotionRequest.target` may be `None` and `MotionRequest.text` carries
the prompt when the catalogue entry has `target.kind: none` and `motion.text_mode: free`; `api.check_text_and_target`
enforces the pairing (`missing_target`, `target_not_accepted`, `missing_text`, `text_too_long` > `generation.free_text.max_chars`,
`text_not_accepted`). The `free` bundle (`profiles.yaml`) is the M0e probe recipe: `DreamControlGenerator._free`
samples OmniControl from the text with `hints=None` (no reach gate, `hint_map: none`), retargets with the `approach`
weights and contact rule `none` (per-frame ground shift, nominal contact frame at half the clip), no refine, imports
with the adapter task `Free` (`convert.free_candidate_to_motion`), no IK, and `_post` ranks on validation and
smoothness only. The motion is placed at `options.robot_base_pose_world` / `pelvis_pose_world` (default the world
origin); `result.target` is `{"frame_pose_world": ..., "target_free": true}`. `cache_first` keys on the text;
`bank_only` answers `no_bank`. The HTTP service's `fake` backend covers only the reach skills (a text-only request answers GENERATION_FAILED
`text_only_unsupported`, not retryable); CPU tests use the library with `FakeGenerator`
(`tests/contract/test_free_motion.py`).

## Public interface

```python
from agentic_humanoids.motiongen.api import generate_motion, load_models
models = load_models()                                     # once per process (trajgen, 1 GPU)
res = generate_motion({"skill_id": "press_button_stand", "seed": 0, "num_candidates": 8,
                       "target": {"position": [0.30, -0.15, 1.0], "frame": "robot_base",
                                  "frame_pose_world": {"pos": [0, 0, 0]}}}, models=models)
res.state.value, res.selected_index, res.motion_path       # 'SUCCEEDED', i, 'runs/motiongen/requests/<id>/motion.npz'
res.candidates[res.selected_index].ee_error_mm             # FK contact error after IK (mm)
```
Errors come back as `res.state == FAILED` + `res.error` (INVALID_REQUEST, UNKNOWN_SKILL, TARGET_UNREACHABLE,
GENERATION_FAILED, NO_FEASIBLE_CANDIDATE); nothing raises across the boundary. CPU example (no model):
`generate_motion({..., "target": {"position": [3.0, 0, 1.2], ...}})` -> `FAILED TARGET_UNREACHABLE` in milliseconds.

Config fingerprints (no model, any env): `expected_config_hash(req, cfg=None) -> str` is the `provenance.config_hash`
that `generate_motion(req, cfg=cfg)` records (the skill's bundle `config` profile applied to `load_config(cfg)`: press
bundles hash the motiongen config, pick bundles the same config with `pick.yaml` attached; both add the bytes of
`ranking.yaml`, `ik.yaml`, `profiles.yaml`, the sampling file, `configs/skills.yaml` and
`configs/motiongen/constraint_presets.yaml`). It
raises `AHError` INVALID_REQUEST (does not validate / skill without a generation pipeline) or UNKNOWN_SKILL; otherwise
it returns the hash of the config `generate_motion` runs with, also for failed results that record none
(GENERATION_FAILED, target / option errors). `hint_files_sha16(req, cfg=None) -> str | None` digests the BYTES of the
hint-calibration files (the config hash only names them; `None` when the map reads no file), from the bundle's hint
map (`profile_impls.hint_files`): `skill` = the file of the skill's effective hint map, `pick_profile` = every
calibration file named in `pick.yaml` `hint_frame` (all profiles; `cfg` not applied). `eval.candidate_cache` compares both to mark
stored candidate sets stale. Paths in results stay repo-relative (`runs/...`) also when `AH_ROOT` is a code snapshot
whose `runs/` is a link; in a snapshot `provenance.git_sha` is the `parent_git_sha` of its `SNAPSHOT.json`.

Determinism (047.1): `generation.deterministic` in `configs/motiongen/motiongen.yaml` (default `{xla: false, torch:
false}` for latency) is applied by `load_models` before any CUDA/XLA work. With `xla: true`, two identical requests in one
process give byte-identical joints (GPU test `tests/gpu/test_motiongen_pipeline_determinism.py`) at the cost of a ~4.6x
slower retarget (about +40 s per K=8 request) and a ~4.3 min first compile; use it for benchmark/regression runs
(`bench_generation.py --deterministic`). Measured: the sampler and the batched stand refine
repeat bit-exactly on identical inputs; only the PyRoki/JAX retarget solve differs without XLA deterministic ops (~1e-4
rad, amplified to ~0.04 rad by the refine). Call `load_models` first in a process: a JAX backend started earlier ignores
the flag (`LoadedModels.determinism["late"]` says so). Probe: `scripts/motiongen/determinism_probe.py`.

Other `api` helpers (no model): `route(req, cfg=None) -> Route` (skill, pipeline, variant, bundle, resolved target,
reach verdict, effective config), `resolve_target(req) -> ResolvedTarget` (robot_base target + arm),
`check_reachability(variant, target_rb, side, cfg)`, `request_reachability(req, cfg=None)` (the 037 gate of the
bundle's reach profile, evaluated even with `generation.check_reachability` off; the API-1 server's pre-flight),
`generatable_skills()` (`press_button`, `press_button_stand`, `pick_side_table`, `pick_top_table`, `pick_ground`),
`config_hash(cfg, *, catalogue=True)`. `LoadedModels.generators` (name -> instance) overrides the generator registry
(CPU tests run API-1 on `generators.fake.FakeGenerator`).

Lower-level entry points: `pipelines.button.generate_button_candidates(target, frame, variant, seed, K, params=...)`
(27-DoF candidate dicts, no IK/ranking), `ranking.rank(list[RankCandidate]) -> RankedResult`,
`cache.MotionBank`, `mirror.mirror_motion`, `bench.build_cells/result_row/summarize`, `latency.select_config`.

## Files

| file | purpose |
|---|---|
| `api.py` | `generate_motion` / `load_models` (047.1): the library the API-1 service wraps; `route` (M2: skill -> profile bundle) and the one generation path |
| `profiles.py` + `configs/motiongen/profiles.yaml` | M2 named profile registries (contact_rule, filter, refine, ik, reach, import_task, hint_map, sampling, extra, config, bank), the validated pipelines / bundles file, `bundle_for`, `generation_status`, `rule_params` |
| `profile_impls.py` | the built-in reach / ik / hint_map / sampling / extra / config / bank profiles: thin wrappers over the pre-M2 press and pick functions |
| `retarget.py` | M2 neutral `Retargeter` (the PyRoki/JAX solve shared by every skill, `solve` + `retarget`) and the contact rules `max_forward_reach` / `nearest_to_constraint` / `none` (bit-exact to the pre-M2 post-processes), trajgen env |
| `generators/` | M2 `MotionGenerator` protocol + registry (`base.py`, `__init__.py`), `DreamControlGenerator` (`dreamcontrol.py`: `legacy` engines or the `generic` profile-driven path; the refine profiles), the CPU `FakeGenerator` (`fake.py`; ground offset and contact window from `motiongen.yaml`) and the M12 `KimodoGenerator` stub (`kimodo.py`: registered as `kimodo`; `generate` / `load` raise `GENERATION_FAILED` with `detail.reason = "not_implemented"` and `detail.needed`, the questions in `docs/modules/motiongen.md` "Kimodo generator (M12)") |
| `ranking.py` + `configs/motiongen/ranking.yaml` | hard gates + weighted, saturating score terms, pluggable scorers (131) |
| `cache.py` | exact-match cache and precomputed motion bank + IK re-target (135) |
| `mirror.py` | left/right mirroring of G1-29 motions (left hand for y > 0) |
| `convert.py` | pipeline candidate -> CanonicalMotion via the adapter importer; rigid placement; FK contact point |
| `bench.py` + `configs/motiongen/bench.yaml` | generation benchmark grid, CSV rows, summary (049) |
| `latency.py` | 033.2 guide-schedule variants, Pareto front, go/no-go rule |
| `latency_study.py` + `configs/motiongen/latency_study.yaml` | 033.2 full study (experiment only, never read by `generate_motion`): config names, targets, per-request rows from API-1 results, per-config aggregates, paired bootstrap deltas, "fastest within tolerance" rule |
| `blas.py` | limits numpy's OpenBLAS pool around small IK solves (64 threads cost ~6 s per solve on a loaded host) |
| `determinism.py` | `generation.deterministic` switch (XLA deterministic ops / torch deterministic algorithms), applied by `load_models` |
| `config.py` | loads `configs/motiongen/motiongen.yaml`, repo/TrajGen paths |
| `registry.py` + `configs/skills.yaml` | skill registry (issue 030): 12 skills (incl. `play_motion`, `walk_to`, `rotate_wrist`, `free_motion`), status, prompts, templates, aliases, version hash (pick variants: `configs/motiongen/pick.yaml`). Since M1 the file is the version-2 skill catalogue (`src/agentic_humanoids/skills/`) and the registry is its `legacy_view`, field for field equal to the version-1 registry |
| `hint_frame.py` | robot_base/world/pelvis target <-> HumanML3D hint frame, per-skill human_from_robot maps, boxes (031.1); `file` profile + optional `calibration_key` (a map of a multi-map set) and its `hint_clip` (`HintPoint.clipped`) |
| `calibration.py` + `configs/motiongen/hint_calibration.yaml` | 031.2 hint -> hand calibration: map fits (offset / height_affine / per_axis / affine / height_quadratic), leave-one-hint-out CV, inverse checks, the calibration set and its loader switch (`calibration_overrides`, `with_calibration`; opt-in for every key except `press_button`; `default_keys` lists the keys the default configs read) |
| `hints.py` | bit-exact port of the upstream hint functions as templates (032.1); since M1 `build_hint` builds from the skill's constraint preset (`constraints.py`) and `TEMPLATES` is the parity oracle and the `preset_impl: legacy` fallback |
| `constraints.py` + `configs/motiongen/constraint_presets.yaml` | M1 generic constraint builder: `load_presets()`, `build_control(preset, target)` -> `(control (J,196,3), joint_ids, t_contact)`, `preset_impl()`; `HML_AXES` maps robot axes fwd/left/up to HumanML3D z/x/y. Bit-identical to the 11 templates over the upstream grids (`tests/unit/test_motiongen_constraints_parity.py`) |
| `prompt.py` + `configs/motiongen/prompt.yaml` | request text prompt (`options.prompt`): `request_prompt` validation, limits |
| `sampling.py` | `SamplingParams` validators + documented step totals (033.1) |
| `sampler.py` | `OmniControlSampler`: model loaded once, SMPL-free (032.2) |
| `trajgen_env.py` | puts the read-only TrajGen on `sys.path`, cwd guard for its relative reads |
| `upstream_adapted/guided_diffusion.py` | copy of `create_gaussian_diffusion` with respacing + overridable guidance (033.1) |
| `upstream_adapted/button_retarget.py` | adapted `Button_Press_{sim,real}/retarget.py` (032.3); since M2 `ButtonRetargeter` is a thin subclass of `retarget.Retargeter` whose post-process is the press bundle's `max_forward_reach` rule |
| `upstream_adapted/button_refine.py` | adapted refine scripts as functions + `refine_stand_batch` (K candidates, one Adam loop) |
| `refine_equivalence.py` + `configs/motiongen/refine_equivalence.yaml` | 032.3 stand-refine equivalence: runs the upstream `Button_Press_real1/refine_motions.py` verbatim (subprocess), our refine on another pytorch_kinematics, joint / task-space / cost metrics and bounds (test + probe only, never used at runtime) |
| `pipelines/button.py` | `generate_button_candidates`, `ButtonEngine` (032.3; the `legacy` DreamControlGenerator implementation until the M2 GPU gate passes), `press_skill_for` / `press_bundle_for` (variant -> skill / bundle, from `profiles.yaml`) |
| `free_probe.py` + `configs/motiongen/free_motion_probe.yaml` | M0e free-text probe: config, generic retarget postprocess (ground shift only, no task filters), tracking selection, contact-sheet tiling, GO rule (section "Free-text probe") |
| `pick/` + `configs/motiongen/pick.yaml` | pick skills 038/039/040 (section "Pick skills"): `config`, `hint_templates`, `reach`, `metrics`, `convert`, `retarget`, `refine`, `pipeline` (`PickEngine`), `ik_carry` (130 IK + correction carried through the lift), `api` (the pick profile helpers the `pick_*` bundles call), bank via `cache.MotionBank` |
| `ik/` | reachability map (037) and target-correcting arm IK (130); owned by WS-ik, see `ik/README.md` |
| `service/` | API-1 client/server glue; owned by WS-api1 |

Scripts (`scripts/motiongen/`): `run_generate.py` (API-1 library CLI), `bench_generation.py` (049; `--rebuild`
re-derives CSV rows from saved results), `build_bank.py` / `bank_eval.py` (135), `exp_latency_sweep.py` (033.2
reduced sweep; `main(argv, engine)` for a mocked dry run), `latency_study.py` (033.2 full study: batched sampling /
retarget / refine replayed request by request through the real `generate_motion`, a real-request latency arm, a
sampler profile and the report; `main(argv, engine=, refine_fn=, models=)` for CPU dry runs), `latency_sonic.py`
(033.2 optional SONIC open-loop check of the study's saved motions, sonic env), `calibrate_hint.py` (provisional stand calibration, `--model height_affine`
writes the shipped file), `determinism_probe.py` (per-stage GPU determinism check), `render_m2a.py` (clip of API-1
results, sonic env), `m2a_report.py` (writes the M2A results report incl. exact re-run commands),
`run_button_pipeline.py` / `render_candidates.py` (raw 27-DoF candidates; `--profile` / `--offset` replace the hint map
of the variant's skill, `hint_frame.per_skill.<skill>`, and `summary.json` records the profile the candidates used),
`probe_free_motion.py` (M0e free-text probe: generate / track / render / report stages), `ref_generate.py` (upstream CLI reference for the sampler test), `smoke_retarget.py`, `refine_equivalence_probe.py` (032.3 probe), `pick_experiments.py` / `pick_report.py` /
`render_pick_clip.py` (pick study, report, clip), `calib_study.py` (031.2: grid sweep through API-1, wide hint-space grid,
fit, held-out A/B against `study.baseline`; `main(argv, models)` for a CPU dry run) + `calib_report.py` (writes
the calibration report).

## Arm rule, frames and outputs

* Right arm for robot_base `y <= 0`; left arm for `y > 0`: the generator gets the mirrored target `(x, -y, z)` and the
  result is mirrored (`mirror.py`; FK-verified: left-hand FK of the mirrored motion = reflected right-hand FK, 1e-4 m).
* The output motion is placed in **world** with the request's robot_base pose (`frame_pose_world`); `motion.target` =
  `{world, robot_base, pelvis, frame_pose_world}`. `root_pos` is sole-grounded (+0.035 m applied once, by the importer).
* Hint calibration (`hint_frame.per_skill`): walk-up = the 031.2 set's `press_button` map (affine inverse + hint clip,
  `configs/motiongen/hint_calibration.yaml`; default since the code freeze, it replaced the R2 constant offset
  `(-0.08, -0.013, +0.172)`); stand = calibration file `configs/motiongen/calib_press_button_stand.yaml` (`hand = A hint + b`, unit forward/lateral
  slope, height slope 0.372; written by `scripts/motiongen/calibrate_hint.py`; provisional, 031.2 owns the study).
  The arm IK removes the residual (max correction `ik.max_correction_m` = 0.30 m in `configs/motiongen/ik.yaml`, WS-ik).
* 031.2 calibration set (`configs/motiongen/hint_calibration.yaml`, `maps.<key>` for `press_button_stand`,
  `press_button`, `pick:<profile>`): the default only for `press_button` (walk-up, see above); every other key is opt-in.
  Opt in per process without touching the defaults:
  ```python
  from agentic_humanoids.motiongen.calibration import calibration_cfg, calibration_overrides, with_calibration
  res = generate_motion(req, models=with_calibration(models),      # same warm sampler/retargeter, new hint maps
                        cfg=calibration_cfg())                     # own provenance config_hash + cache key
  ov = calibration_overrides()   # {"motiongen": {...per_skill...}, "pick": {...}} for load_config / load_pick_config
  ```
  `with_calibration` changes only the engines; without `cfg=calibration_cfg()` a switched result carries the DEFAULT
  config hash and a `cache_first` request shares the default map's cache entries. `bank_only` serves the motion bank
  (built with the default maps) whatever the switch says.
  A key becomes the default by pointing `hint_frame.per_skill.<skill>` (motiongen.yaml) / `hint_frame.<profile>`
  (pick.yaml) at `{profile: file, calibration_file: configs/motiongen/hint_calibration.yaml, calibration_key: <key>}`
  (done for `press_button` at the code freeze; the config hash covers motiongen.yaml, not the set file's bytes, so clear
  that skill's cache entries after re-fitting the set); `calibration.default_keys()` lists the keys the default configs
  read, so a re-fit of those (`calib_study.py --stages fit --write`) changes live generation at once. The study compares
  against `study.baseline` (in the set file: the defaults v1 ran with, i.e. the R2 walk-up offset and the stand's
  upstream guide schedule), so re-running v1 reproduces v1's hints, pinned sampling and current map;
  results and the per-skill recommendation (calibration report from `calib_report.py`; held-out A/B: the walk-up
  map halves the pre-IK error, 8.6 -> 4.4 cm selected median, and is recommended; the stand button got worse with its
  fitted map and the pick maps gave no clear gain, so those keep the current files). Maps carry `hint_clip` (the hint
  range they were measured on): `to_hint_frame` clips to it (`HintPoint.clipped`), so an inverse never extrapolates;
  the 031.1 round trip (< 1e-9 m) therefore holds only for hints inside that box (a clipped hint maps back to the
  predicted hand at the box edge). Adopting the walk-up map departs from the spec's fallback (rely on the IK alone
  when the 3 cm affine hypothesis fails); it rests on the held-out A/B.
* Sampling defaults: `configs/motiongen/sampling.yaml` (033.2: ddim100, upstream guide schedule) for both skills; the
  stand skill overrides it in `generation.skill_sampling` with `guidance_scale: 0.5` (upstream 0.10 because the pelvis is
  hinted every frame) and, since the code freeze, the 033.2 short final burst
  `guide_steps: {steps: 10, final_steps: 100, final_t_below: 1}` (1,090 instead of 5,900 guide gradient steps per
  sample; a request with another `respacing` and no `guide_steps` drops it, see "Sampling parameters"). Stand refine capped at
  2000 Adam iterations (`refine.stand.max_iters`, upstream 10000).

## Modes (135) and when each is allowed

* `live` (default): every number in M4 headline results.
* `cache_first`: exact-match replay of an earlier live request (same skill, mm-rounded target, seed, K, sampling,
  config, model); `provenance.extra.source = "cache"`. Allowed for demos and for mirror-image cells in the benchmark.
* `bank_only`: nearest precomputed motion re-targeted by the arm IK; `source = "bank"`, `bank_distance_m` recorded.
  Gated like a live candidate (043/044 errors or contact error > `bank.max_contact_error_m` = 0.02 m ->
  NO_FEASIBLE_CANDIDATE). Engineering fallback for interactive demos only; never for headline results.
* Every result has `provenance.extra.source` (`live` | `cache` | `bank`, or `none` when the request failed before
  anything was generated or looked up, e.g. TARGET_UNREACHABLE) and `provenance.extra.mode` (the requested mode).

## Request text prompt (`options.prompt`, `prompt.py`)

A live press or pick request may carry its own text: `options: {"prompt": "a person stands in place, gently touches a small
object"}`. It replaces the skill's text (`configs/skills.yaml` `motion.text`) in the sampler; the spatial hint is still
built from the target, and retarget, filters, refine, arm IK and ranking run as before. Limits in
`configs/motiongen/prompt.yaml` (`max_chars`, `skills`: the two press skills and, since wave6, `pick_side_table` /
`pick_ground`, whose pick profile text the prompt replaces: `PickEngine.run(text=...)`, forwarded by the legacy
generator only when the job text is not the variant's / profile's own, so requests without a prompt sample as before).
`free_motion` is not listed: its whole prompt is `MotionRequest.text`. Refused with INVALID_REQUEST
(`detail.field = options.prompt`): not a string, empty, too long, not printable, a skill outside the list (e.g.
`pick_top_table`), or `mode: bank_only` (the bank holds clips sampled with the skill's own text). `provenance.prompt` is the text
used and `extra.prompt_source` is `request` or `skill`; the prompt is part of the `cache_first` key, and a request
without one keeps its previous key and config hash. Study: `scripts/motiongen/prompt_study.py`
(`configs/motiongen/prompt_study.yaml`).

## Skills (configs/skills.yaml)

Since M1 `configs/skills.yaml` is the version-2 catalogue (`src/agentic_humanoids/skills/README.md`). The columns
below are its legacy view (`load_registry()`): "hint template" is the entry's constraint preset in
`configs/motiongen/constraint_presets.yaml`, "pipeline" its `motion.pipeline` (or, for a skill that generates nothing,
the executor backend).


| skill_id | status | agent | hint template | pipeline | note |
|---|---|---|---|---|---|
| press_button | supported | yes | wrist_press | button_approach | walk up, press, retract (upstream Button_Press_sim) |
| press_button_stand | supported | yes | wrist_press_stand | button_stand | pelvis held, stand in place (upstream Button_Press_real) |
| reach | experimental | no | wrist_reach_hold | button_approach | press schedule without the retract; no upstream generator; not in `api.generatable_skills()`, so `generate_motion` does not run it |
| pick_side_table | experimental | no | wrist_hold_lift (approach) / wrist_lift_stand (stand) | pick_side | 038; variants stand / approach / auto (pick.yaml) |
| pick_top_table | experimental | no | wrist_top_lift_stand | pick_top | 039 research skill; top-approach gate |
| pick_ground | experimental | no | wrist_ground_pick | pick_ground | 040 research skill; grasp points >= ~0.25 m only |
| kick_ball, sit | unsupported | no | foot_kick / pelvis_sit | none | scene + detector only; `pelvis_sit` is not in `hints.TEMPLATES` (no generator) |
| play_motion | experimental | yes | none | none | 155: `target_kind: named_clip`; plays a shipped SONIC example clip by name through API-2 (`orchestrator/play_motion.py`); nothing is generated, so `hint_template`, `pipeline` and `text_prompt` must be null (the only kind allowed to omit them; `SkillSpec` and `validate_refs` enforce it) |
| free_motion | experimental | no (loop tool) | none | free | M3: `target.kind: none`, `motion.text_mode: free`; text-only DreamControl (bundle `free`, import task `Free`), executed by `orchestrator/executors/free_motion.py` with `fall_guard`; prompt fidelity not measured |
| rotate_wrist | experimental | no (loop tool) | none | mechanical | wave2: `pipeline: mechanical`, `target_kind: joint_command`; the orchestrator builds the reference from the current pose (`orchestrator/wrist.py`: one wrist joint, minimum jerk); nothing is generated (`generates == False`, `hint_template` / `text_prompt` null, enforced by `SkillSpec`) |

Hint templates ready for skills not yet registered (bit-exact against upstream, `tests/unit/test_motiongen_hints_squat_punch.py`):
`pelvis_squat` / `pelvis_squat_short` (161, upstream `pelvis_squat_real` indices 0-4 / 5-9: pelvis held at the target
on frames [36,44) / [38,42); prompt "A person squats in place and stands up.") and `wrist_punch` (160, upstream
`wrist_boxing`: right wrist at the target on [20,40); prompt "a person performs a single boxing punch with his right hand").

## Extending this module

- **New generated skill:** (1) add an entry to `configs/skills.yaml` (catalogue v2: `status`, `status_reason`,
  `target` {kind, effector, workspace, ...}, `motion` {`text` copied verbatim from upstream: a test greps for it;
  `preset`, `hint_box_hml`, `pipeline`, variants}, `executor`, `detector`, `agent`; see
  `src/agentic_humanoids/skills/README.md`); (2) name an existing constraint preset, or add one to
  `configs/motiongen/constraint_presets.yaml` (data: joint, window, position, contact rule) and, when it reproduces an
  upstream function, a bit-exact test against upstream like `tests/unit/test_motiongen_hints_squat_punch.py`; (3) give
  its `pipeline` id an entry in `configs/motiongen/profiles.yaml` (a reach profile and `variant -> bundle`; reuse a
  bundle or add one naming the generator, contact rule, refine, IK, importer, hint map, sampling, extra gates, config
  and bank profiles; new behaviour = a function registered with `profiles.register_<kind>`), which makes
  `api.generate_motion` route it and puts it in `generatable_skills()` (no code names a skill id); (4) a per-skill hint map in
  `configs/motiongen/motiongen.yaml` `hint_frame.per_skill` and, if needed, `generation.skill_sampling`; (5) a reachability
  model in `ik/` if the effector differs. `Registry.validate_refs()` reports unresolved template / pipeline ids.
- **Non-generated skill** (like `play_motion`): no `motion` section, `executor.kind` `named_clip`; execution lives in
  the orchestrator. A skill whose reference the orchestrator builds itself uses `executor.kind: mechanical` (legacy
  `pipeline: mechanical`, `registry.MECHANICAL`, like `rotate_wrist`) or `walk` (legacy `sonic_planner`, `walk_to`);
  the schema rejects a motion section on these kinds, and `generates` is False.
- **New generator** (M12 pattern): a class with `name`, `caps()`, `load(cfg)` and `generate(job, stage_hook=None)`
  returning `{"candidates", "timings", "meta"}` (candidate keys: `generators.base.CANDIDATE_KEYS`, 27-DoF `q27`),
  registered with `generators.register_generator(name, factory)` (or a lazy `"module:attr"` entry in
  `generators/__init__.py`), and a `profiles.yaml` bundle with `generator: <name>`. `api._post` does not change
  (`tests/unit/test_generator_registry.py` runs a second generator through API-1 this way). `kimodo` is registered as a
  stub until a Kimodo repo/API is given; what it needs is listed in `docs/modules/motiongen.md` "Kimodo generator (M12)".
- **New ranking term:** `ranking.register_scorer(name)` + a weight in `configs/motiongen/ranking.yaml`.
- Contracts: outputs are `CanonicalMotion` (29 joints MuJoCo order, wxyz, soles at z = 0, +0.035 m applied once by the
  adapter importer); data leaves the trajgen env only as `.npz` + JSON; new numbers go in `configs/motiongen/`; picks
  must report `grasp_mode: attach`. Run the CPU tests above, and the GPU tests for sampler / pipeline changes.

## Pick skills (038/039/040)

```
MotionRequest(skill_id=pick_*, target = GRASP POINT (palm point = *_rubber_hand origin at contact), options.variant)
 ─► api.route: pick_* pipeline, reach profile stance_search = pick.reach.select_profile (variant -> pick.yaml profile,
     037 gate per profile) ─► the pick_* bundle (its pick_profile must equal the selected profile)
 ─► DreamControlGenerator (legacy: pick.pipeline.PickEngine, sharing the warm ButtonEngine sampler + retargeter):
     hint_frame (profile map, configs/motiongen/calib_pick_<profile>.yaml) ─► hints (pick templates)
     ─► sampler ─► Retargeter + contact rule nearest_to_constraint (contact = nearest wrist frame, upstream pick
        filters; pick.retarget.make_pick_postprocess) ─► pick.refine (hold/blend prepend; stand: pelvis + legs held;
        left arm constant)
 ─► api._post(to_motion = pick.convert (task Pick, phases ... contact, retract=lift), ik_fn = pick.ik_carry (130 IK
     to the end of the contact window, correction carried through the lift), extra = pick.metrics grasp class + gates)
 ─► rank ─► motion.npz
```

| profile (`pick.yaml`) | skill / variant | prompt (verbatim upstream) | template | retarget filters | refine | reach model |
|---|---|---|---|---|---|---|
| `side_stand` | pick_side_table / stand (main) | Pick_real `stands in place, grabs ... from side` (:1254) | `wrist_lift_stand` (= `wrist_text_lift_real` generalised; bit-exact on its grid) | pick distance <= 0.15, wrist y >= 0.7 | pelvis + legs held, left arm constant | standing pelvis: grasp + 10 cm above |
| `side_approach` | pick_side_table / approach | Pick_sim `walks to cup ...` (:1176) | `wrist_hold_lift` (upstream `wrist_text_hold`) | + heading <= 45 deg, pelvis >= 0.15 m behind the grasp | left arm constant | stance target - (0.5..1.5, 0, 0) |
| `top_stand` | pick_top_table / stand | the stand pick prompt (no top prompt upstream) | `wrist_top_lift_stand` (new: hover 12 cm above, descend, elbow 0.2 m ABOVE the wrist) | as side_stand | as side_stand | as side_stand |
| `ground` | pick_ground / approach | `walks forward, bends down to pick something up off the ground.` (:289) | `wrist_ground_pick` (new: wrist at target + pelvis 0.55 human-scale, 0.35 m behind) | heading <= 60 deg; pelvis <= 0.65 m at contact | prepend only (both arms kept) | crouched pelvis (0.415 m, 27 deg pitch, measured on Ground_Pick_sim2) at stances near the target |

API-1 use (library or HTTP; `options.variant` is accepted by the service):

```python
generate_motion({"skill_id": "pick_side_table", "target": {"position": [0.30, -0.15, 0.92], "frame": "robot_base",
                 "frame_pose_world": {"pos": [0, 0, 0]}}, "options": {"variant": "stand"}}, models=models)
# -> SUCCEEDED, motion_path, provenance.extra = {variant: stand, profile: side_stand, kind: side, grasp_mode: attach, ...};
#    candidates[i].metrics: contact_error_pre_ik_m / contact_error_m (grasp-point error before / after the 130 IK),
#    grasp {top, palm_z, fingers_z, approach_dir, lift_m, pelvis_z_contact}, retarget {pick_dist_hml_m, ...}
generate_motion({"skill_id": "pick_ground", "target": {"position": [0.7, -0.15, 0.05], ...}})
# -> FAILED TARGET_UNREACHABLE detail {reason: out_of_reach, profile: ground, variant: approach} in ~ms (out of workspace)
```

Decisions (pick numbers: `docs/results.md`, Generation):
* No new registry id: the agent's golden tool files enumerate every registry skill, so the stand-in-place side grasp is
  a variant of `pick_side_table` (`pick.yaml skills.pick_side_table.variants`), not a skill of its own.
* Light refine instead of the upstream Adam re-optimisation (3000 / 10000 / 1500 iterations per motion, toward shifted
  copies of one hand-picked base and away from a table box): the 130 arm IK places the grasp point exactly; the
  correction is then CARRIED through the lift (`pick/ik_carry.py`: warm-started per-frame DLS on the shifted path,
  milliseconds; the trajectory solver over the whole lift took 50-110 s per candidate). Table clearance is NOT optimised
  (no table in the generator).
* Top grasp classifier: palm normal (right hand +y of the wrist_yaw frame) z <= -0.8 (upstream Pick_Top_real1 style,
  palm down, fingers forward) OR the spec's wrist->hand vector z <= -0.8 (fingers down); `pick_top_table` gates
  non-top candidates (`grasp:not_top`). Pick_Top_real1 is an Adam re-optimisation of ONE Pick_real base
  (`Pick_real1/refine_motions_top.py`: palm-down orientation cost, 0.15 m descent, table collision), not diffusion.
* Ground pick: the 037 maps (waist fixed) reach grasp points >= ~0.25 m above the floor from the measured crouch; lower
  ground objects answer TARGET_UNREACHABLE (out of workspace), never generated.
* Calibration per profile (`configs/motiongen/calib_pick_<profile>.yaml`: `calib_pick_side_stand`, `calib_pick_side_approach`,
  `calib_pick_top_stand`, `calib_pick_ground`; provisional, by `pick_experiments.py calib`;
  walk-up from the 67 shipped Pick_sim2 clips: hand = hint + (0.074, 0.012, -0.172), rms 4.4 cm).
* Pick bank: `runs/motiongen/bank_pick/v1` (entries keyed `<skill>:<profile>`, right-handed), `options.mode = bank_only`.

## Frames (ADR-06) and human scale

`robot_base` = yaw-only frame at the pelvis xy (z=0), captured at request time; it equals DreamControl's generation
world at motion start. HumanML3D axes (x lateral, y up, z forward): `hml = (robot_y, robot_z, robot_x)`.
Upstream hint boxes are human scale (SMPL 1.74 m vs G1 1.32 m). The global map is the identity; each button skill
overrides it in `hint_frame.per_skill` (see above): `press_button` uses the 031.2 set's map (affine inverse + `hint_clip`),
`press_button_stand` its calibration file (affine, no clip). `hint_frame.profile: shipped_affine_v0` inverts an affine fit
of 96 shipped samples (kept for comparison only: its off-diagonal terms are not identified, R2). Upstream sampling
boxes, and the robot_base target box whose hints fall inside them through each skill's default map (`hint_box(skill)`):

| skill | HumanML3D box (x, y, z) | hint box in robot axes (x fwd, y left, z up) | target box (robot_base) |
|---|---|---|---|
| press_button | [-0.4, 0.4] x [1.1, 1.2] x [1.4, 1.8] | [1.4, 1.8] x [-0.4, 0.4] x [1.1, 1.2] | [1.41, 1.86] x [-0.37, 0.41] x [0.89, 1.02] |
| press_button_stand | [-0.2, 0.0] x [1.05, 1.2] x [0.35, 0.45] | [0.35, 0.45] x [-0.2, 0.0] x [1.05, 1.2] | [0.22, 0.32] x [-0.23, -0.03] x [0.93, 0.98] |
| pick_side_table | [-0.4, 0.4] x [1.1, 1.1] x [1.0, 1.2] | [1.0, 1.2] x [-0.4, 0.4] x [1.1, 1.1] | (identity; the pick profiles' maps are in `pick.yaml`) |

The stand file's height slope (0.372) makes its target box flat in height: the stand's working targets (x 0.30,
y -0.2, z 0.9-1.1) map to hints forward 0.43, lateral -0.17, height 0.97-1.51 (the upstream box spans 1.05-1.2).
Walk-up hints outside the map's `hint_clip` (the hint range the 031.2 set was measured on: forward 1.32-1.72, lateral
-0.363 to -0.013, height 1.072-1.372 m, robot axes) are CLIPPED to it, not extrapolated (`HintPoint.clipped`, `clipped`
in the hint provenance and in `provenance.extra.hint`); `in_box` and `box_distance_m` then describe the clipped hint.
The clip range is not the upstream box, so a walk-up hint, clipped or not, can still lie outside it (`in_box=False`,
`extrapolation=True`). Maps without `hint_clip` (the stand and pick files) do not clamp: targets outside their boxes are
hint extrapolations, generated anyway (`in_box=False` in provenance for the stand). Pick candidates: `in_box` is always
True (their hint-frame call has no skill box); `extrapolation=True` marks hints outside the profile's `hint_box_hml`
(side_stand / side_approach, whose boxes have a zero height span, so nearly every target is flagged); top_stand and
ground have no box and are never flagged. Either way the arm IK corrects the residual when it is within its
radius (0.30 m).

## Sampling parameters (033.1)

| field | effect | range | default |
|---|---|---|---|
| `seed` | torch/numpy/random seeds before sampling | >= 0 | 0 |
| `num_candidates` | batch size K | 1..32 | 8 |
| `respacing` | DDIM-style stride (our `make_diffusion` copy) | `ddimN` (N with an integer stride on 1000) or `a,b,..` | none (1000 steps) |
| `guidance_scale` | overrides the spatial-guidance scale `20/num_keyframes` | (0, 10] | none = upstream |
| `guide_steps` | gradient steps per denoising step: `steps`, `final_steps` when respaced t < `final_t_below` | >= 0 | 10 / 500 / 10 |
| `cfg_scale` | classifier-free guidance | (0, 20] | 2.5 |

`final_t_below` keys on the respaced index: with `ddim50` the last 10 of 50 steps run 500 gradient steps each. Guide
gradient steps per sample (computed): 14,900 (default), 5,900 (ddim100), 5,400 (ddim50).

Through API-1 the effective values are `configs/motiongen/sampling.yaml` (`recommended`: ddim100, 10 / 500 / 10) <
`generation.default_sampling` < `generation.skill_sampling.<skill>` (stand: `guidance_scale` 0.5 and the short burst
10 / 100 / 1) < the request's `options.sampling` (button skills; pick skills use `pick.yaml`
`generation.profile_sampling.<profile>` in place of `skill_sampling`, without the respacing rule below). A `skill_sampling` `guide_steps` schedule is tied to the respacing it
was validated with (the respacing in effect at the skill level: `ddim100` for the stand). A request whose
`options.sampling.respacing` differs from it and that sets no `guide_steps` drops the skill's schedule and gets the
lower levels' one (`sampling.yaml` / `default_sampling`: 10 / 500 / 10); the skill's other keys still apply (stand
`guidance_scale` 0.5). Stand: the default gives `ddim100` + 10 / 100 / 1 (1,090 guide steps); `{respacing: ddim50}` gives
`ddim50` + 10 / 500 / 10 (5,400; `ddim50` with the burst, 590, was rated infeasible in 033.2); `{respacing: ddim100}`
keeps the burst. Pass `guide_steps` to choose a schedule explicitly.

033.2 full study (run `runs/gen_latency/v2`; stand skill, 20 reachable targets
x 3 seeds x K=8, every request measured in robot space after retarget + refine + import + arm IK): today's default
(ddim100, upstream guide schedule) matches 1000 steps (pre-IK contact error +0.1 cm, feasible share -1.3 pp) at 3.0x
faster sampling, and its sampling time is 84 % guide gradients. Shortening the final burst to 100 steps on the last
step (`guide_steps: {steps: 10, final_steps: 100, final_t_below: 1}`, "scaled") is the fastest setting within the stated
tolerance (+2 cm error, +10 pp gated, +20 % peak joint accel/speed vs 1000 steps): sampling 15.6 s vs 66.6 s per K=8
request, stand request 79 s vs 121 s, at +1.4 cm pre-IK error and -7.9 pp feasible share (post-IK error unchanged).
It is the recommended change for the code freeze, for the STAND skill only (per-skill override
`generation.skill_sampling.press_button_stand.guide_steps`); applied at the code freeze (`configs/motiongen/motiongen.yaml`;
`sampling.yaml` unchanged). On the walk-up skill (reduced check, 2 seeds) it fails the error bound (+2.2 cm, 4 of 40 requests without a
feasible candidate: the press lands too late), so the shared default stays. Without any burst 20-32 pp more candidates are gated; ddim50/ddim25 with the upstream schedule also pass
but sample in 49-56 s (the 500-step burst still lands on 10 steps); 10 steps cost 3.6-5.3 cm.

## Free-text probe (M0e)

Question: with a text prompt and **no spatial hint**, how often does the existing pipeline give a motion that the
adapter accepts and SONIC tracks without falling? This decides whether a `free_motion` skill can be offered to the agent
(plan `docs/plan_generalist_mvp.md`, ticket M0e; pre-registered rule: GO if survival >= 70 %).

Pipeline (`scripts/motiongen/probe_free_motion.py`, numbers in `configs/motiongen/free_motion_probe.yaml`, helpers in
`free_probe.py`): 20 everyday prompts x K = 4 text-only samples (`OmniControlSampler.sample(texts, None)`, seed 0,
ddim100, one batch; upstream skips spatial guidance when there is no hint) -> `ButtonRetargeter.retarget(motion, None,
"approach", postprocess=make_free_postprocess(...))` (the one-line `hint_abs=None` guard; the hook keeps the solve and
only grounds it, lowest link origin at z = 0 per frame, no grab detection, freeze or task filters) -> adapter import
(`import_dc_dict`, task `Button_Press` for the effector layout, kind `sim` so no STAND_DRIFT check, contact frame = middle
frame) -> CanonicalMotion; adapter-valid = `validation.passed`. Then 2 samples per prompt (valid first) tracked in Isaac
SONIC from a standing start with the `play_motion` settings (lead-in 1 s, hold 1 s, DR off, pushes off, SONIC
terminations on, seed 0); survival = status `ok`. Contact sheet: reference of the first tracked sample per prompt,
6 key frames, MuJoCo EGL.

Measured on bluesclues GPU 9, 2026-12-09 (branch `wave1/m0e-free-motion`, `runs/motiongen/free_probe/v1/`):

| measure | value |
|---|---|
| sampling, 80 samples in 3 chunks of <= 32 | 21.6 s (model load 4.4 s) |
| retarget, 80 samples (incl. the first-solve JAX compile) | 263.5 s |
| adapter-valid | **51/80 (63.8 %)**; 16/20 prompts have at least one valid sample |
| tracked runs, SONIC status `ok` (survival) | **36/40 (90.0 %) -> GO** (threshold 70 %) |
| runs without a fall | 38/40 (95.0 %): 2 `fell` (SONIC termination), 2 `invalid` (tracker refused the start pose) |
| survival of adapter-valid samples only | 30/30 |
| `mpjpe_l` of the 36 `ok` runs | median 17.6 mm, p90 29.2 mm, max 40.4 mm |
| SONIC wall time | ~40 s per run, 68 s start-up |

Adapter error codes over the 29 invalid samples (one sample can have several): PENETRATION 15, JOINT_VEL 12, JUMP 5,
ROOT_SPEED 5, SKATE 1, JOINT_LIMIT 1.

| # | prompt | adapter-valid | SONIC ok |
|---|---|---|---|
| 0 | a person waves with the right hand | 4/4 | 2/2 |
| 1 | a person does jumping jacks | 0/4 (PENETRATION 27-30 mm) | 2/2 |
| 2 | a person bows | 4/4 | 2/2 |
| 3 | a person claps their hands | 4/4 | 2/2 |
| 4 | a person raises both arms above the head | 1/4 (shoulder pitch 37-46 rad/s) | 2/2 |
| 5 | a person walks forward a few steps | 3/4 | 2/2 |
| 6 | a person turns around in place | 0/4 (waist yaw ~91 rad/s, root yaw 14-16 rad/s) | 0/2 (fell) |
| 7 | a person squats down and stands back up | 0/4 (PENETRATION 35-56 mm) | 1/2 (1 refused: feet 43 mm below floor) |
| 8 | a person stretches their arms out to the sides | 1/4 (shoulder yaw ~50 rad/s) | 2/2 |
| 9 | a person waves with the left hand | 3/4 | 2/2 |
| 10 | a person nods and points forward with the right hand | 4/4 | 2/2 |
| 11 | a person kicks forward with the right leg | 2/4 | 2/2 |
| 12 | a person punches forward with the left hand | 3/4 | 2/2 |
| 13 | a person steps to the left and then back to the right | 3/4 | 2/2 |
| 14 | a person reaches up high with the right hand | 3/4 | 2/2 |
| 15 | a person crosses their arms in front of the chest | 4/4 | 2/2 |
| 16 | a person shrugs their shoulders | 4/4 | 2/2 |
| 17 | a person marches in place | 0/4 (PENETRATION 21-36 mm) | 1/2 (1 refused: feet 32 mm below floor) |
| 18 | a person bends forward and touches the knees | 4/4 | 2/2 |
| 19 | a person salutes with the right hand | 4/4 | 2/2 |

What the numbers do not say:
* Survival is "did not fall", not "did what was asked". Nothing measures prompt fidelity. By eye on the contact sheet,
  the wave, bow, clap, arms-up, stretch, point, punch and bend rows show the action; the squat, jumping-jacks, kick and
  march rows show little visible change at the six key frames. Per-frame grounding also removes any flight phase by
  construction (no real jump is possible).
* One seed, DR off, no pushes, 2 runs per prompt, standing start. Valid samples were tracked first, so the 30/30 of
  valid samples is the number that a filtered `free_motion` (reject adapter-invalid) would see; the 90 % counts the
  invalid ones tracked for the prompts with < 2 valid samples.
* "turns around in place": all 4 samples have a ~4.6 rad single-frame waist-yaw step (JUMP) and a root yaw rate of
  14-16 rad/s. This looks like a yaw wrap in the retarget output, not a real motion; not diagnosed.
* PENETRATION (feet below the floor after the +0.035 m fix) comes from grounding the lowest link *origin* per frame:
  when the foot pitches (squat, march, jumping jacks) a sole corner goes below z = 0. The alternative `ground: clip_min`
  is implemented but was not measured.

Re-run (cluster, from the repo root; each stage its own process):
```bash
scripts/cluster/ah_remote.sh run m0e_generate -- .envs/trajgen/bin/python scripts/motiongen/probe_free_motion.py --stage generate
scripts/cluster/ah_remote.sh run m0e_track    -- .envs/sonic/bin/python   scripts/motiongen/probe_free_motion.py --stage track
scripts/cluster/ah_remote.sh run m0e_render   -- env MUJOCO_GL=egl .envs/sonic/bin/python scripts/motiongen/probe_free_motion.py --stage render
scripts/cluster/ah_remote.sh exec .envs/sonic/bin/python scripts/motiongen/probe_free_motion.py --stage report
```

## Differences from upstream (details in each file header)

- No viser servers; no cwd-relative scripts; all numbers in `configs/motiongen/`.
- Rejected samples are returned with reasons instead of being dropped.
- `refine_stand`: upstream refines one hand-picked base per grid point of wrist shifts; here each candidate is its own
  base with shift 0, and `grab_idx` comes from the candidate (upstream hard-codes 19). `refine_stand_batch` (default,
  `refine.stand.batched`) runs the same per-candidate cost for all K candidates in one Adam loop (GPU test: equal to
  the sequential loop). Upstream equivalence of the stand refine (032.3, `refine_equivalence.py`): our `refine_stand`
  equals the upstream script run verbatim on the same host and input bit for bit (0.0 rad, same iteration count, CPU
  and GPU). The shipped `Button_Press_real2/2_0_0_0.pkl` was made on CUDA with pytorch_kinematics 0.7.x (0.7.5 or
  0.7.6, the latest release when it was committed; same FK code, bit-identical runs); on that stack
  (`.tmp/pk_0.7.5`, outside the env) both reproduce it exactly (0.0 rad <= the spec's 0.036). On our env's
  pytorch_kinematics 0.10.0 the result is 0.060 rad away: different FK rounding (<= 6e-8 m) flips the sign of an L1 step
  term that starts exactly at its kink, Adam turns that into lr-sized steps, and the run stops at another point of the
  same cost (0.015995 vs 0.016000). The verbatim upstream script moves just as much (0.04-0.10 rad) under such
  rounding changes, so on this stack the test uses bounds measured over 20 float environments (joints 0.12 rad, wrist
  in the press window 10 mm, hand orientation 5 deg, cost 2e-5, root 1.1 mm; planner review). The walk-up refine
  reproduces its shipped file (0.014 rad, 0.06 mm).
- The retarget solver (`TrajGen/sample/retarget_helpers/_utils.py`) is imported unchanged, not copied.
- `ButtonRetargeter.retarget` accepts `hint_abs=None` (text-only samples, M0e): the upstream hint scan only sets the
  solver's `pick_point`, which `solve_retargeting` never reads.
- JAX compile cache (`runs/motiongen/jax_cache`) is configured but cannot help the solver: jaxls uses host callbacks
  (CHOLMOD `pure_callback`, logging `debug.callback`) inside `jit_solve_retargeting`, and JAX does not persist
  executables with host callbacks. The first retarget solve of every new process compiles for ~2-3 min (~4.3 min with
  XLA deterministic ops); later calls in the same process take ~1-2 s per motion. Keep one warm process (API-1 server).

## Requests from other modules

- From eval (failure modes): `check_reachability` and API-2's 037 check (`orchestrator.regrounding.workspace_verdict`)
  query different points near the workspace boundary. In M4, three stored candidate sets (generation seed 1) passed API-2's
  check and were refused here as `out_of_reach`, 0.1-8.6 mm outside the right arm's set. This cost 38 runs. Aligning the two
  gates is open; the orchestrator README records the same request.

## Tests

```bash
# CPU unit tests (sonic or trajgen env; every motiongen unit test file, ~1.5 min) + doctests (~5 s)
PYTHONDONTWRITEBYTECODE=1 .envs/sonic/bin/python -m pytest -p no:cacheprovider -o addopts='' -q tests/unit/test_motiongen_*.py \
  tests/unit/test_run_button_pipeline_cli.py tests/unit/test_free_motion_probe.py
PYTHONDONTWRITEBYTECODE=1 .envs/sonic/bin/python -m pytest -p no:cacheprovider -o addopts='' -q --doctest-modules \
  src/agentic_humanoids/motiongen/{free_probe,config,registry,hint_frame,hints,sampling,api,cache,ranking,convert,mirror,bench,latency,latency_study,blas,determinism,sampler,calibration,profiles,profile_impls}.py \
  src/agentic_humanoids/motiongen/generators/{__init__,base,fake,dreamcontrol,kimodo}.py \
  src/agentic_humanoids/motiongen/pipelines/{__init__,button}.py \
  src/agentic_humanoids/motiongen/pick/{__init__,config,hint_templates,reach,metrics,convert,pipeline,api,ik_carry}.py
# M2 (CPU): profiles, generators, the YAML-only-skill / FakeGenerator contract, the legacy-routing guard
PYTHONDONTWRITEBYTECODE=1 .envs/sonic/bin/python -m pytest -p no:cacheprovider -o addopts='' -q tests/unit/test_motiongen_profiles.py \
  tests/unit/test_motiongen_generators.py tests/unit/test_no_legacy_routing.py tests/contract/test_generate_motion_generic.py
# M12 (CPU): the kimodo stub's structured not_implemented error, and a second generator through API-1 (no api._post change)
PYTHONDONTWRITEBYTECODE=1 .envs/sonic/bin/python -m pytest -p no:cacheprovider -o addopts='' -q tests/unit/test_generator_registry.py
# M2 (CPU, trajgen env: JAX): contact rules == pre-M2 post-processes on stored solves; generic == legacy generator
PYTHONDONTWRITEBYTECODE=1 .envs/trajgen/bin/python -m pytest -p no:cacheprovider -o addopts='' -q \
  tests/unit/test_motiongen_postprocess_parity.py tests/unit/test_motiongen_generator_equivalence.py
# pick skills only (CPU, fake pick engine; includes the bit-exact wrist_text_lift_real check)
PYTHONDONTWRITEBYTECODE=1 .envs/sonic/bin/python -m pytest -p no:cacheprovider -o addopts='' -q tests/unit/test_motiongen_pick.py
# 031.2 calibration only (CPU: fit/CV/loader switch + fake-engine dry runs of calib_study.py / calib_report.py, incl.
# the study.baseline reproduction check)
PYTHONDONTWRITEBYTECODE=1 .envs/sonic/bin/python -m pytest -p no:cacheprovider -o addopts='' -q tests/unit/test_motiongen_calib.py
# GPU tests (trajgen env, minutes): sampler == upstream CLI (bit-exact), same-seed sampler determinism, guidance spy;
# retarget/refine regression vs shipped upstream files (walk-up; stand: port check vs the verbatim upstream script,
# shipped file on the upstream stack .tmp/pk_0.7.5 (skips if absent) and on ours); warm JAX; batched stand refine ==
# sequential; two identical live requests give byte-identical joints (fresh subprocess, library defaults)
scripts/remote/clifford/run_job.sh <gpu> logs/motiongen_gpu_tests.log .envs/trajgen/bin/python -m pytest \
  -p no:cacheprovider -o addopts='' -q -rA tests/gpu/test_motiongen_sampler.py tests/gpu/test_motiongen_pipeline.py \
  tests/gpu/test_motiongen_pipeline_determinism.py -m gpu
```
Stand-refine equivalence (032.3): reference stack (once) and the probe behind the numbers; the CPU port check is `tests/unit/test_motiongen_refine_equivalence.py`
(slow, trajgen):
```bash
~/.local/bin/uv pip install --python .envs/trajgen/bin/python --target .tmp/pk_0.7.5 --no-deps --link-mode=copy pytorch-kinematics==0.7.5
CUDA_VISIBLE_DEVICES= .envs/trajgen/bin/python scripts/motiongen/refine_equivalence_probe.py --out runs/motiongen/refine_equivalence/v1 \
  --device cpu --jobs 3 --pk-path pk075=.tmp/pk_0.7.5 --variants ours upstream upstream@pk075 ours@pk075 upstream+pert0
```
The sampler equivalence test needs `runs/motiongen/ref_n4_s10` made on the SAME host by the unmodified upstream CLI
(`scripts/motiongen/ref_generate.py`, run from a symlinked TrajGen workspace that adds `glove/`): different GPUs give different diffusion numerics.

## Demo

M2A clip: `scripts/motiongen/render_m2a.py`; report with the exact re-run commands and the measured numbers:
`scripts/motiongen/m2a_report.py`. Picks (038/039/040): clip and report from `scripts/motiongen/pick_experiments.py`,
`pick_report.py`, `render_pick_clip.py` (grid `configs/motiongen/pick_bench.yaml`).

## Example (CPU, no GPU or model needed)

```python
from agentic_humanoids.motiongen.registry import load_registry
from agentic_humanoids.motiongen.ik.reachable_set import button_reachability

[s.skill_id for s in load_registry().list()]       # press_button, press_button_stand, reach, kick_ball, sit, pick_*, play_motion
r = button_reachability([0.30, -0.2, 1.0])           # tip 0.30 m ahead, 0.2 m right, 1.0 m high (robot_base)
r.reachable, r.arm, r.reason                         # -> (True, 'right', 'ok')
```
A full generation request (GPU, `trajgen` env) is shown under "Public interface" above and runs through the API-1 server
(`services/motiongen_server/README.md`).
