# skills — the skill catalogue (SkillSpec v2, plan_generalist_mvp M1)

**Purpose.** One declarative entry per skill in `configs/skills.yaml` (`version: 2`): what the skill targets, how its
motion is generated (prompt, constraint preset, generation pipeline, variants), which executor kind runs it (API-2
dispatches on it), which detector judges it and how the agent sees it (`agent` + `semantics`; ticket G1 merged the
former `configs/skill_semantics.yaml` and `configs/orchestrator_executors.yaml` here). Code looks a skill up by name instead of keeping its own routing table.
This module loads and validates the catalogue and derives the version-1 registry view the existing callers use.

**Environment:** any (pydantic v2 + pyyaml; the preset loader in `motiongen.constraints` adds numpy). No torch/jax.

## How it works

```
configs/skills.yaml (version 2)            configs/motiongen/constraint_presets.yaml
        │ load_catalogue                              │ motiongen.constraints.load_presets
        ▼                                             ▼
  Catalogue{skills: {id: schemas.skill.SkillSpec}, presets: {name: ConstraintPreset}, version}
        │ legacy_view(spec)                           │ build_control(preset, target)  (motiongen.hints.build_hint)
        ▼                                             ▼
  motiongen.registry.SkillSpec (version-1 fields)   OmniControl control array (J, 196, 3), joint ids, t_contact
  = what load_registry() returns
```

`legacy_view` maps the v2 fields back onto the version-1 registry object, so `load_registry()` returns exactly what it
returned before the rewrite (field-for-field equality with the frozen v1 file `tests/fixtures/skills/skills_v1.yaml` for
all 11 version-1 skills; `free_motion`, added in M3, is not in that file; the 3 G1 entries `place`, `return_to_ready`,
`shift_stance` have no version-1 counterpart and map to `pipeline: mechanical`, so `generates` is False). The mapping: `variant`/`variants` = `motion.default_variant` / the variant names; `hint_template` = the
default variant's preset name; `pipeline` = its generation pipeline, or for a skill that generates nothing the
executor's backend (`EXECUTOR_PIPELINE`: `named_clip` -> null, `walk` -> `sonic_planner`, `mechanical`, `engineered_place`, `ready`,
`walk_bank_step` -> `mechanical`); `controlled_joints` = the preset's joints in first-appearance order (explicit only for `sit`, whose
preset `pelvis_sit` does not exist yet); target, effector, playback limits, detector and agent fields copy over.

## Public interface

| Name | What it does |
|---|---|
| `load_catalogue(path=None, presets_path=None) -> Catalogue` | load + validate `configs/skills.yaml` v2 and the presets; a v1 file raises `ValueError` |
| `catalogue_from_doc(doc, raw, source)` | same from an already parsed document (the registry uses it so the file is parsed once) |
| `Catalogue.get(id_or_alias)` | entry by id or alias (case-insensitive); `AHError(UNKNOWN_SKILL)` otherwise |
| `Catalogue.preset_for(spec, variant=None)` | the `ConstraintPreset` of a skill/variant, `None` if it generates nothing or the preset is undefined |
| `legacy_view(spec, catalogue=None)` | the version-1 `motiongen.registry.SkillSpec` of an entry |
| `spec_hash(spec, variant=None, catalogue=None)` | sha256 of the entry plus the resolved motion and preset contents (ignores YAML comments/formatting); cache-key ingredient for M2 |
| `EXECUTOR_PIPELINE` | executor kinds that generate nothing -> the version-1 `pipeline` value |

The entry schema is `agentic_humanoids.schemas.skill` (`SkillSpec`, `MotionSpec`, `MotionVariant`, `SkillTarget`,
`ExecutorRef`, `DetectorRef`, `AgentExposure`, `AgentSemantics`, `Constraint`, `TContact`, `ConstraintPreset`); JSON
goldens `schemas/json/SkillSpec.json` and `schemas/json/ConstraintPreset.json`.

## Example

```python
>>> from agentic_humanoids.skills import load_catalogue, legacy_view
>>> cat = load_catalogue()
>>> s = cat.get("pick_side_table")
>>> s.motion.resolve("stand").preset, s.motion.resolve().preset, s.executor.kind
('wrist_lift_stand', 'wrist_hold_lift', 'generated_reach')
>>> legacy_view(cat.get("rotate_wrist"), cat).pipeline
'mechanical'
```

## Configuration

- `configs/skills.yaml` (version 2): the catalogue. Prompts are copied verbatim from
  `submodules/DreamControl/TrajGen/utils/text_control_example.py` (a test greps them, variant prompts included).
- `configs/motiongen/constraint_presets.yaml` (owned by motiongen): the presets, and `preset_impl`
  (`constraints` default, `legacy` = the old template functions).

Both files' bytes enter `motiongen.api.config_hash`, and `Registry.version` is the sha256 of `configs/skills.yaml`,
so the M1 rewrite changed every API-1 `config_hash` once. Consequences:

- API-1 cache keys miss once (the motion bank is keyed by skill and target, not by these hashes; M2's planned
  `scripts/tools/rekey_bank.py` re-keys the bank and cache).
- Precomputed eval candidate sets (`eval.candidate_cache`) record the `config_hash` they were made with; every set made
  before M1 is now reported `stale` (the sweep preflight refuses it, CAND regenerates it on a GPU). `rekey_bank.py` is
  not planned to cover these sets: regenerate them with `scripts/eval/precompute_candidates.py`.
- The agent registry version string (`Registry.version`) changes.

`configs/motiongen/pick.yaml` `hint_templates` no longer drives generation: `hints.build_hint` reads the presets. Those
numbers feed only the oracle functions (`hints.TEMPLATES`) and must equal the presets (a test checks it).

## Tests

```bash
OMP_NUM_THREADS=4 PYTHONPATH=src .envs/sonic/bin/python -m pytest -q tests/unit/test_skill_catalogue.py \
    tests/unit/test_motiongen_constraints_parity.py tests/unit/test_motiongen_registry.py
PYTHONPATH=src .envs/sonic/bin/python -m pytest -q --doctest-modules src/agentic_humanoids/skills src/agentic_humanoids/schemas/skill.py
```

- `test_skill_catalogue.py`: legacy view == v1 registry for the 11 version-1 skills (`free_motion` checked apart); `validate_refs`, aliases, agent lists
  unchanged; every skill/variant preset equals its template; pick variants agree with `configs/motiongen/pick.yaml`;
  prompt grep against upstream; `spec_hash` semantics; a new skill is one entry; schema rejections.
- `test_motiongen_constraints_parity.py`: the 11 presets vs the 11 template functions, `np.array_equal` of control,
  joint ids and contact frame over the upstream grids, identical errors outside the schedules.

## Extending this module

- **New generated skill:** add an entry to `configs/skills.yaml` naming an existing preset (or add the preset to
  `configs/motiongen/constraint_presets.yaml` first). It appears in `load_registry()` with no code change
  (`test_a_new_skill_is_one_catalogue_entry`); so does a `status: planned` entry or a new variant name (the legacy
  `SkillSpec.variant` is any name from the entry's `variants`). Until M2, `motiongen.api.generate_motion` still routes by pipeline id,
  so a new pipeline needs the motiongen steps in `src/agentic_humanoids/motiongen/README.md`.
- **New executor kind that generates nothing:** add it to `schemas.skill.NOT_GENERATED_EXECUTORS` and, while the
  legacy view exists, to `EXECUTOR_PIPELINE`.
- **What the agent sees** (ticket G1, done): `agent` (`enabled` = the one p0 switch, `description` = the tool text) and
  `semantics` (`accepts_classes`, `requires` / `effects` in the top-level `predicates` vocabulary, `arguments`,
  `arguments_required`, `deployment_only`) of the entry; `agent.semantics.load_agent_registry` reads nothing else.
- **Which executor runs it**: `executor.kind` (+ `params`) is what API-2 dispatches on
  (`orchestrator.executors.kind_for_skill`); the kind must be registered there.
