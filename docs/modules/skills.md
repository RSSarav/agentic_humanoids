# skills: the skill catalogue (SkillSpec v2)

Implementation details: [`src/agentic_humanoids/skills/README.md`](../../src/agentic_humanoids/skills/README.md).
Plan: [plan_generalist_mvp.md](../plan_generalist_mvp.md) ticket M1.

## Purpose

Each skill is one entry in `configs/skills.yaml` (`version: 2`), validated by
`agentic_humanoids.schemas.skill.SkillSpec`. The entry holds the target (kind, effector, workspace), the motion spec
(verbatim upstream prompt, a named constraint preset, the generation pipeline, variants such as `stand` / `approach`),
the executor kind, the success detector and the agent exposure. Constraint presets
(`configs/motiongen/constraint_presets.yaml`) describe a spatial hint as data: a joint, a frame window, a position in
robot axes (`fwd`, `left`, `up`) and a contact-frame rule.

**Environment:** any (pydantic + pyyaml; numpy for the presets).

## Public interface

```python
from agentic_humanoids.skills import load_catalogue, legacy_view, spec_hash
cat = load_catalogue()                                   # Catalogue(skills, presets, version, source)
spec = cat.get("pick_side_table")                        # by id or alias; AHError(UNKNOWN_SKILL) otherwise
spec.motion.resolve("stand").preset                      # 'wrist_lift_stand'
cat.preset_for(spec, "stand").joint_ids                  # [21, 19, 0]
legacy_view(spec, cat)                                   # motiongen.registry.SkillSpec (version-1 fields)
spec_hash(spec, "stand", cat)                            # sha256 of the entry + resolved preset
```

`motiongen.registry.load_registry()` returns the legacy view of every entry, so existing callers are unchanged.
`motiongen.hints.build_hint(spec, target)` builds the hint from the preset named by `spec.hint_template`
(`motiongen.constraints.build_control`).

## Parity (what "unchanged" means, measured by the CPU tests)

- `legacy_view(entry) ==` the version-1 registry entry (frozen copy `tests/fixtures/skills/skills_v1.yaml`) for all 11
  skills, including `rotate_wrist` (`pipeline: mechanical`), `play_motion` (named clip) and `walk_to` (SONIC planner).
- For all 11 presets, `build_control` gives `np.array_equal` control arrays, identical joint ids and contact frames
  compared with the 11 template functions (`hints.TEMPLATES`), over the upstream sampling grids (400 draws each for
  press / reach / hold / kick / punch, the 500-point stand grid, the 300-point lift grid, 5 squat targets) and dense
  grids for the two new pick templates; errors outside the schedules carry the same code and message.

## Configs read

`configs/skills.yaml`, `configs/motiongen/constraint_presets.yaml` (`preset_impl`: `constraints` default, `legacy` =
template functions). Both enter `motiongen.api.config_hash`, so the M1 rewrite changed every API-1 `config_hash` once.
What that invalidates:

- API-1 cache keys: every cache entry misses once (M2's planned `scripts/tools/rekey_bank.py` re-keys the motion bank
  and cache; it does not exist yet).
- Precomputed eval candidate sets (`eval.candidate_cache`, made by `scripts/eval/precompute_candidates.py`): each set
  records the `config_hash` it was made with, and `entry_status` compares it with `motiongen.api.expected_config_hash`
  now. Every set made before M1 is therefore reported `stale`: the sweep preflight refuses it and CAND regenerates it
  on a GPU. `rekey_bank.py` is not planned to cover these sets, so they must be regenerated.
- `Registry.version` (sha256 of `configs/skills.yaml`) changed, so the agent registry's version string
  (`agent.semantics.load_agent_registry`, prefix `Registry.version[:16]`) changes too.

## Tests

`tests/unit/test_skill_catalogue.py`, `tests/unit/test_motiongen_constraints_parity.py`, `tests/unit/test_motiongen_registry.py`
(CPU, both envs), and the unchanged `tests/unit/test_motiongen_hints*.py` (bit-exact against upstream, trajgen env).

## Limitations

- `configs/motiongen/pick.yaml` still drives the pick pipeline's variants, prompts, boxes and generation profiles
  until M2. Its `hint_templates` numbers no longer drive generation: `hints.build_hint` (which `motiongen.pick.pipeline`
  calls) builds the pick hints from `configs/motiongen/constraint_presets.yaml`. `hint_templates` is read only by the
  oracle template functions (`hints.TEMPLATES`, also used with `preset_impl: legacy`), and a test requires it to equal
  the presets, so changing a number there alone changes no hint and fails that test. Tune the presets.
- A planned skill (`status: planned`) or a new variant name is accepted by both the catalogue and the legacy registry
  view (`tests/unit/test_skill_catalogue.py`); API-1 still refuses to generate a planned skill.
- Generation still routes by pipeline id (`motiongen.api`); M2 moves it onto `spec.motion.generator` and profiles.
- G1 merged `configs/skill_semantics.yaml` and `configs/orchestrator_executors.yaml` into the catalogue: every entry
  has `semantics` (accepts_classes, requires/effects, tool arguments), the top level has `predicates`, and `executor`
  (kind + params) is what API-2 dispatches on. `place`, `return_to_ready` and `shift_stance` are entries (`status:
  planned` kept so the agent's tool text, which ends "Status: planned.", is unchanged).
