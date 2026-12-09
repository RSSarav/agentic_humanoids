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
template functions). Both enter `motiongen.api.config_hash`, so the M1 rewrite changed API-1 config hashes and cache
keys once.

## Tests

`tests/unit/test_skill_catalogue.py`, `tests/unit/test_motiongen_constraints_parity.py`, `tests/unit/test_motiongen_registry.py`
(CPU, both envs), and the unchanged `tests/unit/test_motiongen_hints*.py` (bit-exact against upstream, trajgen env).

## Limitations

- `configs/motiongen/pick.yaml` still drives the pick pipeline (variants, prompts, boxes, template numbers) until M2;
  a test requires it to agree with the catalogue and the presets.
- Generation still routes by pipeline id (`motiongen.api`); M2 moves it onto `spec.motion.generator` and profiles.
- `configs/skill_semantics.yaml` is not merged yet (ticket G1); `SkillSpec.semantics` is empty for every entry.
