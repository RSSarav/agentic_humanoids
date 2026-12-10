# `agentic_humanoids.motiongen.pick`

Target-conditioned pick generation (issues 038 side grasp, 039 top grasp, 040 ground pick).

Same pipeline as the button skills (hint -> OmniControl sampling -> PyRoki retarget -> refine -> adapter import ->
mirror -> 130 arm IK -> 043/044 validation -> 131 ranking), reached through API-1 ``generate_motion`` with the pick skill
ids of ``configs/skills.yaml``. GRASP = ATTACHMENT ABSTRACTION: SONIC's G1 has fixed Dex3 fingers, so a "grasp" is the
palm point (``right_rubber_hand`` origin) reaching the grasp point; the simulator welds the object (sim issue 141).

Modules (pure ones import in any env; ``retarget``/``refine``/``pipeline`` run models only in ``.envs/trajgen``):

* :mod:`.config` - ``configs/motiongen/pick.yaml``; :mod:`.hint_templates` - the new hint templates (registered in
  ``motiongen.hints.TEMPLATES``); :mod:`.reach` - 037 reachability per pick skill; :mod:`.metrics` - grasp
  classification (side / top / ground) from a CanonicalMotion; :mod:`.convert` - candidate -> CanonicalMotion;
* :mod:`.retarget` - pick contact detection + upstream filters on top of the button retargeter;
  :mod:`.refine` - hold/blend prepend, held pelvis/left arm; :mod:`.pipeline` - :class:`~.pipeline.PickEngine`;
* :mod:`.ik_carry` - 130 IK to the end of the contact window, correction carried through the lift;
* :mod:`.api` - the pick profile helpers ``motiongen.api.generate_motion`` uses through the pick bundles (variant
  selection, IK, sampling, grasp gates, the pick motion bank ``api.bank_for``).

Skills and generation profiles (``configs/motiongen/pick.yaml``): ``pick_side_table`` -> ``side_stand`` (stand-in-place,
upstream Pick_real, the main table mode) or ``side_approach`` (walk-up, upstream Pick_sim), chosen by
``options.variant`` (``stand`` | ``approach`` | ``auto`` = stand when reachable standing); ``pick_top_table`` ->
``top_stand`` (039); ``pick_ground`` -> ``ground`` (040).

Which skills are picks is data, not code (M2): ``configs/motiongen/profiles.yaml`` routes ``pick_side_table`` /
``pick_top_table`` / ``pick_ground`` to the ``pick_*`` bundles, and ``pick.yaml skills`` lists their profiles.

Example:

    >>> from agentic_humanoids.motiongen.pick.config import load_pick_config
    >>> sorted(load_pick_config()["skills"])
    ['pick_ground', 'pick_side_table', 'pick_top_table']

Part of the [`motiongen` module](../README.md). This README is drafted from the code's own docstrings (`scripts/dev/draft_dir_readmes.py`).

## Files

| File | Purpose (first docstring line) |
|---|---|
| `api.py` | Pick profile helpers of API-1: what the ``pick_*`` bundles of ``configs/motiongen/profiles.yaml`` call. |
| `config.py` | Loads ``configs/motiongen/pick.yaml`` (every pick number lives there). Pure python (pyyaml); any env. |
| `convert.py` | Pick candidate dict -> :class:`CanonicalMotion` through the adapter importer (134), task ``Pick`` (tag ``grab_pos``). |
| `hint_templates.py` | Pick hint templates (issues 038/039/040), registered in :data:`agentic_humanoids.motiongen.hints.TEMPLATES`. |
| `ik_carry.py` | Target-correcting arm IK for picks: the 130 post-pass up to the end of the contact window, then the correction is |
| `metrics.py` | Grasp classification of a pick motion at its contact frame (039 top-approach classifier, 040 crouch check). |
| `pipeline.py` | Pick pipeline as a library (038/039/040): hint -> K samples -> retarget -> pick filters -> refine -> candidates. |
| `reach.py` | 037 reachability for the pick skills (out-of-workspace targets answer TARGET_UNREACHABLE before any sampling). |
| `refine.py` | Light refinement of retargeted pick motions (hold + blend from the default pose; held pelvis / left arm). |
| `retarget.py` | Pick contact detection + upstream filters, applied after the (unchanged) PyRoki retarget solve. |

## Environment

Any env (pure Python / numpy) for the package itself; some files may need more (see below).

## Tests

- `tests/unit/test_motiongen_calib.py`
- `tests/unit/test_motiongen_pick.py`
- `tests/unit/test_motiongen_sampling_params.py`

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_motiongen_calib.py tests/unit/test_motiongen_pick.py tests/unit/test_motiongen_sampling_params.py
```
