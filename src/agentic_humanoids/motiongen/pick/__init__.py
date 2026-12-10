"""Target-conditioned pick generation (issues 038 side grasp, 039 top grasp, 040 ground pick).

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
"""
