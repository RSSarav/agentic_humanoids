"""Generation engines of the DreamControl generator (one per skill family): :mod:`.button` (press) and
``motiongen.pick.pipeline`` (picks). Since M2 no table here routes skills: a skill's catalogue ``pipeline`` id is
resolved by ``configs/motiongen/profiles.yaml`` (:mod:`agentic_humanoids.motiongen.profiles`).

Example:
    >>> from agentic_humanoids.motiongen.profiles import load_profiles
    >>> sorted(load_profiles().pipelines)  # doctest: +NORMALIZE_WHITESPACE
    ['button_approach', 'button_stand', 'free', 'pick_ground', 'pick_side', 'pick_top', 'place_generated',
     'press_table', 'punch', 'squat']
"""
