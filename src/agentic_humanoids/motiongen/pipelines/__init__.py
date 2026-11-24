"""Generation pipelines (one per skill family). Pure-python id table; heavy modules import lazily.

Example:
    >>> sorted(PIPELINE_IDS)
    ['button_approach', 'button_stand', 'pick_ground', 'pick_side', 'pick_top']
"""

#: pipeline id (used in configs/skills.yaml) -> (module, callable name); resolved lazily by the registry check
PIPELINE_IDS = {
    "button_approach": ("agentic_humanoids.motiongen.pipelines.button", "generate_button_candidates"),
    "button_stand": ("agentic_humanoids.motiongen.pipelines.button", "generate_button_candidates"),
    # pick skills (038/039/040): one engine, generation profiles in configs/motiongen/pick.yaml
    "pick_side": ("agentic_humanoids.motiongen.pick.pipeline", "generate_pick_candidates"),
    "pick_top": ("agentic_humanoids.motiongen.pick.pipeline", "generate_pick_candidates"),
    "pick_ground": ("agentic_humanoids.motiongen.pick.pipeline", "generate_pick_candidates"),
}

__all__ = ["PIPELINE_IDS"]
