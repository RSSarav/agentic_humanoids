"""Orchestrator (API-2 ``execute_skill``, API-3 ``execute_instruction``).

Every skill's executor is its catalogue ``executor.kind`` (``configs/skills.yaml``; ``orchestrator.executors``): since
ticket G1 ``rotate_wrist`` (kind ``mechanical``) and ``shift_stance`` (kind ``walk_bank_step``) are no longer registered
here through ``skill_executors.register_skill_executor``. ``orchestrator.wrist.register_rotate_wrist`` and
``orchestrator.pick.shift_stance.register_shift_stance`` remain for callers that want the override layer explicitly.

Example:
    >>> from agentic_humanoids.orchestrator.execute_skill import executor_path
    >>> executor_path("rotate_wrist"), executor_path("shift_stance")
    ('mechanical', 'walk_bank_step')
"""
