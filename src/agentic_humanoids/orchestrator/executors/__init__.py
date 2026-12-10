"""Executor kinds of API-2 (plan_generalist_mvp): one module per ``configs/skills.yaml`` ``executor.kind``.

M3 adds :mod:`.free_motion` (``executor.kind: free_motion``). Until the M4 executor-kind registry lands here, an executor
plugs into API-2 through :mod:`agentic_humanoids.orchestrator.skill_executors` (``register_free_motion`` is called when
the orchestrator package is imported, like ``rotate_wrist``).

Example:
    >>> from agentic_humanoids.orchestrator.executors.free_motion import FREE_MOTION_SKILL
    >>> FREE_MOTION_SKILL
    'free_motion'
"""
