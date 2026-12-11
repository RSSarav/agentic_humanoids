"""Subtask chain with automatic checks: a pick / place as gated subtasks (see ``README`` of ``orchestrator``,
section "Subtask chain"). Config: ``configs/orchestrator/subtask_checks.yaml``.

Example:
    >>> from agentic_humanoids.orchestrator.subtasks.checks import CHECKS
    >>> sorted(CHECKS)
    ['approach_window', 'contact', 'in_hand', 'lift', 'palm_to_target', 'placed', 'stance', 'target_fresh']
"""
