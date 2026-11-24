"""Which motion an arm really executes, and the check that a run used it (protocol amendment 3).

Eval's arm vocabulary (``ablations/*.yaml`` ``motion_source``) and API-2's differ: API-2 maps ``fresh`` to its bank-first
chain and ``cache`` to its API-1 source (``orchestrator.config.MOTION_SOURCE_ALIASES``). Eval therefore never forwards the
arm word; it resolves the arm (+ the experiment's ``motion_source_override``) with :func:`effective_motion` and sends API-2
an explicit source:

| eval ``source`` | arm ``motion_source`` | API-2 ``motion_source`` | served by |
|---|---|---|---|
| ``generated`` | ``fresh`` / ``api1`` with ``candidate_set: precomputed`` | ``api1`` | the stored API-1 live set of (cell, seed, skill) |
| ``bank`` | ``cache``, or any arm under an experiment override | ``bank`` | API-2's motion bank (135) |
| ``ik`` | ``ik`` | ``ik`` | IK-only reach (C5) |

``skill`` is the API-1 request kind of the stored set: ``press_button_stand`` for stand arms (request at the seed's
spawn), ``press_button`` for walk-up arms (request at the planned standoff stance); see :mod:`.candidate_cache`.

:func:`provenance_mismatch` compares a run's eval label with the clip label API-2 reports (``motion_source_api2``:
``api1:<job>``, ``bank:<clip>``, ``ik:<...>``), so a run labelled "generated" that API-2 served from its bank is caught.

Example:
    >>> from agentic_humanoids.eval.arms import load_arms
    >>> a = load_arms()
    >>> [effective_motion(a[x])["source"] for x in ("B", "A", "J", "G", "H")]
    ['generated', 'generated', 'bank', 'ik', 'generated']
    >>> effective_motion(a["A"])["skill"], effective_motion(a["B"])["api2_motion_source"]
    ('press_button', 'api1')
"""

from __future__ import annotations

from typing import Any

__all__ = ["effective_motion", "candidate_skill", "provenance_mismatch", "LABEL_PREFIX"]

#: API-2 clip-label prefix expected for each eval source.
LABEL_PREFIX = {"generated": "api1:", "bank": "bank:", "ik": "ik:"}
_API2 = {"generated": "api1", "bank": "bank", "ik": "ik"}


def candidate_skill(arm) -> str:
    """API-1 request kind of the arm's stored candidate set: ``press_button`` (walk-up) or ``press_button_stand``.

    Example:
        >>> from agentic_humanoids.eval.arms import load_arms
        >>> candidate_skill(load_arms()["A"]), candidate_skill(load_arms()["Ab"])
        ('press_button', 'press_button_stand')
    """
    return "press_button" if getattr(arm, "variant", None) == "walk_up" else "press_button_stand"


def effective_motion(arm, ec: Any = None) -> dict[str, Any]:
    """``{source, api2_motion_source, candidate_set, skill, reason}`` for an arm in an experiment (``ec`` may be None).

    An experiment's ``motion_source_override`` (``{source: bank, reason}``) applies to every arm that would otherwise use
    generated motion; IK-only arms keep ``ik``. ``candidate_set`` is ``precomputed`` only for generated motion.

    Example:
        >>> from agentic_humanoids.eval.arms import load_arms
        >>> from agentic_humanoids.eval.protocol import load_experiment_cfg
        >>> e = effective_motion(load_arms()["B"], load_experiment_cfg("E4")); e["source"], e["api2_motion_source"], e["candidate_set"]
        ('bank', 'bank', 'none')
        >>> effective_motion(load_arms()["B"], load_experiment_cfg("E1"))["candidate_set"]
        'precomputed'
    """
    ms = getattr(arm, "motion_source", "fresh")
    if ms == "ik":
        src, reason = "ik", None
    elif ms == "cache":
        src, reason = "bank", f"arm {arm.arm_id} is the motion-bank arm (135)"
    else:
        src, reason = "generated", None
    ov = getattr(ec, "motion_source_override", None) if ec is not None else None
    if ov and src == "generated":
        src, reason = str(ov["source"]), f"{ec.id} override: {ov.get('reason', '')}".strip()
    cs = getattr(arm, "candidate_set", "none") if src == "generated" else "none"
    return {"source": src, "api2_motion_source": _API2[src], "candidate_set": cs, "skill": candidate_skill(arm), "reason": reason}


def provenance_mismatch(source: str | None, api2_label: str | None) -> bool:
    """True when API-2's clip label contradicts the eval source (no label = nothing was planned: never a mismatch).

    Example:
        >>> provenance_mismatch("generated", "bank:2_0_-33_-83"), provenance_mismatch("generated", "api1:job#0")
        (True, False)
        >>> provenance_mismatch("bank", None), provenance_mismatch("ik", "ik:min_jerk"), provenance_mismatch("ik", "")
        (False, False, False)
    """
    if not source or not api2_label or source not in LABEL_PREFIX:
        return False
    return not str(api2_label).startswith(LABEL_PREFIX[source])
