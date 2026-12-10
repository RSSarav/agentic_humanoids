"""``KimodoGenerator``: the registered stub for the Kimodo generator (plan_generalist_mvp M12).

No Kimodo repo or API has been handed to this project yet, so this stub does not call Kimodo and does not guess an
API. It is registered under ``kimodo`` so that a ``profiles.yaml`` bundle can name it (``generator: kimodo``), and
every call that would need the model (:meth:`KimodoGenerator.load`, :meth:`KimodoGenerator.generate`) raises one
structured error: ``AHError`` with ``GENERATION_FAILED``, ``retryable=False`` and ``detail.reason ==
"not_implemented"``. ``detail.needed`` holds :data:`NEEDED`, the questions that must be answered before the stub becomes
a real generator. API-1 (``generate_motion``) returns that error as a ``FAILED`` :class:`MotionResult`, so a request
routed to Kimodo fails cleanly and never reaches ``api._post``.

There is no ``NOT_IMPLEMENTED`` member in the 14 canonical error codes (``common/errors.py``, ADR-10), and adding one is
an interface change owned by ``common``. So the "not implemented" state is ``GENERATION_FAILED`` with
``detail.reason = "not_implemented"`` (:data:`NOT_IMPLEMENTED`).

Example:
    >>> from agentic_humanoids.common.errors import AHError
    >>> from agentic_humanoids.motiongen.generators.base import GenerationJob
    >>> job = GenerationJob(skill_id="free_motion", variant="stand", bundle="kimodo_free", seed=0, k=1,
    ...                     text="a person waves")
    >>> try:
    ...     KimodoGenerator().generate(job)
    ... except AHError as e:
    ...     e.code.value, e.info.retryable, e.info.detail["reason"], sorted(e.info.detail["needed"])
    ('GENERATION_FAILED', False, 'not_implemented', ['output_layout', 'repo_or_api', 'retarget'])
"""

from __future__ import annotations

from typing import Any

from agentic_humanoids.common.errors import AHError, make_error

from .base import GenerationJob, GeneratorCaps, StageHook

__all__ = ["KimodoGenerator", "NEEDED", "NOT_IMPLEMENTED", "not_implemented_error"]

#: ``detail.reason`` of the stub's error.
NOT_IMPLEMENTED = "not_implemented"

#: What the project needs from Kimodo before the stub can become a generator (key -> question). The same list is in
#: ``docs/modules/motiongen.md`` ("Kimodo generator (M12)"); ``tests/unit/test_generator_registry.py`` keeps them equal.
NEEDED: dict[str, str] = {
    "repo_or_api": "Which Kimodo to integrate: the repo and commit (or a service URL), and the call that turns a text "
                   "prompt (and constraints, if any) into a motion.",
    "output_layout": "What that call returns: G1 robot joints (joint count and order, root position, root quaternion "
                     "order, fps, clip length) or a human skeleton (which skeleton, joint order, units, fps).",
    "retarget": "Whether the PyRoki human-to-G1 retarget is needed: only if the output is a human skeleton; robot "
                "joints go straight to the importer.",
}  # fmt: skip


def not_implemented_error(job: GenerationJob | None = None) -> AHError:
    """The stub's structured error (``GENERATION_FAILED``, not retryable, ``detail.reason = "not_implemented"``).

    Example:
        >>> e = not_implemented_error()
        >>> e.code.value, e.info.stage, e.info.detail["generator"], e.info.detail["skill_id"]
        ('GENERATION_FAILED', 'generate', 'kimodo', None)
    """
    detail: dict[str, Any] = {"reason": NOT_IMPLEMENTED, "generator": KimodoGenerator.name, "needed": dict(NEEDED),
                              "skill_id": job.skill_id if job is not None else None,
                              "bundle": job.bundle if job is not None else None,
                              "doc": "docs/modules/motiongen.md#kimodo-generator-m12"}  # fmt: skip
    return AHError(make_error("GENERATION_FAILED", "the kimodo generator is a stub (M12): no Kimodo repo or API has been "
                              "integrated yet; see detail.needed", stage="generate", detail=detail,
                              retryable=False))  # fmt: skip


class KimodoGenerator:
    """Registered Kimodo stub (see module docs): it satisfies :class:`.base.MotionGenerator` and generates nothing.

    Args:
        models: ignored (the factory signature of :func:`agentic_humanoids.motiongen.generators.get_generator`).
        cfg: ignored until Kimodo is integrated.

    Example:
        >>> from agentic_humanoids.motiongen.generators.base import MotionGenerator
        >>> isinstance(KimodoGenerator(), MotionGenerator), KimodoGenerator().name
        (True, 'kimodo')
    """

    name = "kimodo"

    def __init__(self, models: Any = None, cfg: dict[str, Any] | None = None):
        self.calls: list[GenerationJob] = []

    def caps(self) -> GeneratorCaps:
        """Capabilities of the stub: nothing (0 frames, no text, no constraints, joint layout ``unknown``). The real
        values come from Kimodo's output layout (:data:`NEEDED` ``output_layout``), not from guesses.

        Example:
            >>> c = KimodoGenerator().caps()
            >>> c.max_frames, c.text_only, c.spatial_constraints, c.joints
            (0, False, False, 'unknown')
        """
        return GeneratorCaps(name=self.name, max_frames=0, fps=0.0, text_only=False, spatial_constraints=False,
                             joints="unknown")

    def load(self, cfg: dict[str, Any] | None = None) -> None:
        """Raises the structured not-implemented error (there is no model to load).

        Example:
            >>> try:
            ...     KimodoGenerator().load()
            ... except AHError as e:
            ...     e.info.detail["reason"]
            'not_implemented'
        """
        raise not_implemented_error()

    def generate(self, job: GenerationJob, *, stage_hook: StageHook | None = None) -> dict[str, Any]:
        """Records ``job`` and raises the structured not-implemented error (no candidates, no stage hook calls).

        Example:
            >>> g = KimodoGenerator()
            >>> job = GenerationJob(skill_id="s", variant="v", bundle="b", seed=0, k=2)
            >>> try:
            ...     g.generate(job)
            ... except AHError as e:
            ...     e.info.detail["bundle"], len(g.calls)
            ('b', 1)
        """
        self.calls.append(job)
        raise not_implemented_error(job)
