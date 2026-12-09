"""Motion-generator interface (plan_generalist_mvp M2): what API-1 asks a generator for, and what it gets back.

API-1 (``motiongen.api.generate_motion``) builds a :class:`GenerationJob` from the request, the catalogue and the
profile bundle, asks the bundle's generator for K candidates, and post-processes them (import, mirror, IK, validate,
rank) the same way for every generator. A generator is any object with the :class:`MotionGenerator` methods;
register a new one with :func:`agentic_humanoids.motiongen.generators.register_generator` (no change to ``api._post``).

Candidates stay plain dicts (the layout the pre-M2 engines produced), because ``api._post``, the cache, the bank and
every CPU fake already consume it; :data:`CANDIDATE_KEYS` lists what ``_post`` and the importers read and
:func:`check_run` verifies it. Pure python + pydantic; any env.

Example:
    >>> job = GenerationJob(skill_id="press_button_stand", variant="stand", bundle="press_stand", seed=0, k=2,
    ...                     text="a person stands in place, presses elevator button", preset="wrist_press_stand",
    ...                     target_gen_rb=(0.3, -0.15, 1.0))
    >>> job.k, job.target_gen_rb
    (2, (0.3, -0.15, 1.0))
    >>> check_run({"candidates": [{"q27": 1}], "timings": {}, "meta": {}})[0].startswith("candidate 0 lacks")
    True
"""

from __future__ import annotations

from typing import Any, Callable, Protocol, runtime_checkable

from pydantic import Field

from agentic_humanoids.schemas.base import AHModel

__all__ = ["GeneratorCaps", "GenerationJob", "MotionGenerator", "CANDIDATE_KEYS", "REQUIRED_KEYS", "check_run",
           "StageHook"]

#: ``stage_hook(name)`` is called at ``sample:start``, ``retarget:start``, ``refine:start`` / ``refine:<i>``; it may
#: raise to cancel the job (the API-1 service uses it).
StageHook = Callable[[str], None]

#: Keys every candidate dict must carry (read by ``api._post``, ``convert.candidate_to_motion`` and the pick importer).
CANDIDATE_KEYS = ("candidate_index", "accepted", "reject_reasons", "refined", "q27", "root_pos", "root_quat_wxyz",
                  "fps", "contact_frame", "phases", "hand_error_m", "provenance")

#: The subset ``api._post`` and the press importer cannot run without (``generate_motion`` refuses a run lacking one
#: with GENERATION_FAILED ``bad_candidates``; the other keys are read with defaults). Pick importers also read
#: ``phases`` and ``sole_reground``; a candidate without them is rejected as ``import_failed``.
REQUIRED_KEYS = ("candidate_index", "reject_reasons", "refined", "q27", "root_pos", "root_quat_wxyz", "contact_frame",
                 "hand_error_m")


class GeneratorCaps(AHModel):
    """What a generator can do.

    Example:
        >>> GeneratorCaps(name="x", max_frames=196, fps=20.0).spatial_constraints
        True
    """

    name: str
    max_frames: int
    fps: float
    text_only: bool = True                 # generates from a prompt with no spatial constraint
    spatial_constraints: bool = True       # honours joint position constraints (the presets)
    joints: str = "g1_27"                  # candidate joint layout (27-DoF DreamControl order)


class GenerationJob(AHModel):
    """One generation request, already resolved (JSON-able: it can cross a process boundary).

    ``variant`` is the skills.yaml variant, ``bundle`` the profiles.yaml bundle; ``text`` / ``preset`` the catalogue
    prompt and constraint preset of that variant; ``target_gen_rb`` the RIGHT-handed target in ``robot_base`` at
    request time (API-1 mirrors left-arm targets first), ``None`` for target-free motions; ``sampling`` the effective
    sampling options (``SamplingParams`` fields).

    Example:
        >>> GenerationJob(skill_id="s", variant="v", bundle="b", seed=1, k=3).sampling
        {}
    """

    skill_id: str
    variant: str
    bundle: str
    seed: int
    k: int
    text: str | None = None
    preset: str | None = None
    target_gen_rb: tuple[float, float, float] | None = None
    sampling: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class MotionGenerator(Protocol):
    """A motion generator: ``name``, ``caps()``, ``load(cfg)`` and ``generate(job, stage_hook=None) -> run``.

    ``run`` is ``{"candidates": [dict, ...], "timings": {name: seconds}, "meta": {...}}``; ``meta`` should carry
    ``hint`` (what the generator was conditioned on) and ``sampling`` (effective options) for provenance.

    Example:
        >>> from agentic_humanoids.motiongen.generators.fake import FakeGenerator
        >>> isinstance(FakeGenerator(), MotionGenerator)
        True
    """

    name: str

    def caps(self) -> GeneratorCaps: ...

    def load(self, cfg: dict[str, Any] | None = None) -> None: ...

    def generate(self, job: GenerationJob, *, stage_hook: StageHook | None = None) -> dict[str, Any]: ...


def check_run(run: Any, keys: tuple[str, ...] = CANDIDATE_KEYS) -> list[str]:
    """Problems with a generator's output: the run shape and, per candidate, the ``keys`` it lacks (default the full
    contract :data:`CANDIDATE_KEYS`; ``generate_motion`` checks :data:`REQUIRED_KEYS`).

    Example:
        >>> check_run({"candidates": [], "timings": {}, "meta": {}})
        []
        >>> check_run([])
        ['run is not a dict with candidates / timings / meta']
        >>> c = {k: 0 for k in REQUIRED_KEYS}
        >>> check_run({"candidates": [c], "timings": {}, "meta": {}}, REQUIRED_KEYS), len(check_run({"candidates": [c],
        ...     "timings": {}, "meta": {}}))
        ([], 1)
    """
    if not isinstance(run, dict) or not all(k in run for k in ("candidates", "timings", "meta")):
        return ["run is not a dict with candidates / timings / meta"]
    out: list[str] = []
    for i, c in enumerate(run["candidates"]):
        miss = [k for k in keys if k not in c]
        if miss:
            out.append(f"candidate {i} lacks {miss}")
    return out
