"""Request/response schemas for the three APIs (issue 007, ADR-10).

* API-1 ``generate_motion(MotionRequest) -> MotionResult``
* API-2 ``execute_skill(SkillRequest, runtime) -> ExecutionResult``
* API-3 ``execute_instruction(...) -> TaskResult`` (see :mod:`agentic_humanoids.schemas.agent`)

Rules: every target carries ``frame`` + ``frame_pose_world`` (bare xyz is rejected unless ``frame == 'world'``);
``slow_down_factor`` in [1, 3]; ``num_candidates`` in [1, 32], default 8; errors are :class:`ErrorInfo`.

Example:
    >>> from agentic_humanoids.schemas.api import MotionRequest, TargetSpec
    >>> req = MotionRequest(skill_id="press_button",
    ...                     target=TargetSpec(position=[0.5, 0.1, 1.0], frame="world"))
    >>> req.num_candidates, req.slow_down_factor
    (8, 1.0)
    >>> MotionRequest.model_validate_json(req.model_dump_json()) == req
    True
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from enum import Enum
from typing import Any

from pydantic import Field, field_validator, model_validator

from agentic_humanoids.common.errors import AHError, ErrorInfo, invalid_request, unknown_skill
from agentic_humanoids.frames.pose import Pose
from agentic_humanoids.frames.transforms import Frame
from agentic_humanoids.schemas.base import AHModel, Finite, SchemaVersion, Vec3, Vec4

__all__ = [
    "DEFAULT_NUM_CANDIDATES",
    "MAX_NUM_CANDIDATES",
    "MAX_INLINE_MOTION_B64_CHARS",
    "TARGET_FRAMES",
    "JobState",
    "ExecutionStatus",
    "PoseModel",
    "TargetSpec",
    "Timings",
    "Provenance",
    "CandidateInfo",
    "MotionRequest",
    "MotionResult",
    "SkillRequest",
    "ExecutionResult",
    "ErrorInfo",
    "from_proposal_json",
    "new_request_id",
]

DEFAULT_NUM_CANDIDATES = 8
MAX_NUM_CANDIDATES = 32
#: size cap for inline base64 motions (4 MiB of base64 text); larger motions must use ``motion_path``
MAX_INLINE_MOTION_B64_CHARS = 4 * 1024 * 1024
#: frames a target may be expressed in at an API boundary
TARGET_FRAMES = ("world", "robot_base", "pelvis", "camera")


def new_request_id() -> str:
    """A fresh 12-hex-char request id.

    Example:
        >>> len(new_request_id())
        12
    """
    return uuid.uuid4().hex[:12]


class JobState(str, Enum):
    """Generation-job states (API-1 HTTP service); serialized upper-case.

    Example:
        >>> JobState("TIMED_OUT").value
        'TIMED_OUT'
    """

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"

    @property
    def terminal(self) -> bool:
        """True for SUCCEEDED/FAILED/CANCELLED/TIMED_OUT.

        Example:
            >>> JobState.RUNNING.terminal, JobState.FAILED.terminal
            (False, True)
        """
        return self in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED, JobState.TIMED_OUT)


class ExecutionStatus(str, Enum):
    """API-2 outcome: SUCCEEDED = executed + detector success; TASK_FAILED = executed, no success;
    ABORTED = a guard fired; ERROR = could not execute.

    Example:
        >>> ExecutionStatus("TASK_FAILED").name
        'TASK_FAILED'
    """

    SUCCEEDED = "SUCCEEDED"
    TASK_FAILED = "TASK_FAILED"
    ABORTED = "ABORTED"
    ERROR = "ERROR"


class PoseModel(AHModel):
    """JSON pose: position (m) + quaternion wxyz. Converts to/from :class:`~agentic_humanoids.frames.Pose`.

    Example:
        >>> p = PoseModel(pos=[1, 2, 3])
        >>> p.quat_wxyz, p.to_pose().pos.tolist()
        ([1.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0])
    """

    pos: Vec3
    quat_wxyz: Vec4 = Field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])

    @field_validator("quat_wxyz")
    @classmethod
    def _unit(cls, v: list[float]) -> list[float]:
        n = sum(x * x for x in v) ** 0.5
        if abs(n - 1.0) > 1e-3:
            raise ValueError(f"quaternion must be unit norm (got {n:.4f})")
        return [x / n for x in v]

    def to_pose(self) -> Pose:
        """Convert to a frames ``Pose``."""
        return Pose(self.pos, self.quat_wxyz)

    @classmethod
    def from_pose(cls, p: Pose) -> PoseModel:
        """Build from a frames ``Pose``.

        Example:
            >>> PoseModel.from_pose(Pose([0, 0, 1])).pos
            [0.0, 0.0, 1.0]
        """
        return cls(pos=[float(x) for x in p.pos], quat_wxyz=[float(x) for x in p.quat])


class TargetSpec(AHModel):
    """A target point with its frame. ``frame_pose_world`` is the world pose of ``frame`` at request time
    (mandatory unless ``frame == 'world'``; a bare xyz in a non-world frame is rejected).

    Example:
        >>> t = TargetSpec(position=[0.4, 0, 0.9], frame="robot_base",
        ...                frame_pose_world={"pos": [1, 0, 0], "quat_wxyz": [1, 0, 0, 0]})
        >>> t.to_world().tolist()
        [1.4, 0.0, 0.9]
    """

    position: Vec3
    frame: str = "world"
    frame_pose_world: PoseModel | None = None
    approach_normal: Vec3 | None = None

    @field_validator("frame")
    @classmethod
    def _frame(cls, v: str) -> str:
        if v not in TARGET_FRAMES:
            raise ValueError(f"frame must be one of {TARGET_FRAMES}, got {v!r}")
        Frame(v)  # also a known Frame
        return v

    @model_validator(mode="after")
    def _need_pose(self) -> TargetSpec:
        if self.frame != "world" and self.frame_pose_world is None:
            raise ValueError(f"frame_pose_world is required when frame == {self.frame!r}")
        return self

    def to_world(self):
        """Target position in world as a numpy array (applies ``frame_pose_world``).

        Example:
            >>> TargetSpec(position=[1, 2, 3]).to_world().tolist()
            [1.0, 2.0, 3.0]
        """
        import numpy as np

        if self.frame == "world" or self.frame_pose_world is None:
            return np.asarray(self.position, dtype=np.float64)
        return self.frame_pose_world.to_pose().apply(np.asarray(self.position, dtype=np.float64))


class Timings(AHModel):
    """Per-stage wall times in seconds (all optional).

    Example:
        >>> Timings(generation_s=61.2, total_s=70.0).execution_s is None
        True
    """

    perception_s: Finite | None = Field(default=None, ge=0)
    llm_s: Finite | None = Field(default=None, ge=0)
    queue_s: Finite | None = Field(default=None, ge=0)
    generation_s: Finite | None = Field(default=None, ge=0)
    adapt_s: Finite | None = Field(default=None, ge=0)
    execution_s: Finite | None = Field(default=None, ge=0)
    total_s: Finite | None = Field(default=None, ge=0)


class Provenance(AHModel):
    """Where a result came from (for reproducibility).

    Example:
        >>> Provenance(skill_id="press_button", seed=3).seed
        3
    """

    skill_id: str | None = None
    prompt: str | None = None
    prompt_version: str | None = None
    provider: str | None = None
    model: str | None = None
    seed: int | None = None
    git_sha: str | None = None
    submodule_shas: dict[str, str] = Field(default_factory=dict)
    model_shas: dict[str, str] = Field(default_factory=dict)
    config_hash: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class CandidateInfo(AHModel):
    """One generated candidate motion and why it was kept/rejected.

    Example:
        >>> CandidateInfo(index=2, valid=False, rejection_reasons=["wrist_limit"]).score is None
        True
    """

    index: int = Field(ge=0)
    valid: bool = True
    score: Finite | None = None
    ee_error_mm: Finite | None = None
    rejection_reasons: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


class MotionRequest(AHModel):
    """API-1 request: generate a reference motion for a skill + target, or (M3) for a target-free skill + text.

    ``target`` is optional at the schema level: a skill whose catalogue target kind is ``none`` (``free_motion``) is
    generated from ``text`` alone, and API-1 refuses a missing target for every other skill (``INVALID_REQUEST``
    ``missing_target``). ``text`` is the free prompt of a ``text_mode: free`` skill; skills with a fixed catalogue
    prompt refuse it (``text_not_accepted``). ``initial_q`` (29, MuJoCo order) optionally gives the measured joint
    state to blend from.

    Example:
        >>> MotionRequest(skill_id="press_button", target={"position": [0.5, 0, 1.0]},
        ...               num_candidates=4, seed=1).num_candidates
        4
        >>> r = MotionRequest(skill_id="free_motion", text="a person waves with the right hand")
        >>> r.target is None, r.text
        (True, 'a person waves with the right hand')

    ``slow_down_factor=0.5``, ``num_candidates=33`` or ``text=""`` raise a validation error.
    """

    schema_version: SchemaVersion = "1"
    request_id: str = Field(default_factory=new_request_id, min_length=1)
    skill_id: str = Field(min_length=1)
    target: TargetSpec | None = None
    text: str | None = Field(default=None, min_length=1)
    slow_down_factor: Finite = Field(default=1.0, ge=1.0, le=3.0)
    num_candidates: int = Field(default=DEFAULT_NUM_CANDIDATES, ge=1, le=MAX_NUM_CANDIDATES)
    seed: int | None = None
    timeout_s: Finite | None = Field(default=None, gt=0)
    end_effector: str | None = None
    initial_q: list[Finite] | None = Field(default=None, min_length=29, max_length=29)
    options: dict[str, Any] = Field(default_factory=dict)


class MotionResult(AHModel):
    """API-1 result. The motion is referenced by ``motion_path`` (a CanonicalMotion ``.npz``) or inlined
    as base64 (``motion_b64``, capped at :data:`MAX_INLINE_MOTION_B64_CHARS`).

    Example:
        >>> r = MotionResult(request_id="r1", state="SUCCEEDED", motion_path="runs/x/motion.npz")
        >>> r.state is JobState.SUCCEEDED
        True
    """

    schema_version: SchemaVersion = "1"
    request_id: str
    job_id: str | None = None
    state: JobState
    motion_path: str | None = None
    motion_b64: str | None = Field(default=None, max_length=MAX_INLINE_MOTION_B64_CHARS)
    candidates: list[CandidateInfo] = Field(default_factory=list)
    selected_index: int | None = Field(default=None, ge=0)
    error: ErrorInfo | None = None
    timings: Timings = Field(default_factory=Timings)
    provenance: Provenance = Field(default_factory=Provenance)

    @model_validator(mode="after")
    def _consistent(self) -> MotionResult:
        if self.state is JobState.SUCCEEDED:
            if self.motion_path is None and self.motion_b64 is None:
                raise ValueError("SUCCEEDED requires motion_path or motion_b64")
            if self.error is not None:
                raise ValueError("SUCCEEDED must not carry an error")
        if self.state in (JobState.FAILED, JobState.TIMED_OUT) and self.error is None:
            raise ValueError(f"{self.state.value} requires an error")
        if self.motion_path is not None and self.motion_b64 is not None:
            raise ValueError("give motion_path or motion_b64, not both")
        return self


class SkillRequest(AHModel):
    """API-2 request: execute one skill in simulation.

    Example:
        >>> SkillRequest(skill_id="press_button", target={"position": [0.5, 0, 1.0]}).closed_loop
        True
    """

    schema_version: SchemaVersion = "1"
    request_id: str = Field(default_factory=new_request_id, min_length=1)
    skill_id: str = Field(min_length=1)
    target: TargetSpec | None = None
    object_id: str | None = None
    slow_down_factor: Finite = Field(default=1.0, ge=1.0, le=3.0)
    num_candidates: int = Field(default=DEFAULT_NUM_CANDIDATES, ge=1, le=MAX_NUM_CANDIDATES)
    seed: int | None = None
    closed_loop: bool = True
    timeout_s: Finite | None = Field(default=None, gt=0)
    options: dict[str, Any] = Field(default_factory=dict)

    def to_motion_request(self) -> MotionRequest:
        """Derive the API-1 request (requires a target).

        Example:
            >>> SkillRequest(skill_id="s", target={"position": [1, 0, 1]}).to_motion_request().skill_id
            's'
        """
        if self.target is None:
            raise AHError(invalid_request("skill request has no target", stage="request"))
        return MotionRequest(
            request_id=self.request_id,
            skill_id=self.skill_id,
            target=self.target,
            slow_down_factor=self.slow_down_factor,
            num_candidates=self.num_candidates,
            seed=self.seed,
            timeout_s=self.timeout_s,
        )


class ExecutionResult(AHModel):
    """API-2 result. ``metrics`` keys (when available): ``mpjpe_l_mm, mpjpe_g_mm, ee_err_world_mm_at_contact,
    ee_err_pelvis_mm, min_ee_target_dist_mm, fell, duration_s``.

    Example:
        >>> ExecutionResult(request_id="r", skill_id="press_button", status="SUCCEEDED",
        ...                 metrics={"fell": False, "duration_s": 6.5}).status.value
        'SUCCEEDED'
    """

    schema_version: SchemaVersion = "1"
    request_id: str
    skill_id: str
    status: ExecutionStatus
    metrics: dict[str, float | bool | None] = Field(default_factory=dict)
    motion_path: str | None = None
    telemetry_path: str | None = None
    video_path: str | None = None
    run_dir: str | None = None
    error: ErrorInfo | None = None
    retries: int = Field(default=0, ge=0)
    timings: Timings = Field(default_factory=Timings)
    provenance: Provenance = Field(default_factory=Provenance)

    @model_validator(mode="after")
    def _consistent(self) -> ExecutionResult:
        if self.status is ExecutionStatus.ERROR and self.error is None:
            raise ValueError("ERROR status requires an error")
        return self


def from_proposal_json(
    d: Mapping[str, Any],
    *,
    frame_pose_world: PoseModel | Mapping[str, Any] | None,
    registry: Mapping[str, str] | Callable[[str], str | None] | None = None,
    frame: str = "robot_base",
) -> SkillRequest:
    """Convert the proposal's ``{"skill_prompt", "target_coordinate", "slow_down_factor"}`` JSON to a
    :class:`SkillRequest`. ``skill_prompt`` is resolved to a ``skill_id`` via ``registry`` (a mapping from
    lower-cased prompt/skill-id to skill_id, or a callable); if no registry is given the prompt must already be
    a skill id. ``target_coordinate`` is read in ``frame`` (the proposal's "robot frame" = ``robot_base``).

    Raises:
        AHError: ``UNKNOWN_SKILL`` if the prompt cannot be resolved; ``INVALID_REQUEST`` on bad fields.

    Example:
        >>> req = from_proposal_json(
        ...     {"skill_prompt": "Press Button", "target_coordinate": [0.5, 0.0, 1.0], "slow_down_factor": 1.5},
        ...     frame_pose_world={"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]},
        ...     registry={"press button": "press_button"})
        >>> req.skill_id, req.slow_down_factor, req.target.frame
        ('press_button', 1.5, 'robot_base')
    """
    try:
        prompt = str(d["skill_prompt"])
        coord = d["target_coordinate"]
    except KeyError as e:
        raise AHError(invalid_request(f"missing proposal field {e}", stage="request")) from e
    key = prompt.strip().lower()
    if registry is None:
        skill_id: str | None = key.replace(" ", "_")
    elif callable(registry):
        skill_id = registry(prompt)
    else:
        skill_id = registry.get(key) or registry.get(key.replace(" ", "_"))
    if not skill_id:
        raise AHError(unknown_skill(f"cannot resolve skill_prompt {prompt!r}", stage="request"))
    pose = (
        frame_pose_world
        if isinstance(frame_pose_world, PoseModel) or frame_pose_world is None
        else PoseModel(**dict(frame_pose_world))
    )
    try:
        return SkillRequest(
            skill_id=skill_id,
            target=TargetSpec(position=coord, frame=frame, frame_pose_world=pose),
            slow_down_factor=d.get("slow_down_factor", 1.0),
        )
    except ValueError as e:  # pydantic ValidationError subclasses ValueError
        raise AHError(invalid_request(str(e).splitlines()[0], stage="request")) from e
