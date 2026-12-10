"""SkillSpec v2: one skill as a declarative catalogue entry (plan_generalist_mvp M1). Pure pydantic, any env.

A skill is data: what it targets (:class:`SkillTarget`), how its motion is made (:class:`MotionSpec`: prompt, a named
constraint preset, generation profiles, variants), which executor runs it (:class:`ExecutorRef`), which detector judges
it (:class:`DetectorRef`) and how the agent sees it (:class:`AgentExposure`). The catalogue lives in
``configs/skills.yaml`` (``version: 2``); constraint presets in ``configs/motiongen/constraint_presets.yaml``. A preset
is a list of :class:`Constraint` (joint, frame window, position in robot axes ``fwd``/``left``/``up``) plus a
:class:`TContact` rule for the contact frame; ``motiongen.constraints.build_control`` turns it into the OmniControl
control array.

Example:
    >>> c = Constraint(joint="right_wrist", window=(40, "end"), rel="contact", offset={"fwd": -0.2})
    >>> c.joint_id, c.window, c.pos
    (21, (40, 'end'), 'target')
    >>> TContact(affine=("fwd", 70, 20, 1.4, 0.4), round_scope="term").frame({"fwd": 1.6, "left": 0.1, "up": 1.15})
    80
    >>> SkillSpec.model_validate({"id": "wave", "status": "planned", "status_reason": "idea",
    ...                           "target": {"kind": "none"}}).motion is None
    True
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from agentic_humanoids.schemas.base import AHModel

__all__ = [
    "Axis", "AXES", "HML_JOINT_IDS", "Constraint", "TContact", "ConstraintPreset", "HintBoxSpec", "MotionVariant",
    "MotionSpec", "SkillTarget", "ExecutorRef", "DetectorRef", "AgentExposure", "AgentSemantics", "SkillSpec",
    "NOT_GENERATED_EXECUTORS",
]

#: Robot-centred axes the constraints are written in (forward, left, up). The generator maps them to its own frame
#: (DreamControl/HumanML3D: left -> x, up -> y, fwd -> z; ``motiongen.constraints.HML_AXES``).
Axis = Literal["fwd", "left", "up"]
AXES: tuple[str, str, str] = ("fwd", "left", "up")

#: Constrainable joints -> HumanML3D/SMPL-22 joint index (the skeleton OmniControl's spatial hint is defined on).
HML_JOINT_IDS: dict[str, int] = {"pelvis": 0, "left_foot": 10, "right_foot": 11, "left_elbow": 18, "right_elbow": 19,
                                 "left_wrist": 20, "right_wrist": 21}

#: Executor kinds that generate nothing (no motion section allowed): a shipped clip, SONIC's planner walk, a reference
#: the orchestrator builds from the current pose (``rotate_wrist``), the engineered place, the return to the ready
#: posture and one step from the measured walk-clip bank (``shift_stance``).
NOT_GENERATED_EXECUTORS = ("named_clip", "walk", "mechanical", "engineered_place", "ready", "walk_bank_step")


class Constraint(AHModel):
    """One joint held at one position over a frame window (``[start, end)``; ``"end"`` = last frame).

    The position per axis is the target coordinate (``pos: target``, or ``"target"`` per axis) or an absolute number
    (a dict; axes it omits stay 0, i.e. unconstrained by upstream's mask convention), then ``offset`` is added, then
    ``offset_polar`` ``(r, deg, a1, a2)`` adds ``r cos(deg)`` to ``a1`` and ``r sin(deg)`` to ``a2`` (the upstream elbow
    offset), then ``ramp`` adds ``start + k (stop - start) / frames`` (``form: lerp``) or ``start (1 - k / frames)``
    (``form: descend``) on frame ``k`` of the window (its length must equal ``frames``, so a ramp window cannot end at
    ``"end"``). ``rel: contact`` makes the window relative to the contact frame; only such a window may start below 0
    (the preset's ``t_contact.check`` must then cover it, see :class:`ConstraintPreset`).

    Example:
        >>> c = Constraint(joint="right_elbow", window=(0, 20), rel="contact", offset_polar=(-0.26, 45.0, "left", "fwd"))
        >>> c.joint_id, c.offset_polar
        (19, (-0.26, 45.0, 'left', 'fwd'))
        >>> Constraint(joint="pelvis", window=(0, "end"), pos={"up": 0.95}).pos
        {'up': 0.95}
        >>> try:
        ...     Constraint(joint="right_wrist", window=(20, "end"), ramp={"up": (0.0, 0.1, 10)})
        ... except ValueError as e:
        ...     "fixed-length window" in str(e)
        True
    """

    joint: Literal["pelvis", "right_wrist", "left_wrist", "right_elbow", "left_elbow", "right_foot", "left_foot"]
    window: tuple[int, int | Literal["end"]]
    rel: Literal["abs", "contact"] = "abs"
    pos: Literal["target"] | dict[Axis, float | Literal["target"]] = "target"
    offset: dict[Axis, float] = Field(default_factory=dict)
    offset_polar: tuple[float, float, Axis, Axis] | None = None
    ramp: dict[Axis, tuple[float, float, int]] = Field(default_factory=dict)
    ramp_form: Literal["lerp", "descend"] = "lerp"

    @property
    def joint_id(self) -> int:
        """HumanML3D joint index of :attr:`joint`.

        Example:
            >>> Constraint(joint="pelvis", window=(0, 1)).joint_id
            0
        """
        return HML_JOINT_IDS[self.joint]

    @model_validator(mode="after")
    def _ramp_fits(self) -> Constraint:
        lo, hi = self.window
        if self.rel == "abs" and lo < 0:
            raise ValueError(f"window {self.window}: an absolute window cannot start before frame 0")
        if hi != "end" and hi < lo:
            raise ValueError(f"window {self.window}: end before start")
        for ax, (_start, stop, frames) in self.ramp.items():
            if frames <= 0:
                raise ValueError(f"ramp on {ax}: frames must be > 0")
            if self.ramp_form == "descend" and stop != 0.0:
                raise ValueError(f"ramp on {ax}: form 'descend' goes from start to 0, so stop must be 0")
            if hi == "end":   # the window length would depend on the clip length, the ramp's does not
                raise ValueError(f"ramp on {ax}: a ramp needs a fixed-length window, not one ending at 'end'")
            if hi - lo != frames:
                raise ValueError(f"ramp on {ax}: window length {hi - lo} != frames {frames}")
        return self


class TContact(AHModel):
    """Contact-frame rule: a constant, or ``base + num (c - c0) / den`` on the target coordinate ``c`` of one axis.

    ``rounding``: ``trunc`` (``int``) or ``round`` (Python ``round``); ``round_scope``: ``sum`` rounds the whole
    expression, ``term`` only the fraction (``base + int(num (c - c0) / den)``, the press schedule). ``clip`` bounds
    the result. ``check`` ``(lo, hi)``: the request is invalid unless ``t + lo >= 0`` and ``t + hi <= n_frames``;
    ``check_message`` picks the error text (``contact`` or ``window``).

    Example:
        >>> TContact(const=30).frame({"fwd": 9.0, "left": 0.0, "up": 0.0})
        30
        >>> t = TContact(affine=("fwd", 50, 10, 1.0, 0.2))           # int(50 + (z - 1) 10 / 0.2)
        >>> t.frame({"fwd": 1.1, "left": 0.0, "up": 1.1}), t.frame({"fwd": 0.99, "left": 0.0, "up": 1.1})
        (55, 49)
        >>> TContact(affine=("fwd", 60, 40.0, 0.6, 1.0), rounding="round", clip=(45, 130)).frame({"fwd": 10.0, "left": 0, "up": 0})
        130
    """

    const: int | None = None
    affine: tuple[Axis, float, float, float, float] | None = None
    rounding: Literal["trunc", "round"] = "trunc"
    round_scope: Literal["sum", "term"] = "sum"
    clip: tuple[int, int] | None = None
    check: tuple[int, int] | None = None
    check_message: Literal["contact", "window"] = "contact"

    @model_validator(mode="after")
    def _one_rule(self) -> TContact:
        if (self.const is None) == (self.affine is None):
            raise ValueError("t_contact needs exactly one of const / affine")
        return self

    def frame(self, target: dict[str, float]) -> int:
        """Contact frame for a target given per robot axis (``{"fwd", "left", "up"}``, generator units).

        Example:
            >>> TContact(affine=("fwd", 70, 20, 1.4, 0.4), round_scope="term").frame({"fwd": 1.2, "left": 0, "up": 0})
            61
            >>> 70 + int(20 * (1.2 - 1.4) / 0.4)     # the upstream press expression: -9.99... truncates to -9
            61
        """
        if self.const is not None:
            t = int(self.const)
        else:
            ax, base, num, c0, den = self.affine
            frac = num * (float(target[ax]) - c0) / den
            rnd = int if self.rounding == "trunc" else round
            t = (_as_num(base) + rnd(frac)) if self.round_scope == "term" else rnd(_as_num(base) + frac)
            t = int(t)
        if self.clip is not None:
            t = min(max(t, int(self.clip[0])), int(self.clip[1]))
        return t


def _as_num(v: float) -> int | float:
    """An integral base stays int (``70 + int(...)``), so the arithmetic matches the upstream expressions."""
    return int(v) if float(v).is_integer() else float(v)


class ConstraintPreset(AHModel):
    """A named constraint list + contact rule (``configs/motiongen/constraint_presets.yaml``).

    A ``rel: contact`` window that starts before the contact frame (negative start) needs ``t_contact.check`` with
    ``check[0] <= start``, so a request whose window would begin before frame 0 is refused instead of being sliced
    wrongly.

    Example:
        >>> p = ConstraintPreset(t_contact=TContact(const=30), constraints=[Constraint(joint="right_wrist", window=(20, 40))])
        >>> p.joint_ids
        [21]
        >>> try:
        ...     ConstraintPreset(t_contact={"const": 5}, constraints=[{"joint": "right_wrist", "window": (-15, -5),
        ...                                                             "rel": "contact"}])
        ... except ValueError as e:
        ...     "t_contact.check" in str(e)
        True
    """

    description: str | None = None
    upstream: str | None = None
    t_contact: TContact
    constraints: list[Constraint] = Field(min_length=1)

    @model_validator(mode="after")
    def _negative_windows_checked(self) -> ConstraintPreset:
        starts = [c.window[0] for c in self.constraints if c.rel == "contact" and c.window[0] < 0]
        if starts:
            chk = self.t_contact.check
            if chk is None or chk[0] > min(starts):
                raise ValueError(f"contact-relative windows start at {min(starts)} frames before contact: "
                                 f"t_contact.check must be set with check[0] <= {min(starts)} (have {chk})")
        return self

    @property
    def joint_ids(self) -> list[int]:
        """Controlled HumanML3D joints in first-appearance order (the order of the control array).

        Example:
            >>> ConstraintPreset(t_contact={"const": 1}, constraints=[{"joint": "right_wrist", "window": (0, 1)},
            ...     {"joint": "pelvis", "window": (0, 1)}, {"joint": "right_wrist", "window": (2, 3)}]).joint_ids
            [21, 0]
        """
        out: list[int] = []
        for c in self.constraints:
            if c.joint_id not in out:
                out.append(c.joint_id)
        return out


class HintBoxSpec(AHModel):
    """Upstream sampling box in the generator frame (HumanML3D: x lateral, y up, z forward), metres, human scale.

    Example:
        >>> HintBoxSpec(lo=(-0.4, 1.1, 1.4), hi=(0.4, 1.2, 1.8)).hi
        (0.4, 1.2, 1.8)
    """

    lo: tuple[float, float, float]
    hi: tuple[float, float, float]


class MotionVariant(AHModel):
    """Per-variant override of the motion section (e.g. ``stand`` vs ``approach``); unset fields inherit.

    Example:
        >>> MotionVariant(preset="wrist_lift_stand").text is None
        True
    """

    text: str | None = None
    preset: str | None = None
    hint_box_hml: HintBoxSpec | None = None
    pipeline: str | None = None


class MotionSpec(AHModel):
    """How a skill's reference motion is generated.

    ``text`` the prompt (copied verbatim from upstream where one exists); ``preset`` the constraint preset;
    ``pipeline`` the motiongen generation pipeline (``motiongen.pipelines``; M2 replaces it with named profiles);
    ``variants`` overrides keyed by variant name, ``default_variant`` the registry default.

    Example:
        >>> m = MotionSpec(text="a person walks", preset="wrist_press", pipeline="button_approach",
        ...                default_variant="approach", variants={"approach": {}})
        >>> m.resolve().preset, m.resolve("approach").pipeline
        ('wrist_press', 'button_approach')
    """

    generator: str = "dreamcontrol"
    text: str | None = None
    text_mode: Literal["fixed", "free"] = "fixed"
    preset: str | None = None
    hint_box_hml: HintBoxSpec | None = None
    pipeline: str | None = None
    controlled_joints: list[int] | None = None
    default_variant: str | None = None
    variants: dict[str, MotionVariant] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _default_is_a_variant(self) -> MotionSpec:
        if self.default_variant is not None and self.default_variant not in self.variants:
            raise ValueError(f"default_variant {self.default_variant!r} is not one of {list(self.variants)}")
        return self

    def resolve(self, variant: str | None = None) -> MotionVariant:
        """The effective (text, preset, hint box, pipeline) of ``variant`` (default: ``default_variant``).

        Example:
            >>> m = MotionSpec(text="a", preset="p", variants={"x": {"text": "b"}}, default_variant="x")
            >>> m.resolve().text, m.resolve().preset
            ('b', 'p')
        """
        v = variant if variant is not None else self.default_variant
        if v is not None and v not in self.variants:
            raise KeyError(f"unknown variant {v!r} (have {list(self.variants)})")
        over = self.variants[v] if v is not None else MotionVariant()
        return MotionVariant(
            text=over.text if over.text is not None else self.text,
            preset=over.preset if over.preset is not None else self.preset,
            hint_box_hml=over.hint_box_hml if over.hint_box_hml is not None else self.hint_box_hml,
            pipeline=over.pipeline if over.pipeline is not None else self.pipeline,
        )


class SkillTarget(AHModel):
    """What the skill acts on and with which effector.

    ``kind``: ``point_on_surface``, ``point_in_space``, ``object_centroid``, ``named_clip``, ``joint_command`` or
    ``none``; ``required_inputs`` the request fields it needs; ``workspace`` names a reachability model (owned by
    motiongen/orchestrator).

    Example:
        >>> SkillTarget(kind="joint_command", required_inputs=["side", "axis", "angle_deg"]).effector
        {}
    """

    kind: str
    required_inputs: list[str] = Field(default_factory=list)
    effector: dict[str, Any] = Field(default_factory=dict)
    contact_semantics: str = "none"
    workspace: str | None = None


class ExecutorRef(AHModel):
    """Which executor kind runs the skill and its timing limits. API-2 dispatch reads ``kind`` and ``params`` from
    here (``orchestrator.executors.kind_for_skill``, ticket G1); the kind must be registered in
    ``orchestrator.executors``.

    Example:
        >>> ExecutorRef(kind="generated_reach").slow_down_range
        (1.0, 3.0)
    """

    kind: str
    params: dict[str, Any] = Field(default_factory=dict)
    slow_down_factor: float = 1.0
    slow_down_range: tuple[float, float] = (1.0, 3.0)


class DetectorRef(AHModel):
    """Success detector by name (``sim``) plus parameters.

    Example:
        >>> DetectorRef(name="button_pressed").params
        {}
    """

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class AgentSemantics(AHModel):
    """What the agent may assume about a skill (ticket G1: the former ``configs/skill_semantics.yaml`` entry).

    ``accepts_classes``: scene-graph ``class_name`` values the skill can target (``"*"`` = any; ``[]`` = the step takes
    no object). ``requires`` / ``effects``: predicates of the closed vocabulary (the catalogue's top-level
    ``predicates``); the LLM never authors them, the agent's validator executes them. ``arguments``: JSON-schema
    properties of the skill's loop tool: the tool's only arguments for an object-less skill (``rotate_wrist``), optional
    "how" choices next to ``object_id`` for an object skill (``place`` ``release_point``); ``{}`` = an object-less tool
    with no arguments (``return_to_ready``), ``None`` = no argument block. ``arguments_required``: the tool schema's
    ``required`` (``None`` = every argument; object-less skills only). ``deployment_only``: visible only when a
    deployment enables the skill (``walk_to``), never through the ``all_skills`` profile.

    Example:
        >>> AgentSemantics(requires=["hand_free"]).effects, AgentSemantics().accepts_classes
        ([], ['*'])
        >>> AgentSemantics(accepts_classes=[], arguments={"side": {"type": "string"}}, arguments_required=["side"]).arguments_required
        ['side']
        >>> try:
        ...     AgentSemantics(accepts_classes=["box"], arguments={"h": {"type": "number"}}, arguments_required=["h"])
        ... except ValueError as e:
        ...     "optional" in str(e)
        True
    """

    accepts_classes: list[str] = Field(default_factory=lambda: ["*"])
    requires: list[str] = Field(default_factory=list)
    effects: list[str] = Field(default_factory=list)
    arguments: dict[str, dict[str, Any]] | None = None
    arguments_required: list[str] | None = None
    deployment_only: bool = False

    @model_validator(mode="after")
    def _arguments_consistent(self) -> AgentSemantics:
        req = self.arguments_required
        if req is not None and (self.arguments is None or not set(req) <= set(self.arguments)):
            raise ValueError(f"'arguments_required' must name entries of 'arguments' (got {req})")
        if req and self.accepts_classes:
            raise ValueError("an object skill's 'arguments' are optional (no 'arguments_required')")
        return self


class AgentExposure(AHModel):
    """How the agent sees the skill: ``enabled`` is the one switch for profile ``p0`` (planned / unsupported skills
    cannot be enabled), ``description`` the tool text, ``required_arguments`` the request inputs (version-1 field).

    Example:
        >>> AgentExposure(enabled=True, description="press", required_arguments=["target_xyz"]).enabled
        True
    """

    enabled: bool = False
    description: str | None = None
    required_arguments: list[str] = Field(default_factory=list)


class SkillSpec(AHModel):
    """One catalogue entry (``configs/skills.yaml`` version 2).

    Example:
        >>> s = SkillSpec.model_validate({"id": "rotate_wrist", "status": "experimental", "status_reason": "mechanical",
        ...     "target": {"kind": "joint_command"}, "executor": {"kind": "mechanical"}})
        >>> s.generates, s.executor.kind
        (False, 'mechanical')
    """

    id: str
    status: Literal["supported", "experimental", "unsupported", "planned"]
    status_reason: str | None = None
    upstream_source: str | None = None
    aliases: list[str] = Field(default_factory=list)
    target: SkillTarget
    motion: MotionSpec | None = None
    executor: ExecutorRef | None = None
    detector: DetectorRef | None = None
    semantics: AgentSemantics = Field(default_factory=AgentSemantics)
    agent: AgentExposure = Field(default_factory=AgentExposure)

    @model_validator(mode="after")
    def _consistent(self) -> SkillSpec:
        if self.status != "supported" and not self.status_reason:
            raise ValueError(f"{self.id}: status_reason is required when status != supported")
        if self.status in ("unsupported", "planned") and self.agent.enabled:
            raise ValueError(f"{self.id}: {self.status} skills cannot be agent-enabled")
        if self.executor is not None and self.executor.kind in NOT_GENERATED_EXECUTORS and self.motion is not None:
            raise ValueError(f"{self.id}: a {self.executor.kind} skill is not generated and must not have a motion section")
        return self

    @property
    def generates(self) -> bool:
        """True when the skill's reference motion is generated (it has a motion section).

        Example:
            >>> SkillSpec(id="x", status="supported", target={"kind": "none"}, motion={"preset": "p"}).generates
            True
        """
        return self.motion is not None
