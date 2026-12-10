"""Agent driver (issue 073/074/076): instruction + scene graph -> structured decision list or typed error.

Flow of :meth:`AgentDriver.run`: build tools from the registry -> render the prompt -> provider call (replay) ->
schema-enforced parse (one repair round) -> normalise to a plan -> validate (symbolic execution, reachability) ->
:class:`AgentResult`. ``run`` never raises: every failure is an ``ErrorInfo`` with a canonical ``ErrorCode``.

Example:
    >>> from agentic_humanoids.agent.fixtures import GoldenSet
    >>> from agentic_humanoids.agent.llm.replay import ReplayProvider
    >>> gs = GoldenSet.load(); case = gs.get("direct_001")
    >>> drv = AgentDriver(ReplayProvider(store=gs))
    >>> res = drv.run(case.instruction, gs.scene(case), case_id=case.case_id)
    >>> (res.status.value, res.decisions[0].skill_id, res.decisions[0].object_id)
    ('PLAN', 'press_button', 'button_1')
"""

from __future__ import annotations

from typing import Any

from agentic_humanoids.agent.config import AgentConfig, load_agent_config
from agentic_humanoids.agent.llm.base import LLMClient, LLMResponse
from agentic_humanoids.agent.models import (
    INFEASIBLE_TO_ERROR,
    AgentResult,
    AgentStatus,
    Clarification,
    FailureRecord,
    Infeasible,
    Plan,
    RobotState,
)
from agentic_humanoids.agent.planner import build_messages, parse_response, repair_messages
from agentic_humanoids.agent.semantics import AgentRegistry, load_agent_registry
from agentic_humanoids.agent.tools import build_tools
from agentic_humanoids.agent.validation import Reachability, validate_plan
from agentic_humanoids.common.errors import (
    RETRYABLE_DEFAULTS,
    AHError,
    ErrorInfo,
    agent_invalid_output,
    ambiguous_instruction,
    from_exception,
    invalid_request,
    make_error,
)
from agentic_humanoids.common.logging import get_logger, log_event
from agentic_humanoids.schemas import SceneGraph

__all__ = ["AgentDriver"]

_log = get_logger("agent")


class AgentDriver:
    """Provider-agnostic agent driver.

    ``reachability`` is the injected issue-037 callback ``(skill_id, SceneObject) -> bool | None`` (default: the
    scene graph's ``reachable`` flag). ``registry`` defaults to the profile in ``cfg``; ``cfg.executable_skills`` /
    ``cfg.extra_accepts`` are applied to it (:meth:`~agentic_humanoids.agent.semantics.AgentRegistry.for_deployment`).

    Example:
        >>> from agentic_humanoids.agent.llm.mock import MockProvider
        >>> reg = load_agent_registry("p0")
        >>> drv = AgentDriver(MockProvider.from_registry(reg), registry=reg)
        >>> drv.cfg.ambiguity_policy
        'ask'
    """

    def __init__(
        self,
        provider: LLMClient,
        registry: AgentRegistry | None = None,
        cfg: AgentConfig | None = None,
        reachability: Reachability | None = None,
    ):
        self.cfg = cfg or load_agent_config()
        self.registry = (registry or load_agent_registry(self.cfg.registry_profile)).for_deployment(
            self.cfg.executable_skills, self.cfg.extra_accepts
        )  # deployment settings (G1: the sort runs the planned place; cube / bucket classes); no-op by default
        self.provider = provider
        self.reachability = reachability

    # -- provider call -----------------------------------------------------------------------------------------
    def _call(self, messages, tools, md: dict[str, Any]) -> LLMResponse | ErrorInfo:
        try:
            return self.provider.complete(
                messages, tools, None, self.cfg.temperature, None, model=self.cfg.model, metadata=md
            )
        except AHError as exc:
            return exc.info
        except Exception as exc:  # provider bug / bad stored fixture: typed, never raised
            return from_exception(exc, stage="agent.llm")

    # -- main entry --------------------------------------------------------------------------------------------
    def run(
        self,
        instruction: str,
        scene_graph: SceneGraph,
        *,
        robot_state: RobotState | None = None,
        case_id: str | None = None,
        scene_id: str | None = None,
        turn: int = 0,
        user_reply: str | None = None,
        previous_question: str | None = None,
        failures: list[FailureRecord] | None = None,
        replans_used: int = 0,
    ) -> AgentResult:
        """Decide what to do for ``instruction`` in ``scene_graph`` (see module docstring).

        ``failures`` marks a **replan**: allowed at most ``cfg.max_replans`` times per task (``replans_used`` is
        tracked by the caller) and only if a failure is retryable; otherwise a typed ``INVALID_REQUEST`` is returned
        without calling the provider. ``turn`` indexes the conversation (replay lookup, logs).

        Example:
            >>> from agentic_humanoids.agent.fixtures import GoldenSet
            >>> from agentic_humanoids.agent.llm.replay import ReplayProvider
            >>> gs = GoldenSet.load(); c = gs.get("amb_001")
            >>> r = AgentDriver(ReplayProvider(store=gs)).run(c.instruction, gs.scene(c), case_id=c.case_id)
            >>> (r.status.value, r.error_code, r.clarification.candidate_object_ids)
            ('CLARIFICATION', 'AMBIGUOUS_INSTRUCTION', ['button_1', 'button_2'])
        """
        cfg, reg = self.cfg, self.registry
        base = dict(prompt_version=cfg.prompt_version, provider=getattr(self.provider, "name", "?"),
                    model=cfg.model, turn=turn, replans_used=replans_used)  # fmt: skip

        def fail(*errs: ErrorInfo, **kw: Any) -> AgentResult:
            log_event(
                _log,
                "warning",
                "agent.error",
                stage="agent",
                codes=[e.code.value for e in errs],
                turn=turn,
            )
            return AgentResult(status=AgentStatus.ERROR, errors=list(errs), **{**base, **kw})

        if failures:
            if replans_used >= cfg.max_replans:
                return fail(invalid_request(f"replan budget exhausted ({replans_used}/{cfg.max_replans})", stage="agent", detail={"cause": "replan_budget_exhausted"}))  # fmt: skip
            if not any(f.retryable if f.retryable is not None else (RETRYABLE_DEFAULTS[f.error_code] if f.error_code else False) for f in failures):  # fmt: skip
                return fail(invalid_request("no failed step is retryable; replanning would repeat the failure", stage="agent", detail={"cause": "replan_not_retryable"}))  # fmt: skip
            base["replans_used"] = replans_used + 1

        tool_specs = build_tools(reg, scene_graph, cfg=cfg)
        tools = [t.to_neutral() for t in tool_specs]
        structural = {
            t.name: t.parameters for t in build_tools(reg, scene_graph, cfg=cfg, strict_enums=False)
        }
        messages = build_messages(
            instruction, scene_graph, reg, cfg, robot_state=robot_state, failures=failures,
            user_reply=user_reply, previous_question=previous_question,
        )  # fmt: skip
        md = {"case_id": case_id, "scene_id": scene_id, "instruction": instruction, "registry_profile": reg.profile,
              "ambiguity_policy": cfg.ambiguity_policy, "turn": turn, "call": "initial"}  # fmt: skip
        calls, usage, repaired = 0, {"input_tokens": 0, "output_tokens": 0}, False

        resp = self._call(messages, tools, md)
        calls += 1
        if isinstance(resp, ErrorInfo):
            return fail(resp, llm_calls=calls)
        usage["input_tokens"] += resp.usage.input_tokens
        usage["output_tokens"] += resp.usage.output_tokens
        parsed, err = parse_response(resp, structural, cfg)
        rounds = 0
        while err is not None and rounds < cfg.repair_rounds:
            rounds += 1
            repaired = True
            resp2 = self._call(
                repair_messages(messages, resp, err), tools, {**md, "call": "repair"}
            )
            calls += 1
            if isinstance(resp2, ErrorInfo):
                return fail(resp2, llm_calls=calls, repaired=True)
            resp = resp2
            parsed, err = parse_response(resp, structural, cfg)
        if err is not None:
            err.detail["repair_attempted"] = repaired
            return fail(err, llm_calls=calls, repaired=repaired, raw_tool=(resp.tool_calls[0].name if resp.tool_calls else None))  # fmt: skip
        raw_tool = resp.tool_calls[0].name
        extra = dict(raw_tool=raw_tool, llm_calls=calls, repaired=repaired, usage=usage)

        if isinstance(parsed, Clarification):
            ids = set(scene_graph.ids())
            unknown = [c for c in parsed.candidate_object_ids if c not in ids]
            if unknown:
                return fail(agent_invalid_output(f"clarification names objects not in the scene: {unknown}", stage="validate", detail={"cause": "candidate_not_in_scene_graph", "unknown": unknown}), **extra)  # fmt: skip
            e = ambiguous_instruction(parsed.question, stage="agent", detail={"cause": parsed.reason, "candidate_object_ids": parsed.candidate_object_ids, "source": "llm"}, retryable=False)  # fmt: skip
            log_event(
                _log, "info", "agent.clarification", stage="agent", turn=turn, reason=parsed.reason
            )
            return AgentResult(
                status=AgentStatus.CLARIFICATION,
                clarification=parsed,
                errors=[e],
                **{**base, **extra},
            )

        if isinstance(parsed, Infeasible):
            code = INFEASIBLE_TO_ERROR[parsed.reason_code]
            detail: dict[str, Any] = {"cause": parsed.reason_code, "reason": parsed.reason, "nearest_skill_id": parsed.nearest_skill_id}  # fmt: skip
            if parsed.reason_code == "no_matching_object":
                detail["cause"] = "object_not_in_scene_graph"
            if parsed.reason_code == "skill_not_enabled":
                detail["cause"] = "skill_disabled"
            e = make_error(code, parsed.reason, stage="agent", detail=detail, retryable=False)
            return AgentResult(
                status=AgentStatus.INFEASIBLE, infeasible=parsed, errors=[e], **{**base, **extra}
            )

        assert isinstance(parsed, Plan)
        eff_instruction = (
            f"{instruction}. {user_reply}" if user_reply else instruction
        )  # a reply may disambiguate
        rep = validate_plan(parsed, scene_graph, eff_instruction, reg, cfg, robot_state=robot_state, reachability=self.reachability)  # fmt: skip
        vdump = rep.model_dump(
            mode="json", include={"ok", "stage", "trace", "final_state", "non_executable_steps"}
        )
        assumptions = [*parsed.assumptions, *rep.assumptions]
        for a in rep.assumptions:
            log_event(_log, "info", "agent.assumption", stage="agent", turn=turn, assumption=a)
        if rep.ok:
            log_event(_log, "info", "agent.plan", stage="agent", turn=turn, steps=[s.skill_id for s in rep.plan.steps], n_assumptions=len(assumptions))  # fmt: skip
            return AgentResult(status=AgentStatus.PLAN, plan=rep.plan, assumptions=assumptions, validation=vdump, **{**base, **extra})  # fmt: skip
        if rep.clarification is not None:  # validator-detected ambiguity under policy "ask"
            return AgentResult(status=AgentStatus.CLARIFICATION, plan=parsed, clarification=rep.clarification, errors=rep.errors, assumptions=assumptions, validation=vdump, **{**base, **extra})  # fmt: skip
        return AgentResult(status=AgentStatus.ERROR, plan=rep.plan or parsed, errors=rep.errors, assumptions=assumptions, validation=vdump, **{**base, **extra})  # fmt: skip
