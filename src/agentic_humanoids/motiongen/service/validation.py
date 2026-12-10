"""API-1 request validation (issue 048): JSON -> ``MotionRequest`` + semantic checks, errors as ``ErrorInfo``.

Schema-level limits come from ``schemas.api`` (``num_candidates`` 1..32, ``slow_down_factor`` [1, 3], finite xyz, a known
``frame`` and ``frame_pose_world`` whenever ``frame != world``). This module adds: request_id charset (it names folders),
``seed >= 0``, the skill exists (``UNKNOWN_SKILL``) and has a generation pipeline, supported end effector, known
``options`` keys of the 047.1 library with their types (``mode``, ``sampling`` as ``SamplingParams``, ``ik_postpass``,
``save_candidates``, ``robot_base_pose_world``, ``pelvis_pose_world``, ``out_dir``, ``prompt`` via ``motiongen.prompt``), and refuses ``options.out_dir`` from
remote (HTTP) callers: the server chooses where files go.

Pure python: runs in every env.

Example:
    >>> req = parse_request(b'{"skill_id": "press_button_stand", "target": {"position": [0.4, -0.15, 1.1],'
    ...                     b' "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}}')
    >>> req.skill_id, check_request(req) is None
    ('press_button_stand', True)
    >>> parse_request(b'{"skill_id": 1').code.value
    'INVALID_REQUEST'
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from agentic_humanoids.common.errors import AHError, ErrorInfo, invalid_request
from agentic_humanoids.schemas.api import MotionRequest, PoseModel

from .config import ServiceConfig, load_service_config
from .errors import validation_error_info

__all__ = ["REQUEST_ID_RE", "parse_request", "check_request", "skill_variant", "resolve_skill"]

#: request ids name run folders, so only a safe charset is accepted
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def parse_request(payload: bytes | str | Mapping[str, Any] | MotionRequest) -> MotionRequest | ErrorInfo:
    """Parse JSON bytes / str / dict into a ``MotionRequest``; malformed input -> ``INVALID_REQUEST`` (never raises).

    Example:
        >>> parse_request({"skill_id": "press_button", "target": {"position": [1.5, 0, 1.1]}}).target.frame
        'world'
        >>> e = parse_request({"skill_id": "press_button", "target": {"position": [1, 0, 1], "frame": "robot_base"}})
        >>> e.code.value, e.detail["errors"][0]["loc"]
        ('INVALID_REQUEST', 'target')
        >>> parse_request(b"[1, 2]").detail["reason"]
        'not_an_object'
    """
    if isinstance(payload, MotionRequest):
        return payload
    try:
        if isinstance(payload, (bytes, bytearray, str)):
            try:
                data = json.loads(payload)
            except (ValueError, UnicodeDecodeError) as exc:
                return invalid_request(f"malformed JSON: {str(exc)[:200]}", stage="request",
                                       detail={"reason": "malformed_json"})  # fmt: skip
        else:
            data = dict(payload)
        if not isinstance(data, dict):
            return invalid_request("request body must be a JSON object", stage="request",
                                   detail={"reason": "not_an_object", "got": type(data).__name__})  # fmt: skip
        return MotionRequest.model_validate(data)
    except ValidationError as exc:
        return validation_error_info(exc)
    except (TypeError, ValueError, RecursionError) as exc:
        return invalid_request(f"invalid request: {type(exc).__name__}: {str(exc)[:200]}", stage="request",
                               detail={"reason": "unparseable"})  # fmt: skip


def resolve_skill(skill_id: str, registry: Any = None) -> Any:
    """Registry lookup (by id or alias); raises ``AHError(UNKNOWN_SKILL)``.

    Example:
        >>> resolve_skill("press button standing").skill_id
        'press_button_stand'
    """
    if registry is None:
        from agentic_humanoids.motiongen.registry import load_registry

        registry = load_registry()
    return registry.get(skill_id)


def skill_variant(spec: Any) -> str:
    """Registry variant of a generatable skill (``approach`` | ``stand``); raises ``AHError(INVALID_REQUEST)``.

    Generatable = the library can generate it (``motiongen.api.generatable_skills()``: the button skills and the pick
    skills 038/039/040), its status is ``supported`` or ``experimental`` and its pipeline is registered.

    Example:
        >>> skill_variant(resolve_skill("press_button")), skill_variant(resolve_skill("press_button_stand"))
        ('approach', 'stand')
        >>> skill_variant(resolve_skill("pick_ground"))
        'approach'
        >>> try:
        ...     skill_variant(resolve_skill("kick_ball"))
        ... except AHError as e:
        ...     e.code.value, e.info.detail["reason"]
        ('INVALID_REQUEST', 'skill_not_generatable')
    """
    from agentic_humanoids.motiongen.api import generatable_skills
    from agentic_humanoids.motiongen.pipelines import PIPELINE_IDS

    if (spec.status in ("unsupported", "planned") or spec.skill_id not in generatable_skills() or spec.pipeline not in PIPELINE_IDS
            or spec.variant is None):
        raise AHError(invalid_request(
            f"skill '{spec.skill_id}' has no supported generation pipeline (status={spec.status})",
            stage="request",
            detail={"reason": "skill_not_generatable", "skill_id": spec.skill_id, "status": spec.status,
                    "status_reason": spec.status_reason, "pipeline": spec.pipeline},
        ))  # fmt: skip
    return str(spec.variant)


def _err(msg: str, loc: str, **detail: Any) -> ErrorInfo:
    return invalid_request(msg, stage="request", detail={"errors": [{"loc": loc, "msg": msg}], **detail})


_MODES = ("live", "cache_first", "bank_only")


def _check_options(req: MotionRequest, cfg: ServiceConfig, backend: str, remote: bool) -> ErrorInfo | None:
    opts = req.options or {}
    unknown = sorted(set(opts) - set(cfg.api.allowed_options))
    if unknown:
        return _err(f"unknown options {unknown}; allowed {cfg.api.allowed_options}", "options", unknown=unknown)
    if "fake" in opts and (backend != "fake" or not isinstance(opts["fake"], dict)):
        return _err("options.fake (fault injection) is an object accepted only by the fake backend", "options.fake")
    if "out_dir" in opts and (remote or not isinstance(opts["out_dir"], str)):
        return _err("options.out_dir is set by the server (remote) or must be a string (in-process)", "options.out_dir")
    if "mode" in opts and opts["mode"] not in _MODES:
        return _err(f"options.mode must be one of {list(_MODES)}", "options.mode")
    for key in ("ik_postpass", "save_candidates"):
        if key in opts and not isinstance(opts[key], bool):
            return _err(f"options.{key} must be a boolean", f"options.{key}")
    if "variant" in opts and not isinstance(opts["variant"], str):
        return _err("options.variant must be a string (pick skills: stand | approach | auto)", "options.variant")
    if "sampling" in opts:
        if not isinstance(opts["sampling"], dict):
            return _err("options.sampling must be an object", "options.sampling")
        bad = sorted(set(opts["sampling"]) & {"seed", "num_candidates"})
        if bad:
            return _err(f"set {bad} as top-level request fields, not in options.sampling", "options.sampling")
        from agentic_humanoids.motiongen.sampling import validate_params

        try:
            validate_params(opts["sampling"])
        except AHError as exc:
            return exc.info.model_copy(update={"stage": "request"})
    for key in ("robot_base_pose_world", "pelvis_pose_world"):
        if key in opts:
            try:
                PoseModel.model_validate(opts[key])
            except ValidationError as exc:
                return validation_error_info(exc, prefix=f"options.{key}")
    return None


def check_request(
    req: MotionRequest, registry: Any = None, cfg: ServiceConfig | None = None, backend: str = "real",
    remote: bool = False,
) -> ErrorInfo | None:
    """Semantic checks beyond the schema; returns the first problem as ``ErrorInfo`` or ``None`` (never raises).

    Example:
        >>> req = MotionRequest(skill_id="fly", target={"position": [1, 0, 1]})
        >>> check_request(req).code.value
        'UNKNOWN_SKILL'
        >>> req = MotionRequest(skill_id="press_button", target={"position": [1, 0, 1]}, seed=-1)
        >>> check_request(req).detail["errors"][0]["loc"]
        'seed'
        >>> req = MotionRequest(skill_id="press_button", target={"position": [1, 0, 1]}, options={"sampling": {"respacing": "ddim7"}})
        >>> check_request(req).code.value
        'INVALID_REQUEST'
    """
    cfg = cfg or load_service_config()
    try:
        if not REQUEST_ID_RE.match(req.request_id):
            return _err("request_id must match ^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$", "request_id")
        if req.seed is not None and req.seed < 0:
            return _err("seed must be >= 0", "seed")
        if req.end_effector is not None and req.end_effector not in cfg.api.supported_end_effectors:
            return _err(f"end_effector must be one of {cfg.api.supported_end_effectors}", "end_effector")
        bad = _check_options(req, cfg, backend, remote)
        if bad is not None:
            return bad
        spec = resolve_skill(req.skill_id, registry)
        skill_variant(spec)
        if "prompt" in (req.options or {}):  # text for the sampler (motiongen.prompt: press skills, live generation only)
            from agentic_humanoids.motiongen.prompt import request_prompt

            request_prompt(req.options, spec.skill_id, req.options.get("mode"))
    except AHError as exc:
        return exc.info
    except Exception as exc:  # noqa: BLE001 - a validator bug must not escape the API boundary
        return invalid_request(f"request check failed: {type(exc).__name__}: {str(exc)[:200]}", stage="request")
    return None
