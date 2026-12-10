"""Request text prompts of API-1: ``MotionRequest.options.prompt`` replaces the skill's own text in the sampler.

The agent (or any caller) describes HOW the body should move; WHERE it goes still comes from the request target, which
becomes the spatial hint. Only live generation can honour a prompt (``mode`` ``live`` / ``cache_first``): the bank holds
clips sampled with each skill's own text. Limits and the allow-list (press and pick skills; wave6 added
``pick_side_table`` / ``pick_ground``, whose pick profile text the prompt replaces) in ``configs/motiongen/prompt.yaml``.
``free_motion`` is not listed: its whole prompt is ``MotionRequest.text``. Pure python, imports in every env.

Example:
    >>> request_prompt({"prompt": " a person stands in place, touches a small object "}, "press_button_stand")
    'a person stands in place, touches a small object'
    >>> request_prompt({}, "press_button_stand") is None
    True
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import yaml

from agentic_humanoids.common.errors import AHError, make_error

from .config import repo_root

__all__ = ["PROMPT_CONFIG", "load_prompt_config", "request_prompt"]

PROMPT_CONFIG = "configs/motiongen/prompt.yaml"


@lru_cache(maxsize=1)
def load_prompt_config() -> dict[str, Any]:
    """``configs/motiongen/prompt.yaml`` as a dict (``max_chars``, ``skills``).

    Example:
        >>> c = load_prompt_config(); c["max_chars"], "press_button_stand" in c["skills"]
        (200, True)
    """
    c = yaml.safe_load((repo_root() / PROMPT_CONFIG).read_text())
    return {"max_chars": int(c["max_chars"]), "skills": [str(s) for s in c["skills"]]}


def _bad(msg: str, **detail: Any) -> AHError:
    return AHError(make_error("INVALID_REQUEST", msg, stage="request", detail={"field": "options.prompt", **detail}))


def request_prompt(options: dict[str, Any] | None, skill_id: str, mode: str | None = None) -> str | None:
    """The validated prompt of a request's ``options`` (whitespace collapsed), or ``None`` when it sends none.

    Raises ``AHError`` INVALID_REQUEST for a prompt that is not a string, empty, longer than ``max_chars``, not printable,
    sent to a skill outside ``skills``, or sent with ``mode="bank_only"``.

    Example:
        >>> from agentic_humanoids.common.errors import AHError
        >>> for o, s, m in [({"prompt": 3}, "press_button", None), ({"prompt": "wave"}, "reach", None),
        ...                 ({"prompt": "press"}, "press_button", "bank_only")]:
        ...     try:
        ...         request_prompt(o, s, m)
        ...     except AHError as e:
        ...         print(e.info.detail["reason"])
        not_a_string
        skill_takes_no_prompt
        prompt_needs_live_generation
    """
    raw = (options or {}).get("prompt")
    if raw is None:
        return None
    cfg = load_prompt_config()
    if not isinstance(raw, str):
        raise _bad("options.prompt must be a string", reason="not_a_string")
    text = " ".join(raw.split())
    if not text:
        raise _bad("options.prompt is empty", reason="empty")
    if len(text) > cfg["max_chars"]:
        raise _bad(f"options.prompt has {len(text)} characters (max {cfg['max_chars']})", reason="too_long")
    if not text.isprintable():
        raise _bad("options.prompt must be printable text", reason="not_printable")
    if skill_id not in cfg["skills"]:
        raise _bad(f"skill '{skill_id}' takes no request prompt (skills that do: {cfg['skills']})",
                   reason="skill_takes_no_prompt", skill_id=skill_id)  # fmt: skip
    if mode == "bank_only":
        raise _bad("options.prompt needs live generation (mode live or cache_first); the bank holds clips sampled with "
                   "the skill's own text", reason="prompt_needs_live_generation")  # fmt: skip
    return text
