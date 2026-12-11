"""The UI's LLM selector: validate a ``(provider, model)`` choice, keep it in a JSON file, apply it as environment.

The choice is applied as ``AH_LLM_PROVIDER`` / ``AH_LLM_MODEL`` (read by :func:`.backends.load_llm_settings`, so every
``make_backend()`` caller follows it: the task-loop brain, the image questions, the perception hypotheses) in the UI
server's own environment; the runs it starts inherit it. :func:`verify` makes one tiny call and reports the model that
actually answered (``claude_cli``: the CLI's ``modelUsage``), so a silent fallback to another model is visible.

Example:
    >>> import tempfile, os
    >>> from pathlib import Path
    >>> f = Path(tempfile.mkdtemp()) / "llm_choice.json"
    >>> env = {}
    >>> save(f, validate("claude_cli", " claude-opus-5-5 ")); apply_env(load(f), env)
    {'provider': 'claude_cli', 'model': 'claude-opus-5-5'}
    >>> env
    {'AH_LLM_PROVIDER': 'claude_cli', 'AH_LLM_MODEL': 'claude-opus-5-5'}
    >>> validate("claude_cli", "rm -rf /")
    Traceback (most recent call last):
    ...
    ValueError: model id may only contain letters, digits and . _ : / - (got 'rm -rf /')
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

__all__ = ["PROVIDERS", "apply_env", "load", "save", "validate", "verify"]

PROVIDERS = ("claude_cli", "anthropic_api", "openai_api")
_MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,99}$")


def validate(provider: Any, model: Any) -> dict[str, str]:
    """A checked choice ``{provider, model}``; raises ``ValueError`` with the reason (shown in the UI)."""
    if provider not in PROVIDERS:
        raise ValueError(f"provider must be one of {list(PROVIDERS)} (got {provider!r})")
    m = str(model or "").strip()
    if not _MODEL.match(m):
        raise ValueError(f"model id may only contain letters, digits and . _ : / - (got {m!r})")
    return {"provider": str(provider), "model": m}


def save(path: str | Path, choice: dict[str, str]) -> None:
    """Write the choice (atomically)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(choice))
    os.replace(tmp, p)


def load(path: str | Path) -> dict[str, str] | None:
    """The saved choice, or None (no file / unreadable / invalid).

    Example:
        >>> load("/no/such/llm_choice.json") is None
        True
    """
    try:
        d = json.loads(Path(path).read_text())
        return validate(d.get("provider"), d.get("model"))
    except (OSError, ValueError, AttributeError):
        return None


def apply_env(choice: dict[str, str] | None, env: MutableMapping[str, str] | None = None) -> dict[str, str] | None:
    """Set (or, for None, clear) ``AH_LLM_PROVIDER`` / ``AH_LLM_MODEL`` in ``env`` (default ``os.environ``)."""
    env = os.environ if env is None else env
    if choice is None:
        env.pop("AH_LLM_PROVIDER", None)
        env.pop("AH_LLM_MODEL", None)
        return None
    env["AH_LLM_PROVIDER"], env["AH_LLM_MODEL"] = choice["provider"], choice["model"]
    return choice


def verify(backend: Any = None) -> dict[str, Any]:
    """One tiny call through the active backend: ``{ok, configured, answered_by, reply, error}``. ``answered_by`` is
    the model that ran (``claude_cli``: from the CLI's ``modelUsage``; API backends: the reply's model, when given).

    Example (a stub backend):
        >>> class B:
        ...     model = "claude-opus-5-5"
        ...     def ask_text(self, system, prompt): return "claude-opus-5-5", {"modelUsage": {"claude-opus-5-5": {"costUSD": 0.01}}}
        >>> r = verify(B()); r["ok"], r["answered_by"]
        (True, ['claude-opus-5-5'])
    """
    try:
        if backend is None:
            from agentic_humanoids.agent.llm.backends import make_backend

            backend = make_backend()
        text, meta = backend.ask_text("Answer with only your exact model id, nothing else.", "Which model are you?")
        used: list[str] = []
        if isinstance(meta, dict):
            if meta.get("modelUsage"):
                from agentic_humanoids.agent.llm.claude_cli import models_from_cli

                used = models_from_cli(meta)
            elif meta.get("model"):
                used = [str(meta["model"])]
        return {"ok": True, "configured": getattr(backend, "model", None), "answered_by": used, "reply": str(text)[:80],
                "error": None}  # fmt: skip
    except Exception as e:  # noqa: BLE001 - shown in the UI
        return {"ok": False, "configured": getattr(backend, "model", None), "answered_by": [], "reply": "",
                "error": str(e)[:300]}  # fmt: skip
