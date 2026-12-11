"""Swappable LLM backends for the robot agent, chosen by ``configs/llm.yaml`` (``active``), credentials from the
git-ignored ``configs/llm.secrets.env`` (template ``configs/llm.secrets.example.env``) or the environment.

Every backend offers the two calls the real-robot agent makes:

* ``ask_text(system, prompt) -> (text, meta)``: planning (``real.claude_agent.ClaudeCodeProvider``);
* ``ask_image(png, question, system=None, schema=None) -> dict``: head-camera questions (``real.ask.ClaudeAsker``);
  the reply follows ``schema`` and carries ``model``, ``cost_usd``, ``latency_s``.

Backends: ``claude_cli`` (the local ``claude -p``; ``CLAUDE_CODE_OAUTH_TOKEN`` from ``claude setup-token`` is passed
to it when set), ``anthropic_api`` (Anthropic Messages API, ``ANTHROPIC_API_KEY``), ``openai_api`` (Chat Completions,
``OPENAI_API_KEY`` [+ ``OPENAI_ORG_ID``, ``OPENAI_BASE_URL``]). A failure raises :class:`LLMError` whose message names
the provider, the account label and what to fix; secret values are never put in messages, logs or :func:`describe`.

Example (no network: the settings come from a dict and nothing is called):
    >>> s = LLMSettings.model_validate({"active": "openai_api", "providers": {"openai_api": {"model": "m1", "account": "lab"}}})
    >>> d = describe(s, secrets={"OPENAI_API_KEY": "sk-123"}); d["provider"], d["model"], d["account"], d["credentials"]["OPENAI_API_KEY"]
    ('openai_api', 'm1', 'lab', 'set')
    >>> "sk-123" in str(d)
    False
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

__all__ = ["LLMSettings", "LLMError", "load_llm_settings", "load_secrets", "describe", "cli_login", "make_backend",
           "ClaudeCliBackend", "AnthropicBackend", "OpenAIBackend"]  # fmt: skip

Provider = Literal["claude_cli", "anthropic_api", "openai_api"]


class ClaudeCliCfg(BaseModel):
    """``providers.claude_cli``."""

    account: str = ""
    command: str = "claude"
    model: str | None = None
    timeout_s: float = Field(default=120.0, gt=0)
    token_env: str = "CLAUDE_CODE_OAUTH_TOKEN"
    #: the CLI's login file (``/login`` writes it); only its existence and mtime are read. Empty: ``$CLAUDE_CONFIG_DIR``
    #: (else ``~/.claude``) ``/.credentials.json``
    credentials_file: str = ""


class AnthropicCfg(BaseModel):
    """``providers.anthropic_api``."""

    account: str = ""
    model: str = "claude-opus-5-5"
    max_tokens: int = Field(default=4096, gt=0)
    timeout_s: float = Field(default=120.0, gt=0)
    key_env: str = "ANTHROPIC_API_KEY"


class OpenAICfg(BaseModel):
    """``providers.openai_api``."""

    account: str = ""
    model: str | None = None
    max_tokens: int = Field(default=4096, gt=0)
    timeout_s: float = Field(default=120.0, gt=0)
    key_env: str = "OPENAI_API_KEY"
    org_env: str = "OPENAI_ORG_ID"
    base_url_env: str = "OPENAI_BASE_URL"


class Providers(BaseModel):
    """``providers``."""

    claude_cli: ClaudeCliCfg = ClaudeCliCfg()
    anthropic_api: AnthropicCfg = AnthropicCfg()
    openai_api: OpenAICfg = OpenAICfg()


class LLMSettings(BaseModel):
    """``configs/llm.yaml``.

    Example:
        >>> LLMSettings().active, LLMSettings().providers.anthropic_api.key_env
        ('claude_cli', 'ANTHROPIC_API_KEY')
    """

    active: Provider = "claude_cli"
    secrets_file: str | None = "configs/llm.secrets.env"
    providers: Providers = Providers()
    model_choices: dict[str, list[str]] = {}  # the UI's LLM selector presets per provider (any other id can be typed)


class LLMError(RuntimeError):
    """An LLM call failed; the message says which provider / account and what to fix (never a secret)."""


def _root() -> Path:
    from agentic_humanoids.common.runs import repo_root

    return repo_root()


def load_llm_settings(path: str | Path | None = None) -> LLMSettings:
    """``configs/llm.yaml`` (defaults when the file is absent). ``AH_LLM_PROVIDER`` overrides ``active`` and
    ``AH_LLM_MODEL`` the active provider's ``model`` (the UI's LLM selector sets both: ``agent.llm.choice``).

    Example:
        >>> load_llm_settings("/no/such.yaml").active in ("claude_cli", "anthropic_api", "openai_api")
        True
        >>> os.environ["AH_LLM_MODEL"] = "claude-sonnet-5-5"
        >>> s = load_llm_settings("/no/such.yaml"); getattr(s.providers, s.active).model
        'claude-sonnet-5-5'
        >>> del os.environ["AH_LLM_MODEL"]
    """
    import yaml

    p = Path(path) if path else _root() / "configs" / "llm.yaml"
    data = yaml.safe_load(p.read_text()) if p.is_file() else {}
    s = LLMSettings.model_validate(data or {})
    if os.environ.get("AH_LLM_PROVIDER"):
        s = s.model_copy(update={"active": os.environ["AH_LLM_PROVIDER"]})
        LLMSettings.model_validate(s.model_dump())  # an unknown provider name fails here
    if os.environ.get("AH_LLM_MODEL"):
        cfg = getattr(s.providers, s.active).model_copy(update={"model": os.environ["AH_LLM_MODEL"]})
        s = s.model_copy(update={"providers": s.providers.model_copy(update={s.active: cfg})})
    return s


def load_secrets(settings: LLMSettings | None = None, path: str | Path | None = None) -> dict[str, str]:
    """``KEY=VALUE`` lines of the secrets file (comments / blanks / empty values skipped), over the environment:
    a key set in the file wins. Never log the result.

    Example:
        >>> import tempfile
        >>> f = Path(tempfile.mkdtemp()) / "s.env"; _ = f.write_text("# c\\nOPENAI_API_KEY=sk-x\\nANTHROPIC_API_KEY=\\n")
        >>> s = load_secrets(path=f); s["OPENAI_API_KEY"], "ANTHROPIC_API_KEY" in s and s["ANTHROPIC_API_KEY"] == os.environ.get("ANTHROPIC_API_KEY")
        ('sk-x', False)
    """
    out = {k: v for k, v in os.environ.items() if k.endswith(("_API_KEY", "_TOKEN", "_ORG_ID", "_BASE_URL")) and v}
    if path is None:
        rel = (settings or load_llm_settings()).secrets_file
        path = (_root() / rel) if rel and not Path(rel).is_absolute() else (Path(rel) if rel else None)
    if path is not None and Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            v = v.strip().strip('"').strip("'")
            if v:
                out[k.strip()] = v
    return out


def _cred_names(s: LLMSettings) -> list[str]:
    p = s.providers
    return {"claude_cli": [p.claude_cli.token_env], "anthropic_api": [p.anthropic_api.key_env],
            "openai_api": [p.openai_api.key_env, p.openai_api.org_env, p.openai_api.base_url_env]}[s.active]  # fmt: skip


def cli_login(cfg: ClaudeCliCfg | None = None) -> dict[str, Any]:
    """The Claude Code CLI's login state on this machine: whether its credentials file exists and when it was last
    written (UTC). The file is never opened: no token is read.

    Example:
        >>> import tempfile
        >>> f = Path(tempfile.mkdtemp()) / ".credentials.json"
        >>> cli_login(ClaudeCliCfg(credentials_file=str(f)))["signed_in"]
        False
        >>> _ = f.write_text("{}"); d = cli_login(ClaudeCliCfg(credentials_file=str(f))); d["signed_in"], d["mtime"][-1]
        (True, 'Z')
    """
    cfg = cfg or ClaudeCliCfg()
    base = os.environ.get("CLAUDE_CONFIG_DIR") or "~/.claude"
    p = Path(os.path.expanduser(cfg.credentials_file or str(Path(base) / ".credentials.json")))
    try:
        st = p.stat()
    except OSError:
        return {"signed_in": False, "credentials_file": str(p), "mtime": None}
    mtime = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime))
    return {"signed_in": True, "credentials_file": str(p), "mtime": mtime}


def describe(settings: LLMSettings | None = None, secrets: dict[str, str] | None = None) -> dict[str, Any]:
    """What the UI shows: provider, model, account label, and each credential as ``set`` / ``missing`` (never values).
    For ``claude_cli`` the token is optional (``set`` / ``not set (optional)``) and ``login`` (:func:`cli_login`) says
    whether the CLI is signed in; ``ok`` is False when neither the login file nor the token is there.

    Example (see also the module docstring):
        >>> d = describe(LLMSettings.model_validate({"providers": {"claude_cli": {"credentials_file": "/no/such.json"}}}), secrets={})
        >>> d["credentials"], d["login"]["signed_in"], d["ok"]
        ({'CLAUDE_CODE_OAUTH_TOKEN': 'not set (optional)'}, False, False)
    """
    s = settings or load_llm_settings()
    sec = load_secrets(s) if secrets is None else secrets
    cfg = getattr(s.providers, s.active)
    out: dict[str, Any] = {"provider": s.active, "model": getattr(cfg, "model", None) or "(provider default)",
                           "account": cfg.account or "", "providers": ["claude_cli", "anthropic_api", "openai_api"],
                           "choices": s.model_choices}  # fmt: skip
    if s.active == "claude_cli":
        tok = bool(sec.get(cfg.token_env))
        out["credentials"] = {cfg.token_env: "set" if tok else "not set (optional)"}
        out["login"] = cli_login(cfg)
        out["ok"] = tok or out["login"]["signed_in"]
    else:
        out["credentials"] = {k: ("set" if sec.get(k) else "missing") for k in _cred_names(s)}
        out["ok"] = bool(sec.get(_cred_names(s)[0]))
    return out


def _json_reply(text: str) -> dict[str, Any]:
    from agentic_humanoids.agent.llm.claude_cli import first_json_object

    return first_json_object(text)


def _schema_text(schema: dict[str, Any] | None) -> str:
    return "" if not schema else "\n\nReply with only one JSON object that follows this JSON schema:\n" + json.dumps(schema)


class ClaudeCliBackend:
    """``claude -p`` (Claude Code CLI). ``token`` (``CLAUDE_CODE_OAUTH_TOKEN``) is passed in the child's environment.

    Example:
        >>> b = ClaudeCliBackend(ClaudeCliCfg(account="lab"), token=None); b.name, b.model
        ('claude_cli', None)
    """

    name = "claude_cli"

    def __init__(self, cfg: ClaudeCliCfg, token: str | None = None, runner: Any = None) -> None:
        import subprocess

        from agentic_humanoids.agent.llm.claude_cli import ClaudeCliProvider

        self.cfg, self.model = cfg, cfg.model
        env = dict(os.environ, **({cfg.token_env: token} if token else {}))
        base = runner or subprocess.run
        self._run = lambda cmd, **kw: base(cmd, env=env, **kw)
        self._cli = ClaudeCliProvider(command=cfg.command, model=cfg.model, timeout_s=cfg.timeout_s, runner=self._run)

    def _hint(self) -> str:
        return (f"claude_cli{' (' + self.cfg.account + ')' if self.cfg.account else ''}: sign the CLI in on this machine "
                f"(`claude` then /login) or put a `claude setup-token` token in {self.cfg.token_env} "
                "(configs/llm.secrets.env); or switch `active` in configs/llm.yaml")  # fmt: skip

    def ask_text(self, system: str, prompt: str) -> tuple[str, dict[str, Any]]:
        """One ``claude -p`` call; ``(result text, CLI json meta)``. Raises :class:`LLMError`."""
        import shlex
        import shutil
        import subprocess

        exe, *rest = shlex.split(self.cfg.command)
        local = os.path.expanduser("~/.local/bin/" + exe)
        exe = shutil.which(exe) or (local if os.path.isfile(local) else exe)
        cmd = [exe, *rest, "-p", prompt, "--output-format", "json", "--tools", "", "--strict-mcp-config",
               "--setting-sources", "", "--no-session-persistence", "--system-prompt", system]  # fmt: skip
        if self.cfg.model:
            cmd += ["--model", self.cfg.model]
        try:
            out = self._run(cmd, capture_output=True, text=True, timeout=self.cfg.timeout_s, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise LLMError(f"{type(e).__name__}: {e}. {self._hint()}") from e
        if out.returncode != 0:
            raise LLMError(f"claude exited {out.returncode}: {(out.stderr or out.stdout)[-240:]}. {self._hint()}")
        meta = json.loads(out.stdout)
        if meta.get("is_error"):
            raise LLMError(f"claude error: {str(meta.get('result'))[:240]}. {self._hint()}")
        return str(meta.get("result", "")), meta

    def ask_image(self, png: bytes, question: str, system: str | None = None, schema: dict[str, Any] | None = None) -> dict[str, Any]:
        """Head-camera question through ``ClaudeCliProvider.ask_image``. Raises :class:`LLMError`."""
        try:
            return self._cli.ask_image(png, question, system=system, schema=schema)
        except Exception as e:  # noqa: BLE001 - one typed error with the fix
            raise LLMError(f"{e}. {self._hint()}") from e


class AnthropicBackend:
    """Anthropic Messages API (``anthropic`` package).

    Example (a stub client stands in for ``anthropic.Anthropic``):
        >>> from types import SimpleNamespace as NS
        >>> msg = NS(content=[NS(type="text", text='{"intent": "question"}')], model="claude-x", usage=NS(input_tokens=5, output_tokens=2))
        >>> b = AnthropicBackend(AnthropicCfg(), key="k", client=NS(messages=NS(create=lambda **kw: msg)))
        >>> b.ask_image(b"png", "a cup?", schema={"type": "object"})["intent"], b.ask_text("s", "p")[0]
        ('question', '{"intent": "question"}')
    """

    name = "anthropic_api"

    def __init__(self, cfg: AnthropicCfg, key: str | None, client: Any = None) -> None:
        self.cfg, self.model = cfg, cfg.model
        if client is None:
            if not key:
                raise LLMError(f"anthropic_api: {cfg.key_env} is not set (configs/llm.secrets.env or the environment)")
            try:
                import anthropic
            except ImportError as e:
                raise LLMError("anthropic_api: the `anthropic` package is not installed (pip install -e '.[llm]')") from e
            client = anthropic.Anthropic(api_key=key, timeout=cfg.timeout_s)
        self.client = client

    def _call(self, system: str, content: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        t0 = time.time()
        try:
            m = self.client.messages.create(model=self.cfg.model, max_tokens=self.cfg.max_tokens, system=system,
                                            messages=[{"role": "user", "content": content}])  # fmt: skip
        except Exception as e:  # noqa: BLE001 - auth / network / rate limit: one typed error
            raise LLMError(f"anthropic_api{' (' + self.cfg.account + ')' if self.cfg.account else ''} failed: "
                           f"{type(e).__name__}: {str(e)[:240]}; check {self.cfg.key_env} and the model id") from e  # fmt: skip
        text = "".join(getattr(b, "text", "") for b in m.content if getattr(b, "type", "") == "text")
        u = getattr(m, "usage", None)
        return text, {"model": getattr(m, "model", self.cfg.model), "latency_s": round(time.time() - t0, 2), "cost_usd": None,
                      "input_tokens": getattr(u, "input_tokens", None), "output_tokens": getattr(u, "output_tokens", None)}  # fmt: skip

    def ask_text(self, system: str, prompt: str) -> tuple[str, dict[str, Any]]:
        """One text request; ``(text, meta)``."""
        return self._call(system, [{"type": "text", "text": prompt}])

    def ask_image(self, png: bytes, question: str, system: str | None = None, schema: dict[str, Any] | None = None) -> dict[str, Any]:
        """One image + question; the JSON reply plus ``model`` / ``latency_s`` / ``cost_usd``."""
        img = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png).decode()}}
        text, meta = self._call(system or "You answer questions about a robot head-camera image.",
                                [img, {"type": "text", "text": question + _schema_text(schema)}])  # fmt: skip
        return {**_json_reply(text), "model": meta["model"], "cost_usd": None, "latency_s": meta["latency_s"]}


class OpenAIBackend:
    """OpenAI Chat Completions (``openai`` package; any compatible endpoint through ``OPENAI_BASE_URL``).

    Example (a stub client stands in for ``openai.OpenAI``):
        >>> from types import SimpleNamespace as NS
        >>> r = NS(choices=[NS(message=NS(content='{"tool": "detect"}'))], model="m1", usage=NS(prompt_tokens=3, completion_tokens=1))
        >>> b = OpenAIBackend(OpenAICfg(model="m1"), {}, client=NS(chat=NS(completions=NS(create=lambda **kw: r))))
        >>> b.ask_image(b"png", "a cup?", schema={"type": "object"})["tool"]
        'detect'
    """

    name = "openai_api"

    def __init__(self, cfg: OpenAICfg, secrets: dict[str, str], client: Any = None) -> None:
        if not cfg.model:
            raise LLMError("openai_api: set providers.openai_api.model in configs/llm.yaml")
        self.cfg, self.model = cfg, cfg.model
        if client is None:
            key = secrets.get(cfg.key_env)
            if not key:
                raise LLMError(f"openai_api: {cfg.key_env} is not set (configs/llm.secrets.env or the environment)")
            try:
                import openai
            except ImportError as e:
                raise LLMError("openai_api: the `openai` package is not installed (pip install -e '.[llm]')") from e
            client = openai.OpenAI(api_key=key, organization=secrets.get(cfg.org_env) or None,
                                   base_url=secrets.get(cfg.base_url_env) or None, timeout=cfg.timeout_s)  # fmt: skip
        self.client = client

    def _call(self, system: str, content: Any, schema: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
        t0 = time.time()
        kw: dict[str, Any] = {"model": self.cfg.model, "max_tokens": self.cfg.max_tokens,
                              "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}  # fmt: skip
        if schema:
            kw["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema, "strict": False}}
        try:
            r = self.client.chat.completions.create(**kw)
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"openai_api{' (' + self.cfg.account + ')' if self.cfg.account else ''} failed: "
                           f"{type(e).__name__}: {str(e)[:240]}; check {self.cfg.key_env} and the model id") from e  # fmt: skip
        u = getattr(r, "usage", None)
        return str(r.choices[0].message.content or ""), {"model": getattr(r, "model", self.cfg.model), "latency_s": round(time.time() - t0, 2),
                                                         "cost_usd": None, "input_tokens": getattr(u, "prompt_tokens", None),
                                                         "output_tokens": getattr(u, "completion_tokens", None)}  # fmt: skip

    def ask_text(self, system: str, prompt: str) -> tuple[str, dict[str, Any]]:
        """One text request; ``(text, meta)``."""
        return self._call(system, prompt)

    def ask_image(self, png: bytes, question: str, system: str | None = None, schema: dict[str, Any] | None = None) -> dict[str, Any]:
        """One image + question; the JSON reply plus ``model`` / ``latency_s`` / ``cost_usd``."""
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        text, meta = self._call(system or "You answer questions about a robot head-camera image.",
                                [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": question + _schema_text(schema)}],
                                schema)  # fmt: skip
        return {**_json_reply(text), "model": meta["model"], "cost_usd": None, "latency_s": meta["latency_s"]}


def make_backend(settings: LLMSettings | None = None, secrets: dict[str, str] | None = None) -> Any:
    """The active backend of ``configs/llm.yaml``; raises :class:`LLMError` when it cannot be built (missing key,
    package or model id).

    Example:
        >>> make_backend(LLMSettings(), secrets={}).name
        'claude_cli'
        >>> make_backend(LLMSettings(active="anthropic_api"), secrets={})
        Traceback (most recent call last):
        ...
        agentic_humanoids.agent.llm.backends.LLMError: anthropic_api: ANTHROPIC_API_KEY is not set (configs/llm.secrets.env or the environment)
    """
    s = settings or load_llm_settings()
    sec = load_secrets(s) if secrets is None else secrets
    p = s.providers
    if s.active == "claude_cli":
        return ClaudeCliBackend(p.claude_cli, token=sec.get(p.claude_cli.token_env))
    if s.active == "anthropic_api":
        return AnthropicBackend(p.anthropic_api, key=sec.get(p.anthropic_api.key_env))
    return OpenAIBackend(p.openai_api, sec)
