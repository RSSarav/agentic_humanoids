"""configs/llm.yaml backends: selection, credentials never leak, every backend answers ask_text / ask_image."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from agentic_humanoids.agent.llm.backends import (AnthropicCfg, ClaudeCliBackend, ClaudeCliCfg, LLMError, LLMSettings,
                                                  OpenAICfg, OpenAIBackend, describe, load_llm_settings, load_secrets,
                                                  make_backend)  # fmt: skip


def test_repo_config_and_template_are_valid_and_secret_free() -> None:
    root = Path(__file__).resolve().parents[2]
    s = load_llm_settings(root / "configs" / "llm.yaml")
    assert s.active in ("claude_cli", "anthropic_api", "openai_api")
    for line in (root / "configs" / "llm.secrets.example.env").read_text().splitlines():
        if line and not line.startswith("#"):
            assert line.endswith("="), f"template must not hold a value: {line}"


def test_secrets_file_wins_and_describe_never_shows_values(tmp_path: Path) -> None:
    f = tmp_path / "s.env"
    f.write_text("OPENAI_API_KEY=sk-secret-value\n# comment\nOPENAI_ORG_ID=\n")
    sec = load_secrets(path=f)
    s = LLMSettings.model_validate({"active": "openai_api", "providers": {"openai_api": {"model": "m"}}})
    d = describe(s, sec)
    assert d["credentials"]["OPENAI_API_KEY"] == "set" and "sk-secret-value" not in json.dumps(d)


def test_missing_credentials_name_the_fix() -> None:
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY is not set"):
        make_backend(LLMSettings(active="anthropic_api"), secrets={})
    with pytest.raises(LLMError, match="set providers.openai_api.model"):
        make_backend(LLMSettings(active="openai_api"), secrets={"OPENAI_API_KEY": "k"})


def test_claude_cli_passes_the_token_only_in_the_child_env_and_explains_a_logout() -> None:
    seen = {}

    def runner(cmd, **kw):
        seen["env"] = kw.get("env", {})
        return NS(returncode=1, stdout="", stderr="Invalid API key · Please run /login")

    b = ClaudeCliBackend(ClaudeCliCfg(account="lab account"), token="tok-123", runner=runner)
    with pytest.raises(LLMError) as e:
        b.ask_text("sys", "hi")
    assert seen["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == "tok-123"
    assert "lab account" in str(e.value) and "/login" in str(e.value) and "tok-123" not in str(e.value)


def test_openai_backend_sends_the_image_and_the_schema() -> None:
    sent = {}

    def create(**kw):
        sent.update(kw)
        return NS(choices=[NS(message=NS(content='{"intent": "question", "phrases": ["bottle"]}'))], model="m1", usage=None)

    b = OpenAIBackend(OpenAICfg(model="m1"), {}, client=NS(chat=NS(completions=NS(create=create))))
    r = b.ask_image(b"\x89PNG", "can you see the bottle?", schema={"type": "object"})
    assert r["phrases"] == ["bottle"] and r["model"] == "m1"
    assert sent["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert sent["response_format"]["type"] == "json_schema"


def test_planner_uses_the_configured_backend() -> None:
    from agentic_humanoids.real.claude_agent import ClaudeCodeProvider

    class Fake:
        name, model = "openai_api", "m1"

        def ask_text(self, system, prompt):
            return json.dumps({"tool_name": "report_infeasible", "reason": "no box", "reasoning": "r"}), {"cost_usd": None}

    p = ClaudeCodeProvider(backend=Fake())
    p.complete([{"role": "user", "content": "touch the box"}], [])
    assert p.last_info["provider"] == "openai_api" and p.last_info["fallback_reason"] is None


def test_claude_cli_describe_reports_login_not_a_missing_optional_token(tmp_path: Path) -> None:
    cred = tmp_path / ".credentials.json"
    s = LLMSettings.model_validate({"providers": {"claude_cli": {"credentials_file": str(cred)}}})
    d = describe(s, secrets={})
    assert d["credentials"] == {"CLAUDE_CODE_OAUTH_TOKEN": "not set (optional)"} and not d["login"]["signed_in"] and not d["ok"]
    cred.write_text('{"claudeAiOauth": {"accessToken": "secret-tok"}}')
    d = describe(s, secrets={})
    assert d["login"]["signed_in"] and d["login"]["mtime"] and d["ok"] and "secret-tok" not in json.dumps(d)
    assert describe(s, secrets={"CLAUDE_CODE_OAUTH_TOKEN": "t"})["credentials"]["CLAUDE_CODE_OAUTH_TOKEN"] == "set"
