"""The UI's LLM selector: choice validation / persistence, the AH_LLM_MODEL override, the /api/llm endpoints."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from agentic_humanoids.agent.llm import choice
from agentic_humanoids.agent.llm.backends import describe, load_llm_settings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("AH_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("AH_LLM_MODEL", raising=False)


def test_validate_rejects_bad_ids():
    assert choice.validate("anthropic_api", "claude-sonnet-5-5") == {"provider": "anthropic_api", "model": "claude-sonnet-5-5"}
    for bad in ["", "a b", "x;rm", "-x", "m" * 200]:
        with pytest.raises(ValueError):
            choice.validate("claude_cli", bad)
    with pytest.raises(ValueError):
        choice.validate("gemini", "x")


def test_override_reaches_load_llm_settings_and_describe():
    choice.apply_env({"provider": "anthropic_api", "model": "claude-haiku-5-5"})
    s = load_llm_settings()
    assert s.active == "anthropic_api" and s.providers.anthropic_api.model == "claude-haiku-5-5"
    d = describe(s, secrets={})
    assert d["model"] == "claude-haiku-5-5" and "claude-opus-5-5" in d["choices"]["claude_cli"]
    choice.apply_env(None)
    assert "AH_LLM_MODEL" not in os.environ


def test_repo_default_is_opus():
    s = load_llm_settings()
    assert getattr(s.providers, s.active).model == "claude-opus-5-5"


def test_launcher_keeps_choice_across_restart(tmp_path: Path):
    from agentic_humanoids.ui.config import RealUIConfig
    from agentic_humanoids.ui.real_launcher import RealLauncher

    L = RealLauncher(RealUIConfig(), root=tmp_path, dry_run=True)
    L.set_llm("claude_cli", "claude-sonnet-5-5")
    choice.apply_env(None)
    RealLauncher(RealUIConfig(), root=tmp_path, dry_run=True)  # a UI restart re-applies the saved choice
    assert os.environ["AH_LLM_MODEL"] == "claude-sonnet-5-5"
    assert L.status_extra()["llm"]["model"] == "claude-sonnet-5-5"


def test_verify_reports_a_silent_fallback():
    class B:
        model = "claude-opus-5-5"

        def ask_text(self, system, prompt):
            return "x", {"modelUsage": {"claude-haiku-5-5": {"costUSD": 0.001}}}

    r = choice.verify(B())
    assert r["ok"] and r["configured"] == "claude-opus-5-5" and r["answered_by"] == ["claude-haiku-5-5"]
