# `agentic_humanoids.agent.llm`

LLM provider layer: interface, replay (by case / by hash cassette), a rule-based mock, the live Claude provider and the
provider registry.

Part of the [`agent` module](../README.md). This README is drafted from the code's own docstrings (`scripts/dev/draft_dir_readmes.py`).

## Files

| File | Purpose (first docstring line) |
|---|---|
| `base.py` | Provider-agnostic LLM client interface and data types (issue 073). No SDK import, no network. |
| `mock.py` | Rule-based mock provider (issue 073): a deterministic *test double*, never an agent baseline. |
| `claude.py` | Live Claude provider (Anthropic Messages API): the agent's tool call comes from a real model instead of a replay. |
| `registry.py` | Provider registry: pick the agent's LLM provider by name, so a new one plugs in without touching API-3. |
| `replay.py` | Replay provider (issue 073): serves pre-built agent outputs, no live LLM, no API key, no network. |

## Environment

See the parent module README.

## Tests

- `tests/unit/test_agent_grounding_driver.py`
- `tests/unit/test_agent_llm_planner.py`

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_agent_grounding_driver.py tests/unit/test_agent_llm_planner.py
```

## Choosing the LLM and its account (`configs/llm.yaml`, `backends.py`)

The real-robot agent (head-camera questions, planning, pick / hand steps) takes its LLM from `configs/llm.yaml`:
`active: claude_cli | anthropic_api | openai_api`, one block per provider (model, timeout, an `account` label shown
in the UI header). Credentials go in the git-ignored `configs/llm.secrets.env` (copy `configs/llm.secrets.example.env`):
`CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`, for the CLI), `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`
(+ `OPENAI_ORG_ID`, `OPENAI_BASE_URL`). The environment works too; a key in the file wins. `AH_LLM_PROVIDER`
overrides `active` for one process. `backends.make_backend()` returns an object with `ask_text(system, prompt)` and
`ask_image(png, question, system, schema)`; a failure raises `LLMError` naming the provider, account and the fix.
Secret values are never logged or shown (`describe()` reports `set` / `missing`). For `claude_cli` the token is
optional: `describe()` reports it as `set` / `not set (optional)` and adds `login` (`cli_login()`: whether the CLI's
login file `~/.claude/.credentials.json`, or `providers.claude_cli.credentials_file`, exists and its mtime; the file
is never opened); the UI header shows "CLI signed in (login <time>)" or, in red, "CLI NOT signed in".

## Choosing the model from the UI

The real page's header has an LLM selector (provider + model; presets in `configs/llm.yaml` `model_choices`, any
other id via "Other..."). `POST /api/llm` validates the choice (`agent.llm.choice.validate`), keeps it in
`<runs>/llm_choice.json` (re-applied when the UI restarts) and applies it as `AH_LLM_PROVIDER` / `AH_LLM_MODEL`:
`load_llm_settings` reads both, so every `make_backend()` caller (task-loop brain, image questions, perception
hypotheses) follows it, in the UI server and in every run it starts. Refused (409) while a run is going.
**Verify** (`POST /api/llm/verify`, `choice.verify`) makes one tiny call and shows the model that actually answered
(`claude_cli`: the CLI's `modelUsage`), in red when it is not the configured one. The repo default is pinned to
`claude-opus-5-5`: `model: null` meant "the CLI default", and a machine's `~/.claude/settings.json` made that Haiku.

