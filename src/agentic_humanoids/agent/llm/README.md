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
