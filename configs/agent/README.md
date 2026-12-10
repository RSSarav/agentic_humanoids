# `configs/agent/`

Configuration files (YAML, validated by the owning module's pydantic models). Every tunable number lives in `configs/`; the owning module is named in each file's header comment.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `agent.yaml` | Agent module config (issues 072-076, 145). Loaded with load_config("agent/agent", model=AgentConfig). |
| `motions.yaml` | Clip catalogue the agent may name in play_motion's `motion` field (ticket 155): names (must equal list_example_clips()) and the descriptions the model sees. |
| `loop.yaml` | Closed agent tool loop (ticket M0f). Loaded with agent.loop_config.load_loop_config() into LoopConfig. |
| `example.yaml` | Sample config for group 'agent' (stub: modules define their own pydantic models and files). |
| `prompts/` | see `prompts/README.md` |
