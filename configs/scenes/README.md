# `configs/scenes/`

Configuration files (YAML, validated by the owning module's pydantic models). Every tunable number lives in `configs/`; the owning module is named in each file's header comment.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `button.yaml` | Parameterized elevator-button wall scene (issues 055 + 064 + 085). |
| `example.yaml` | Sample config for group 'scenes' (stub: modules define their own pydantic models and files). |
