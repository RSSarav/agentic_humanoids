# `configs/eval/`

Configuration files (YAML, validated by the owning module's pydantic models). Every tunable number lives in `configs/`; the owning module is named in each file's header comment.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `example.yaml` | Sample config for group 'eval' (stub: modules define their own pydantic models and files). |
| `results_doc.yaml` | Results write-up: which analysis outputs are copied into the tracked snapshot (data_root), and which template renders |
