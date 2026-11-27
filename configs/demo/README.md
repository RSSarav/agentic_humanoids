# `configs/demo/`

Configuration files (YAML, validated by the owning module's pydantic models). Every tunable number lives in `configs/`; the owning module is named in each file's header comment.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `camera_f420.yaml` | Demo-only torso-camera overlay for the presentation clips. Dotted overrides of configs/perception.yaml, applied by |
| `clip_v2.yaml` | Demo clip v2 layout and timing (scripts/demo_e2e/build_stage_clip_v2.py). Presentation only; no pipeline code reads it. |
