# `configs/perception/`

Configuration files (YAML, validated by the owning module's pydantic models). Every tunable number lives in `configs/`; the owning module is named in each file's header comment.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `example.yaml` | Sample config for group 'perception' (stub: modules define their own pydantic models and files). |
| `hsv_ransac.yaml` | Opt-in perception backend 'hsv_ransac' (src/agentic_humanoids/perception/interop/hsv_ransac.py): the adapted |
| `interop.yaml` | Teammate perception-API interop (src/agentic_humanoids/perception/interop/; results: |
| `steps.yaml` | Perception step images (src/agentic_humanoids/perception/steps.py): what a backend did on one frame, saved as images + |
