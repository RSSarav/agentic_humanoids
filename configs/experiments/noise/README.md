# `configs/experiments/noise/`

Configuration files (YAML, validated by the owning module's pydantic models). Every tunable number lives in `configs/`; the owning module is named in each file's header comment.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `depth_image.yaml` | Depth-image noise (issue 095), exercised only when perception (070/018.x) consumes it. |
| `extrinsics.yaml` | Camera-extrinsic noise (issue 095), exercised only when perception (070/018.x) consumes it. |
| `target_iso.yaml` | Noise spec for E4 (issue 095). Loaded by agentic_humanoids.eval.noise.NoiseSpec. sigma comes from the run's sigma_cm factor. |
