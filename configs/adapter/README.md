# `configs/adapter/`

Configuration files (YAML, validated by the owning module's pydantic models). Every tunable number lives in `configs/`; the owning module is named in each file's header comment.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `adapter.yaml` | Adapter (DreamControl -> CanonicalMotion -> SONIC) tunables. Read by agentic_humanoids.adapter.config. |
| `native29.yaml` | Native free-waist 29-DOF retarget (issue 153, eval arm R29). Read by agentic_humanoids.adapter.native29. |
| `smpl_converter.yaml` | SMPL converter (issue 148, E6): DreamControl / HumanML3D human joints -> the SMPL inputs of SONIC's SMPL encoder (mode 2). |
