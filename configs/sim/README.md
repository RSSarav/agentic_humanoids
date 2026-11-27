# `configs/sim/`

Configuration files (YAML, validated by the owning module's pydantic models). Every tunable number lives in `configs/`; the owning module is named in each file's header comment.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `button_tiers.yaml` | Button tiers + press command + penetration x stiffness sweep grid (user decision, HANDOFF_STATE section 3). |
| `detectors.yaml` | Task success detectors computed from simulator state (issues 086, 087, 067.1, 067.2). All are echoed into results. |
| `dex3_link_hulls.npz` | (no header) |
| `example.yaml` | Sample config for group 'sim' (stub: modules define their own pydantic models and files). |
| `grasp.yaml` | Attachment grasp (issue 141, ADR-08). SONIC's G1 asset has FIXED Dex3 fingers, so picking welds the object to the palm. |
| `hand_collision_vertices.npz` | (no header) |
| `m3a_smoke.yaml` | M3A scene smoke runs (issues 065, 066, 067.1, 067.2, 141, 086, 087 + button tiers). One Isaac launch per run. |
| `scenes/` | see `scenes/README.md` |
