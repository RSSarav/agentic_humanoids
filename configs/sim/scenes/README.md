# `configs/sim/scenes/`

Configuration files (YAML, validated by the owning module's pydantic models). Every tunable number lives in `configs/`; the owning module is named in each file's header comment.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `ball_basket.yaml` | Ball-and-basket scene (issue 066), ball-on-a-table first (user decision). Env-local world frame, metres. |
| `kick.yaml` | Kick scene (issue 067.1). One dynamic ball placed from the reference RIGHT-FOOT forward kinematics at the kick frame |
| `sit.yaml` | Sit scene (issue 067.2). A static box chair whose seat top is `clearance_m` below the reference pelvis lowest point. |
| `tabletop.yaml` | Tabletop manipulation scene (issue 065). Env-local world frame: robot spawns at the origin facing +x, z-up, metres. |
| `sort_bins.yaml` | Sort-bins scene draft (plan M0a): where three coloured buckets can stand so that the robot places a held cube into each from the standing pick stance (owner: `orchestrator.pick.sort_reach`; the 6 MVP layouts in `layouts.candidates`). |
| `punch.yaml` | Punch scene (issue 160). One pad (box) placed from the reference RIGHT-WRIST path of the punch motion. |
