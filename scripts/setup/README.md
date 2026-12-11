# `scripts/setup/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `check_doc_paths.py` | Check that every repo path a Markdown guide mentions exists (issues 013/116; launches nothing). |
| `check_setup.sh` | Clean-setup check (issue 013): verifies an existing setup end to end WITHOUT installing, downloading or |
| `fetch_inspire_hand.sh` | Download Unitree's G1 + Inspire RH56DFTP URDF and the 60 Inspire hand meshes at a pinned unitree_ros commit into assets/inspire_hand/<commit>/ (sha256-checked; tracking `hand_model: inspire`). |
