# `scripts/render/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `export_dc_motion.py` | Export a DreamControl TrajGen ``*_n.pkl`` to a pure-numpy ``.npz`` (run in the TRAJGEN env). |
| `make_phase0_M1.py` | Phase0/M1 demo (SONIC env): side-by-side kinematic replay of |
| `make_phase0_M1_compare.py` | Convert a compat-investigation traj.npz (one motion) to the telemetry.npz layout, then render_telemetry |
| `run_phase0_M1.sh` | Re-run the phase0/M1 demo clip (render module): DreamControl Button_Press vs pretrained-SONIC tracking. |
