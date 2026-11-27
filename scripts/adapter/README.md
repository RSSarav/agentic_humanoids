# `scripts/adapter/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `export_clips.py` | Export CanonicalMotion ``.npz`` files to one SONIC motion-lib PKL (issue 132). |
| `fk_equivalence.py` | FK equivalence (issue 041): DC 27-DoF URDF FK (yourdfpy) vs the adapter's numpy G1-29 FK on DC motions. |
| `make_phase1_M2B_clip.py` | Phase-1 / M2B demo clip (sonic env, MuJoCo EGL, headless): the adapter at work on one DreamControl Button_Press motion. |
| `run_adapter_report.py` | Phase-1 / M2B adapter measurements (trajgen env). Writes ``runs/adapter/report/metrics.json``. |
| `run_shipped_import.py` | Bulk import of the SHIPPED DreamControl references (tickets 134 / 044 acceptance), trajgen env, CPU only. |
| `sonic_loader_check.py` | SONIC-side checks of the adapter (sonic env, CPU only, headless): exports 4 imported clips and reads them with |
| `validate_shipped.py` | Run the 043 validator over shipped / regenerated DreamControl folders (issue 043, evidence for the spec table). |
| `write_results_md.py` | Render ``internal/results/phase1_M2B_adapter.md`` and ``phase1_M2B_completed.md`` from the measured JSONs. |
