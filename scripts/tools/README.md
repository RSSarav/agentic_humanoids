# `scripts/tools/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `export_json_schemas.py` | Export JSON Schemas of the API models to schemas/json/*.json (contract artifacts, issue 007). |
| `gen_g1_constants.py` | Regenerate src/agentic_humanoids/schemas/g1_limits.py from the SONIC G1 MJCF (issue 008). |
| `gen_g1_kinematics.py` | Generate ``src/agentic_humanoids/adapter/g1_kinematics.py`` (issue 041). |
| `gen_g1_mass.py` | Generate ``src/agentic_humanoids/real/g1_mass.py`` (body masses for `real.balance`; same MJCF). |
| `rekey_bank.py` | M2: re-key a motion bank index to ``<skill>:<bundle>`` keys (``motiongen.cache.bank_rekey``; any env, no GPU). |
| `licence_census.py` | Licence census of the running Python environment (installed distribution metadata), grouped for triage (P4-licence; groups in `configs/licence_census.yaml`, results in `docs/release_review.md` §8). Run once per env with that env's interpreter. |
| `release_scan.py` | Pre-release scan of the git history: secrets, host names, absolute paths, `internal/` references, large blobs, commit/tag identities; prints the scanned refs with SHAs and the loaded/missing local term files, `--json` writes a log (P4-licence; rules in `configs/release_scan.yaml`, findings in `docs/release_review.md`). |
| `versions_manifest.py` | Write or check ``configs/versions.yaml``: env versions, upstream pins, checkpoint hashes (issue 002). |
