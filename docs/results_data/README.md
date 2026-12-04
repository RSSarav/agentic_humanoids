# Results data

A snapshot of the benchmark analysis outputs, kept in the repository because `runs/` is not. The "Pre-registered
benchmark" section of [`../results.md`](../results.md) is rendered from [`benchmark.md.in`](benchmark.md.in), whose numbers
are all placeholders that point into these files.

- `<experiment>/`: `verdict.json`, `analysis.json`, `success_definitions.csv`, `failure_modes.csv` and per DR condition
  `dr_<on|off>/summary.csv` and `paired.csv` (E2 adds `selection_summary.csv`, E4 `monotonicity.csv`).
- `failures/`, `failures_E1W/`: pooled failure-mode report; `timing/`, `timing_E1W/`: execution-time report.
- `155/`: `play_motion` over the 13 SONIC example clips (`scripts/orchestrator/run_play_motion.py`): per DR condition
  `dr_<on|off>/rows.jsonl`, `summary.json`, `summary.md`, and the clip `phase2_M155_completed.mp4`. Not in the manifest.
- `e2e_demo/`: typed instructions through API-3 in Isaac (`scripts/orchestrator/run_nl_demo.py`): `rows.jsonl`,
  `summary.json`, `summary.md`, and the video `e2e_skills_demo.mp4` (re-encoded to 480 px). Not in the manifest.
- `e2e_live/`: the same instructions with the live Claude agent and live API-1 generation
  (`scripts/orchestrator/run_full_pipeline.sh`): `rows.jsonl`, `summary.json`, `summary.md`, and the video
  `full_pipeline_claude.mp4` (re-encoded to 480 px). Not in the manifest.
- `MANIFEST.json`: sha16, size and source path of every file.

```bash
.envs/sonic/bin/python scripts/eval/results_doc.py snapshot   # refresh from runs/ (after re-running the analyses)
.envs/sonic/bin/python scripts/eval/results_doc.py render     # re-render the section of docs/results.md
.envs/sonic/bin/python scripts/dev/trace_numbers.py           # check: every number traces to a file here
```
