# `scripts/agent/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `gen_golden.py` | Author the golden fixture set (issue 145): scenes + one JSON case per file. |
| `gen_tool_goldens.py` | Write the golden tool-spec JSON files (issue 072) under tests/data/agent_golden/golden_tools/. |
| `record_cassette.py` | Record the sha256-keyed cassette used by the provider-contract test (issue 073). |
| `run_demo.py` | Demo for milestone phase3_M3C: replay 10 golden instructions and write the decision/validation table. |
