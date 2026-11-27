# scripts/dev: documentation checks

| script | issue | what it does |
|---|---|---|
| `check_readmes.py` | 114 | Documentation gate: README in every code/config directory, module READMEs cover purpose / environment / public interface / example / tests / configuration, every public function/class/method under `src/` and `services/` has a docstring (sample input/output share reported; `--require-examples` makes it gating), top-level README links every module README. Report `runs/docs/readme_audit.json`, exit 1 on a gap. Tests: `tests/unit/test_check_readmes.py`. |
| `check_arch_paths.py` | 115, 122 | Checks Markdown docs against the repository; by default the architecture write-up and the methods draft, which are not part of the published repository (details below). |

`check_arch_paths.py` runs these checks:

- **Paths.** Every repo path in the docs and diagrams exists. `runs/` paths are checked only with `--check-runs`,
  because they are host-local.
- **Mermaid blocks.** Each block is non-empty, declares a known diagram type, and has balanced brackets.
- **Embedded diagrams.** Each embedded diagram equals its `diagrams/*.mmd` source. `--sync` copies the sources into the
  README.
- **API-3 state diagram.** It has exactly the edges of `TRANSITIONS` in
  `src/agentic_humanoids/orchestrator/state_machine.py`.
- **API examples.** The JSON examples validate against the 007 pydantic models. This is skipped when pydantic cannot be
  imported.
- **Methods-draft claim rules.** DreamVLA sentences are limited to the allowed set, and the contribution section has no
  unhedged outcome verbs.

```bash
.envs/sonic/bin/python scripts/dev/check_arch_paths.py            # all checks; prints one summary line, exit 1 on problems
python3 scripts/dev/check_arch_paths.py --sync                    # after editing a diagrams/*.mmd source
.envs/sonic/bin/python scripts/dev/check_arch_paths.py --check-runs   # also require the cited run artifacts (this host)
# tests (CPU):
.envs/sonic/bin/python -m pytest -p no:cacheprovider tests/unit/test_check_arch_paths.py --doctest-modules scripts/dev/check_arch_paths.py -q
```

Example output:

```
docs 2 | paths 126 ok 0 missing (runs/ skipped 8) | mermaid 8 | includes 8 | state edges 23 | schemas 5 | PROBLEMS 0
```
