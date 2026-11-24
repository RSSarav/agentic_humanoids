# scripts/regression — baseline fixtures (129), offline regression check (100 a), time-scale study (059)

Freezes the SONIC tracking metrics of the 14 DreamControl baseline clips into a small fixture and checks fresh runs against
it; the same runner sweeps `slow_down_factor` for issue 059. Tracking code is used read-only (`SonicTracker.reset` +
`run_until_ref_done`, exactly as the `dc14` stage of `scripts/tracking/validate_tracking.py`).

| File | Purpose | Env |
|---|---|---|
| `baseline_lib.py` | pure numpy: clip sets, reference construction, pelvis-frame hand error, tolerance bands, fixture build/check, tables | any |
| `run_sonic_baseline.py` | Isaac runner; jobs `baseline14` (14 clips x seeds, +0.035 m), `negative` (no height fix), `timescale` (4 clips x factors); one JSON line per episode | sonic, GPU |
| `regression_cli.py` | CPU: `freeze` (write `tests/fixtures/baseline_14/metrics.json` + `<run>/diff.md`), `check` (fresh run vs fixture, exit 1 on failure), `timescale` (059 tables) | any |

Inputs: `runs/compat_investigation/experiment/motions/dc_full29.pkl` (the 14 clips as a SONIC motion library, the same file
the tracking `dc14` stage and the eval sim regression use). Outputs: `runs/regression/baseline_14/<run_id>/` (episodes.jsonl,
run_meta.json, diff.md, check.{json,md}, timescale_tables.md) and the fixture.

## How it works
1. Each episode: `reset(seed, reference=...)` spawns the robot on the clip's first frame (DR off, `use_encoder=g1`, one env,
   SONIC eval terminations on, our 058 guards on), then steps until the clip ends (+2 s hold) or a guard/termination fires.
2. Metrics per episode: `mpjpe_l` / `mpjpe_g` (tracking's definitions), right/left pelvis-frame hand error (T2), fall flag,
   minimum pelvis height.
3. Fixture band per clip: mean over 3 seeds +- max(3 mm, 2 sigma); the 14-clip mean has its own band; success must be 14/14.
4. `check` passes when every clip survives and lies inside its band and the mean lies inside the overall band.

## Run
```
# freeze (68 episodes, one Isaac launch, ~50 min)
scripts/remote/clifford/run_job.sh 2 logs/regression_baseline_freeze.log .envs/sonic/bin/python \
    scripts/regression/run_sonic_baseline.py --jobs baseline14,negative,timescale --seeds 0 1 2 \
    --out runs/regression/baseline_14/freeze_v1
.envs/sonic/bin/python scripts/regression/regression_cli.py freeze --run runs/regression/baseline_14/freeze_v1
.envs/sonic/bin/python scripts/regression/regression_cli.py timescale --run runs/regression/baseline_14/freeze_v1

# regression test (fresh run of 14 clips + the no_height_fix mutation; sim, slow)
scripts/remote/clifford/run_job.sh 2 logs/regression_pytest_offline.log .envs/sonic/bin/python -m pytest \
    tests/regression/test_offline_baseline.py -m sim -q

# CPU tests (library, fixture contract, safety doc vs code)
.envs/sonic/bin/python -m pytest tests/regression -m "not sim" -q \
    --doctest-modules scripts/regression/baseline_lib.py scripts/regression/run_sonic_baseline.py
```

Example `check` output: `check PASS (15 checks, 0 failed) -> runs/regression/baseline_14/pytest_fresh/check.json`.
