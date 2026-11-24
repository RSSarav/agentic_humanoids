# baseline_14 fixture (issue 129; consumed by issue 100 part a)

`metrics.json` holds **metrics only** (no motions, no telemetry): SONIC tracking of the 14 DreamControl baseline clips
(`dc_Pick_{10,13,14,17}_n`, `dc_Button_Press_{0,10,11,12}_n`, `dc_Kick_{0,11,13,14}_n`, `dc_Sit_0_n`, `dc_Ground_Pick_0_n`)
with the +0.035 m ground fix, 3 seeds, DR off, `use_encoder=g1`, one env, SONIC eval terminations and the 058 guards on.

- **Produced by:** `scripts/regression/run_sonic_baseline.py --jobs baseline14,negative,timescale --seeds 0 1 2 --out
  runs/regression/baseline_14/freeze_v1` (GPU 2 via `run_job.sh`), then `scripts/regression/regression_cli.py freeze`.
  Input `runs/compat_investigation/experiment/motions/dc_full29.pkl`; its SHA-256 and a hash of the tracking source and
  config at run time are in `metrics.json["provenance"]`.
- **Tolerance:** per clip, mean over seeds +- max(3 mm, 2 sigma); the 14-clip mean has its own band; every clip must
  survive. Seeds gave bitwise-identical mpjpe_l (sigma = 0: deterministic physics, and with DR and observation noise off
  the seed changes nothing), so every band is the 3 mm floor.
- **Result:** 42/42 episodes survive, 0 guard trips; mean mpjpe_l 21.226 mm (investigation R2 F29: 21.6 mm, one seed,
  SONIC's own eval). Per-motion diff: `runs/regression/baseline_14/freeze_v1/diff.md`; the largest difference is
  Button_Press_10 (-3.12 mm), so no clip passes the 5 mm explain-threshold. Same per-clip numbers as the tracking `dc14`
  stage (`runs/tracking/validation/dc14.json`, mean 21.23 mm).
- **Negative control (`no_height_fix`, ground_fix_m = 0):** 14/14 fall (SONIC termination at 0.78-1.20 s); the check fails
  on all 15 rows. Note: 4 of the 14 clips (Pick_17, Kick_0, Sit_0, Ground_Pick_0) keep a pre-fall mpjpe_l inside their band,
  so the hard success check, not mpjpe_l alone, is what catches this mutation.
- **Differences from the 129 spec:** clips are taken from the investigation's SONIC PKL with the tracker's +0.035 m fix
  (the same arrays as the tracking `dc14` stage), not re-converted through the adapter's CanonicalMotion path; metrics come
  from our runtime's telemetry (`tracking.mpjpe_l`, same definition as SONIC's `mpjpe_l`), not from `eval_agent_trl`.

Re-check a fresh run: `tests/regression/test_offline_baseline.py` (markers sim, gpu, slow). Re-freeze only after an
intended change, and say why in this file.
