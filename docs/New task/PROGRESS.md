# Progress: gap experiments (branch `gaps-overnight`)

Newest first. Status values: running, built (awaiting approval), blocked. Nothing here is accepted until the user approves it.

## 153 / 148 — retarget robustness (R153) and SMPL-encoder (E6) studies — running

- **Started:** input build (dc14 stage, then g2a stage) followed by the DR-on study workers, one GPU job on GPU 8:
  `scripts/remote/clifford/run_job.sh 8 logs/r153_chain_on.log bash -c '<build dc14>; <build g2a> || echo G2A_INPUTS_FAILED; scripts/tracking/run_retarget_studies.sh on'`.
  The study runner covers R27 vs R29 (153), the SMPL encoder T2 (148/E6) and the joint-noise sweep.
- **Prerequisite rebuilt on this host:** `runs/ik/reachable_set.json` (clifford's copy is not here).
  `.envs/trajgen/bin/python scripts/motiongen_ik/reachable_set_report.py` reproduces clifford's set:
  standoff 0.30 m → 19 reachable cells (0.25 m: 25, 0.35 m: 11, 0.40 m: 0).
- **Fix (motiongen/ik script):** `scripts/motiongen_ik/reachable_set_report.py` crashed when drawing the plot without
  `--g2a` (formatted a `None` threshold). The second legend label now falls back to "reachable".
- **Known risk:** the g2a stage needs the stored G2A references (`runs/ik/g2a_generated/`), which are not on this host.
  If it fails, the log shows `G2A_INPUTS_FAILED` and the study runs on the 14 DreamControl clips only; next round
  decides whether to regenerate G2A references (generation is ~1-2 min per request).
- **Next round:** check `logs/r153_chain_on.log` (`[run_job] EXIT_CODE=`), then launch the DR-off condition on GPU 9
  (`scripts/tracking/run_retarget_studies.sh off`) if GPU 9 is idle and no rl_tacmap process exists, then summarise with
  `scripts/eval/retarget_study_subsets.py`.

## Questions for the user
- (none yet)
