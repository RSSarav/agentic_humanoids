# Post hoc experiments (outside the pre-registration)

An experiment here was designed **after** pre-registered results were seen. It is exploratory: hypothesis `none`, no verdict
rule, descriptive statistics only. It is never pooled with a pre-registered experiment and never used to revise a
pre-registered hypothesis. Every analysis output carries the label from `registry.yaml`: `verdict.json` gets
`post_hoc = {label, after, reason, files_hash}`, and `report.md` gets a POST HOC banner and the heading
"Verdict (post hoc: no pre-registered rule)".

## Why these files are outside the protocol bundle

* `protocol_v1.yaml` allows amendments only before the first result (`stopping_rules.amendments_only_before_first_result`).
* An amendment changes the bundle hash (`eval.protocol.bundle_hash`). Every E1-E4 / ABL plan and run manifest records that
  hash, and `sweep run --reuse-from` copies a run only when its `protocol_hash` matches. A new hash would therefore refuse to
  reuse the very runs a post hoc experiment pairs with.
* `eval.protocol.protocol_files` never reads `experiments/post_hoc/`. The bundle hash, the pre-registered plans and the
  pre-registered analyses stay as they are. The post hoc files are hashed on their own (`eval.post_hoc.post_hoc_files_hash`).

Runs of a post hoc experiment still record the protocol bundle hash, because they use its grid, seeds, DR conditions, fixed
settings, statistics, exclusion and stopping rules. That shared hash is also what lets them reuse pre-registered runs.

Wiring: `eval.protocol.load_experiment_cfg` falls back to `registry.yaml` for an id that `protocol_v1.yaml` does not list.
`eval.arms.load_arms()` also reads the registry's `arms_dirs`, and an arm id defined twice is refused.

## Arms

One YAML per arm in `arms/`, validated by `agentic_humanoids.eval.arms.ArmConfig`. A unit test parses this table and checks it
against the YAML files.

| arm | condition | hypothesis | execution | pose source | IK post-pass | target source | motion | requires |
|---|---|---|---|---|---|---|---|---|
| Bw | C3 | - (post hoc) | closed loop (re-ground) on arm A's walk-up request (`press_button`) | gt (simulator) | on | gt | fresh: A's stored `press_button` set | 060.2, 139, 140, 130 |
| BSw | C3+S2 | - (post hoc) | Bw + online arm servo (S2), the API-2 default | gt (simulator) | on | gt | fresh: A's stored `press_button` set | 060.2, 139, 140, 130 |

Bw differs from A only in the loop (`execution_mode`, `pose_source`, condition) and from B only in the request (`skill_id`,
`variant`). BSw relates to A and BS in the same way.

## E1W (issue 146): re-grounding after a walk-up

In E1 only the open-loop arm A walks up. Its button sits `walkup_extra_m` = 1.15 m further ahead, SONIC covers a median
0.56 m of that walk, and A presses about 0.6 m short. B and BS press in place at the standoff. E1W runs Bw and BSw on E1's
14 right-hand cells x 5 seeds at DR on, E1's headline condition (profile `m4hr` mapped to `reachable_right`): 140 new runs.
A, B and BS (210 runs) are copied from `runs/E1_m4r5`, not re-run. Every Bw / BSw run uses the run id, sim seed, spawn
perturbation, button position and stored candidate set of A's run on the same (cell, generation seed).

| pair (baseline, treatment) | what the difference measures |
|---|---|
| A, Bw | closed vs open loop for the same walk-up request |
| A, BSw | the same, with the arm servo |
| B, Bw | walking up vs standing in place, both C3 (the stored clip and the reach lead-in also differ) |
| BS, BSw | the same for C3+S2 |
| Bw, BSw | the arm servo after a walk-up |

Caveats:

* API-2's closed-loop walk-up is not "A's walk, then re-ground". Only the first walk command equals A's. After it, API-2
  measures the pelvis and walks again (up to `approach.max_iterations`, gain-corrected), may take corrective steps, and uses
  the whole-body reach lead-in. Bw - A is therefore closed vs open loop for the whole approach and reach.
* The stored `press_button` set was generated for the nominal standoff stance. Bw / BSw re-ground it at the measured stance
  (`cand_request_offset_mm` reports the distance), so IK or contact-gate rejections can rise. These are results, not exclusions.
* The copied runs ran in other worker processes. Runs are not bitwise reproducible across processes, so pairing means the same
  request and seeds, not the same numbers.
* 70 pairs per comparison, DR on only, 5 comparisons: descriptive (bootstrap 95 % CIs), no multiplicity correction, no claim.
* Profile names are reused: in E1W, `m4hr` means E1's 14 `reachable_right` cells; in E2 / E4 / ABL it means 10 `smoke_right`
  cells.
* Run E1W on E1's code. E1 ran from code snapshot `m4_908ee7322708`; `scripts/eval/derive_snapshot.sh` builds that snapshot
  plus only the E1W files, so the new arms do not pick up later API-2 changes. Include
  `src/agentic_humanoids/eval/candidate_cache.py` (and its test `tests/unit/test_eval_candidate_provenance.py`) in that
  list: its only change since E1 is that `CachedApi1Client.select` resets `last_info`, so a run that stops before asking
  API-1 records no candidate set instead of the previous run's (provenance only, no behaviour change). Then run
  `"$SNAP"/scripts/eval/run_m4_benchmarks.sh --variant right --seeds 5 --gpus <ids> E1W` (stage `E1W`: sweep with
  `--reuse-from runs/E1_m4r5 --reuse-required A,B,BS`, then the analysis into `runs/E1W_m4hr/_analysis/`).
