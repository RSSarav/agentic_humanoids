# Work status (live)

Updated at every milestone. Plan: [plan_generalist_mvp.md](plan_generalist_mvp.md). Check cluster jobs yourself at any
time with `scripts/cluster/ah_remote.sh jobs` (bluesclues) and `AH_CLUSTER=clifford scripts/cluster/ah_remote.sh jobs`:
every job on every branch, its exit code (or `running`) and its last result line. Each ticket runs on its own branch
`wave1/<ticket>` (GitHub) and its own cluster worktree.

**Last update:** 2026-12-09 09:25 UTC.

## Wave 1: probes (investigations) and the first feature

| Ticket | Kind | Question | State | Numbers so far (measured) |
|---|---|---|---|---|
| M0 learning map | docs | Where to read first, stage by stage | **done, reviewed** (no blockers) | n/a |
| M0f agent tool loop | **feature** (CPU) | Can Claude's tool loop sort 3 cubes on a fake world, with retries and a budget? | **done, reviewed** (no blockers) | `m0f_agent_tests_3`: 428 passed |
| M0e free-text motion | probe | Do text-only OmniControl motions survive SONIC? | **done, reviewed** (5 minor notes): **GO** | 36/40 tracked runs without a fall (90 %, gate 70 %); prompt fidelity not measured |
| M0a bucket reach | probe | Can 3 buckets be reached from one stance? | **re-running** after review (branch `wave1/m0a-reach-map-r2`) | first pass: decision A, 6 layouts reachable, robust to ±0.05 m stance error, not to ±0.10 m |
| M0c world camera | probe | Headless third-person Isaac camera, and its cost? | **measured, writing up** (clifford) | camera off 11.5-12.0 steps/s; every 10 steps gated 11.9-12.4; every 5 not gated 8.5-8.8. Real-time factor about 0.24. Video: `outputs/clifford/m0c/isaac_world_camera.mp4` |
| M0b cube pick + place | probe | Does today's pick → place work on cubes? | **running**, investigating place failures (clifford) | 6 cm cubes: pick 4/9, place 1/9, full 1/9. 10 cm tall cubes (7 of 9 done): pick 7/7, **place 0/7**. Left-hand layout ends in ERROR |

## What the numbers mean so far

- The UI can show a real Isaac third-person camera (on driver 570 nodes) at almost no cost at 1 frame per 10 steps.
- Picking cubes works when they are tall enough (10 cm); **placing is the weak link** and is being diagnosed in M0b.
- `free_motion` passes the survival gate; we still need a check that a motion matches its prompt.

## Next

Wave 2 (features: the skill-as-data refactor, executor registry, sort scene, UI) starts after wave 1 merges into main.
