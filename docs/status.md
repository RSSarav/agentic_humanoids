# Work status (live)

Updated at every milestone. Plan: [plan_generalist_mvp.md](plan_generalist_mvp.md). Check cluster jobs yourself at any
time with `scripts/cluster/ah_remote.sh jobs` (bluesclues) and `AH_CLUSTER=clifford scripts/cluster/ah_remote.sh jobs`:
every job on every branch, its exit code (or `running`) and its last result line. Each ticket runs on its own branch
`wave1/<ticket>` (GitHub) and its own cluster worktree.

**Last update:** 2026-12-09 (wave 1 merged into main; wave 2 started). Videos: `scripts/cluster/ah_remote.sh media` (and with `AH_CLUSTER=clifford`) copies every video into `outputs/<cluster>/<branch>/runs/`.

## Wave 3 (in progress): everything except the real robot

User request (2026-12-09): do every remaining item except hardware (section F of the remaining list). Two workflows, because the
sort work builds on the place fix that is still finishing.

**Wave 3a (running):** each ticket is built on its own branch, reviewed by an independent agent, fixed, then merged.

| Lane | Tickets (in order) | What |
|---|---|---|
| Generalist motion | M1 → M2 → (M3, M12, P2 in parallel) | skills as config data with exact parity; one retargeter + generator interface; free-text motion end to end with a prompt-fidelity check; Kimodo generator; per-cell API-1 table |
| UI | M7 → M8 | event stream of everything the agent does; web app (Isaac video + agent chat timeline + detectors + "why?") with replay |
| Leftovers | A-fixes | true close-up camera, banner clipping, absolute wrist angle for the agent, wrist-pitch cause, flaky/order-dependent tests, gripper README lines |
| Release | P4-licence | licence and weights review, secrets/host-name scan (nothing is published) |

**Wave 3b (starts when the place fix merges):** M4 executor registry + WorldState → M5 three-bucket sort scene and scripted sort →
agent semantics → M6 live Claude sort in Isaac → M11 benchmark; M9 live UI; M14 new skills as data; P1 camera-only perception and VLM
input; M10 walking if needed; paper draft.

## Wave 2 (in progress): videos, wrist, honest place

Wave 1 is merged into `main` (all six branches). Wave 2 runs as one workflow; each ticket is built on its own branch,
GPU-validated on clifford (Isaac RTX cameras only work there), reviewed by an independent agent, then merged.

| Ticket | Kind | What | State |
|---|---|---|---|
| `wave2/isaac-video` | feature | Every Isaac run records the Isaac RTX camera (world + table close-up + side-by-side), >= 1280x720, >= 25 fps, overlay with sim time, skill and "ATTACHED (sim weld)". MuJoCo replays stay for debugging only and are stamped "KINEMATIC REPLAY" | building |
| `wave2/rotate-wrist` | feature | `rotate_wrist(side, axis, angle_deg)`: a mechanical skill (minimum-jerk on one wrist joint from the measured pose, joint limits, tracked by SONIC); no diffusion or training. The agent can call it, including while holding a cube | building |
| `wave2/place-fix` | feature | Honest grasp (attach only with the cube between the fingers, snapped into the palm), table-collision check measured and the clearance gate on, release just above the rim, closed-loop release, "placed = comes to rest inside the bucket" detector, hand on the bucket's side; re-run M0b grid | waits for the camera merge |

## Wave 1: probes (investigations) and the first feature

| Ticket | Kind | Question | State | Numbers so far (measured) |
|---|---|---|---|---|
| M0 learning map | docs | Where to read first, stage by stage | **done, reviewed** (no blockers) | n/a |
| M0f agent tool loop | **feature** (CPU) | Can Claude's tool loop sort 3 cubes on a fake world, with retries and a budget? | **done, reviewed** (no blockers) | `m0f_agent_tests_3`: 428 passed |
| M0e free-text motion | probe | Do text-only OmniControl motions survive SONIC? | **done, reviewed** (5 minor notes): **GO** | 36/40 tracked runs without a fall (90 %, gate 70 %); prompt fidelity not measured |
| M0a bucket reach | probe | Can 3 buckets be reached from one stance? | **done, reviewed, merged** | **Decision A:** 6 layouts with 3/3 buckets reachable, still 3/3 from every stance in the ±5 cm (x) × ±5 cm (y) × ±5° (yaw) box (`m0a_reach_v7_confirm`). The review had found the first pass only tested y |
| M0c world camera | probe | Headless third-person Isaac camera, and its cost? | **done, reviewed, merged** (clifford) | Works (Isaac RTX, clifford only). Paired re-measure (v4, 3 rounds): capture every 10 steps gated costs median 5.6 %, every 5 gated 8.2 % (6-18 %), every 5 ungated 28.7 %. The earlier "almost no cost" reading was a run-order artefact. Each captured frame costs 25-40 ms |
| M0b cube pick + place | probe | Does today's pick → place work on cubes? | **done, reviewed, merged** | 6 cm cubes: pick 4/9, place 1/9, full 1/9. 10 cm tall cubes: pick **7/9**, place **0/9**. Place failures: right hand `place:drop` 4 (released over the opening, 0.1-106 mm from centre, cube not detected inside), left hand `place:ik` 3 (no arm solution). Pick failures: 1 drift, 1 IK |

## Place-failure diagnosis (done): [investigations/m0b_place_diagnosis.md](investigations/m0b_place_diagnosis.md)

Of the 9 failed places: 3 never placed (left hand cannot reach the right-side basket: IK, all 45 release points), 2 had
no cube (the pick had failed), 4 were right-hand drops, and **3 of those 4 cubes ended at rest inside the basket** but
were scored as failures. Root causes, ranked: (1) at release the palm is 76-232 mm from its planned point, because the
pelvis drifts 59-85 mm during the 2.5 s carry (SONIC does not hold root position) plus arm tracking error;
(2) the basket detector is too strict for cubes: it needs the cube inside from the first step after release and shrinks
the basket by a 5 cm "radius" (largest half extent) while the cube is 3 cm half-wide; (3) the left hand has no reach to a
basket on the right. Fixes: measure the release, close the loop before releasing (re-measure pelvis and cube, re-solve,
correct, then detach), shape-aware settle-based detector, and re-stance so the basket is on the holding hand's side.

## What the numbers mean so far

- The UI can show a real Isaac third-person camera (on driver 570 nodes); it costs about 6-8 % of sim speed at 5-10 fps capture, and more at the 25 fps wave 2 targets (being measured).
- Picking cubes works when they are tall enough (10 cm: 7/9). **Placing is the weak link (0/9):** the left hand has no IK solution for the place, and right-hand releases land over the opening yet the cube is not counted inside (it falls out, bounces, or the detector bound is wrong). This must be fixed before the sort can work: first ticket of wave 2.
- `free_motion` passes the survival gate; we still need a check that a motion matches its prompt.

## Next

Wave 2 (features: the skill-as-data refactor, executor registry, sort scene, UI) starts after wave 1 merges into main.
