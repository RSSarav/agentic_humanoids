# M0b place failures: diagnosis (December 9, 2026)

Read-only diagnosis of probe M0b (branch `wave1/m0b-cube-pick`, clifford). Three competing hypotheses were tested against the recorded run telemetry; an adjudicator re-checked the decisive data.


The probe scored 0/9 places, but that score hides three separate problems. The 9 failures split like this:
- **3 left-hand runs (L1):** the arm cannot reach the basket, so nothing is executed.
- **2 runs (L2_s1, L2_s2):** the pick had already failed, so there was nothing to place.
- **4 right-hand drops:** the cube was released and fell. Three of these four cubes ended at rest inside the basket. The detector still scored all four as failures.

### What I re-checked myself (read-only, clifford worktree at HEAD 8ada258)
1. **Release and final cube positions** (`place/telemetry.npz`, at the step where `attached` turns off). The `release_from_centre_mm` column is the FK *plan* (`execute.py:654-656`), not a measurement.

| run | planned offset | cube at release (x, y, z) | cube at rest | `final_obj_in_aabb` |
|---|---|---|---|---|
| L0_s0 | 0.1 mm | (0.4998, -0.3771, 0.8286) | (0.4056, -0.3134, 0.062) | true |
| L0_s1 | 1.3 mm | (0.298, -0.3628, 0.7313) | (0.4012, -0.3064, 0.042) | true |
| L0_s2 | 106.1 mm | (0.5472, -0.2437, 0.9249) | (0.277, -0.4092, 0.062) | true |
| L2_s0 | 104.6 mm | (0.2524, -0.2624, 0.7217) | (0.0192, -0.3503, 0.030), on the ground | false |

2. **Detector replay.** I ran the real `BasketDetector` class over the recorded telemetry.
   - With r = 0.05 (the value the run used), all 4 fail.
   - With r = 0.03, only L0_s1 flips to success (in basket 2.02 s, speed 0.0).
   - L0_s0, L0_s2 and L2_s0 have `in_basket_time_s` 0.0 with either radius. They fail at the release step itself.
3. **Right palm at release vs the planned `palm_target_w`:**
   - L0_s0: (0.495, -0.318, 0.895) vs (0.352, -0.354, 0.820), about 165 mm off.
   - L0_s1: about 76 mm. L0_s2: about 232 mm. L2_s0: about 84 mm.
   - The pelvis drifted 85.1, 60.1, 58.5 and 73.9 mm in xy between the start of the place segment and the release.
4. **Left hand.** L1_s0, s1 and s2 all end with `ERROR TARGET_UNREACHABLE {'reason': 'ik_place', 'tried': 9}`. The pelvis at the end of the pick is at y = 0.126, 0.097 and 0.099. The basket centre is at y = -0.42 (`orchestrator_pick.yaml:253`).

I did not re-check the 6 cm run (`t_sort_probe_v1`) myself. Those numbers come from the investigators.

### (1) What happens during a failed right-hand place, step by step (L0_s0)
1. **Plan.** The planner picks a release point over the basket centre, 0.6 m above the rim. The height is this high on purpose: the config comment says the right hand only reaches the basket side at z ≥ 0.8 m (`yaml:203-204`). The IK solves the arm exactly (`ik_err_mm` ≤ 0.35). The body is frozen at the pelvis pose measured before the move (`execute.py:613`).
2. **Move.** SONIC does not hold root position. During the 2.5 s move the pelvis slides 85 mm, and the arm and waist also lag their reference. At the release step the palm is 165 mm from its target, and the cube is at x = 0.4998, close to the basket wall at 0.51.
3. **Release.** The cube detaches with almost no sideways velocity (under 0.04 m/s, per H2). It falls 0.6 m and reaches the rim at about 3 m/s.
4. **Landing.** In L0_s0 it hits the rim, bounces inward and settles upright inside the basket. In L2_s0 the same kind of rim hit throws it out onto the ground. In L0_s2 the cube stayed on the fixed fingers for about 2-3 s (z 0.925 → 0.883, per H2) and only then fell in, after the detector's 2 s window had closed.
5. **Scoring.** The detector requires the cube centre to be inside the basket from the very first step after release (`basket.py:106-112`). On top of that, it shrinks the basket by r = 0.05 m. So x must stay ≤ 0.46, y ≤ -0.32 and z ≥ 0.059. L0_s0 starts at x = 0.4998, so it is marked failed at t = 0, even though it ends inside. L0_s1 is released inside the shrunk box. It then tips onto its side, which puts its centre at z = 0.042, below the 0.059 floor bound, so it is marked failed too.

### (2) Root causes, ranked
1. **The hand misses its target at release.** This is the main cause for the right hand.
   - The cube is 84-162 mm from the planned point at release, even when the plan was exactly the centre (L0_s0, L0_s1).
   - The miss comes from pelvis drift (59-85 mm) plus arm and waist tracking error (palm 76-232 mm off in world).
   - This error put 3 of 4 releases outside the detector box, and it caused the one real miss (L2_s0, released over the near wall).
   - Ruled out by the telemetry: velocity given to the cube at detach, a hand sweep after release, and collisions while carrying.
2. **The detector is too strict for this task.** As a result, 3 of 4 drops are false negatives.
   - (a) Release-time rule (`basket.py:106-112`): a cube that bounces or slides in after release never counts. This fails L0_s0 and L0_s2.
   - (b) Wrong size for a tall cube. `execute.py:597` and `:672` pass the largest half extent (0.05) as one "radius". The detector then shrinks x and y by 5 cm even though the cube is only 3 cm half-wide. Its floor bound (0.059) is also above the resting height of a cube lying on its side (0.042). This alone fails L0_s1.
3. **The left hand cannot reach the right-side basket.** This explains 3 of 9 failures.
   - Place keeps the hand that did the pick (`execute.py:606`) and does not move the body. The release point is 0.52-0.55 m to the right of the pelvis.
   - All 9 ordered points and all 36 search points fail, even with the relaxed 50 mm residual (`yaml:217`).
   - This is a reach limit. The code has no right-hand-only path: `left_hand.py` does not exist on either branch.
4. **Smaller issues.**
   - The 0.6 m drop makes rim bounces likely: that bounce caused L2_s0.
   - Fixed fingers can keep holding a "detached" cube (L0_s2).
   - The fallback release points sit right at the detector's edge: 30 mm and 4.5 mm of margin, against about 90 mm of execution error.
   - `release_from_centre_mm` reports the plan, which hid the real misses.

### (3) Concrete fixes
**Right-hand drop (in this order):**
- **Measure honestly, in the orchestrator.** In `execute.py` near line 656, add a measured metric next to the planned one: the cube position and palm error at the detach step.
- **Close the loop before releasing, in the orchestrator.**
  - After the move, re-read the pelvis and the held object (`sim.pelvis_pose()`, `sim.objects()`).
  - If the cube is not inside the opening with margin, re-solve `place_reference` from the measured pelvis and run a short correction move.
  - Detach only once the error is small.
  - New keys under `place:` in `configs/orchestrator_pick.yaml`, for example `release_gate_max_err_m: 0.03` and `max_release_corrections: 2`.
  - Also raise `opening_margin_m` (now 0.03) until it covers the error that remains after this loop.
- **Make the detector shape-aware and settle-based, in the sim module.**
  - Change `BasketDetector.__init__` (`basket.py:58-64`) to take per-axis half extents. Shrink x and y by the footprint half-width. Set the floor bound with the smallest half extent, so a cube at rest on any face passes.
  - Change the rule (`basket.py:102-112`) to: inside the true inner box, not attached, and speed < 0.05 m/s once the cube has settled. Allow the window to extend past 2 s until it settles. Keep "inside from release" only as a diagnostic.
  - New keys in `configs/sim/detectors.yaml`.
  - Caller side: `execute.py:672` and `runtime.py:160-170` pass `primitive_extents/2` instead of `r`.
  - Per CLAUDE.md rule 6, this goes in as a request in the sim module README, not as an edit from the orchestrator.
- **Lower the release later.** Lowering `release_heights_m` does not work yet, because the right hand cannot reach lower poses over the basket. It needs a re-stance step first (see the left-hand fix).

**Left-hand IK:**
- Add a re-stance step before place: step or turn so the basket is on the holding hand's side, reusing the closed-loop re-grounding from the pick approach. The pick orchestrator owns this.
- Cheaper interim option: make `t_sort_probe` put a basket on the side of the picking hand (scene and task config).
- In both cases, log the best IK residual for failed place points. Today a failed place records only `tried: 9`.

### (4) Cheap confirming experiments, with pass criteria stated in advance
- **A. CPU only, about 1 minute.** Replay a prototype detector (per-axis extents plus the settled rule) on the existing telemetry.
  - **Pass if:** tall10 L0_s0, L0_s1 and L0_s2 succeed and L2_s0 fails; v1 L2_s1 and L2_s2 succeed; the 083 ball runs give the same verdicts as before.
  - **If this passes:** the detector accounts for 3 of the 4 right-hand failures, and the true physical place rate is 3/9.
- **B. CPU only, plan-only.** Call `place_reference(side='left')` from the three recorded L1 pick-end pelvis poses, shifting the pelvis y by 0 to -0.4 m in 0.05 m steps.
  - **Pass if:** the residual is above 50 mm at a shift of 0, and below 20 mm at some shift of 0.35 m or less. That would show re-stance fixes the left hand.
- **C. GPU job, which you would launch.** Re-run tall10 L0/L2 with the release gate from (3).
  - **Pass if:** the measured cube xy is within 30 mm of the plan in at least 3 of 4 releases.
  - **If the error stays at 80 mm or more:** the limit is SONIC tracking, not planning.

### (5) What remains uncertain
- **Small sample.** Only 4 right-hand drops ran. The rankings rest on very little data.
- **Unknown whether the release gate can succeed.** I don't know if SONIC can hold the palm within 20-30 mm with a fixed-root reference. If it cannot, closed-loop correction may oscillate instead of converging.
- **You need to decide what "placed" means.** Does a tipped or upside-down cube count? Does a cube that bounces in count? The detector fix depends on your answer.
- **L0_s2 finger sticking.** This may be an artefact of the attachment grasp (fixed Dex3 fingers). I took the finger-contact story from H2's trace and did not verify it.
- **Joint-level tracking numbers** (q vs q_ref) were not used, because the joint order of q_ref in the telemetry was not verified.

### Verdict on the three investigators
- **H1 (detector):** right for 3 of the 4 drops.
- **H2 (the cube physically leaves the basket):** true only for L2_s0. Its other proposed mechanisms are refuted.
- **H3 (planning):** confirmed for the left hand. For the right hand it correctly found that execution error, not planning, dominates.
## Fix results (branch `wave2/place-fix`, December 9, 2026)

What was changed, by the fixes proposed above:

| proposal above | what the branch does | config |
|---|---|---|
| measure honestly | every place records the planned and the measured release (object and palm) at the detach step: `release_err_xy_mm`, `release_palm_err_mm`, `release_measured_from_centre_mm`, `release_clearance_above_rim_m`; `release_from_centre_mm` stays the plan | - |
| close the loop before releasing | `place.mode: closed_loop` (`orchestrator/pick/place_exec.py`): IK on the held object's centre to the lowest reachable release, measure, re-solve from the measured pelvis with the measured tracking error pre-compensated, at most 2 corrections, then release | `place.release_clearances_m`, `release_gate_max_err_m: 0.03`, `max_release_corrections: 2`, `correction_gain` |
| shape-aware, settle-based detector | `sim/detectors/container.py` `ContainerRestDetector`: oriented-box extents, any orientation, bounces allowed, at rest (< 0.05 m/s for 0.5 s) inside the inner walls within 5 s; reasons `inside` / `bounced_out` / `rim_resting` / `still_moving`; the strict BasketDetector is reported alongside | `configs/sim/detectors.yaml` `container` |
| left hand | not fixed: no re-stance step. The pick uses the hand on the basket's side unless the cube is > 5 cm across the body (a forced cross-body pick failed `ik_transit`) | `tasks.t_sort_probe.pick_hand`, `cross_body_max_m` |
| lower the release | the lowest reachable clearance is tried first; with the basket on the floor that is 0.42-0.62 m; a basket on a 0.5 m stand gives 2-71 mm | `scenes.basket_stand_m` |

Also changed (ticket): the attach rule is now honest (weld only with the cube centre inside a palm-frame region between
the thumb and the fingers, then a 0.3 s snap; attach distance and snap displacement in every row), the grasp puts the
PALM toward the cube (`side_palm`), and a kinematic hand-table clearance gate re-plans penetrating plans. A separate Isaac
probe showed that the hand and the table do collide in PhysX (max 0.8 mm into the table-top slab; the palm ended 173 mm
from its command vs 49 mm for the same motion in free space).

Re-run on the same 9 cells and seeds (6 x 6 x 10 cm cubes), measured on clifford:

| | pick | placed (cube at rest in the basket) | full | strict BasketDetector |
|---|---|---|---|---|
| before (`t_sort_probe_tall10`) | 7/9 | 0/9 by the strict detector (3/9 by final pose) | 0/9 | 0/9 |
| after (`t_sort_fix_v3`) | 9/9 | 6/9 | 6/9 | 3/9 |
| after, basket on a 0.5 m stand (`t_sort_fix_stand`, right-hand layouts) | 6/6 | 6/6 | 6/6 | 2/6 |
| after review fixes (`t_sort_fix_v4`: tighter palm region, 5 cm / 30 deg snap limit, hand turned onto the cube face) | 8/9 | 4/9 | 4/9 | 2/9 |
| after review fixes, basket on a 0.5 m stand (`t_sort_fix_stand_v2`, right-hand layouts) | 4/6 | 4/6 | 4/6 | 2/6 |

Per failure mode: the 3 failures are the 3 left-hand cells (L1), all `ik_place` in planning, the reach limit found above.
The right hand placed 6/6 (floor) and 6/6 (stand).

Against the pass criteria of experiment C above ("measured cube xy within 30 mm of the plan in at least 3 of 4
releases"): floor 6/6 within 30 mm (13.9-23.8 mm after 1-2 corrections; first attempt 43-91 mm), stand 4/6 (16.4-27.6
mm; 45.7 and 114.1 mm after the 2 allowed corrections). So the error before correction is SONIC tracking, as concluded
above, and one or two re-planned moves from the measured pelvis remove most of it at the high floor-basket release; near
the low stand release the correction did not always converge.

Like for like (final pose in the basket / strict 087): before 3/9 / 0/9, v3 6/9 / 3/9, v4 4/9 / 2/9. The 3 left-hand
cells cannot succeed under the current hand rule (no left-hand pose over the right-side basket), so 6/9 is the ceiling
in this scene. v4 lost two right-hand cells: L0 s0 (palm 185 mm forward / 239 mm above plan at release, correction had
no IK, released 0.644 m above the rim, bounced out) and L2 s2 (cube knocked over before the weld during a half-turned
approach). The v4 snap is 5.0-21.5 mm / 6.4-26.8 deg. The floor-basket release is still a drop (0.475-0.644 m above the
rim); "just above the rim" needs the basket raised. The release gate measures the cube with simulator ground truth.

Still open: a re-stance step for the left hand (or a basket on each side), the 3-colour sort scene (one basket today), and
the two v4 right-hand failures above. Details and per-cell numbers:
`src/agentic_humanoids/orchestrator/pick/README.md` ("Place fix").
