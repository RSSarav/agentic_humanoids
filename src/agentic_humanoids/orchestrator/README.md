# orchestrator: closed-loop re-grounding, API-2 `execute_skill`, API-3 `execute_instruction`

Issues: 139 (closed-loop re-grounding), 152 (drift warp), 140 (approach), 060.2 (API-2), 077 (CLI), 078 (state machine),
079 (retry policy), 080 (run reporting), 081 (NL button press, API-3). Env: **sonic** (`.envs/sonic`, py3.11); the
simulator part needs one GPU; everything else (planning, IK, fakes, state machine, tests) is CPU/numpy.

## Why it exists
SONIC (mode 0) reads no root position, so an open-loop reference drifts in the world: the first open-loop sim pressed
**1 of 6** buttons, and every miss was root drift (world hand error 55-694 mm vs 12-37 mm pelvis-relative).
The orchestrator closes the loop *outside* SONIC: it measures where the robot actually is and re-plans the reach there.

## How it works (one `press_button` request)
1. **Validate + resolve** (`execute_skill.validate_request`, `resolve_target`): registry alias -> skill id; target frame
   (`world` | `robot_base` | `pelvis`) -> world button face; press direction = `-approach_normal` (else the robot heading).
2. **Pressing hand + workspace (037)**: the hand is chosen once per request (`left_hand.press_hand`,
   `provenance.extra.press_hand`; pre-freeze round): with `press.allow_left_mirror` (default **true**) a button on the
   robot's left is pressed with the **left** hand: stand skill = the contact point's y in the request pelvis frame
   > `press.left_min_y_m` (0); walk-up skill = the button's lateral offset from the robot in the wall-facing frame
   > `approach.left_min_lateral_m` (0.10 m; nearer the centre line the right-hand standoff is kept: the forward walk
   clips drift left). Every reach source is right-handed, so a left-hand clip is the source's clip for the mirrored
   target `(x, -y, z)`, mirrored back (`left_hand.MirroredSource` around bank / API-1 / IK sources:
   `motiongen.ik.mirror.mirror_motion` swaps left/right joints, negates roll/yaw joints and the root's y / yaw; phases,
   contact frame and fps unchanged; the label keeps its `bank:` / `api1:` / `ik:` prefix, `provenance.left_mirror`
   records it); the plan then runs the same press-frame search, left-arm IK, stroke, clearance and gate. The walk-up
   approach aims for the mirrored standoff `(0.45, +0.20)` and reach box y `[0.06, 0.33]` with the walk-up clips
   mirrored too (`approach.left_walks: mirrored`, `approach.MirroredWalkBank`: the clips walk up to a right-hand press
   and drift left; unmirrored they overshot to the left). `false` = right hand only (previous). Then the target is classified with the 037 reachable set (`button_reachability` for that hand, from the
   request stance; walk-up: from the standoff stance). Outside it -> `TARGET_UNREACHABLE` with `reason:
   out_of_workspace` before anything moves (reported separately, never a failure). `provenance.extra.workspace` records
   the verdict.
3. **Approach** (140, `approach.py`, walk-up skill only): measure the pelvis -> button in the `robot_base` frame -> if
   outside the reach box, pick a DreamControl walk-up clip (bank `runs/import_dc/Button_Press`) and a *double-support*
   stop frame whose pelvis displacement matches the need (divided by the measured walk gain, floored at
   `approach.gain_min` 0.67: at most 1.5x the need), keep the arms at a walking/standing pose (below), blend the legs
   to standing, execute (the tracker re-anchors it on the measured pose), repeat up to `approach.max_iterations` (4). A walk whose best clip matches the
   need worse than `max_match_cost_m` (0.45 m: backward / sideways needs; the bank only walks forward) is skipped.
   Standoff = button at (0.45, -0.20) m (SONIC stops 5-15 cm short of the aim). Optional `aim_short_m` (off) shortens
   later walks but never cancels a needed one.
   **Approach arm pose** (`approach.arm_pose`, default `walking`): DreamControl walk-up clips start raising the pressing
   arm inside their labelled `approach` phase (86_n: onset frame 24, the `reach` label only at 79). The arms follow the
   clip until the arm-raise onset (`motion_ops.arm_raise_onset`: a wrist rises `arm_rise_m` 5 cm above its frame-0
   height; the onset is the local minimum before that), then blend over `arm_blend_s` (0.5 s) to the clip's frame-0
   standing arm pose, which is every reach clip's frame 0, and stay there through settle and generation. (5_n, 25_n,
   76_n raise both wrists 12-37 cm from the start of the walk: onset frame 10, so those walks run with standing arms.)
   `reach_freeze` = the pre-fix behaviour (arms frozen at the stop frame: with 86_n stopped at 36 the right wrist was held
   +0.156 m above the pelvis for ~6 s, and the reach lead-in then dropped it 0.19 m and the pelvis lurched 30 mm along
   the press axis, see the demo run 20261123T193008Z).
   **Corrective step** (`approach.corrective`, default on): a reach plan that misses the 30 mm contact gate by at most
   `margin_m` (30 mm; bp_12: 32.4 mm after the first walk overshot) is not refused: the robot takes a short step toward
   the standoff (`plan_approach(force=True)`: walks even inside the reach box, the walk-clip stop may be any
   double-support frame, i.e. the clip's first steps (`min_frac: 0`), command clipped to `max_step_m` 0.25 m), stands
   `settle_s`, and re-plans; at most `max_retries` (2) steps. Beyond the margin, after the retries, for the stand skill
   or open loop it is still `TARGET_UNREACHABLE`. Policy = `approach.corrective_step_decision` (`provenance.extra.
   corrective_decision` / `corrective_steps`, metric `corrective_steps`). `enabled: false` = refuse as before.
   **Step chosen by foot displacement** (`corrective.stop_by: feet`, default since the pre-freeze round): the stop is
   matched on the clip's ankle-midpoint displacement (`WalkBank.feet_index` / `best_feet`, forward kinematics, cached in
   `walk_index_feet.json`) at stops where both feet moved >= `min_foot_move_m` (5 cm) and alike (a completed step);
   matching the *pelvis* displacement (`stop_by: pelvis`, previous) picked 37_n stopped after its first step for bp_12
   s0: the pelvis leaned ~5 cm forward without the feet moving (left foot 0.27 m, right 0.09 m), and the whole-body
   pre-pose took it back (-46 / -48 mm), so two steps changed nothing. Each step logs the measured foot displacement
   (`feet_moved_m`, FK of the measured state).
4. **Re-ground** (139, `regrounding.py`): hold while "generation" runs, measure the pelvis (`pose_source`: `gt` = sim
   state, `perception` = injected estimator, `nominal` = open loop), express the commanded contact point (button face +
   15-20 mm penetration) in that frame (`plan_frame: yaw_only`, SONIC keeps the clip's pelvis upright), take a
   stand-in-place press clip (`regrounding.motion_source`: `auto` = the DreamControl `Button_Press_real2` bank, nearest
   contact first; `api1`; `ik` = the IK-only reference of issue 147, condition C5). **Reach escalation** (`reach:`;
   `auto` only): when every bank candidate needs more than the 25 cm IK radius (or fails the posture gate), retry with
   the 0.30 m radius that passed G2A, then API-1 (`api1:` block; default in-process library, `bank_only` = the 135
   bank over the 037 reachable set; `transport: http` + `mode: live` = on-demand diffusion, best-of-K). Every step is
   in `provenance.extra.escalation`. **Posture gate**: a plan whose IK moves an arm joint more than 1.7 rad is
   rejected (`contorted_ik`).
5. **Press clip** (`press_clip.py`): DreamControl's `grab_idx` is not where the fingers are deepest (they are 4-6 cm
   further forward ~17 frames earlier and jam on the wall), so the press frame = deepest hand front along the press
   direction. Target-correcting arm IK (issue 130 `motiongen.ik.correct_motion`, tip = hand contact patch from the
   Dex3 collision mesh) moves that frame to a **pre-press point** 6 cm in front of the button; a hold (0.9 s) lets
   SONIC's arm settle; a straight IK **stroke** along the press direction (0.15 m/s) goes to the target; dwell
   0.3-0.5 s; retract. **Gate**: predicted contact error (FK at the measured pelvis) > 30 mm -> `TARGET_UNREACHABLE`.
   **Clearance** (`press.clearance_m`, default 0.03 m; 0 = off; `clearance.py`): in the **plan** (the reference, pelvis
   frame) the hand's front-most collision vertex stays >= 30 mm behind the button face plane on the way to the pre-press
   point (capped at the pre-press point's own clearance, ~38 mm); violating frames are pulled back along the press
   normal with per-frame arm IK (cosine envelope), so the stroke is the only *planned* motion toward the cap and it runs
   along the normal (`ik.clearance` in `plan.json`, with `stroke_lateral_max_m`). Planned paths keep 35.5-44.5 mm
   (walk-up runs, a 48-target stand grid >= 37.7 mm), so it never changed a plan; a path that cannot be fixed rejects
   the candidate (`reason: clearance`). It is **not** an execution guarantee: the *measured* hand (front vertex at the
   measured wrist pose; `scripts/orchestrator/analyze_approach_arm.py` `exec_clear_*`) comes closer because the pelvis
   leans 7-41 mm into the reach and the arm overshoots its reference: minimum before the stroke median 19.4 mm
   (-3.2..+28), < 30 mm in 20/20 walk-up runs, past the face plane in 1/20 (2.7 mm cap contact, no activation). The
   opt-in **executed clearance guard** (`servo.clearance_guard`, below) acts on the measured hand.
6. **Execute** (`isaac_runtime.py`): hot-swap into `tracking.SonicTracker` (no reset; public tracker API:
   `body_poses()`, `isaac_scene`, `origin`), step at 50 Hz with the `sim.ButtonDetector` in the loop (cap travel >= 5 mm
   for 3 steps by a hand link). **Default = C3+S2** (user decision): the plan plus the online arm servo. The
   pre-registered C3 (plan executed once) is `condition="C3"` / `servo.enabled=false`.
   **Reach arm lead-in** (`execution.reach_arm_blend_s`, default 1.0 s; 0 = pre-fix): the reach's arms start at the
   last *measured* arm joints and the offset decays with a cosine into the clip within its pre-reach hold
   (`motion_ops.blend_arms_from`; never past the `reach` phase start; `provenance.extra.reach_arm_lead_in`), instead of
   relying on the tracker's 0.5 s lead-in alone. Pre-fix behaviour in full = `approach.arm_pose=reach_freeze` +
   `execution.reach_arm_blend_s=0`.
   **Arm lead-in length** (`execution.reach_arm_blend_fit`, default `cut` = the M4 results): API-1 / DreamControl clips
   label their pre-reach hold as press frame - `press.ik_ramp_frames` (`press_clip.with_press_frame`), so in 62 of 124
   executed E3 stand runs it was 8-19 frames and the arm lead-in was cut there (peak arm speed in the lead-in median
   2.36 rad/s instead of 1.39). `pad` holds the clip's first frame for the missing frames first
   (`motion_ops.blend_arms_from(fit="pad")`, `motion_ops.prepend_frames`: phases, `contact_frame` and the press-stroke
   frame numbers move with it; `reach_arm_lead_in.pad_frames`), so the lead-in always lasts `reach_arm_blend_s`
   (replayed on the 62 recorded clips: 20 frames, peak 1.39 rad/s, the reach 0.43 s later at the median). `pad` changes
   the arm lead-in only: the whole-body in-clip blend after a walk (`blend_body_from`, `execution.reach_leadin`) keeps
   the cut. Recorded E3 robot jerk (091, medians): the lead-in window adds about the same to the run's jerk RMS^2 in cut
   and full B runs and in G (208 / 217 / 215 rad^2/s^6), while its own RMS is higher when cut (79 vs 61 rad/s^3, G 54)
   because it is shorter (29 vs 50 steps); the larger B - G gap of the cut runs (paired median +1003 rad^2/s^6, DR on)
   comes mostly after contact (+898), and 51 of the 62 cut runs are at z >= 1.10 m. Simulator check on motion-bank clips
   (DR on, 6 stand cells x 3 seeds x closed / open loop, plus the 6-cell walk-up; `scripts/orchestrator/analyze_handoff.py`):
   bank clips hold 18-19 frames before the reach, so `pad` added only 1-2 frames, to all 34 executed stand runs and the
   18 open-loop walk-up runs (the closed-loop walk-up uses the whole-body lead-in and was bit-identical). Success did not
   change (stand 12/17 closed, 11/17 open, in both settings) and robot jerk RMS moved by under 1 % (paired medians). The
   API-1 clips `pad` is meant for (8-19 hold frames) have not been run with it.
   **Hand-over from any pose** (`execution.reach_leadin_gap_speed_rad_s`, default 2.0 rad/s; 0 = off): the pose SONIC
   holds when the reach is requested can be far from the generated clip's first frame (an arm still raised, a crouch,
   the end of a played clip). `motion_ops.handover_gap` computes the peak joint speed the short lead-ins would need
   (arms over `reach_arm_blend_s`, the other joints over `lead_in_s`); above the limit the whole-body pre-pose runs
   first, as after a walk: a quintic blend of every joint and the pelvis height / tilt from the measured state to the
   clip's frame 0, stretched until no joint exceeds the adapter's `blend.max_joint_speed_rad_s`, a settle, then the
   reach is re-planned from the settled pose. SONIC's usual standing offsets (0.2 rad at a knee) stay below the limit,
   so those runs are unchanged. `extra.reach_leadin_gap` records the gap of every run. Probe:
   `scripts/orchestrator/handover_probe.py` (`configs/handover_probe.yaml`).
   **Agent prompt** (`options["motion_prompt"]`): `sources.with_motion_prompt` gives the text to the API-1 source that
   generates live (`motion.source=api1`), which sends it as `options.prompt`; with a bank source the prompt is recorded
   as not applied (`extra.motion_prompt`).
   **Segment hand-off** (`execution.lead_in_from`, default `measured` = the M4 results): every hot-swap's tracker lead-in
   (`SonicTracker.set_reference`) starts at the robot's *measured* joints, so the reference SONIC tracks jumps by SONIC's
   tracking error in one control step. Standing on the all-zero hold pose (`CanonicalMotion.standing`), SONIC keeps its
   knees ~0.18 rad bent, so in every recorded E3 run the reference stepped 0.17-0.24 rad at a knee into the generation
   hold and again into the reach (recorded `q_ref` = the tracker's lead-in from the measured state to 1e-7 rad).
   `reference` starts each lead-in at the reference frame SONIC tracked at the last control step instead
   (`IsaacButtonRuntime.reference_frame()` from the tracker's step callback; `motion_ops.handoff_reference` prepends
   the lead-in to the installed reference with the tracker's quintic profile and no tracker lead-in, counted in
   `n_lead_in`; the reach's arm / whole-body blends and the pre-pose segment start there too, `reach_arm_lead_in.from`).
   The reference is then continuous across the hand-off (replayed on the 264 recorded E3 reaches: the hand-off step falls
   from a median 0.19 to 0.0003 rad and the largest step in the first 30 steps to 0.03 rad, max 0.045; the clip's first
   frame comes at the same step). Open-loop segments (installed with `align=False`, not re-grounded: the C1 / C1b / C2
   walk and reach) blend the pelvis xy and yaw from that frame as well; holding frame 0's instead would have stepped the
   pelvis reference a median 602 mm (max 916 mm) and 3.4 deg of yaw at the reach swap of E1's open-loop arm A (140
   recorded runs replayed). Online warps (`drift_warp.lead_in_s`) keep their measured-state lead-in.
   Simulator check (same runs as `pad` above, 70 pairs with `measured`, same target, seed and loop): the hand-off step fell
   from a median 0.18 to 0.0003 rad standing (walk-up 0.29-0.33 to 0.0006; knee 0.18 to 0.0003), the largest step in the
   first 30 steps after a hand-off to 0.03 rad (walk-up 0.07), and the reference's jerk RMS by 13-14 % standing and
   28-39 % on walk-up. The robot's own motion changed little: robot jerk RMS (all joints) moved by at most 1.2 % (paired
   medians, no interval excludes zero), the right arm on closed-loop walk-up was 4 % lower (-2.8 rad/s^3, 95 % CI
   [-3.7, -1.9]), and the run's peak knee speed did not change; the peak knee speed within 0.5 s after a hand-off was
   0.01-0.02 rad/s lower standing but 0.13-0.14 rad/s (about 20 %) higher on walk-up (not investigated). Success: stand
   12/17 closed and 11/17 open in both settings; closed-loop walk-up 15/18 vs 16/18 (one run gained, two lost; hand
   error at contact +2.3 mm paired median, CI [-1.2, 8.5]); open-loop walk-up 0/18 in both. In `measured` mode the
   step lands on the robot's measured pose, so removing it changes the reference far more than the robot's motion.
   **Whole-body reach lead-in + late re-grounding** (reach lead-in fix;
   `execution.reach_leadin: whole_body`, default, closed loop, after an approach / corrective walk):
   *cause*: the hold after a walk keeps the walk clip's stop-frame **pelvis pitch** (86_n@36 -3.2 deg, 25_n@70 -1.6,
   76_n@65 +8.5), the reach clip is upright (0.0 deg), and SONIC tracks pelvis orientation (anchor orientation is a g1
   encoder input) but not root xy, so when the reach lead-in commands the pitch change the body rotates over the planted
   feet and the pelvis moves 10-13 mm per commanded degree along the press axis (13 runs: r = 0.91; legs, height and
   pelvis-over-feet offset predict it worse) *after* the plan was made. *Fix*: (1) a pre-pose segment `reach_leadin`
   (`motion_ops.body_leadin_motion` = `adapter.blend.blend_from_state`: every joint + pelvis height/tilt from the measured
   state to the reach clip's frame 0 over `reach_body_blend_s` 1.0 s, then `reach_leadin_settle_s` 1.0 s holding it, no
   tracker lead-in); (2) late re-grounding (`regrounding.late_reground: true`): re-measure the pelvis and re-fit the *same*
   clip there (`regrounding.refit_plan` / `ReGrounder.replan`; full plan if the re-fit fails; no new API-1 request), so
   the approach to the pre-press point and the stroke use the post-lead-in pelvis (the servo then works from that plan);
   (3) hand-over: when the re-fitted clip's frame 0 equals the pre-pose's last frame (same clip: so far always), the reach
   continues that reference with no tracker lead-in and no blend (`reach_arm_lead_in.mode: reference_continuous`,
   segment `n_lead_in` 0); restarting it from the *measured* state (first fix run) re-commanded SONIC's ~1 deg standing
   pitch error and swung the pelvis ~15 mm after the re-plan. Otherwise the reach starts at the measured state for all
   joints + pelvis tilt/height (`motion_ops.blend_body_from` over `reach_arm_blend_s`). Option `approach.stand_tilt`
   (default false): straighten the pelvis already in the post-walk hold (`truncate_for_approach(stand_tilt=True)`);
   measured (21 runs), it moves the lurch into the approach, but the approach's walk sequence changes: more stops at the
   far edge of the reach box (contact point > 0.57 m ahead: 5/21 vs 2/21), one too close (0.31 m), 19/21 success with
   1 refusal and a miss at the demo target, so it stays off. `provenance.extra`: `reach_leadin` (mode that ran), `reach_body_leadin` (segment, pelvis
   displacement along the press axis, end speed), `late_reground` (pelvis shift since the first plan, predicted errors,
   `refit_ok`); `plan_initial.json` = the first plan. `reach_leadin_after: always` also applies it without a walk
   (stand skill: SONIC's standing pose is upright, no pitch step). Previous default (arm fix only):
   `execution.reach_leadin=arms regrounding.late_reground=false press.clearance_m=0 approach.corrective.enabled=false`.
   Online corrections (`drift_warp.py`, at most one per run):
   **arm servo** (`servo.enabled`, condition **C3+S2**, the API default; the S2 closed-loop-arm variant): during the
   pre-press hold, every 0.3 s compare the hand tip from the *measured* joints with the reference tip and re-measure
   the pelvis; re-solve the press block so that `command + SONIC's arm bias` lands on the target.
   **Stroke follow** (`servo.stroke_follow`, default **true** since the pre-freeze round): the settle updates stop
   ~0.15 s before the stroke, and the pelvis keeps moving back while the hand pushes (median 5.7 mm during the stroke,
   21 walk-up runs), so some strokes ended shallow (bp_11 s1 / bp_15 s1: hand front 5.1 / 4.3 mm past the face).
   One full-gain update `stroke_lead_frames` (1) before the stroke (pelvis and hand bias measured with the arm still at
   the pre-press pose: the pre-press point and the stroke end follow the measured pelvis), then, while the reference
   holds the press pose (dwell, `stroke_dwell: depth`), every `stroke_period_s` (0.1 s): only while the *measured*
   hand front is less than `stroke_hand_depth_m` (8 mm) past the face, deepen along the press direction by the larger
   of the pelvis' backward move and that shortfall (shortfall term at most every `servo.period_s`), lateral unchanged;
   never mid-stroke (a swap's lead-in from the lagging arm would slow it); depth change <= `stroke_max_extra_m`
   (0.03 m), updates >= `stroke_min_update_m`, <= `stroke_max_updates`. The first variant (`stroke_dwell: follow`,
   pelvis only, no gate) ran away: pushing on the bottomed cap moved the robot back and the command followed (30 mm
   bound in 10/18 runs, pelvis up to 36 mm back). `provenance.extra.stroke_follow` / `stroke_follow_log`; "at contact"
   then uses the step the reference reached the contact frame (`contact_step_planned` keeps the old one). Measured
   (21 walk-up runs): first activation in the stroke 20/21 (was 17/20), hand front >= 6.0 mm (was 4.3), pelvis back
   during the press median 7.7 mm (was 5.7), worst 26.7 mm; stand presses gain nothing (6/6 either way).
   `false` = previous servo.
   **Executed clearance guard** (`servo.clearance_guard`, default **false**, part of the S2 servo; after a walk only
   unless `clearance_guard_after: always`; reach lead-in fix pass):
   from the reach start to the stroke, every `guard_period_s` (0.1 s) it measures the hand's front vertex (measured
   joints on the measured pelvis, full orientation) against the planned face plane and evaluates the remaining settle
   pose of the reference on the measured pelvis; if that pose is closer than `press.clearance_m + max(guard_margin_m,
   measured overshoot) + min(pelvis speed x guard_lookahead_s, guard_lookahead_max_m)` it retreats the pre-press point
   (`press_clip.retreat_press_block`: smooth ramp during the rise, `restroke` in the settle; total <= `guard_max_retreat_m`
   0.04 m, <= `guard_max_updates` 6 swaps). The stroke still ends at the commanded contact point and keeps
   `press.stroke_speed_mps` (it starts earlier in the settle hold; contact frame unchanged). With the guard, "at contact"
   uses the actual contact step (each swap delays the clip by `drift_warp.lead_in_s`; `contact_step_planned` keeps the
   old value). Measured (21 walk-up runs, `--set servo.clearance_guard=true`): executed minimum median 19.4 -> 30.7 mm
   (worst -3.2 -> 22.1), crossings 1 -> 0, but still < 30 mm in 8/20 (it reacts after the pelvis lean / arrival
   overshoot it measures), the stroke starts 5.6-40 mm further back (4 runs at the cap) and success is 19/21 (20/21
   without; one 4.4 mm stroke). Hence off by default; `false` is bit-identical to the version before it (checked in sim).   **Drift warp** (152, `drift_warp.enabled=true`, condition **C2**): the reach is planned once at the request pose (no
   re-grounding, no approach loop) and the remaining arm frames (`arm_reik`) or the reference heading (`heading`) are
   re-solved every 0.5 s from the measured pelvis; `drift_warp.regrounding=true` gives C3+152. Enabling the warp turns
   the servo off (recorded in `provenance.extra.notes`).
7. **Result**: metrics + error decomposition (`metrics.py` / `execute_skill`): **generation** = predicted contact error
   of the plan (kinematic), **tracking** = `tracking_err_mm` (hand tip from the measured joints vs from the reference
   joints at contact, pelvis frame: SONIC's joint tracking only), **drift** = pelvis at contact vs the pelvis the plan
   assumed; `provenance.extra.error_split_mm`. Run directory (`reporting.py`), `ExecutionResult` (never raises).

Conditions (H1 labels, `provenance.extra.condition`, `config.condition_label`). Select by name with
`execute_skill(..., condition="C3")`, `SkillRequest.options["condition"]`, the config's `condition:` field or the CLI's
`--condition`; the presets (`conditions:` in `configs/orchestrator.yaml`) set every switch they depend on, and a name
whose effective label differs (e.g. `C1` on the stand skill) is `INVALID_REQUEST` (`condition_mismatch`).

| condition | switches | what it is |
|---|---|---|
| **C3+S2** | **default** (`servo.enabled: true`) | re-ground on the simulator pelvis + arm IK + online arm servo during the pre-press hold |
| C3 | `servo.enabled=false` | pre-registered 139 condition: re-ground + arm IK, plan once (approach loop for walk-up) |
| C1 / C1b | `closed_loop=False` | open loop, walk-up / stand-in-place (one approach from the request pose, nominal pelvis) |
| C2 | `drift_warp.enabled=true` | open-loop plan + drift warp 152 (no re-grounding) |
| C3+152 | `drift_warp.enabled=true drift_warp.regrounding=true` | re-ground, then the drift warp |
| C3p / C3p+S2 | `regrounding.pose_source=perception` + `OrchestratorRuntime.perception_pose` | C3 / C3+S2 on perception's pelvis estimate (`live_perception.make_c3p_runtime`; wall fiducial placed in the camera's view, `c3p:` block) |
| C4 | `regrounding.ik_postpass=false` (preset also relaxes the 30 mm gate) | C3 without the IK post-pass |
| C5 / C5+S2 | `regrounding.motion_source=ik` | C3 with the IK-only reach reference (issue 147, E3 arm G) instead of DreamControl |

Experiment switches (`SkillRequest.options`): `condition`; `motion_source` (`auto`, `bank`, `api1`, `ik`; the words
`fresh` / `cache` read the opposite way in eval's vocabulary and are refused, `INVALID_REQUEST` `ambiguous_motion_source`,
unless `regrounding.motion_source_aliases=legacy`); `candidate_index` (E2: plan + execute exactly candidate i of
`num_candidates`; for API-1 clips the one whose `provenance.api1_candidate.index` is i, `NO_FEASIBLE_CANDIDATE`
`candidate_missing` when API-1 dropped it; `regrounding.candidate_match=position` = the i-th file, previous; metrics `candidate_index`,
`cand_feasible`, `score_s1` (API-1's 131 score, None for bank clips), `score_s2` (-pre-IK contact error, m; higher =
better)); `eval_target_robot_base` + `target_noise` `{sigma_m, axis: iso|x|y|z|depth, seed}` (E4: the robot plans for
the noisy target, the button sits at the true one, `ee_err_true_mm_at_contact` is measured against it);
`target_source: perception` (planned target from `OrchestratorRuntime.target_perceiver`).

API-3 (`execute_instruction.py` + `state_machine.py`): OBSERVE -> PERCEIVE (gt perceiver or any backend) -> DECIDE
(**replayed** agent, pre-built tool calls) -> GROUND (scene graph -> numeric target) -> VALIDATE -> EXECUTE_SKILL (API-2)
-> VERIFY -> DONE, with per-state timeouts, cancellation, the 079 retry policy and a logged timeline.

```mermaid
stateDiagram-v2
    [*] --> OBSERVE
    OBSERVE --> PERCEIVE
    PERCEIVE --> DECIDE
    DECIDE --> GROUND
    DECIDE --> NEEDS_CLARIFICATION
    GROUND --> VALIDATE
    VALIDATE --> EXECUTE_SKILL
    EXECUTE_SKILL --> VERIFY
    VERIFY --> GROUND: more plan steps
    VERIFY --> DONE
    OBSERVE --> ABORTED
    OBSERVE --> ERROR
    note right of ERROR: every non-terminal state -> ABORTED (cancel / fall) or ERROR (timeout / system error)
```

## Public interface
```python
from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime, execute_skill          # API-2
from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime, execute_instruction  # API-3
from agentic_humanoids.schemas import SkillRequest

orch = OrchestratorRuntime.from_config(tracker_overrides={"gpu": 4})        # Isaac + SONIC + button wall (~40 s)
orch.sim.reset(seed=0); orch.sim.hold(1.0)
res = execute_skill(SkillRequest(skill_id="press_button", target={"position": [1.6, 0.1, 1.0], "frame": "robot_base",
                    "frame_pose_world": {"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}}, slow_down_factor=1.0, seed=42), orch)
res.status.value, res.metrics["success"], res.provenance.extra["condition"]             # e.g. ('SUCCEEDED', True, 'C3+S2')
execute_skill(req, orch, condition="C3")                                                   # the pre-registered C3

rt = InstructionRuntime.from_orchestrator(orch)
task = execute_instruction("Press the elevator button", None, rt, {"case_id": "direct_001"})
task.status.value, [d.skill_id for d in task.decisions]                                   # ('SUCCEEDED', ['press_button'])

from agentic_humanoids.orchestrator.pipeline import build_pipeline, load_pipeline_config   # whole pipeline from one config
pipe = build_pipeline(load_pipeline_config(path="configs/pipeline_full.yaml"))   # live Claude + live camera + live API-1
rt = pipe.runtime(); execute_instruction("Press the button and then dance", None, rt, pipe.agent_cfg())
```
`configs/pipeline.yaml` switches, each independent: `agent.provider` (`replay` | `mock` | `claude` | a registered name or
`"package.module:factory"`), `perception.backend` (`gt` | `oracle` | `hybrid` | `learned` | `hsv_ransac`; anything but
`gt` installs the live Isaac RTX torso camera, run under `AH_ISOLATE=bwrap`) and `motion.source` (`auto` | `bank` | `ik` |
`api1`, live generation over HTTP). `scripts/orchestrator/run_full_pipeline.sh <gpu>` starts the API-1 service and runs
`run_nl_demo.py` with `configs/pipeline_full.yaml`. `task` picks the runtime: `button` (default) or `pick` / `sort`
(the pick runtime on a `configs/orchestrator_pick.yaml` task scene, `pick.task_id` default `t083` / `t200_sort`,
`pick.layout`, `pick.overrides`; API-3 through `pick.instruction.make_pick_instruction_runtime`). `configs/pipeline_sort.yaml`
is the sort in plan mode: the replayed (or live) agent returns one 6-step plan, with the sort's agent overrides
(`executable_skills=[place]`, cube / bucket classes, `max_steps=10`).
`ExecutionResult.metrics`: `success, mpjpe_l_mm, mpjpe_g_mm, ee_err_world_mm_at_contact, ee_err_pelvis_mm,
min_ee_target_dist_mm, fell, duration_s` (+ `tracking_err_mm, depth_err_mm, lateral_err_mm, drift_mm, predicted_error_mm,
pre_ik_error_mm, max_travel_mm, approach_iterations, warp_swaps, ee_err_true_mm_at_contact, depth_err_true_mm,
lateral_err_true_mm`; E2 runs: `candidate_index, num_candidates, cand_feasible, score_s1, score_s2`).
`ee_err_world_mm_at_contact` is measured against the PLANNED contact point (the request, after any injected noise);
`ee_err_true_mm_at_contact` against the TRUE one (equal without noise / perception). "At contact" = the step closest to the commanded
contact point within [planned contact, +dwell +`regrounding.contact_window_s` (0.3 s)] (SONIC lags ~0.1-0.15 s).
`ee_err_pelvis_mm` = hand vs the planned target in the measured pelvis frame (plan convention `yaw_only`); it includes
the servo's / warp's deliberate shift, so the tracking term is `tracking_err_mm`. `provenance.extra`: `condition`,
`condition_requested`, `online_correction` (what actually ran), `notes`, `generation_hold`, `gate_rejections`, `workspace`
(037 verdict), `escalation`, `candidate`, `target_noise`, `true_target`, `perceived_target`, `approach_final`
(stop-pose residual vs the intended standoff after the last walk, and whether the button was in reach), `reach_leadin`,
`reach_arm_lead_in`, `reach_body_leadin`, `late_reground`, `corrective_steps`, `corrective_decision` (reach lead-in fix),
`reach_leadin_passes` (every pre-pose + late re-ground when corrective steps re-ran them; the plain keys keep the last),
`clearance_guard` (`enabled`, checks, swaps, `retreat_mm`, `min_measured_mm`, final `stroke_frames`), `clearance_guard_log`
and `contact_step_planned` (guard runs only); pre-freeze round: `press_hand` (`side`, `rule`, `y_m`), `stroke_follow`
(`swaps`, `depth_vs_start_mm`) + `stroke_follow_log`, corrective steps `stop_by` / `commanded_feet_xy` / `feet_moved_m`;
`motion.provenance.left_mirror` on mirrored clips.
Status: SUCCEEDED (detector success) | TASK_FAILED (executed, no press) | ABORTED (`ROBOT_FELL`) | ERROR (could not execute).

CLI (077): `python -m agentic_humanoids.orchestrator.cli run-skill --skill press_button --target 1.6 0.1 1.0 --out runs/...`
and `... run-instruction "Press the elevator button" --case-id direct_001`. All flags: `run-skill --skill --target X Y Z
[--frame robot_base] [--slow-down 1.0] [--seed 0] [--open-loop] [--condition C] [--dry-run] [--out DIR] [--gpu N]
[--set a.b=v ...]`; `run-instruction TEXT [--case-id] [--cassette] [--provider replay] [--button X Y Z (default 1.6 0.1
1.0)] [--seed 0] [--condition C] [--out DIR] [--gpu N] [--set a.b=v ...]`. Exactly one JSON line on stdout (while the
simulator runs, fd 1 goes to `<out>/sim_stdout.log`: SONIC's motion library prints progress bars); exit codes
0 SUCCEEDED, 1 TASK_FAILED, 2 validation (no simulator started), 3 ERROR (incl. a simulator crash: `SIM_ERROR` line,
never a traceback on stdout), 4 ABORTED, 5 NEEDS_CLARIFICATION, 6 unavailable. Offline-check ranges: `cli` block of
`configs/orchestrator.yaml`.

### `play_motion` (issue 155, `play_motion.py`, `configs/orchestrator_play_motion.yaml`)
`execute_skill(SkillRequest(skill_id="play_motion", options={"clip": "squat_001__A359"}, seed=0), orch)` resets the
runtime, plays one SONIC example clip (`tracking.example_clips`, 13 clips) open loop with a 1 s lead-in and 1 s final
hold, and reports `success` = clip finished and SONIC never terminated, `fell`, `duration_s`, `steps`
(`SUCCEEDED` / `TASK_FAILED` / `ABORTED` + `ROBOT_FELL`; a missing or unknown clip is `INVALID_REQUEST` with
`detail.reason` `missing_clip` / `unknown_clip`). No target and no re-grounding. In Isaac: 78/78 runs completed, 0 falls
(13 clips x 3 seeds, DR on and off; `docs/results.md`). Registered in `configs/skills.yaml` and selectable by the agent;
through API-3 a `play_motion` step has no `GroundedTarget` and its `AgentDecision.motion` names the clip. Because each
`play_motion` step resets the runtime, a plan such as "press the button and then dance" restarts from a standing pose
before the clip.

### `walk_to` (`walk.py`, `configs/walk.yaml`)
`execute_skill(SkillRequest(skill_id="walk_to", target={"position": [x, y, z]}), runtime)` plans a walk with SONIC's
kinematic planner (`plan_walk`: forward/sideways displacement that brings the point to `goal_xy_m`, speed, settle) and
hands it to `runtime.extra["walk"]` (`(req, plan) -> ExecutionResult`). Nothing goes through API-1
(`pipeline: sonic_planner`, `generates == False`). A runtime without that hook (the Isaac Lab runtime) gets `ERROR` /
`INVALID_REQUEST` with `detail.reason="runtime_cannot_walk"`; a walk over the limits is `TARGET_UNREACHABLE`. The real
G1 executor (`real.executor`) writes the plan to `walk.json`; `scripts/real/robot/sonic_planner.py` sends it to the
deploy's `zmq_manager` input. Open loop: re-perceive before a precise reach.

### `rotate_wrist` (wave2, `wrist.py`, `configs/orchestrator_rotate_wrist.yaml`)
A mechanical skill: the caller (the agent) gives semantic parameters, the skill builds the motion. Nothing is generated,
trained or solved with IK.
```python
execute_skill(SkillRequest(skill_id="rotate_wrist", options={"side": "right", "axis": "roll", "angle_deg": 90}), rt)
# options: side left|right, axis roll|pitch|yaw, exactly one of angle_deg (relative) / target_deg (absolute joint angle)
```
* **Reference** (`build_wrist_motion`): a 29-DoF `CanonicalMotion` (MuJoCo/SDK order, wxyz) that starts at the robot's
  current pose (`hold_from: measured` = `robot_state()["q"]`, or `reference` = the frame SONIC tracks now), holds
  every other joint and the measured pelvis, and moves `<side>_wrist_<axis>_joint` on a minimum-jerk profile whose
  peak speed is `max_speed_deg_s` (90 deg/s: a 90 deg turn takes 1.875 s). The target is clamped to the G1 MJCF limits
  (`schemas.g1.JOINT_LOWER/UPPER`, minus `limit_margin_deg`); `clamped` and `provenance.extra.clamp_note` report it.
  The measured pelvis already has the soles on the ground plane; `execution.ground_fix_m` (0) is subtracted because the
  executor adds it, so the adapter's +0.035 m fix is never applied twice.
* **Execution**: `runtime.sim.execute(..., align=True)`, the hot-swap path of `play_motion` and the pick runtime, **without
  a reset**, so it runs mid-task. With a pick runtime (`PickRuntime` or `OrchestratorRuntime.extra["pick"]`) an attached
  object keeps following the palm pose (the attach driver runs every step) and the motion becomes
  `PickRuntime.last_reference`, so a later `place` starts from the rotated wrist.
* **Closed loop** (`correction`): SONIC tracks the wrist joints with a steady-state error, so after the profile and
  `settle_s` the measured angle is compared with the target; while it misses by more than `trigger_deg`, the wrist
  command is shifted by the residual (at most `max_iterations` = 2 times, at most `max_offset_deg` beyond the target,
  inside the same margin-shrunk limits as the target). `provenance.extra.open_loop` is true only when no correction ran.
  The control period comes from the runtime (`sim.step_s`).
* **Success is judged against the requested angle**: `success` = no fall, object still attached and
  `requested_error_deg` (|requested - measured|) <= `success_tol_deg` = 10. A request the joint limit cuts short is
  `TASK_FAILED` with `TARGET_UNREACHABLE` (`detail.reason = joint_limit`, requested / reached / limit angles), even
  when the wrist reached the clamped target (e.g. a +90 deg request with the wrist already at the limit is a no-op and
  fails); a tracking miss is `TASK_FAILED` with `TRACKING_FAULT`.
* **Metrics**: `success`, `fell`, `clamped`, `start_deg`, `requested_target_deg`, `commanded_target_deg`,
  `measured_final_deg`, `final_error_deg` (vs the commanded target), `requested_error_deg`, `achieved_delta_deg`
  (measured final - start), `limit_lower_deg` / `limit_upper_deg`, `max_tracking_error_deg` (measured vs the profile),
  `profile_error_deg` (before any correction), `corrections`, `final_command_deg`, `duration_s`, `steps`; holding an
  object also `still_attached`, `palm_rot_deg`, `object_rot_deg`, `object_rel_rot_deg`.
* **Attachment grasp (sim weld)**: while an object is held, the pick runtime's attach driver re-poses it on the palm every
  step. `still_attached` and `object_rel_rot_deg = 0` therefore hold **by construction**; they say the weld followed the
  palm, not that a hand held the object. Such results carry `provenance.extra.grasp_mode` = `attach (sim weld): ...`.
* **Registration**: since G1 API-2 runs it through its catalogue executor kind `mechanical` (`executors/builtin.py`:
  `validate_rotate_wrist`, then `execute_rotate_wrist`); `register_rotate_wrist()` (the override layer) is no longer
  called at import; legacy registry entry `pipeline: mechanical` in `configs/skills.yaml`; agent loop tool `rotate_wrist(side, axis, angle_deg | target_deg)` (`agent/README.md`): the
  absolute `target_deg` lets the agent pick an angle inside the reported `limits_deg` instead of a relative turn that
  the limit would cut short.
* **Agent path** (`agent_env.py`, `SkillToolEnv`): the agent loop's `ToolEnv` backed by API-2. Each tool call becomes one
  `execute_skill` on the same runtime without a reset: `pick_side_table` / `place` with the named object id and its
  world position, `rotate_wrist` with the model's arguments verbatim. The tool result is `ok` only for `SUCCEEDED` and
  shows the model `state.wrist_deg` (current wrist angles), the reached / requested / limit angles of a turn and the
  grasp disclosure. `rotate_wrist_run.py --only agent` runs `AgentLoop` with the deterministic `SortPolicyProvider`
  (pick -> rotate_wrist +90 -> place -> rotate_wrist -90 -> done) through it in Isaac.

**Isaac results (clifford, 2026-12-09, `scripts/orchestrator/rotate_wrist_run.py`, Isaac RTX world-camera video per
episode, commit 323ed5e).** Standing (`runs/orchestrator/wrist/standing_v2`, seeds 0-2, 15 calls): 0 falls, 0 clamped,
12/15 calls succeed (final error <= 10 deg).

| sequence | calls ok | final error median / max (deg) | error before correction median / max | max tracking error median |
|---|---|---|---|---|
| right roll +90 then -90 | 6/6 | 2.4 / 4.3 (+90: 3.8-4.3, back: 0.3-1.1) | 4.9 / 8.9 | 8.6 |
| left roll -90 | 3/3 | 2.7 / 2.9 | 14.2 / 14.4 | 14.2 |
| right pitch +40 | **0/3** | 17.4 / 17.5 | 23.4 / 23.6 | 26.6 |
| right yaw +40 | 3/3 | 2.1 / 2.8 | 2.1 / 4.3 | 9.3 |

Right wrist pitch saturates near +23 deg: with the closed loop's full `max_offset_deg` (+70 deg commanded for a
+40 deg target) the measured angle is 23.1-23.2 deg. Re-commanding does not fix it. **Cause (wave3 A-fixes,
`scripts/orchestrator/wrist_effort_probe.py`, physics only, seed 0): SONIC's pretrained policy does not command the
angle.** Per control step the probe logs the reference (`ref_q`), the policy's raw action, the PD target the env's action
term sends (`processed_actions` = default 0 + 0.0745 rad x action for wrist pitch), the measured angle and the PD torque
before and after the effort clip, plus the asset's limits as Isaac reads them. Its calls and verdict thresholds are the
`probe` block of `configs/orchestrator_rotate_wrist.yaml` (verdict "tracking" = within `success_tol_deg` of the
reference). The table is the rerun with that config (`logs/afx_wrist_effort_v2.log`, clifford GPU 8,
`runs/orchestrator/wrist/effort_v2/`); every verdict below is the one the log records:

| call (`target_deg`, closed loop) | reference at the end | PD target max | measured max | applied torque | raw action peak | verdict (logged) |
|---|---|---|---|---|---|---|
| right pitch +40 | 70.0 | 20.55 | 24.08 | -0.97 .. -1.40 N m | 4.82 | policy_target (TASK_FAILED) |
| right pitch -40 | -70.0 | -26.54 | -23.12 | -0.99 .. -1.41 N m | -6.22 | policy_target (TASK_FAILED) |
| left pitch +40 | 70.0 | 28.00 | 30.94 | -0.85 .. -1.33 N m | 6.56 | policy_target (call succeeded, 30.9 deg) |
| right yaw +40 (control) | 40.0 | 42.31 | 42.22 | -0.11 .. 0.14 N m | 9.91 | tracking |
| right roll +40 (control) | 48.3 | 39.94 | 39.22 | -0.04 .. 0.09 N m | 1.59 | tracking |

The first run (`logs/a3_wrist_effort_v1.log`, bluesclues, before the thresholds moved to the config) gave the same
pitch numbers within 0.1 deg (right +40: PD max 20.549, measured max 24.079); it logged the roll control call as
`policy_target` (reference 43.9, PD target 38.9, measured 38.8) because `classify` then had no "within
`success_tol_deg`" rule.

* Not the joint limits: Isaac reads the URDF limits (pitch +-92.5 deg, the same as the MJCF; soft limits +-83.25 deg,
  `soft_joint_pos_limit_factor` 0.9), and the joint stops at 23-31 deg.
* Not the effort limit: the wrist pitch drive (stiffness 16.78 N m/rad, damping 1.07, effort limit 5 N m, PhysX max
  force 5 N m) applies at most 1.41 N m (28 % of the limit). The torque is a steady -1 to -1.4 N m that holds the hand
  against gravity; it puts the joint 3-4 deg past its PD target (1.1 N m / 16.78 N m/rad = 3.8 deg), so the measured
  angle tracks the PD target, not the reference.
* The policy: the PD target for wrist pitch stays at 20.5-28.0 deg while the reference asks for 70 deg; the raw
  action peaks at 4.8-6.6, against 9.9 for the yaw joint with the same action scale in the same episode, so the action
  range is not clipped. SONIC (`submodules/GR00T-WholeBodyControl`, pretrained) is not ours; no change here fixes it.
  Use for callers: a wrist pitch request beyond about +-20-25 deg (right) / 28 deg (left, standing) is not reached in
  Isaac; `requested_error_deg` reports the miss and the call fails as before. The probe reruns the measurement:
  `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log env PYTHONPATH=src .envs/sonic/bin/python
  scripts/orchestrator/wrist_effort_probe.py --out runs/orchestrator/wrist/<name> --hard-exit` (one standing episode,
  about 3 min with Kit start).

Without the correction (`standing_v1`, commit b7059e9, same seeds),
right roll +90 missed by 8.7-8.9 deg and the return by 5.0-5.7 deg. Left roll -90 missed by 13.9-14.4 deg (0/3
succeeded), and pitch +40 by 23.3-23.6 deg. Calls succeeded 9/15, with 0 falls.

Holding (`runs/orchestrator/wrist/holding_v2`, `t_sort_probe` with 10 cm tall cubes, layouts 0 and 2, seeds 0-2;
**attachment grasp, sim weld**): 6/6 picks succeed and 6/6 rotate calls finish with no fall; the palm turned
76.7-85.6 deg. `still_attached` 6/6 and an object rotation relative to the palm of 0.0 deg in 6/6 are guaranteed by the
attach driver (it re-poses the cube on the palm every step) and are not evidence of a physical grasp; in the Isaac
frames the cube floats above the fingertips. Final roll error is 0.35-2.9 deg in 4/6. In the other 2 (layout 2, seeds
0 and 2) the pick left the wrist at 25-27 deg, so +90 deg was clamped to the 111 deg limit (`clamped: true`); they
reached 97.6-97.7 deg and reported TASK_FAILED (that run, commit 323ed5e, judged success against the clamped target
and failed them on its 13.3-13.5 deg miss; the current rule fails them as `TARGET_UNREACHABLE` because the requested
115-117 deg is beyond the limit). The `place` that follows releases the cube in 6/6 and reports `failure_mode: drop`
in 6/6. Its planned release point is 0.60-0.62 m above the basket rim (`release_height_above_rim_m` in each
`place/result.json`) and 56.8-282.1 mm from the basket centre in xy (`place_xy_err_mm`); the cube ends inside the
basket's AABB in 5/6 (`final_obj_in_aabb`). Why the detector says `drop` while the cube ends inside the AABB is not
established here (this run does not log the detector's rejection reason; the release height is above the 0.35-0.55 m
already linked to rim bounces). `place` also ignores the rotated object orientation and plans for an upright object.

Agent-driven (`runs/orchestrator/wrist/agent_v3`, commit a629a4e, layout 0 seed 0, `--only standing agent`, Isaac RTX
world camera): the loop (`SortPolicyProvider`, deterministic test double, not a live model) drove the robot through
`SkillToolEnv`: `pick_side_table(cube_red)` SUCCEEDED (attachment grasp), `rotate_wrist(right, roll, +90)` SUCCEEDED
(start 2.3 deg, reached 91.4 deg, requested error 0.96 deg, palm turned 83.9 deg, cube still attached by the weld),
`place(basket)` TASK_FAILED with `failure_mode: drop` (cube released and ends inside the basket AABB, planned release
0.60 m above the rim, 122.4 mm from the centre). Because place reported a failure, the policy re-perceived and tried to
pick `cube_red` again from the basket: `grasp_window` once, then the robot fell (`ROBOT_FELL`), and the loop ended with
`report_infeasible` after 8 tool calls (3 failures). The standing roll in the same run: +90 reached 87.6 deg (error 4.27
deg after 2 corrections), the return reached -1.4 deg (error 1.05 deg, no correction, `open_loop: true`).

## Executor kinds, `return_to_ready`, WorldState (plan M4; `executors/`, `world.py`)
API-2 dispatch is data-driven: the `executor` section (`kind`, `params`) of each `configs/skills.yaml` entry names the
executor KIND that runs the skill (ticket G1; before it a second file, `configs/orchestrator_executors.yaml`, did), and
`execute_skill` / `validate_request` look up, in order:
1. the override layer: `skill_executors.register_skill_executor(skill_id, run, validate)` (unchanged; wins over a kind;
   nothing registers there at import since G1);
2. the catalogue kind of the skill id (`executors.kind_for_skill`, exact id);
3. the press path (`execute_skill._validate_press` / `_execute_press`) for every id without an executor (`kick_ball`,
   `sit`, aliases, unknown ids): registry aliases, `UNKNOWN_SKILL` for ids the registry does not know and
   `INVALID_REQUEST` `skill_not_executable` for known ids API-2 cannot run are unchanged.

**Which file decides the executor.** Only `configs/skills.yaml` (plus the override layer). Compared with main before
G1 (pinned by `tests/unit/test_skill_catalogue_single_source.py` against a frozen snapshot): `rotate_wrist` and
`shift_stance` run through their kinds `mechanical` / `walk_bank_step` instead of import-time override registrations
(same validator and executor, so the same results; `why.executor` reads `mechanical` / `walk_bank_step` instead of
`skill_executors:<id>`); `reach` and `pick_top_table` now carry their catalogue kind `generated_reach` without
`params.grasp`, which is the same press path and the same `skill_not_executable` error; `return_to_ready`'s kind params
are the ready numbers. Every other id dispatches and validates exactly as before. `free_motion` (M3) has its catalogue kind `free_motion`.

| kind | runs | skills (`configs/skills.yaml`) |
|---|---|---|
| `generated_reach` | the press path; with `params.grasp: true` the attachment-grasp pick (`pick.execute_pick_skill`) | `press_button`, `press_button_stand`, `pick_side_table`, `pick_ground` |
| `engineered_place` | the closed-loop place (`pick.place_exec`) | `place` |
| `walk` | `walk.execute_walk_skill` (finite target required, `missing_target`) | `walk_to` |
| `named_clip` | `play_motion.execute_play_motion` | `play_motion` |
| `ready` | `executors.ready.execute_return_to_ready` | `return_to_ready` |
| `mechanical` | `wrist.execute_rotate_wrist` (validated first) | `rotate_wrist` |
| `walk_bank_step` | `pick.shift_stance.execute_shift_stance` (validated first) | `shift_stance` |
| `free_motion` | `executors.free_motion.execute_free_motion` (M3, text-only API-1 motion, `fall_guard`) | `free_motion` |
| (`generated_reach`, no grasp) | the press path, which refuses them (`skill_not_executable`) | `reach`, `pick_top_table` |

A new kind: `executors.register_executor_kind(ExecutorKind(name, needs_target, run, validate))` (an existing name needs
`override=True`), then name it in a catalogue entry. For a mapped skill whose kind is not registered `kind_for_skill` raises
`KeyError` (config error); `execute_skill` returns it as an `ERROR` result (`INTERNAL`), with or without a UI event
emitter. A kind that raises also becomes an `ERROR` result (never raises across the API).

`return_to_ready` (`executors/ready.py`, yaml `ready:`): min-jerk blend of the arms from the measured pose to the ready
arms (`pose: reference_start` = frame 0 of the last PICK reference, `PickRuntime.last_pick_reference`, i.e. the
clip's standing arms; place, shift_stance, rotate_wrist and return_to_ready do not change it; zeros when a non-pick
reference ran before any pick; `pose: standing` = always the zeros of `CanonicalMotion.standing`) over `move_s`, then
`hold_s`; legs and waist from the last reference's end frame, root at the measured pelvis xy / yaw. Without any
reference (nothing executed yet) the pick runtime's pre-pick posture stands in for it (`sim.settle_motion()`,
`execution.settle_pose` of `configs/orchestrator_pick.yaml`: frame 0 of a pick-bank clip, legs, waist, root height and
the `reference_start` arms; see `pick/README.md` "Pre-pick posture and sort standoff"). While an object is held
(`keep_held_arm`) the holding arm stays where it is. Metric `ready_arm_err_rad` (max
|measured - ready| over the returned arm joints after the hold). Since G1 it is a `configs/skills.yaml` entry (executor
kind `ready`, whose params are the numbers above; nothing is generated, `status: planned` kept for the agent's tool
text). The agent can choose it: its `agent` + `semantics` define the tool and the agent sort enables it
(`sort.agent.loop_set` in `configs/orchestrator_pick.yaml`); the scripted sort calls it after every cube.

`schemas.WorldState` (golden `schemas/json/WorldState.json`): objects (pose, colour, `in_container`, `held_by`),
containers (inner AABB, colour), `holding` per hand, robot pelvis pose, `scene_version`, facts (`holding(cube_red)`,
`in(cube_red,bucket_red)`). `world.world_state(sim, prev)` refreshes it from a pick runtime (simulator ground truth:
privileged; the in-container test is `sim.detectors.ContainerRestDetector.inside`); `world.containers_of(spec)` reads
`extras["containers"]` (sort scene) or the 083 basket.

### `free_motion` (M3, `executors/free_motion.py`, `configs/orchestrator_free_motion.yaml`)

```python
execute_skill(SkillRequest(skill_id="free_motion", options={"text": "a person waves with the right hand"}, seed=0), rt)
```

* **What it does**: sends `MotionRequest(skill_id="free_motion", text=..., target=None)` to API-1 (HTTP by default,
  `api1.transport`; `runtime.extra["free_motion_api1"]` overrides the client, e.g. `FakeApi1Client` for CPU tests),
  with the measured pelvis pose in `options.pelvis_pose_world` so the clip starts where the robot stands, then tracks
  the returned `CanonicalMotion` with SONIC (`sim.execute(align=True, lead_in_s, extra_hold_s)`).
* **Success** (`fall_guard`): the reference finished and SONIC did not terminate. A fall is `ABORTED` / `ROBOT_FELL`;
  an API-1 failure is `ERROR` with API-1's error; a missing / too long text is `INVALID_REQUEST` before any call.
* **Metrics**: `success`, `fell`, `duration_s`, `steps`, `mpjpe_l_mm` (root-relative MPJPE of this segment, SONIC's
  `mpjpe_l`), `mpjpe_g_mm`. `provenance.extra` holds the text, the API-1 request id / candidate and
  `prompt_fidelity: "not measured"`.
* **Agent**: loop tool `free_motion(text)` (`configs/skills.yaml` `free_motion.semantics`, maxLength the single text bound), reached
  through `SkillToolEnv.run_skill("free_motion", None, {"text": ...})`. Off in the plan profiles.
* **Registration**: executor kind `free_motion` (`executors/builtin.py`), named by the catalogue entry's
  `executor.kind` (`configs/skills.yaml`, the one source since G1).
* **Isaac validation**: `scripts/orchestrator/run_free_motion.sh <gpu> <port>` (API-1 server + warm-up + Isaac job on
  the same GPU via `AH_GPU_SHARE`) runs `free_motion_run.py`: `validation.prompts` x `validation.seeds` through API-2 on
  the `t_sort_probe` scene (spawn 0.7 m further back than the pick runs, so whole-body motions clear the table), an
  Isaac RTX video for `video_seeds`, and one live-agent run of `agent_instruction`.

**Isaac results (clifford, 2026-12-10, one GPU shared by the API-1 server and Isaac, K = 4 candidates, live mode,
`runs/orchestrator/free_motion/v1`).** 5 prompts x 3 seeds: 12/15 tracked to the end without a fall (0 falls); the 3
failures are all "a person squats down and stands back up", where API-1 rejected all 4 candidates of every seed
(NO_FEASIBLE_CANDIDATE, adapter `validation:PENETRATION`), so nothing reached SONIC. Root-relative MPJPE over the 12
tracked runs: mean 19.0 mm, median 17.9 mm (8.6-38.6); per prompt (mean of 3): wave right hand 13.9, bow 22.2, raise
both arms 27.7, clap 12.1 mm. Global MPJPE: median 48.2 mm (15.3-623.1; SONIC does not track root position). API-1
time per request (HTTP, K = 4, after a warm-up): median 21.2 s. Live agent (`claude_cli`, instruction "Wave with your
right hand.", tools `pick_side_table`, `place`, `free_motion`): Claude called `free_motion(text="a person waves with the
right hand")`, SUCCEEDED (no fall, root-relative MPJPE 10.8 mm), then `done`; 2 tool calls. Prompt fidelity (does the
motion show the text) was not measured; look at the videos.

## Camera-grounded agent sort (P1; `agent_env.py`, `pick/instruction.py`, `pick/execute.py`)
- `SkillToolEnv(runtime, perceiver, target_yaw=False, vlm=None)`: with a camera perceiver (one with
  `world_target(object_id)`, e.g. `pick.instruction.SortCameraPerceiver`) an object skill's target is the perceived
  world position. A cube the camera did not perceive fails with `PERCEPTION_FAILED`, with no simulator fallback. The
  perceiver's `fixture_classes` (the sort's buckets, class `basket`) come from the scene layout. With `target_yaw` a pick
  request carries `options.target_yaw_rad` (the perceived box yaw). Each call records `target_source` and the pick's
  `target_error_mm` (perceived vs true centre; evaluation only, never shown to the model). `locate` / `inspect` serve
  the agent's perception tools (`perception.tools`), and `perception_calls` logs them with the error of each located
  point vs the nearest true object (evaluation only). `locate` takes ids in use and merge candidates from both the last
  scene graph and the objects located before (two `locate` calls on different things give `located_1`, `located_2`).
  `inspect` falls back to the whole frame for an object off the image (`data["crop"] = "frame_fallback"`, `crop_note`)
  and returns any failure as a structured error (`INTERNAL` for a non-`AHError`). A successful pick of a located object,
  or the place of a held one, calls the perceiver's `forget_located` (its stored position is stale).
- `SortCameraPerceiver` stores only the world position (+ class, colour, yaw) of a located object (`add_located`) and
  rebuilds its scene object (robot_base centroid, distance, bearing, `reachable`) from the pelvis of every new
  perception; a located object the robot holds is dropped. `reachable` of every object is `pick_reachable`
  (approach-inclusive: the pick walks up first); perception's 037 tabletop flag (side-grasp point from the current
  stance, no walk) stays in `LiveTabletopPerceiver.last_result` and is not shown to the agent.
- `pick.execute`: `options.target_yaw_rad` replaces the simulator yaw in the grasp plan (`extra.planned_yaw_source =
  "request"`); without it nothing changes.
- `pick.instruction`: `sort_perception_config(spec, pcfg, backend)` (`sort.perception.set` of
  `configs/orchestrator_pick.yaml`), `SortCameraPerceiver`, `LiveTabletopPerceiver.grab_frame()`.
  `pick_perception_config` now limits the tabletop classes to the scene's graspable classes.
- `run_agent_sort(..., perceiver=None, vlm=None)`; `scripts/orchestrator/sort_run.py --perception <backend> [--pset ...]
  [--no-vlm]` (agent sort in Isaac only; `--perception gt` is the default and unchanged).

## Camera perception loop of the agent sort (wave6; `perception_loop.py`, `agent_env.py`, `pick/sort.py`)
Claude orchestrates the sort by calling skills: perception skills (`perceive`, `locate`, `inspect`, `verify_placed`),
DC-SONIC motions and IK motions. In Isaac the perception skills now look through cameras, not the simulator:

- **Backend by config**: `sort_run.py --agent ...` without `--perception` uses `sort.perception.backend`
  (`hsv_ransac`); scripted and `--fake` sorts stay `gt`. Every `perceive` result the model sees carries
  `perception: {backend, algorithm}`; the episode row has `perception` (the perceiver's tier).
- **Per-perceive trace**: `SkillToolEnv(..., artifacts_dir=<run>)` writes `perception/perceive<k>/` (frame, depth, mask
  overlays, `trace.json`; `perception.trace`) after every `perceive` and emits `perception_trace` (paths relative to
  the run folder); `perception_result.image` = the overlay. Truth and error are in `evaluation` blocks only.
- **Completion check**: `SkillToolEnv.verify_placed(object_id, container_id)` (agent tool `verify_placed`, offered when
  the perceiver has the workspace camera) and automatically after every `place` that released the object
  (`data["camera_check"]` in the place result; `tools.verify_placed.after_place`) and at episode end for every cube vs
  the bucket of its colour (`final_checks`, run from the emitter's `on_task_complete` hook). Each check:
  `perception_loop.completion_check` -> `perception/check<k>_<obj>_<cont>/` (`check.jpg` evidence, `frame.jpg`,
  `check.json`) and a `completion_check` event; `evaluation` = the SortDetector's status at that moment
  (`gt_status`, `gt_inside`, `agree`), never shown to the model. `hide_sim_container_verdict`
  (`sort.perception.hide_sim_container_verdict`, true) removes `container_reason` and `metrics.final_obj_in_aabb` from
  what the model sees of a place. The place's own status still comes from the simulator's container detector (the
  skill's success criterion), and the place release gate still measures the held object with the simulator pose.
  A check that fails (camera, simulator, I/O) never fails the place: it is recorded as verdict `unsure` with `error`
  (`verify_placed` then returns `PERCEPTION_FAILED`).
- **Episode row** (`run_agent_sort`): `perception_traces` (per call: files, per-object estimate + evaluation),
  `perceive_error_mm` (per call, p50 / p95 / max, evaluation only), `completion_checks` (with `evaluation_final` = the
  SortDetector's final status after the settle hold) and `completion_check_summary` (per trigger: verdicts, agree /
  disagree / unsure).
- **Events**: `sort_run.py --events` attaches a UI event stream per agent episode (`<out>/<run_id>/events.jsonl`,
  incl. `perception_trace` / `completion_check`); without it the episode-end checks still run (after the loop).

## Run directory (080)
`result.json` (ExecutionResult/TaskResult), `plan.json`, `approach.json`, `motion_reach.npz` / `motion_approach<k>.npz`
(CanonicalMotion), `telemetry.npz` (per step: pelvis pose, q, tracker `q_ref`, hand press tips, wrist poses, cap
travel/force, detector flag), API-3: `scene_graph.json`, `observation.npz` (perceived objects as arrays; `rgb`/`depth`
when a live camera perceiver kept its frame; the `gt` tier has no sensor frame), `state_log.jsonl` (transitions and
retry events with their attempt index), `llm_transcript.jsonl` (redacted), `manifest.json` (git sha, submodule shas,
config hash of the effective config (API-3: orchestrator + retry + agent config), seeds, file list incl. telemetry;
written last). `reporting.load_run(dir)` reads it back. A run dir that cannot be created is recorded in
`provenance.extra.notes`; the APIs still return a result.

## UI events (`events.py`, ticket M7)

The agent UI (M8) replays `runs/ui/<run>/events.jsonl` (schema `schemas/ui_events.py`) and `state.jsonl`. The
orchestrator's emit points, all no-ops without an emitter:

* `execute_skill` (API-2): `skill_start`, one `detector_status` per detector result in the `ExecutionResult`
  (`pick_detector` -> `pick`, `container_detector` -> `container` (the place success authority), `basket_detector` -> `basket` (the older inside-the-basket check), press `detector` -> `button`) and `skill_result`
  (status, typed error, failure mode, scalar metrics, `grasp_mode`, `why`: `executor` = the dispatch path that
  ran (`executor_path(skill_id)`: `pick` / `walk` / `play_motion` / `ready` / `mechanical` / `walk_bank_step` / `press` / `skill_executors:<id>`, read
  from the same override layer and catalogue executor kinds (`configs/skills.yaml`) that the dispatch uses),
  `motion_source` from API-1's provenance, `profiles` (API-1 profile / variant, pick profile),
  `files` (motion clip, telemetry, run folder), condition; wave6: `motion_mode`, `motion_text` + `motion_text_source`
  = the text DreamControl sampled from and whether it was the agent's, `motion_prompt`, `motion_fallback`,
  `generation_s`). Every `skill_start` gets its `skill_result`: an executor
  that raises gives an ERROR result, and a payload that cannot be built gives a minimal one (the failure is counted
  in `emitter.errors`). `detector_status` carries the detector's echoed scalar `thresholds`;
  the press path's `target_source=perception` also emits `perception_result` (`source: skill_target`);
* the pick's API-1 requests (`pick/motion_source.py`, wave6): `generation_status` `requested` -> `done` / `failed` with
  the mode, the source that served, the text DreamControl got and the elapsed seconds;
* `execute_skill` also emits the call's pipeline stages (`skill_stage`, `stages.py`), after its `skill_start` and
  before its `detector_status` / `skill_result`.
  - Pick: approach, plan, generate, refine, track, grasp, verify. Place: plan, track, refine, release, verify. Other
    skills: generate / track / execute.
  - They are built from the `ExecutionResult` and the rows of the call's `telemetry.npz` after the `skill_start` sim
    time (the file is cumulative since reset).
  - `pick/execute.py` emits `running` markers for `generate` (before API-1) and `track` (before `sim.execute`) and
    records them (`stages.mark_running`); a marker that no final stage replaces (the call raised or returned first)
    gets a `failed` stage from `execute_skill` before the `skill_result` (`stages.close_running`).
  - Physics grasp (`grasp_mode: physics`, finger telemetry) gives a "fingers (physics)" grasp stage, the attach path
    is unchanged; `extra.camera_check` (camera completion check) fills the verify stage (contract in `stages.py`).
  - It records what the stages read: `extra.api1.{selected_index, stage_timings, candidates}`, and
    `extra.pick_segment` `{start_step, steps}` (the window of the track / grasp stages);
* `SkillToolEnv.perceive`: `perception_result` with the backend / algorithm the configuration chose
  (`perceiver_info`: `gt` / `GTPickPerceiver` for the privileged scene graph), then the `perceive` / `segment` /
  `localize` stages (`stages.perception_stages`). A camera backend shows its masks and pixel -> world numbers there by
  exposing `last_stage_info` (contract in `stages.py`); the wording follows the backend (`gt` privileged scene graph,
  `oracle` privileged segmentation ids, others `camera (<backend>)`), and the perceiver's `fixture_classes` rows are
  labelled `sim_privileged (layout fixture)`;
* `SkillToolEnv.perceive` / `locate` / `inspect`: one `sensor_call` each, inside the tool call (`sensor_calls.py`:
  the camera frame written once to `<run>/sensors/s<NNN>/`, the objects as overlays - mask, box, projected point,
  label - for the page to draw; gt perception: the scene graph as privileged values). A failing builder never breaks
  the tool (kept on `em.errors`);
* pick runtimes (`IsaacPickRuntime._after_step`, `KinematicPickRuntime._advance`): `StateSampler` rows at
  `events.state_hz` of sim time when `sim.state_sampler` is set (one attribute check per step otherwise);
* `RunVideoMixin`: `video` start / stop events; `video_frame_index()` is stamped on every event (`video_frame`), so
  the UI shows mp4 frame `video_frame - 1` next to the chat card. `attach_events(..., stop_video_on_complete=True)`
  registers `sim.stop_video` as a `task_complete` hook: the video stops (and its stop event is written) just before
  `task_complete`, so `task_complete` stays the last event; the episode's later `stop_video()` / `close()` finds
  nothing recording. To pass `stop_video(**extra)` yourself, attach with `stop_video_on_complete=False` and register
  `emitter.on_task_complete(lambda: sim.stop_video(success=...))`.

```python
from agentic_humanoids.common.events import EventEmitter, StateSampler
from agentic_humanoids.orchestrator.events import attach_events
run_dir = run_dir_for("<run>")                                                   # common.events: runs/ui/<run>
em = attach_events(runtime, EventEmitter.for_run(run_dir), StateSampler(run_dir))   # sim time + video frame bound
env = SkillToolEnv(runtime); AgentLoop(provider).run(instruction, env)              # the loop finds env.events
```

Measured (CPU, `tests/unit/test_ui_events.py::test_kinematic_fake_three_cube_sort_writes_valid_events`, bluesclues,
`logs/m7fix_suite_after.log`): a scripted 3 x (`pick_side_table`, `place` into the basket) on the kinematic fake
(`t_sort_probe` layout 0, robot reset at the first cube's pick stance, no walking) writes an `events.jsonl` that
validates, with every invariant holding. Skill outcomes in that run: pick 1 SUCCEEDED, place 1 SUCCEEDED, pick 2
SUCCEEDED, place 2 ERROR (`ik`: no hand pose over the container opening), pick 3 TASK_FAILED (`grasp_window`), place
3 SUCCEEDED. `t_sort_probe` has one basket; the colour sort into three buckets needs M5's `sort_scene`, which is not
on main yet, so the plan's "kinematic-fake sort" is covered here as a 3-cube pick-and-place, not a colour sort.

## Run videos (`video.py`, `configs/ui.yaml` `video`)
Both Isaac runtimes (`isaac_runtime.IsaacButtonRuntime`, `pick.runtime.IsaacPickRuntime`) mix in `RunVideoMixin`. A
runtime records only when asked: `video="auto"` or a `sim.cameras.VideoSession` (`make_video_session(scene_kind)`,
built before SONIC launches so the Isaac RTX cameras are part of the scene). The default `video=None` adds no cameras
and leaves Kit's render settings alone. The recording scripts opt in: `pick_run.py`, `run_play_motion.py`,
`run_nl_demo.py` (through `build_pipeline(video=...)`). A runtime with perception's RTX torso camera gets no video
unless `video.record.with_perception: true` (`video.runtime_video`; why: [docs/modules/orchestrator.md](../../../docs/modules/orchestrator.md)).

```python
rt.start_video("<run>/video", run="t_sort_probe_L0_s0")   # Isaac RTX world (+ close-up for pick scenes), 1280x720, 25 fps
rt.set_video_label("skill", "place")                        # banner label; the segment name is shown as `phase`
rt.add_video_overlay(lambda ctx: [f"step {ctx['step']}"])   # generic hook: extra banner lines per captured step
rt.stop_video()        # -> world_camera.mp4, closeup_camera.mp4, composite.mp4, provenance.json (source, why)
```

While the attachment grasp holds an object the banner reads `ATTACHED: <obj> (sim weld, not a physical grasp)`.
`execute_pick_skill` sets the `skill` label itself. On hosts without Isaac RTX (no `AH_ISOLATE=bwrap`, or a blocked
driver) the same calls produce the MuJoCo replica, every frame labelled `KINEMATIC REPLAY - no physics`. Scripts that
record: `scripts/orchestrator/pick_run.py` (`<out>/<run_id>/video/`), `run_nl_demo.py` (`<out>/<case>_s<seed>/video/`),
`run_play_motion.py` (`<out>/video/<clip>_s<seed>/`); each has `--no-video`. Details and measured cost:
[`sim/cameras/README.md`](../sim/cameras/README.md).

## Subtask chain with automatic checks (wave7; `subtasks/`, `configs/orchestrator/subtask_checks.yaml`)
A pick (and a place) can run as a chain of subtasks instead of one open-loop motion. Each subtask gets fresh
perception, its own motion generated from the robot's **current measured state**, the robot executes it, then the
subtask's checks (plain code verifiers) run before the next subtask. The first failed check stops the chain.

| skill | subtasks (motion) |
|---|---|
| pick (`pick_side_table`; real `pick_stand`) | stance (walk only if out of reach) -> approach (DreamControl whole-body reach to a pre-grasp point `pre_grasp_standoff_m` 8 cm off, with the agent's `motion_prompt`) -> pre_grasp (IK correction from the measured palm to the freshly perceived target) -> close (IK stroke + hand close) -> lift (IK, 6 cm) |
| `place` | transport (IK) -> lower (IK) -> release (hand open) -> retreat (IK) |

Checks (YAML: `check`, `sensors`, `when`, `error_code`, thresholds):

| check | id | sensors | passes when |
|---|---|---|---|
| C1 target fresh | `target_fresh` | camera | object moved <= 2 cm since the plan |
| C2 stance | `stance` | camera, odometry, imu | object inside the reach band, tilt <= 10 deg |
| C4a approach | `approach_window` | joint_encoders, camera | palm 2-15 cm from the grasp point (HERO window) |
| C4 pre-grasp | `palm_to_target` | joint_encoders, camera | palm <= 3 cm from the fresh pre-grasp point, hand <= 25 deg off |
| C5 contact | `contact` | hand_force | >= 2 fingers over 0.5 N (sim) / 150 raw FORCE_ACT (Inspire); attachment grasp: the weld (disclosed) |
| C6 lift | `lift` | camera, joint_encoders | object rose >= 3 cm, palm-object lag <= 2 cm |
| C7 transport | `in_hand` | camera, joint_encoders, hand_force | held, object <= 12 cm from the palm |
| C8 place | `placed` | camera, container, hand_force | object inside the container footprint, released |

* **Sensors**: `subtasks.sensors.SensorSource` = anything with `read(name, **args) -> dict` (the wave7 sensor
  registry has this shape and replaces the adapters). Real G1: `real.subtask_runner.RealSensorSource` (rt/lowstate
  joints + FK palm at the feet/IMU pelvis, IMU tilt, Inspire `FORCE_ACT`, head-camera `locate`; every read logged with
  its camera evidence; no ground truth). Sim: `SimSensorSource` + `GroundTruthSensorSource` (privileged state grades
  every check: `gt_passed`, `agree`, `check_accuracy`).
* **Limits (code-enforced, `limits`)**: a retry identical to the failed attempt (same target incl. aim offset, stance,
  hand, grasp yaw, subtask) is refused before anything moves (`INVALID_REQUEST`, `reason: identical_retry`); at most 3
  replans per object (`TARGET_UNREACHABLE`, `replan_budget_exhausted`, `escalate: true`); the same (subtask, check)
  failing 3 times sets `escalate: true`.
* **What the agent sees**: `ExecutionResult` `SUCCEEDED` / `TASK_FAILED` (`ERROR` when nothing moved); the error
  message names subtask, check and numbers ("pick_side_table(cube) stopped at pre_grasp: pre_grasp failed: palm 4.1 cm
  left, 2.3 cm short, 0.0 cm high: 4.7 cm from the pre-grasp point (limit 3.0 cm)"); `error.detail`: `failed_subtask`,
  `failed_check`, `m_<measured>`, `t_<threshold>`, `escalate`, `replans`; `provenance.extra.subtasks` (per subtask ok
  + each check's verdict and message, also `ToolResult.data["subtasks"]` in `SkillToolEnv`). Options:
  `subtask` (run one), `from_subtask`, `aim_dx_cm` / `aim_dy_cm` / `aim_dz_cm`, `hand`, `grasp_yaw_deg`, `motion_prompt`.
* **UI**: each subtask = `skill_stage` (`running`, then `ok` / `failed`; additive `subtask`), each check =
  `detector_status` `check:<id>` (additive `subtask`, `message`, `sensors`, `gt_passed`), drawn as a chip with the
  message.
* **Where it runs**: real G1: `real.subtask_runner.attach_subtask_chain(executor, RealSubtaskBackend(sensors, cfg,
  generate=..., execute=..., walk=...))` routes `RealPressExecutor`'s pick / place through the chain (`generate` /
  `execute` / `walk` are injected: live API-1 DreamControl, export + gantry checks + stream on the robot, SONIC planner
  walk; without the attach the one-shot reference folder is planned as before). Sim: `enabled: false` (default) keeps
  the one-shot `pick.execute`; `enabled: true` or `SkillRequest.options["subtask_chain"] = true` runs
  `subtasks.sim_backend.execute_sim_chain`.
* **Not verified**: nothing of the chain has run on the robot or in Isaac; only CPU unit tests with fake sensors /
  a fake robot (`tests/unit/test_subtask_checks.py`). The agent tool schema does not expose `subtask` / `aim_*` yet
  (catalogue change in `configs/skills.yaml` + its snapshot test).

## Retry policy (079, `configs/orchestrator_retry.yaml`)
| code | action |
|---|---|
| GENERATION_FAILED, NO_FEASIBLE_CANDIDATE | regenerate with a new seed, 3 attempts |
| TIMEOUT | 1 retry | 
| SERVICE_UNAVAILABLE | backoff 1 s / 2 s, 3 attempts |
| PERCEPTION_FAILED | recapture once after a 0.5 s settle |
| AGENT_INVALID_OUTPUT | ask the agent again once |
| ROBOT_FELL, TRACKING_FAULT | abort (no retry: it would hide failures) |
| INVALID_REQUEST, UNKNOWN_SKILL, TARGET_UNREACHABLE, SIM_ERROR, INTERNAL | terminal |
| AMBIGUOUS_INSTRUCTION | NEEDS_CLARIFICATION |
`benchmark_mode: true` disables all retries; every retried error is kept in `TaskResult.errors` with `detail.attempt`,
and every retry is a `{"event": "retry", "attempt": k}` row in the state log. Per-state timeouts (078):
`state_timeouts_s` in `configs/orchestrator.yaml`, loaded by `InstructionRuntime.from_orchestrator`.

## Files
| file | purpose |
|---|---|
| `config.py` | `OrchestratorConfig` (`configs/orchestrator.yaml`) |
| `play_motion.py` | API-2 `play_motion`: one named SONIC example clip, open loop, success = finished without a fall (155) |
| `executors/free_motion.py` | API-2 `free_motion` (M3): text -> API-1 (no target) -> SONIC, `fall_guard`, root-relative MPJPE; registered at package import |
| `wrist.py` | API-2 `rotate_wrist` (wave2): mechanical wrist rotation from the current pose (minimum jerk, joint-limit clamp, closed-loop correction), no reset, registered at package import |
| `agent_env.py` | `SkillToolEnv`: the agent loop's `ToolEnv` backed by API-2 `execute_skill` on a pick runtime (agent -> pick / rotate_wrist / place in sim); `events=` attaches a UI emitter, `perceive()` emits `perception_result`, `perception_info()`, `grasp_mode`; tool results carry `motion` (source, DreamControl text, prompt applied; wave6) |
| `events.py` | UI event wiring (M7): `attach_events(runtime, emitter, state_sampler=None, *, stop_video_on_complete=True)` (``extra["events"]``, sim time, video frame, video stop before `task_complete`, `sim.state_sampler`), `perceiver_info(perceiver)` (backend / algorithm / class), `perception_fields`, `skill_result_fields`, `detector_events`, `DETECTOR_KEYS` |
| `geometry.py` | pelvis / robot_base frames, world<->pelvis, hand contact patch |
| `motion_ops.py` | dwell, approach truncation (+stand blend, arm-raise onset, walking arm pose), reach arm lead-in from the measured arms (`fit` cut / pad), whole-body lead-in (`body_leadin_motion` pre-pose, `blend_body_from`), segment hand-off from the last tracked reference (`handoff_reference`, `reference_lead_in`), `prepend_frames` (frame numbers shifted), `pelvis_pitch_deg`, re-anchoring, tracker arguments |
| `clearance.py` | hand clearance from the button face plane before the pre-press point (`enforce_clearance`), stroke on the press normal |
| `press_clip.py` | press-frame selection, pre-press + straight IK stroke, `restroke` (servo; optional `standoff_m` / `q_back` / `stroke_frames`), `retreat_press_block` (clearance guard), `front_depths(_q)` |
| `motion_bank.py` | stand-in-place press bank reader + contact index |
| `sources.py` | API-1 source (`press_button_stand`; library or HTTP transport, modes, all-candidates for E2; left targets by mirroring, `request_for(side=)`), fallback chain |
| `left_hand.py` | left-hand presses: `MirroredSource` (right-handed source -> left clips), `press_hand` (hand rule), mirrored standoff / reach box |
| `regrounding.py` | 139: plan in the measured pelvis frame, IK, contact + posture gates, reach escalation, 037 verdict, E2 candidate |
| `ik_reach.py` | 147: IK-only reach reference (min-jerk to an arm IK solution, fingers along the press) = condition C5 |
| `drift_warp.py` | 152: arm re-IK / heading warp of the remaining reference; `ArmServo` (pre-press hand feedback + opt-in executed clearance guard, `frame_step`); `on_step` callbacks |
| `approach.py` | 140: standoff state (per hand), walk bank (double-support stops; foot-displacement index `feet_index` / `best_feet`), approach selection, corrective-step policy, `feet_midpoint` |
| `runtime.py` | `SimRuntime` protocol, step recorder, segment result |
| `isaac_runtime.py` | SONIC + button wall + in-loop detector (GPU); last tracked reference frame (`reference_frame`); run video (`RunVideoMixin`) |
| `stages.py` | UI pipeline stages of a skill call (`skill_stage` events): `pick_stages`, `place_stages`, `generic_stages`, `stages_for_result`, `result_stages` (live), `perception_stages` (+ the `last_stage_info` camera contract), `call_rows` (a call's rows of the cumulative telemetry), `pick_start_step`, `track_numbers`, `FrameIndex` (sim time -> run video frame), `running_stage`, `mark_running` / `close_running`, `physics_grasp_stage`, `camera_check_stage`, `emit_stages` |
| `sensor_calls.py` | `sensor_call` events (sensor reads inline in the chat): `sensor_call_fields` (any sensor), `camera_sensor_call` (image + masks + overlays), `scene_graph_sensor_call`, `perceiver_sensor_call`, `reading_sensor_call` (a `perception.sensors` reading: LiDAR plot PNG, values for the force-bar / IMU-level cards), `tabletop_objects`, `emit_sensor_call`, `run_folder_of`; config `configs/ui.yaml` `sensor_calls` |
| `video.py` | run videos of the Isaac runtimes: `make_video_session`, `runtime_video` (opt-in, perception-safe), `RunVideoMixin` (`start_video` / `set_video_label` / `add_video_overlay` / `stop_video`; `video_frame_index()` and `video` start / stop UI events) |
| `skill_executors.py` | registry of skill executors: a new skill plugs into API-2 / API-3 with `register_skill_executor` |
| `pipeline.py` | `configs/pipeline.yaml` (`configs/pipeline_sort.yaml`) -> wired API-3 runtime: task (button / pick / sort), agent provider, perceiver (gt or live camera), motion source |
| `live_perception.py` | API-3 perceiver on live Isaac RTX torso-camera frames (perception backends; bwrap); `make_c3p_runtime` (C3p: fiducial in view, capture retries, `orch.extra["c3p"]` handles) |
| `fakes.py` | kinematic test double + synthetic press clip (CPU) |
| `metrics.py` | press metrics, error decomposition, Wilson CI |
| `execute_skill.py` | API-2 (dispatch: registered executors, then the catalogue `executor.kind` of `configs/skills.yaml`, then the press path) |
| `executors/` | executor-kind registry (`__init__.py`), built-in kinds (`builtin.py`), `return_to_ready` (`ready.py`), container lookup of `place` (`place.py`, `container_inner_aabb`) |
| `world.py` | `world_state(sim, prev)`: `schemas.WorldState` from a pick runtime (gt); `containers_of(spec)` |
| `pick/` | pick / place skills (`execute_pick_skill`, attachment grasp, `configs/orchestrator_pick.yaml`); own `pick/README.md` |
| `press_clip.py`, `motion_bank.py`, `sources.py` | see above |
| `state_machine.py` | 078: `STATES`, `TRANSITIONS`, `StateMachine`, `CancelToken`, `Clock` / `FakeClock` |
| `retry.py` | 079: `RetryPolicy` (`configs/orchestrator_retry.yaml`) |
| `reporting.py` | 080: run directory writer, `load_run` |
| `execute_instruction.py` | 081: API-3, `InstructionRuntime`, `AgentCallConfig`, `GTButtonPerceiver` |
| `cli.py` | 077: `run-skill` / `run-instruction` |

Scripts: `scripts/orchestrator/{build_press_bank.py (trajgen), run_button_experiment.py, run_nl_button.py, run_nl_demo.py + render_nl_demo.py
(end-to-end skills demo through API-3, `configs/demo_nl_skills.yaml`; stages from `configs/pipeline.yaml`),
run_full_pipeline.sh (everything live: Claude agent, live camera, live API-1), run_m2e_m3d.sh,
run_checks_gpu.sh, render_press_clip.py, summarize_runs.py, smoke_execute_skill.py, smoke_stream1.py, ah.sh, probe_runtime.py,
analyze_approach_arm.py (walk-up press diagnostics: press events by phase, pre-stroke pushes, lead-in pelvis displacement,
stance at the hand-over, pressing hand + contacting link, press depth in the stroke window (hand front, commanded on the
measured pelvis), stroke follow, corrective-step foot displacement; `--summary`), analyze_handoff.py (segment
hand-off settings compared on paired runs: `q_ref` step at each boundary, knee speed, robot / reference jerk RMS,
success), diag_c3p_landmarks.py (C3p: label pixels,
fiducial read-back, camera vs FK per reset; RTX, bwrap), run_play_motion.py + render_play_motion_clip.py (`play_motion`), rotate_wrist_run.py (`rotate_wrist` Isaac validation:
standing rotations, pick -> rotate -> place, and the agent loop driving it through `SkillToolEnv` (`--only agent`);
Isaac RTX video per episode with `--video`),
pick_run.py, sort_run.py (M5 scripted colour sort, see `pick/README.md`), pick_report.py, pick_compare.py, pick_render_clip.py, pick_ground_workspace.py, pick_walk_calibration.py
(pick / place, see `pick/README.md`), smoke_api1_live.sh (live API-1 reach escalation), rehearse_offline.sh (CPU-only
rehearsal)}`; `run_button_experiment.py --runtime c3p --dr on|off --conds c3p`
runs C3p presses.

## Tests
```bash
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest tests/unit/test_orchestrator_*.py \
    --doctest-modules src/agentic_humanoids/orchestrator -q -p no:cacheprovider          # CPU, ~1-2 min
OMP_NUM_THREADS=4 .envs/sonic/bin/python -m pytest -q tests/unit/test_run_video.py   # run videos with fake cameras (CPU)
OMP_NUM_THREADS=4 scripts/remote/clifford/run_job.sh 6 logs/orch_test_sim.log .envs/sonic/bin/python -m pytest \
    tests/sim/test_orchestrator_sim.py -m sim -q -p no:cacheprovider                    # GPU, Isaac + SONIC
```
Always cap BLAS threads (`OMP_NUM_THREADS`): on a loaded host the IK's small solves otherwise spin dozens of threads.
One-time bank build (trajgen env): `JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/orchestrator/build_press_bank.py`.
Reach lead-in fix: `tests/unit/test_orchestrator_reach_leadin.py` (whole-body blend continuity, pre-pose, stand tilt,
clearance, re-fit / late re-plan on the fake's pitch-lurch model, corrective-step policy and execution; fix pass: the
pre-press retreat (ramp, restroke, constant-speed stroke, unchanged restroke defaults), the executed clearance guard on
a leaning pelvis / measured overshoot / bounds / switches, opt-in wiring, passive when clear (identical execution) and
acting on the fake's forward drift with `KinematicRuntime(chain_swaps=True)`, corrective-step pass logs).
Segment hand-off and arm lead-in length: `tests/unit/test_orchestrator_handoff.py` (defaults unchanged; reference
lead-in continuity, frame-0 landing and shifted frame numbers; the hand-off step through the tracker's own resampler and
lead-in, measured vs reference; two recorded E3 reaches reproduced exactly and made continuous, skipped without
`runs/E3_m4r5`; the fake's `lead_in_from=reference` and API-2 presses in both modes; open-loop (`align=False`) lead-ins
blending pelvis xy / yaw from the reference, in `motion_ops`, the fake and the Isaac runtime wiring; the whole-body
pre-pose and in-clip blend starting at the tracked reference; `execution.ground_fix_m` removed once; the online
correctors' step map when slowed down; `pad` on a short hold: full lead-in, clip unchanged after it, frame numbers
shifted; no-op on a long hold; API-2 presses with `pad`).
Pre-freeze round: `tests/unit/test_orchestrator_prefreeze.py` (mirrored source: mirrored request, mirrored clip, FK
symmetry, left plan from a right-handed source, explicit side; hand rules incl. the wall frame; left press on the fake
and the switch off; API-1 left requests; mirrored standoff; C3p fiducial placement; stroke follow at the stroke start /
in the dwell / bound / switch off / deeper on the fake with backward drift; foot-matched corrective stops and measured
foot displacement; the real walk bank excludes bp_12's half step; eval requests: ambiguous motion-source words,
API-1 candidate index).

Executor kinds (M4, G1): `tests/unit/test_orchestrator_executor_kinds.py` (catalogue -> registered kinds, override layer wins,
UNKNOWN_SKILL vs not-executable unchanged, kind exceptions -> ERROR, `return_to_ready` on the fake and without a
simulator), `tests/unit/test_skill_catalogue_single_source.py` (every kind from the catalogue; dispatch outcomes vs a frozen main snapshot); WorldState / sort scene / scripted sort: `tests/unit/test_pick_sort_scene.py`.

`rotate_wrist`: `tests/unit/test_rotate_wrist.py` (reference holds the other joints, minimum jerk within the speed
limit, MJCF clamp, no reset, relative / absolute targets, fall, ground fix once, `hold_from`, closed-loop correction,
attached object turning with the palm and `last_reference` for place, success vs the requested angle /
`TARGET_UNREACHABLE` at the limit, correction clipped to the margin-shrunk limits, `open_loop` flag, control period from
the runtime, one angle bound shared with the agent schema); `tests/unit/test_orchestrator_agent_env.py` (`SkillToolEnv`:
loop calls reach API-2 verbatim, limit / unknown-object failures, grasp disclosure); `tests/sim/test_rotate_wrist_sim.py`
(Isaac: standing right roll +90 and back, and one agent-loop call, bounds from `standing_v2`).

## Extending this module
- **New executor kind / remap a skill:** see "Executor kinds" above (`register_executor_kind` + the skill's `executor` in `configs/skills.yaml`).
- **New skill:** write `run(req, runtime) -> ExecutionResult` (never raise; return structured `ErrorInfo`) and an optional
  `validate(req) -> ErrorInfo | None`; register an executor kind for it (`executors.register_executor_kind`) and name the
  kind in its `configs/skills.yaml` entry (`executor.kind`), which also carries what the agent sees (`agent`,
  `semantics`). `skill_executors.register_skill_executor(skill_id, run, validate)` still works as an override layer
  (plug-ins, tests): `validate_request` and `execute_skill` consult it before the kind. Put tunables in a new
  `configs/orchestrator_<skill>.yaml` with a pydantic model (pattern: `play_motion.py`).
- **New condition:** add a preset to `conditions:` in `configs/orchestrator.yaml` (`closed_loop` + dotted `set:` overrides);
  no code change unless it needs a new switch.
- **New API-3 state:** edit `STATES` / `TRANSITIONS` in `state_machine.py` together with `state_timeouts_s`; tests in
  `tests/unit/test_orchestrator_state_retry.py` check the edges.
- **New retry rule:** `configs/orchestrator_retry.yaml` (keyed by `ErrorCode`), `retry.py`.
- **New perceiver / agent provider / motion source:** wired from `configs/pipeline.yaml` by `pipeline.build_pipeline`;
  perceivers implement the `execute_instruction.Perceiver` protocol and must not depend on a specific perception backend.
- Tests: CPU unit tests against `fakes.make_fake_runtime()` in `tests/unit/test_orchestrator_*.py`, a sim test in
  `tests/sim/` for runtime changes. Keep the contracts: `CanonicalMotion` (wxyz, 29 joints), results never raise, the
  run directory's `manifest.json` written last.

## Requests from other modules
- From eval (sort benchmark, M11 review), for `scripts/orchestrator/sort_run.py` and `orchestrator.pick.sort`; open,
  not implemented (eval works around them, see `src/agentic_humanoids/eval/README.md` "Sort MVP benchmark"):
  1. **One snapshot per launch.** `sort_run.py` rewrites `<out>/config_snapshot.json` on every launch, `--resume`
     relaunches included, so episodes of earlier launches lose their flags. Keep every launch: append the snapshot,
     with a `launch_id` (e.g. start time + pid) and the git sha, to `<out>/config_snapshots.jsonl` (keep
     `config_snapshot.json` as the latest for compatibility), and write that `launch_id` into every row (TIMEOUT rows
     included). The benchmark can then check each episode against the flags it actually ran with instead of dating
     run directories by modification time.
  2. **The model that ran, in the row.** `run_agent_sort` writes `agent.model = getattr(provider, "model", None)`, the
     *configured* model (None for `claude_cli` = the CLI default), and `summary.json` says `claude_cli (None)`. Also
     record the models that answered, e.g. `agent.models_used` = the distinct `LoopResult.turn_usage[].model` values
     (`claude_cli` fills them from the CLI's `modelUsage`), keeping `agent.model` as the configured value.

## Known limits
- Left-hand presses are mirrored right-hand clips (`press.allow_left_mirror`, default on; pre-freeze round):
  stand y +0.20, z 0.90-1.10 x 2 seeds 6/6 with the left hand (right
  hand across the body: 3/6), walk-up to 3 mirrored targets x 2 seeds 6/6 (mirrored walk clips; with the right-hand
  clips the approach overshot left, 2/3). A button within 0.10 m of the centre line keeps the right-hand standoff.
- C3p: the wall fiducial is placed in the camera's view (`c3p.marker_placement: view`); estimate 8/8 with DR on / off
  (within 0.6 mm of the simulator pelvis). Without the servo (C3, C3p) presses at z 1.30 miss on both sides (SONIC's
  raised-arm tracking, 100-140 mm); C3+S2 / C3p+S2 press there.
- The approach is the walking prefix of DreamControl walk-up clips; SONIC walks short and short truncated walks move
  little, so far targets can need 2-3 iterations (and the reach then works near the edge of the IK range).
- Clip source in the M2E runs is the DreamControl `Button_Press_real2` bank + IK (API-1 generation takes minutes per
  request); `provenance.extra.motion_source` records it per run.
- Results (measured, fix pass 2, DR off, before the stream-1 approach changes): walk-up 6 targets x 3 seeds: C1 0/18, C3 15/18, C3+S2 16/18 (060.1 baseline 1/6);
  stand 5 x 3: C1b 3/15, C3 5/15, C3+S2 15/15; API-3 at z 1.0-1.3 m: C3+S2 6/10, C3 1/10
  (`docs/results.md`). Standing, the limit is SONIC's arm tracking error
  (50-120 mm at z >= 1.0 m), not drift; the servo (S2) is what removes it.
- Bank + 25 cm IK radius reach buttons up to about 1.2-1.25 m; above that the reach escalates (0.30 m radius, then API-1) and the
  press is executed; targets outside the 037 reachable set are answered `out_of_workspace` and never executed. Measured (stream 1,
  one run each): stand z 1.30 pressed, z 1.33 missed (SONIC arm tracking at height, 110-220 mm); API-3 z 1.25 / 1.30 pressed.
- Approach failure modes seen in v4 (a fall during a second walk with a 2x command, a stop out of reach after 3 walks, a stop with the
  button too close) are addressed by the 140 fixes above (those cases now press; API-3 10 seeds 9/10);
  left: a button far to the side (~0.4 m lateral after the first walk) because the walk clips only walk forward.
- Approach-arm fix (7 targets x seed 0): no raised-arm hold and no arm
  drop at the reach start any more. The remaining 30-40 mm pelvis sway at the reach start (pelvis-pitch step) is handled by
  the reach lead-in fix (7 targets x 3 seeds): first activations before
  the planned stroke 4/20 -> 0/20, post-plan pelvis sway median 19 -> 7 mm, success 20/21 both. The 3/20 late
  activations (bp_11 s1 / bp_15 s1 shallow: hand 5.1 / 4.3 mm past the face; bp_7 s1 a lateral miss) and bp_12 s0's
  refusal (a pelvis-matched corrective stop that only leaned the pelvis) are addressed by the pre-freeze round: stroke
  follow + foot-matched corrective steps, regression 21/21, first activation in the stroke 20/21 (bp_7 s1 is still a
  lateral miss), hand front >= 6.0 mm. Cost: the dwell push moves the pelvis back more (median 7.7 vs 5.7 mm, worst
  26.7 mm when the hand never gets 8 mm deep and the push runs to its 30 mm bound). The executed hand keeps < 30 mm
  clearance in most runs (see Clearance; opt-in guard); the flow can still discard a plan that passed before its own
  pre-pose (reach lead-in fix report).
- The fake runtime is a kinematic model for control-flow tests, not a physics claim.
- Request from eval (failure modes): `workspace_verdict` (the 037 check before moving) and API-1's reachable-set gate
  (`motiongen.api.check_reachability`) query different points, so near the workspace boundary a request can pass here and
  be refused by API-1 (`TARGET_UNREACHABLE` / `out_of_reach`). In M4 this cost 38 runs: three stored candidate sets,
  generation seed 1, which passed here with a 1.1-4.7 cm margin and were 0.1-8.6 mm outside API-1's set. Aligning the two
  query points is open.
- Observation from eval (E1W, post hoc): after a closed-loop walk-up, 19 of 140 runs were refused with
  `TARGET_CORRECTION_TOO_LARGE`, the needed IK correction being 0.25-0.35 m against `regrounding.ik_max_correction_m` =
  0.25 m (17 of them within 0.30 m, the motiongen default). Standing, the same refusal occurs only with 0.27-0.70 m
  corrections. Whether a 0.30 m cap after walk-ups would press is not measured.
- Simulator stalls: twice a run never finished (a ground pick, and a stand-in-place button press). The process stayed
  alive with its main thread blocked, one worker thread spinning and the GPU idle; the cause is not established.
  `scripts/orchestrator/run_button_experiment.py` and `scripts/orchestrator/pick_run.py` therefore take
  `--run-timeout-s S` (a `common.watchdog.RunWatchdog` ends the process with exit code 75 after recording a `TIMEOUT`
  row; in pick summaries it counts as an unsuccessful run with `failure_mode: timeout`) and `--resume` (skips runs
  already in `rows.jsonl`, which both scripts now write as each run finishes); relaunch with `--resume` while the exit
  code is 75. The benchmark sweep worker times runs out with
  `SIGALRM`, which a stall inside native code would not interrupt; no benchmark run has stalled so far.
