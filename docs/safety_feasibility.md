# Simulation safety and feasibility thresholds (ticket 012)

Every numeric threshold that decides whether a reference motion is feasible, whether a running simulation is aborted,
or whether a run counts as a fall or a success. Simulation only: there is no hardware safety here.

The table is the single place to read these numbers. Each value is **implemented** in the file or config model named in
`where`; `tests/regression/test_safety_spec.py` parses this table and fails if any value differs from the code, so the
doc and the implementation cannot drift apart. To change a threshold, change it in `where` and in this table together.

Columns: `check` (what is tested), `value`, `unit`, `where` (implementing config or model), `on violation`
(`error` = reject / abort, `warn` = report and continue, `metric` = recorded only, `stop` / `abort` = runtime action),
`consumer` (ticket that uses it), `validate_in` (ticket whose run or test validates the number).

| id | check | value | unit | where | on violation | consumer | validate_in |
|---|---|---|---|---|---|---|---|
| S-01 | reference joint position beyond the joint limit | 0.001 | rad | configs/adapter (validation.limit_tol_rad) | error | 043 | 043 |
| S-02 | reference joint closer to a limit than this margin | 0.02 | rad | configs/adapter (validation.limit_margin_warn_rad) | warn | 043 | 043 |
| S-03 | reference joint speed above this fraction of the velocity limit | 0.8 | fraction | configs/adapter (validation.vel_warn_fraction) | warn | 043 | 043 |
| S-04 | smallest joint velocity limit (G1 asset) | 20.0 | rad/s | adapter.validate.velocity_limits() | error | 043 | 043 |
| S-05 | largest joint velocity limit (G1 asset) | 37.0 | rad/s | adapter.validate.velocity_limits() | error | 043 | 043 |
| S-06 | per-frame jump: speed above this factor times the velocity limit | 2.0 | factor | configs/adapter (validation.jump_speed_factor) | error | 043 | 043 |
| S-07 | reference joint acceleration | 800.0 | rad/s^2 | configs/adapter (validation.acc_warn_rad_s2) | warn | 043 | 043 |
| S-08 | reference root linear speed | 3.0 | m/s | configs/adapter (validation.root_lin_speed_max_m_s) | error | 043 | 043 |
| S-09 | reference root angular speed | 6.0 | rad/s | configs/adapter (validation.root_ang_speed_max_rad_s) | error | 043 | 043 |
| S-10 | reference duration minimum | 2.0 | s | configs/adapter (validation.duration_min_s) | error | 043 | 043 |
| S-11 | reference duration maximum | 30.0 | s | configs/adapter (validation.duration_max_s) | error | 043 | 043 |
| S-12 | limit repair: largest overshoot that may be clipped back | 0.1 | rad | configs/adapter (validation.repair_max_overshoot_rad) | error | 043 | 043 |
| S-13 | NaN or Inf anywhere in joints or root | any | count | adapter.validate.check_finite | error | 043 | 043 |
| S-14 | root quaternion sign flip between frames | any | count | adapter.validate.check_quat_continuity | error | 043 | 043 |
| S-15 | strict waist contract: waist roll/pitch differ from 0 | 0.0001 | rad | configs/adapter (strict.waist_tol_rad) | error | 041 | 041 |
| S-16 | foot sole below the ground | 0.005 | m | configs/adapter (contact.penetration_warn_m) | warn | 044 | 044 |
| S-17 | foot sole below the ground | 0.02 | m | configs/adapter (contact.penetration_err_m) | error | 044 | 044 |
| S-18 | foot skating during stance | 0.15 | m | configs/adapter (contact.skate_err_m) | error | 044 | 044 |
| S-19 | stand-in-place clip: foot drift | 0.03 | m | configs/adapter (contact.stand_drift_err_m) | error | 044 | 044 |
| S-20 | ground-height fix added to the root once at import | 0.035 | m | configs/adapter (ground.offset_m) | error | 042 | 042 |
| S-21 | tracker check that the ground fix was applied | 0.02 | m | configs/tracking.yaml (height_check_tol_m) | error | 054 | 054 |
| S-22 | time scaling: largest slow-down factor | 3.0 | factor | configs/adapter (timescale.max_factor) | error | 046 | 046 |
| S-23 | runtime fall: pelvis height below | 0.45 | m | configs/tracking.yaml (guards.fall_z_m) | stop | 058 | 058 |
| S-24 | runtime fall: torso tilt above | 45.0 | deg | configs/tracking.yaml (guards.fall_tilt_deg) | stop | 058 | 058 |
| S-25 | runtime fall: condition must hold for | 0.2 | s | configs/tracking.yaml (guards.fall_hold_s) | stop | 058 | 058 |
| S-26 | runtime fall: pelvis below the reference by more than | 0.2 | m | configs/tracking.yaml (guards.fall_ref_margin_m) | stop | 058 | 058 |
| S-27 | runtime fall: tilt beyond the reference tilt by more than | 30.0 | deg | configs/tracking.yaml (guards.fall_ref_tilt_deg) | stop | 058 | 058 |
| S-28 | runtime joint-limit guard margin | 0.05 | rad | configs/tracking.yaml (guards.limit_margin_rad) | stop | 058 | 058 |
| S-29 | runtime joint-limit guard: condition must hold for | 0.1 | s | configs/tracking.yaml (guards.limit_hold_s) | stop | 058 | 058 |
| S-30 | runtime NaN check on actions and state | true | flag | configs/tracking.yaml (guards.check_nan) | stop | 058 | 058 |
| S-31 | action taken when a guard trips | stop | mode | configs/tracking.yaml (guards.on_trip) | stop | 058 | 058 |
| S-32 | guard evaluation period (one control step) | 0.02 | s | tracking.guards.STEP_DT | stop | 058 | 058 |
| S-33 | SONIC's own eval terminations enabled in the tracker | true | flag | configs/tracking.yaml (sonic_terminations) | stop | 054 | 054 |
| S-34 | SONIC eval termination: anchor position error (not applied as our guard) | 0.25 | m | SONIC terminations/tracking/eval.yaml (anchor_pos) | stop | 054 | 054 |
| S-35 | SONIC eval termination: anchor orientation error (not applied as our guard) | 1.0 | rad | SONIC terminations/tracking/eval.yaml (anchor_ori_full) | stop | 054 | 054 |
| S-36 | SONIC eval termination: end-effector position error (not applied as our guard) | 0.25 | m | SONIC terminations/tracking/eval.yaml (ee_body_pos) | stop | 054 | 054 |
| S-37 | SONIC training termination: adaptive anchor height (not applied) | 0.15 | m | SONIC sonic_release/config.yaml (anchor_pos) | stop | 054 | 054 |
| S-38 | SONIC training termination: foot position (not applied) | 0.2 | m | SONIC sonic_release/config.yaml (foot_pos_xyz) | stop | 054 | 054 |
| S-39 | SONIC action clip | 20.0 | action units | SONIC sonic_release/config.yaml (action_clip_value) | stop | 054 | 054 |
| S-40 | Isaac soft joint limit factor of the G1 asset | 0.9 | fraction | SONIC envs/manager_env/robots/g1.py | stop | 054 | 054 |
| S-41 | contact force counted as touching | 1.0 | N | configs/tracking.yaml (contact_force_threshold_n) | metric | 056 | 056 |
| S-42 | button counted as pressed: cap travel | 0.005 | m | configs/scenes/button.yaml (detector.press_threshold_m) | metric | 085 | 085 |
| S-43 | button press must persist for | 3 | steps | configs/scenes/button.yaml (detector.min_consecutive_steps) | metric | 085 | 085 |
| S-44 | button press attributed to the hand within | 0.15 | m | configs/scenes/button.yaml (detector.hand_attribution_max_m) | metric | 085 | 085 |
| S-45 | commanded press penetration past the cap | 0.0175 | m | configs/orchestrator.yaml (press.penetration_m) | metric | 060.2 | 139 |
| S-46 | fall metric: pelvis height below | 0.45 | m | configs/eval (stability.fall_z_m) | metric | 090 | 090 |
| S-47 | fall metric: tilt above | 45.0 | deg | configs/eval (stability.fall_tilt_deg) | metric | 090 | 090 |
| S-48 | fall metric: condition must hold for | 0.2 | s | configs/eval (stability.fall_hold_s) | metric | 090 | 090 |
| S-49 | re-grounding: largest accepted predicted contact error | 0.03 | m | configs/orchestrator.yaml (regrounding.max_contact_error_m) | error | 139 | 139 |
| S-50 | reachability check before executing a reach | true | flag | configs/orchestrator.yaml (reach.workspace_check) | error | 060.2 | 037 |
| S-51 | arm servo: largest correction offset | 0.12 | m | configs/orchestrator.yaml (servo.max_offset_m) | error | 139 | 139 |
| S-52 | longest executed segment | 40.0 | s | configs/orchestrator.yaml (execution.max_segment_s) | abort | 060.2 | 058 |
| S-53 | API-3 timeout of the EXECUTE_SKILL state | 900.0 | s | configs/orchestrator.yaml (state_timeouts_s.EXECUTE_SKILL) | abort | 078 | 078 |
| S-54 | retry policy after a fall | abort | mode | configs/orchestrator_retry.yaml (ROBOT_FELL.action) | abort | 079 | 079 |

## Notes

- **Two fall definitions on purpose.** S-23 to S-27 are the runtime guard that stops a simulation; S-46 to S-48 are the
  metric `fell` reported in results. Their shared thresholds (0.45 m, 45 deg, 0.2 s) must stay equal:
  `tests/unit/test_eval_fall_consistency.py` fails if S-23..S-25 and S-46..S-48 diverge.
- **SONIC's own thresholds** (S-34 to S-40) are quoted for reference; the tracker keeps SONIC's eval terminations on
  (S-33), and our guards (S-23 to S-31) are an additional layer.
- **Single file vs per-module configs.** The ticket proposed one `configs/tracking/safety.yaml`. The implementation keeps
  each threshold in its owning module's config (adapter, tracking, scenes, orchestrator, eval), and this table plus its
  drift test is the single source of truth. Whether to consolidate into one file is an open question for the user.
