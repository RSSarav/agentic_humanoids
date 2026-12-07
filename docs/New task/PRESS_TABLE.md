# Physical press-table demo and follow-on tickets

## Demo contract for December 6

From the Mac, the operator enters `press table` once with the G1 standing outside arm's reach of a visible table. The robot identifies a clear patch on its top, approaches, stops, measures the target again, presses downward, releases and returns to a stable stance. Bluesclues computes the DreamControl reference and records its provenance. SONIC tracks the reference on the G1. Success requires independent evidence of physical contact and release on that patch. Use a marked, instrumented patch for the first demo and disclose the fixture. An abort or an unavailable measurement gets its own outcome.

## What changed on main

The merge brings in real RGB-D and low-state capture, camera projection checks, API-3 keyword selection, API-1 standing-press bank retrieval with arm IK, SONIC reference-folder export, MuJoCo deployment-binary rehearsal and operator playback/review scripts. The Mac can coordinate capture and file transfer over SSH. The cluster can plan without holding the robot's control loop open. The existing ZMQ transport and the folder playback workflow are separate options. Use the existing folder workflow as the first integration target to limit new dependencies.

Milestone 1 baseline tracking and milestone 2 generation results retain their existing evidence. Milestone 3 gains a real-input planning entry point on main. Milestone 4 gains hardware staging and review tooling on main. The previous audit already counted this branch, so merging it adds no new physical success or workspace coverage. See the [proposal audit](../proposal_audit.md) and [hardware guide](../real_robot.md).

On merged commit `bd50710`, all 14 real-pipeline tests passed on Bluesclues with the released bank installed. A separate synthetic run of the literal instruction returned `TASK_FAILED`, `PERCEPTION_FAILED: no matching object in the scene`, and `ready=false`. The fitted table height was 0.90 m and the only scene object was `box_1`. The current executor selects a point on the near vertical box face. The real profile selects `press_button_stand` and limits leg and root excursions. The sim benchmark also recorded 0/70 successes for the open-loop walk-up under domain randomization. These results make the physical walk-up demo a development target with an uncertain delivery date.

## Tickets for the demo

Each row is independently assignable. Start PT-01, PT-02, PT-04 and PT-05 in parallel. Integrate in simulation at PT-06 before scheduling the physical trials.

| ID and owner area | Deliverable | Depends on | Acceptance check |
|---|---|---|---|
| PT-01 · Perception | Extend the real tabletop perceiver to publish a table surface with stable ID, plane normal, visible footprint and clear patch. Ground the literal instruction against it. | Existing RGB-D capture and plane fit | On saved captures of an empty table and a table with a box, select the visible tabletop in both. Overlay the patch inside the footprint and outside occupied regions. Report ambiguity for two plausible tables or missing depth. |
| PT-02 · Motion generation | Add a downward tabletop press skill to the registry. Use the surface normal, hand geometry and release pose to build and validate a DreamControl reference on Bluesclues. Record source mode, model or bank ID, IK residual and timing. | Existing API-1 and adapter. Develop with fixture targets until PT-01 lands. | On reachable left/right patches at two heights, exported SONIC references approach from above, reach and retract along the intended normal. Reject unreachable patches. Report fresh generation and bank reuse separately. |
| PT-03 · Locomotion | Implement a supported physical approach with a stand-off pose outside the table footprint. Stop, settle, capture again and re-ground in the measured frame. Keep the existing fixed-foot gantry profile for stationary trials. | PT-01, existing simulated approach and re-grounding | From two out-of-reach starts in simulation, enter the reachable stance region, stop outside the table, and compute a new target from the second observation. Lost target, blocked path or failed settle terminates the sequence before pressing. |
| PT-04 · Controller integration | Repair incomplete-playback false passes in the sim gate. Bind reference, model/config, telemetry and review to a unique run ID and content hashes. | Existing gate, export and review scripts | Fail fixtures with a single playing tick, missing height, nonfinite data, truncated telemetry or a different reference hash. Pass a complete matching fixture. Review retrieves the selected run even after another trial. |
| PT-05 · Evaluation | Add independent contact and release scoring for a tabletop patch. Specify sensor, calibration, contact threshold, dwell and release criterion from the fixture before running a trial. Align sensor events with SONIC state. | Can start with recorded signals | Score a hover, a sustained press followed by release, and a stuck-on sensor correctly. Missing evidence yields an unscored trial. Save raw measurements, video and timestamps. |
| PT-06 · Orchestration | Add one Mac task entry point for capture → approach → settle → recapture → cluster generation → reference transfer → SONIC playback → outcome. Return stage and run ID to the caller. | PT-01–05 | Complete the literal command in simulation from outside reach with a moving base and independently measured contact. Inject stale capture, generation failure and transfer interruption. Verify no later stage starts after a failed prerequisite. |
| PT-07 · Hardware acceptance | Run staged trials on the deployed model and controller. First validate a stationary tabletop press and release, then an approach-only stop, then the complete instruction. | PT-06, tested hardware locomotion setup and instrumented patch | Archive first attempts, aborts and any retries. One complete physical run must show initial out-of-reach geometry, measured approach and stop, second target, DreamControl artifact, SONIC tracking, contact, release and stable finish under one ID. |

**End-of-day decision.** If PT-03 is outstanding, deliver a stationary tabletop press only if its own contact evidence exists. If only planning and simulation pass, publish the captured input, reference, simulated outcome and outstanding hardware tickets. Reserve the walk-and-press claim for PT-07.

The [coding plan](END_TO_END.md) maps these tickets to files. The first release assumes a fixed hand and adds a block push. EX-04 and EX-05 below are deferred until suitable grasp hardware exists.

## Expand the skill set after the first press

| ID | Feature | Depends on | Acceptance check |
|---|---|---|---|
| EX-01 | Generalize surface interaction to wall buttons and panels with different surface normals. | PT-07 | Run held-out targets at multiple heights and offsets. Report requested, rejected, reached and actuated counts separately. |
| EX-02 | Add target reacquisition and bounded recovery after occlusion or displacement. | PT-01, PT-03, PT-06 | Move the target between observations. Demonstrate correct reacquisition or a clean abort and report first-attempt and recovered outcomes. |
| EX-03 | Add hardware-aware skill discovery and multi-step language planning. | PT-06 | Expose only skills supported by the installed hands, controller and scene. Execute two known actions in order and request clarification for an ambiguous object. |
| EX-04 | Add physical grasp, lift, transport and release for a cube. | Compatible actuated hand and sensing, PT-03, PT-05 | Measure unsupported lift, retention during transport and release into a marked region. Record failures by phase. |
| EX-05 | Extend pick-and-place to ground pickups and basket placement. | EX-04 | Demonstrate reach, recovery to standing and sensed release into the basket at held-out positions. |
| EX-06 | Build a matched simulation and hardware benchmark for each released skill. | PT-05, PT-07 | Publish paired placements, seeds, source modes, latency, tracking, object effects and failure videos. Report denominators including refusals and aborts. |
