# Progress report against the original proposal · December 8, 2026

Spec: [proposal.md](proposal.md). Numbers below are copied from the tracked evidence ([results.md](results.md),
[proposal_audit.md](proposal_audit.md) of December 6, [real_robot.md](real_robot.md), [inspire_hands.md](inspire_hands.md));
nothing new was measured for this report.

## Summary

The simulation pipeline the proposal describes exists end to end: language → agent → 3D grounding → DreamControl (API-1)
→ adapter → pretrained SONIC in Isaac Lab → success detection, with a pre-registered benchmark. Button pressing is the
mature skill. Picking works in simulation only through an attachment grasp (SONIC's G1 has fixed fingers). The live
language runs used privileged simulator state rather than camera-based grounding. **Nothing has yet been executed on
the physical G1 except the Inspire hands**: the hardware press workflow is built and passes sim-to-sim, and the hands
can now be driven and report HELD/EMPTY grasps.

| Proposal part | Status |
|---|---|
| Tier 1: agent (LLM/VLM) | **Mostly done in sim**; vision grounding not yet used in the live agent runs |
| Tier 2: DreamControl generation | **Done** for press and picks; sit/reach gaps |
| Tier 3: SONIC tracking | **Done in sim**; not run on hardware |
| Milestone 1 · setup and baselines | **Done** (sit uses a shipped sample) |
| Milestone 2 · parametric generation API | **Done**; per-cell table measured (P2: 19/81 press references make contact when tracked open loop) |
| Milestone 3 · agent integration | **Done with privileged state**; camera-grounded repeat outstanding |
| Milestone 4 · sim benchmark | **Done** (E1-E4 published) |
| Milestone 4 · real G1 deployment | **Started**: tooling and hands, no physical task trial |
| Deliverables (code, benchmark, video/paper) | Code and benchmark done; open-source release, hardware demo and paper outstanding |

## By module of the plan

### 1. High-level agent (proposal Phase 3, Milestone 3)

**Done**
- API-3 `execute_instruction`: observe → perceive → agent tool call → validate against the skill registry → ground
  object id → execute; it can also clarify or refuse ([apis.md](apis.md), `src/agentic_humanoids/orchestrator/`).
- Providers `replay`, `mock` and live `claude`; 119 golden agent cases. The agent outputs skill and object ids, never
  raw numbers; the proposal's `skill_prompt` / `target_coordinate` / `slow_down_factor` JSON is exposed as a
  compatibility view.
- Perception with pluggable backends (`gt`, `oracle`, `learned`, `hybrid`, opt-in `hsv_ransac`) from the torso RGB-D
  camera to a `SceneGraph`. Measured: learned tabletop grasp-point error 131 mm p95 vs 3.7 mm hybrid.
- Live run: 9 live-Claude cases at seed 0 gave 8 successes and 1 unsupported-skill result; the live press recorded
  7.49 mm button travel.
- Real-robot entry: a keyword planner that turns real RGB-D + low state into a standing-press plan.

**Remaining**
- Every recorded live row used privileged simulator ground truth (after a renderer failure). Repeat with sensor RGB-D
  only, unseen placements and several seeds.
- Proposal asks for a VLM reading the scene; the live agent currently gets structured scene information.
- Re-acquisition / recovery when the target moves (ticket EX-02); multi-step plans limited to supported skills (EX-03).

### 2. Motion generation: DreamControl (Phase 1, Milestones 1-2)

**Done**
- API-1 `generate_motion`: library, localhost HTTP job service and client; diffusion → PyRoki retarget → target-correcting
  arm IK → candidate ranking; cache and motion bank.
- Skill registry with 9 skills (press, standing press, reach, kick, sit, side/top table pick, ground pick, named clip
  playback).
- Baselines: 68 pick, 98 button, 68 kick and 1 sit reference regenerated and loaded.
- Button workspace grid covers z 1.0-1.5 m and y -0.4-0.4 m at two depths (19 of 60 cells classified reachable in grid
  v2). 81/81 reachable press requests produced references; median 133.1 s per live standing request at K=8.
- Picks (kinematic): standing side 8/8; tabletop top 10/10 with fallback (0/10 diffusion alone); ground 6/10.

**Remaining**
- Sit has no upstream sampler branch (it retargets a shipped sample); `reach` is registered but not generatable; squat
  and punch have templates and detectors but no registry entry.
- Per-cell table (P2, [results.md](results.md#per-cell-api-1-table-ticket-p2)): measured. Open-loop tracking of the 81
  valid press references gives contact in 19/81 (0/18 walk-up, 0/18 at z >= 1.2 m); tracked picks 4/9 (t061) and 1/6
  (t062). Pick lift/retention across heights is still open.
- Tabletop downward press skill for the hardware demo (PT-02).

### 3. Adapter (glue between Phases 1 and 2)

**Done.** DreamControl 27-DoF → G1 29-DoF `CanonicalMotion`, ground fix applied once, strict validation, resampling,
blending and SONIC export; shipped-clip import evidence in `docs/New task/evidence/adapter_shipped.json`.
**Remaining.** Nothing blocking.

### 4. Tracking: SONIC (Phase 2, Milestone 1)

**Done**
- Closed-loop SONIC runtime in Isaac Lab with hot-swappable references, guards and telemetry.
- Zero-shot tracking: 14/14 shipped DreamControl and 13/13 native motions survived (one seed); the DC group averaged
  21.6 mm root-relative and 310.7 mm global joint position error.
- Because SONIC does not track root position, API-2 re-grounds the reach in the measured pelvis frame.
- `play_motion` runs named SONIC example clips.

**Remaining.** Global drift remains a limitation; the tracker has not run on hardware.

### 5. Simulation, evaluation and benchmark (Milestone 4, Deliverable 2)

**Done**
- Scenes and detectors (button wall, tabletop, ground, punch pad; button, pick, squat, punch detectors).
- Pre-registered benchmark E1-E4 with noise conditions. E1 with domain randomization: open-loop walk-up 0/70, standing
  open-loop 29/70, re-grounded standing 35/70, standing with arm servo 60/70. E2 (best-of-K) hypothesis unsupported;
  E4 (noise) inconclusive.
- Metrics, statistics, gates, sweeps, figures, regression suite; surface-press contact/release scoring (PT-05 code).

**Remaining**
- Asset fingerprints: recovered (P2). clifford's workspace maps match the pinned fingerprints and `build_protocol_cells.py --check` passes for v1 and v2; Bluesclues holds a different build.
- Paired sim/hardware benchmark per skill (EX-06).

### 6. Real G1 deployment (Milestone 4)

**Done**
- `deploy`: ZMQ reference publisher and read-only telemetry recorder; onboard MessagePack format.
- `real`: RGB-D and low-state capture scripts, standing-press bank (501 entries) + arm IK, SONIC folder export, sim gate,
  operator workflow `scripts/real/g1_task.sh`. Planning tests: 14/14; 4 of 5 box placements planned, the 0.45 m one
  correctly refused. MuJoCo sim-to-sim with the deploy binary: 6 of 7 runs passed.
- **Inspire hands (new, merged Dec 8):** `scripts/real/hand_task.sh` finds, reads, moves, calibrates and grasps. On the
  robot: 12/12 joints moved; calibration zeroed idle force; grasp gave HELD with a 3D-printed handle in either hand and
  EMPTY with empty hands (single runs).

**Remaining**
- No physical task trial yet: capture scripts, the patched binary on the Orin and stages R1-R3 have not run on the robot.
- Known issues before hardware acceptance: the sim gate can pass incomplete playback; run identity is weak (bind
  reference, config and logs to a hash and run id, PT-04); the publisher counts a send before it succeeds; the onboard
  10-frame window is shorter than the policy's 45-tick horizon.
- Press-table demo tickets PT-01-PT-07 (table perception, downward press, physical approach, gate fixes, contact scoring,
  one-command orchestration, staged hardware trials).
- Proposal's suggested hardware task, ground ball → basket, needs grasp, lift, transport and sensed release (EX-04,
  EX-05). The Inspire hands make this possible; the press pipeline still treats hands as rigid fists and simulation
  still uses an attachment grasp.
- Tracking accuracy, jitter and latency on hardware are unmeasured.

### 7. Deliverables

| Deliverable | Status |
|---|---|
| Modular open-source codebase | Code done and documented ([building_on_the_code.md](building_on_the_code.md)); repository private with no license; release and dependency/weight licensing review outstanding |
| Benchmark suite | Done in simulation; hardware column empty |
| Demo video and paper | Simulation videos exist; hardware demo and paper not started |

## Recommended next steps (in order)

1. A supervised physical standing press with measured contact, synchronized telemetry and latency (PT-04, PT-05, PT-07).
2. Repeat the live-language experiment with camera-only grounding on unseen placements.
3. Integrate the Inspire hands into a physical pick (EX-04), then ground pick into a basket (EX-05).
4. Paired sim/hardware benchmark and the paper.
