# `configs/`

Configuration files (YAML, validated by the owning module's pydantic models). Every tunable number lives in `configs/`; the owning module is named in each file's header comment.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `demo_e2e.yaml` | Storyboard of the end-to-end presentation video (internal/results/demo_e2e.mp4). Built by: |
| `pipeline.yaml` | API-3 pipeline switches (`orchestrator.pipeline`): agent provider, perception backend, motion source. |
| `pipeline_sort.yaml` | The 3-colour sort through API-3 in plan mode (`task: sort`, `t200_sort` layout 0, replayed case `sort_001`; the sort's agent overrides: all_skills, `max_steps=10`, `executable_skills=[place]`, cube / bucket classes). |
| `pipeline_full.yaml` | Everything live: Claude agent (`claude-fable-5-2`), oracle perception on the live torso camera, live API-1. |
| `demo_nl_skills.yaml` | End-to-end skills demo: golden cases run through API-3 by `scripts/orchestrator/run_nl_demo.py`, and the button pose. |
| `demo_v1.yaml` | Storyboard of the first simulation demo video (issue 120, draft v1). Built by: |
| `eval_gates.yaml` | Eval configuration: metric parameters, statistics settings and the three-tier gates (R3 section 3.4/5.4). |
| `eval_regression.yaml` | Benchmark regression suite (issue 100). Loaded by agentic_humanoids.eval.regression.load_regression_config(). |
| `licence_census.yaml` | Licence groups (ordered regexes) and text limits for `scripts/tools/licence_census.py`, the per-environment dependency licence census (`docs/release_review.md` §8). |
| `motiongen_service.yaml` | API-1 generation service (issues 047.1 library, 047.2 HTTP job service, 047.3 client, 048 errors/timeouts). |
| `orchestrator.yaml` | Orchestrator (APIs 2/3, closed-loop re-grounding). Loaded by agentic_humanoids.orchestrator.config.load_orchestrator_config(). |
| `orchestrator_play_motion.yaml` | play_motion execution (issue 155): lead-in, final hold and time margin for one SONIC example clip. |
| `orchestrator/subtask_checks.yaml` | subtask chain (wave7): subtasks per pick / place with their motion type, the checks (verifier, sensors, thresholds, error code), retry limits (no identical retry, 3 replans per object, escalate after 3 identical failures), real-G1 reach box; `enabled: false` keeps the one-shot pick |
| `orchestrator_rotate_wrist.yaml` | rotate_wrist execution (wave2): mechanical wrist rotation (minimum-jerk speed, lead-in, settle, joint-limit margin, closed-loop correction, success tolerance vs the requested angle) and the Isaac validation matrix (standing, holding, agent episodes). The agent angle bound lives only in `skills.yaml` (`rotate_wrist.semantics.arguments`). |
| `orchestrator_free_motion.yaml` | free_motion execution (M3): API-1 client (transport, timeout, candidates, mode), SONIC lead-in / hold / time margin, and the Isaac validation matrix (prompts, seeds, video seeds, spawn, agent instruction and loop overrides). The text bound lives only in `skills.yaml` (`free_motion.semantics.arguments.text`, agent) and `motiongen/motiongen.yaml` `generation.free_text` (API-1). |
| `orchestrator_pick.yaml` | Pick / place execution through SONIC (orchestrator.pick; issues 061 tabletop side pick, 062 ground pick, |
| `orchestrator_retry.yaml` | Failure handling / retry policy (issue 079). Loaded by agentic_humanoids.orchestrator.retry.load_retry_policy(). |
| `perception.yaml` | Perception module (src/agentic_humanoids/perception). Loaded by perception.config.load_perception_config(). |
| `release_scan.yaml` | Pre-release history scan (`scripts/tools/release_scan.py`): secret / hygiene regex rules, large-blob threshold, git-ignored local files whose host and user values are searched for. |
| `render.yaml` | Render module defaults (src/agentic_humanoids/render). All numbers here are overridable per call. |
| `skills.yaml` | Skill catalogue, version 2 (plan_generalist_mvp M1; issue 030 before it): the single source of truth for generation, execution (API-2 dispatches on `executor.kind`; the `return_to_ready` executor params are the ready-posture numbers), success detection and the agent (`agent`, `semantics`, top-level `predicates`; ticket G1 merged the former `skill_semantics.yaml` and `orchestrator_executors.yaml` into it). Schema `schemas/skill.py`, loader `agentic_humanoids.skills`; `motiongen.registry` reads it through `skills.legacy_view`. |
| (moved) `sensors.yaml` | now `library/sensors.yaml` (skill library, category `sensor`; see `library/README.md`). The real live UI's perception tool texts (formerly `real/perception_tools.yaml`) are in `library/perception.yaml`. |
| `tracking.yaml` | SonicTracker defaults (src/agentic_humanoids/tracking/config.py reads this; every key maps to a TrackerConfig field). |
| `taskloop.yaml` | Generic task loop (`taskloop.config.TaskloopConfig`): position tolerance, retry caps / identical-failure escalation / wall clock (R12), HERO window + IK-vs-regenerate threshold (R4), standoff rule, explore caps, stance band (R5), perception freshness / ambiguity (R9), runtime monitor thresholds (R8), DreamControl generation host (`local` default, or `ssh` via hosts.env keys), context limits (R3 / R10), gate log (R13). Starting proposals, not calibrated |
| `taskloop_perceive.yaml` | Task loop track P (`taskloop.perceive.config.PerceiveConfig`): head-camera mount + uncalibrated offsets, frame / state freshness, locate candidates (KnowNo threshold, duplicate merge, workspace, centre point), extents, C2 re-perception fallback, hypothesis context, visual-diff measure, explore motion texts. Not calibrated |
| `taskloop_motion.yaml` | Task-loop motion track (`taskloop.motion.config.MotionTrackConfig`): API-1 server port / autostart / GPU choice / K, DCMotionSpec -> API-1 skill map, approach directions + DreamControl aim tip, explore-move prompts, whole-body displacement tolerances + seed tries, walk backend (dreamcontrol / planner), export (slow-down, lead-in from the held pose, end hold, writer), IK correction pacing / residual / margin, R7 feasibility, robot copy / stream / breach stop, R8 monitor details. Starting proposals, not calibrated |
| `taskloop_loop.yaml` | The task loop itself (`taskloop.loop_config.LoopConfig`): Claude turn budget, refused-reply / plan-attempt / user-question caps, `auto_advance` (GaP runtime mode), tactile (C3 / C4 / C5 / C8) and place (C7) gate thresholds, walk bounds, stance walk margin, DreamControl texts of code-built motions (explore moves, walks), `robot_io` (lowstate `stream` / `capture`, stream rate and maximum sample age, `hands_command` off until the hand mapping is confirmed, hand sensors). Starting proposals, not calibrated |
| `ui.yaml` | Agent UI (docs/plan_generalist_mvp.md section 4) and run videos. The `video` block is read by sim.cameras (world / close-up cameras, presets, `record` quality, off switch, `keep_frames`, `with_perception`, banner colours; `rtx` availability and render settings; `fps` is derived from `every_n_steps`). The `events` block is read by `common.events` (M7 event stream: `state_hz`, file names, rounding, text cut-off) |
| `tracking_studies.yaml` | Tracking-level studies E6 (issue 148: SONIC SMPL encoder vs g1 encoder) and R153 (issue 153: 27+zeros vs native |
| `versions.yaml` | Version & checkpoint manifest (issue 002). GENERATED: do not edit by hand. |
| `adapter/` | see `adapter/README.md` |
| `agent/` | see `agent/README.md` |
| `demo/` | see `demo/README.md` |
| `eval/` | see `eval/README.md` |
| `experiments/` | see `experiments/README.md` |
| `motiongen/` | see `motiongen/README.md` |
| `perception/` | see `perception/README.md` |
| `scenes/` | see `scenes/README.md` |
| `sim/` | see `sim/README.md` |
| `tracking/` | see `tracking/README.md` |
