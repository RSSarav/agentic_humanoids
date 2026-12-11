# `agentic_humanoids`

agentic_humanoids: shared pure-Python package (pydantic v2 + numpy + pyyaml only).

Example:

    >>> import agentic_humanoids
    >>> agentic_humanoids.__version__
    '0.1.0'

Module READMEs are linked from the top-level `README.md` and `docs/index.md`. This README is drafted from the code's own docstrings (`scripts/dev/draft_dir_readmes.py`).

## Files

| File | Purpose (first docstring line) |
|---|---|
| `adapter/` | Adapter: DreamControl 27-DoF motion -> CanonicalMotion (29-DoF, sole-grounded) -> SONIC motion-lib reference. |
| `agent/` | Agent: tool definitions, replay and live providers, schema-enforced calls, grounding, validation, fixtures. |
| `deploy/` | Interface to SONIC's deployment binary (module ``deploy``): the ZMQ reference stream and the state recorder. |
| `common/` | Shared infrastructure: errors, logging, GPU/host helpers, config, run manifests. |
| `eval/` | Evaluation: metrics from telemetry, statistics, tiered gates, aggregation and markdown reports (CPU only, any env). |
| `frames/` | Coordinate frames, quaternion (wxyz) and SE(3) utilities (numpy only). |
| `motiongen/` | (sub-package) |
| `orchestrator/` | (sub-package) |
| `perception/` | Perception: torso RGB-D camera -> 3D targets -> scene graph in ``robot_base`` (issues 018.1/018.2/068-071/143/154), |
| `real/` | Real G1: language instruction -> checked SONIC reference folder, planned offline (no `__init__.py`; see its `README.md`). |
| `render/` | MuJoCo EGL offscreen replay of humanoid motions (module ``render``, runs in the sonic env). |
| `taskloop/` | Generic task loop (any typed task, real G1): plan graph, tool catalogue, gates, retry guard, track interfaces. |
| `schemas/` | Shared data contracts (pydantic v2 / numpy only): CanonicalMotion, API request/result models, scene and |
| `sim/` | (sub-package) |
| `tracking/` | SONIC closed-loop tracking runtime (milestone M2D).  See ``README.md`` in this directory. |

## Environment

Any env (pure Python / numpy) for the package itself; some files may need more (see below).

## Tests

- `tests/contract/test_api1_contract.py`
- `tests/contract/test_eval_regression.py`
- `tests/gpu/test_motiongen_api_live.py`
- `tests/gpu/test_motiongen_pipeline.py`
- `tests/gpu/test_motiongen_pipeline_determinism.py`
- `tests/gpu/test_motiongen_sampler.py`
- `tests/gpu/test_perception_twin.py`
- `tests/regression/test_baseline_lib.py`
- `tests/regression/test_safety_spec.py`
- `tests/sim/test_adapter_sonic_roundtrip.py`
- `tests/sim/test_button_contact_sim.py`
- `tests/sim/test_button_scene_sim.py`
- `tests/sim/test_orchestrator_sim.py`
- `tests/sim/test_perception_rtx.py`
- `tests/sim/test_perception_tabletop_rtx.py`
- `tests/sim/test_scenes_sim.py`
- `tests/sim/test_tracking_sim.py`
- `tests/unit/test_adapter_export_import.py`
- `tests/unit/test_adapter_fk_root.py`
- `tests/unit/test_adapter_joint_map.py`
- `tests/unit/test_adapter_native29.py`
- `tests/unit/test_adapter_resample_timescale_blend.py`
- `tests/unit/test_adapter_smpl_converter.py`
- `tests/unit/test_adapter_strict.py`
- `tests/unit/test_adapter_validate_contact.py`
- `tests/unit/test_agent_golden.py`
- `tests/unit/test_agent_grounding_driver.py`
- `tests/unit/test_agent_llm_planner.py`
- `tests/unit/test_agent_tools_semantics.py`
- `tests/unit/test_agent_validation.py`
- `tests/unit/test_check_arch_paths.py`
- `tests/unit/test_check_readmes.py`
- `tests/unit/test_code_snapshot.py`
- `tests/unit/test_common_infra.py`
- `tests/unit/test_common_watchdog.py`
- `tests/unit/test_demo_camera_overlay.py`
- `tests/unit/test_detector_kick_sit.py`
- `tests/unit/test_detector_pick_basket.py`
- `tests/unit/test_errors.py`
- `tests/unit/test_eval_aggregate.py`
- `tests/unit/test_eval_analysis_figures.py`
- `tests/unit/test_eval_backends.py`
- `tests/unit/test_eval_candidate_provenance.py`
- `tests/unit/test_eval_candidate_staleness.py`
- `tests/unit/test_eval_failure_report.py`
- `tests/unit/test_eval_fall_consistency.py`
- `tests/unit/test_eval_gates.py`
- `tests/unit/test_eval_m4_amendment2.py`
- `tests/unit/test_eval_m4_amendment3.py`
- `tests/unit/test_eval_m4_stream1.py`
- `tests/unit/test_eval_metrics.py`
- `tests/unit/test_eval_noise_selection_verdicts.py`
- `tests/unit/test_eval_post_hoc_e1w.py`
- `tests/unit/test_eval_protocol.py`
- `tests/unit/test_eval_results_doc.py`
- `tests/unit/test_eval_stats.py`
- `tests/unit/test_eval_sweep.py`
- `tests/unit/test_eval_timing_report.py`
- `tests/unit/test_frames.py`
- `tests/unit/test_grasp_attach.py`
- `tests/unit/test_motion.py`
- `tests/unit/test_motiongen_api_http.py`
- `tests/unit/test_motiongen_api_jobs.py`
- `tests/unit/test_motiongen_api_library.py`
- `tests/unit/test_motiongen_api_validation.py`
- `tests/unit/test_motiongen_bank.py`
- `tests/unit/test_motiongen_calib.py`
- `tests/unit/test_motiongen_determinism_config.py`
- `tests/unit/test_motiongen_hints.py`
- `tests/unit/test_motiongen_ik.py`
- `tests/unit/test_motiongen_ik_api.py`
- `tests/unit/test_motiongen_latency_study.py`
- `tests/unit/test_motiongen_pick.py`
- `tests/unit/test_motiongen_pipeline_api.py`
- `tests/unit/test_motiongen_pipeline_bench.py`
- `tests/unit/test_motiongen_pipeline_cpu.py`
- `tests/unit/test_motiongen_pipeline_mirror.py`
- `tests/unit/test_motiongen_rank.py`
- `tests/unit/test_motiongen_refine_equivalence.py`
- `tests/unit/test_motiongen_registry.py`
- `tests/unit/test_motiongen_sampling.py`
- `tests/unit/test_motiongen_sampling_params.py`
- `tests/unit/test_motiongen_sampling_sweep.py`
- `tests/unit/test_orchestrator_api3_cli.py`
- `tests/unit/test_orchestrator_approach_arm.py`
- `tests/unit/test_orchestrator_execute_skill.py`
- `tests/unit/test_orchestrator_handoff.py`
- `tests/unit/test_orchestrator_pick.py`
- `tests/unit/test_orchestrator_pick_closed_loop.py`
- `tests/unit/test_orchestrator_prefreeze.py`
- `tests/unit/test_orchestrator_reach_leadin.py`
- `tests/unit/test_orchestrator_regrounding.py`
- `tests/unit/test_orchestrator_state_retry.py`
- `tests/unit/test_orchestrator_stream1.py`
- `tests/unit/test_orchestrator_timings_budget.py`
- `tests/unit/test_perception_backends.py`
- `tests/unit/test_perception_contract.py`
- `tests/unit/test_perception_core.py`
- `tests/unit/test_perception_hsv_ransac.py`
- `tests/unit/test_perception_hsv_ransac_steps.py`
- `tests/unit/test_perception_interop.py`
- `tests/unit/test_perception_pelvis.py`
- `tests/unit/test_perception_scene_graph_reach.py`
- `tests/unit/test_perception_tabletop.py`
- `tests/unit/test_render_dex3.py`
- `tests/unit/test_render_math.py`
- `tests/unit/test_render_smoke.py`
- `tests/unit/test_run_button_pipeline_cli.py`
- `tests/unit/test_scene_specs.py`
- `tests/unit/test_schemas.py`
- `tests/unit/test_sim_contact_rule.py`
- `tests/unit/test_sim_detector_placement.py`
- `tests/unit/test_sim_doctest_data.py`
- `tests/unit/test_smpl_skeleton.py`
- `tests/unit/test_snapshot_relpaths.py`
- `tests/unit/test_tracking_cap_contact.py`
- `tests/unit/test_tracking_dr.py`
- `tests/unit/test_tracking_fixpass.py`
- `tests/unit/test_tracking_reference.py`
- `tests/unit/test_tracking_runtime.py`
- `tests/unit/test_tracking_smpl.py`
- `tests/unit/test_tracking_studies.py`

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/contract/test_api1_contract.py tests/contract/test_eval_regression.py tests/gpu/test_motiongen_api_live.py tests/gpu/test_motiongen_pipeline.py tests/gpu/test_motiongen_pipeline_determinism.py tests/gpu/test_motiongen_sampler.py
```
