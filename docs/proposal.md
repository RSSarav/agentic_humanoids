# Original project proposal (the spec)

Transcribed from the four-page proposal *Agentic Humanoids*. Progress against it: [progress_report.md](progress_report.md).
Detailed evidence audit: [proposal_audit.md](proposal_audit.md).

**Title:** Target-Conditioned Humanoid Skill Execution via DreamControl Diffusion Trajectories, SONIC Tracking, and LLM
Orchestration. **Advisor:** Dvij Kalaria. **Audience:** undergraduate research assistants (UC Berkeley BAIR / EECS).
**Platform:** Unitree G1 humanoid (Isaac Sim simulation and real hardware).

## Overview

Training a separate tracking or task policy for every interactive skill is expensive and hard to scale. The proposal is
a three-tier hierarchy that separates task selection, trajectory generation and low-level tracking, so that new tasks
run zero-shot without retraining dynamic policies:

| Layer | Component | Function | In → Out |
|---|---|---|---|
| High | LLM / VLM agent (e.g. Astra, GPT-4o) | Reads scene RGB-D / point cloud, selects the skill, determines the 3D target | task prompt, scene visuals → skill prompt, `p_target` |
| Mid | DreamControl | Guided diffusion prior synthesizes target-conditioned reference motion, retargeted to G1 | skill prompt, `p_target` → `q_1:T` |
| Low | SONIC | Generalist whole-body tracking policy, zero-shot | `q_1:T` → joint torques / motor commands |

## Methodology

1. **Guided motion synthesis (DreamControl).** Reference motions conditioned on arbitrary 3D points
   `p_target = (x, y, z)`. SMPL human trajectories are retargeted to the 27-DoF G1, preserving end-effector precision and
   contacts.
2. **Foundation controller execution (SONIC).** Pass generated trajectories directly into SONIC instead of training
   task-specific RL policies. Evaluate zero-shot tracking on button pressing, object picking, kicking and reaching.
3. **Agentic orchestration.** Natural-language goals ("Press the elevator button on the wall", "Pick up the green mug on
   the table"). 3D grounding of `p_target` in the robot frame with vision models or spatial APIs. Closed loop: the agent
   calls DreamControl and sends the reference to SONIC for real-time tracking.

## Milestones

1. **Environment setup and baselines (week 1).** Isaac Sim / Isaac Lab for the G1. Baseline DreamControl generation for
   Pick, Press Button, Kick and Sit. Pretrained SONIC tracking basic references in Isaac Sim.
2. **Parametric trajectory generation (weeks 2-3).** A lightweight API service wrapping DreamControl sampling, with
   arbitrary `p_target`:
   - precision button press: height z in [1.0, 1.5] m, offset y in [-0.4, 0.4] m;
   - tabletop picking: side-grasp and top-grasp at variable positions;
   - pick from ground: top-grasp at variable positions.

   Benchmark generation speed, kinematic feasibility and contact stability.
3. **High-level agent integration (week 4).** LLM / Astra driver using vision-language models; structured JSON function
   calling, e.g. `{"skill_prompt": "a person walks towards elevator, presses elevator button", "target_coordinate":
   [1.2, -0.15, 1.15], "slow_down_factor": 1.5}`; connect agent outputs to automated execution in simulation.
4. **Sim-to-real deployment and evaluation (week 5).** Success rates in Isaac Sim across object positions and noise.
   Deploy LLM agent → DreamControl → SONIC on the physical G1 (suggested task: pick balls from the ground and place them
   in a basket). Measure tracking accuracy, execution jitter and sim-to-real performance.

## Deliverables

1. Modular, open-source codebase integrating DreamControl, SONIC tracking and an agent interface.
2. Benchmark suite: success rates, tracking errors and execution times across parameterized targets.
3. Demo video and paper: language-driven humanoid interaction in simulation and on the real G1.
