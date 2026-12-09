# Motion generation: DreamControl, Kimodo, ARDY, and lessons from HomeBody · December 8, 2026

Why the pipeline cannot take any typed motion today, what Kimodo, ARDY and HomeBody each offer, and the proposed
architecture. The external repos were read from local checkouts (git-ignored, under `internal/other_repos/`):
Kimodo at `e1c219c` and ARDY at `e706e27`; HomeBody is a squashed release. Nothing here was run on a GPU.

## 1. What DreamControl actually is, and why free text does not work today

DreamControl (`submodules/DreamControl`) has three stages:

| Stage | What it does | Our use |
|---|---|---|
| OmniControl (TrajGen) | Text-to-motion diffusion trained on HumanML3D, with optional **spatial hints** (joint xyz at chosen frames). Output: 22 SMPL body joints (no fingers), always 196 frames = 9.8 s at 20 fps | Used as is (`motiongen/sampler.py`) |
| Retarget | PyRoki least-squares human → G1 (`TrajGen/sample/retarget_helpers/_utils.py:82 solve_retargeting`). **The core solver is target-free**; each task wraps it in a script that finds the contact frame and filters samples | Adapted for button and pick only (`motiongen/upstream_adapted/button_retarget.py`, `motiongen/pick/retarget.py`) |
| RL tracking | One Isaac Lab environment and one trained policy **per task** | Replaced by pretrained SONIC, which tracks any reference |

**The model accepts any text.** Upstream, `--text_prompt "<anything>"` runs with no hint, and our sampler accepts
`hints=None`. What blocks free text is our wrapper, which was built for *targeted* skills:

1. `MotionRequest` requires `skill_id` and `target` and has no prompt field (`schemas/api.py`). The agent tool takes only
   `skill_id` and `object_id` (`schemas/agent.py`).
2. The registry accepts only the 9 skills in `configs/skills.yaml`, each with a fixed prompt copied verbatim from
   upstream. A test enforces this (`tests/unit/test_motiongen_registry.py`).
3. API-1 dispatches only skills whose catalogue pipeline has an entry in `configs/motiongen/profiles.yaml` (since M2:
   the button and pick pipelines; `generatable_skills()`); anything else returns `no_pipeline`.
4. Hint templates, target-relative calibration, the post-processing that finds the contact frame, candidate ranking by
   contact error, the IK post-pass and the success detectors all assume a target.

A generic path is small. Call `ButtonRetargeter.retarget(..., postprocess=<no-op>)` with zero hints (they feed only an
unused argument), skip ranking by contact error, and play the result through the existing clip-playback path. **Quality
is the real limit:** HumanML3D is roughly 44 h of everyday actions (general knowledge, not stated in the repo), clips are
capped at 9.8 s, and the motion has no fingers.

## 2. Kimodo (NVIDIA): the better free-text generator

- **What it is:** a kinematic diffusion model trained on 700 h of mocap (Bones Rigplay) or 288 h of public data
  (BONES-SEED).
- **Inputs:**
  - free text, including several prompts in sequence;
  - root waypoints and paths;
  - full-body keyframes;
  - hand and foot end-effector constraints.
- **Clip length:** at most 10 s per prompt, at 30 Hz.
- **G1 models:** dedicated checkpoints (`Kimodo-G1-RP-v1`, `Kimodo-G1-SEED-v1`), so no human-to-robot retarget is needed.
  `kimodo/exports/mujoco.py` writes qpos with 36 columns:
  - root xyz;
  - root quaternion in **wxyz** order;
  - 29 joint angles in the standard Unitree/MuJoCo order, the same as our `CanonicalMotion`.
- **Already proven with SONIC:** NVIDIA's own GEAR-SONIC web demo is exactly "Kimodo generates, SONIC tracks in sim".
- **Caveats:**
  - **Hand targets are weak for G1:**
    - a hand constraint needs a full reference pose;
    - it also pins the pelvis position and heading;
    - hits are approximate;
    - the constraint-snapping post-process is disabled for G1.
  - **Joint limits:** the command-line CSV export does not clamp angles to the joint limits.
  - **Resources:**
    - about 17 GB of VRAM, or under 3 GB with the text encoder on CPU;
    - a gated Llama-3-8B text encoder, so you need Hugging Face access;
    - `transformers==5.1.0`, which needs its own environment.
- **Licenses:**
  - code: Apache-2.0;
  - G1 weights: NVIDIA Open Model License;
  - SMPL-X weights: research-only.

## 3. ARDY (NVIDIA): streaming, interactive generation

ARDY is a separate autoregressive model, related to Kimodo but not built on its code.

- **How it runs:** it generates short windows in a loop: 52 frames or 8 frames at 25 fps for G1.
- **Inputs:** text that can change mid-motion, plus root, full-body and end-effector constraints. In the demo, the
  joystick is converted to root waypoints.
- **Output:** it exports G1 qpos in the same format as Kimodo.
- **Missing:** no object awareness, no tracker loop or streaming output in the code, and no latency figures.
- **Use for us:** continuous locomotion such as walking up to a table, and live re-targeting while SONIC tracks. This
  comes later, after the offline path works.
- **Licenses:** code Apache-2.0; weights NVIDIA Open Model License.

## 4. HomeBody (Stanford TML): no motion model, but good engineering

- **Agent loop:** a VLM picks one of `navigate`, `pick` or `place` each turn. Its arguments are **clicks on the image**
  (0-1000 grid), which become a segmented point cloud: SAM2 on the real robot, MuJoCo segmentation in simulation. The
  model never receives object poses.
- **No motion generation:**
  - walking is the AMO RL velocity policy;
  - arms use classical IK with min-jerk paths and PD joint gates;
  - grasp candidates are computed from depth.
- **Result:** only 3 task skills, and no whole-body reach or squat.
- **Worth copying:**
  - a 9-method `Robot` protocol shared by MuJoCo and the real G1; skills never import a backend;
  - a skill contract: `prepare` then `execute`, declared `NEEDS` and `FAILURES`, and refusal codes fed back to the
    model as ordinary outcomes;
  - an evaluator that only reads recorded physics after the run and is never imported by skills;
  - success rates measured over repeated "waves" of runs, never single runs;
  - typed settings that refuse unknown keys and are recorded with every run;
  - LLM providers driven through the Claude Code / Codex CLI with a JSON schema and a read-only sandbox;
  - hash-pinned vendored code.

## 5. Which remaining steps depend on these repos

| Remaining step | Blocked without them? | Best source |
|---|---|---|
| Type any motion → sim (Kimodo-style demo) | **No.** DreamControl can do it (section 1), at HumanML3D quality | Kimodo-G1 for quality, DreamControl text-only as a baseline |
| Precise contact skills (press, pick) | No | Keep DreamControl: spatial hints plus our arm IK hit targets far more precisely than Kimodo's approximate G1 hand constraints |
| Walk up to a target, then act | No, but open-loop walk-up is 0/70 today | Kimodo or ARDY root waypoints to a stand-off pose, then re-ground and a DreamControl standing press |
| Camera-only grounding for the live agent | No | HomeBody's click → segmentation → depth pattern is a good model |
| Physical grasp with the Inspire hands | **Not helped by any of them.** No generator outputs fingers | Our Inspire hand tools plus a grasp state machine |
| Physical press on the G1 | No | Our existing hardware workflow |

**Conclusion:** none of the remaining steps strictly needs these repos. Kimodo is the one that most expands what we
can do (any-text motion, generated directly for the G1). HomeBody mainly improves how we structure the code.

## 6. Proposed architecture (combining the best of each)

```
instruction ─► agent (Claude: chooses, never generates numbers or motion)
                 ├─ targeted skill + object_id ─► perception grounds a target ─► DreamControl (hint + IK)  ┐
                 ├─ free motion + prompt ───────────────────────────────────► Kimodo-G1 (or DC text)   ├─► CanonicalMotion
                 └─ locomotion goal ─────────────► perception stand-off pose ─► Kimodo/ARDY root path    ┘   (29 DoF, wxyz)
                                                                                                             │
                                          adapter (limits, ground, timing) ─► SONIC in Isaac Lab ─► evaluator (physics only)
```

1. **One motion-generator interface:** `generate(prompt, constraints) -> CanonicalMotion`, with backends `dreamcontrol`
   (targeted), `dreamcontrol_text`, `kimodo` and later `ardy`. The constraint vocabulary follows Kimodo's serializable
   classes: root path, keyframe, end-effector and contact point. Each backend lives in its own env and talks over the
   existing job service, returning `.npz` + JSON.
2. **The skill registry becomes a router:** a skill declares a backend, a required target kind (none, point, surface or
   pose) and a success detector. `free_motion` is one skill whose argument is a prompt. Its success is "tracked
   without falling" plus tracking error, with no task detector.
3. **HomeBody's contracts:** refusal codes returned to the agent, a `Robot` protocol over Isaac Lab, MuJoCo and the
   real G1, and an evaluator kept apart from skills.
4. **Order of work:**
   1. Kimodo-G1 into SONIC in simulation from typed text: the Kimodo-style demo.
   2. Add free-text DreamControl as a baseline.
   3. Agent routing between targeted skills and free motion.
   4. Walk-up with root waypoints, followed by re-grounding.
   5. ARDY streaming.
