# The real-robot task loop: type any task, Claude orchestrates perception, DreamControl, SONIC and IK

Status as of 2026-12-10, branch `wave7/task-loop`.
- **Built and tested on fakes and synthetic camera frames:** 488 targeted tests pass on the Legion laptop.
- **Not yet run on the robot.**
- **Wiring:** `taskloop/wiring.py` builds the live classes: perception, a streaming read-only lowstate, live DreamControl, the SONIC executor with monitors, and Inspire hands. Hand commands are on (each behind its card); the left .210 / right .211 mapping was confirmed on 2026-12-07.

Package reference: [modules/taskloop.md](modules/taskloop.md) and `src/agentic_humanoids/taskloop/README.md`.
Live UI: [modules/ui.md](modules/ui.md). Robot set-up and safety: [real_robot.md](real_robot.md).

## 1. What it does

You type a task in the live UI's chat. A question ("what is on the table?") is answered from the head camera. An
action ("reach the bottle") runs the task loop:

```
typed task
  → Claude declares a plan graph (typed subtask nodes, gates, bounded recovery edges); code checks it statically (R1)
  → for each node, code runs the tool and its gate; Claude is consulted only when local recovery is spent (R2)

  locate(object) on ONE fresh head-camera frame → point + extents in robot_base
      camera pose = torso FK on the current joints × the D435 mount; stale or undated frames are refused
      ambiguous / low confidence → ask the user (R9)
      not found → explore:
         0 retry this frame (lower threshold, other method)
         1 Claude looks at the image and ranks where the object likely is
         2 one small bounded move toward the best guess (back / forward / sidestep / turn / look lower / stand tall)
         3 walk to a farther viewpoint
         4 ask the user
         every move is a generated motion with an approval card; code enforces the move and displacement caps
  → stance / reachability check (R5); if out of reach → walk
      walk: the head LiDAR measures the distance to the table edge (else nearest surface) ahead before and after;
      the difference is the walk's measured displacement, reported next to the commanded one
  lidar (any time, read-only): head LiDAR corridor ahead - nearest surface, table edge + top height, obstacles
  → feasibility before generating (R7)
  → live DreamControl generation (text + target) through API-1; standoff from the object's size and grasp type
  → export: hold-at-end, hard joint-limit and joint-speed refusal
  → approval card (always shown for anything that moves the robot) → stream to SONIC
      runtime monitors while SONIC plays: tilt, hand force, joint tracking; a stale/hung reader counts as a breach;
      breach or stream failure → soft stop (R8)
  → verify (C2): palm by FK on measured joints + Inspire palm offset vs the RE-PERCEIVED pre-grasp goal
        (object centre − standoff along the approach); HERO window (R4):
        < 2 cm pass · < 10 cm own IK correction (goal shifted by −1.6 × error) · ≤ 15 cm regenerate DreamControl ·
        > 15 cm re-perceive and re-approach · max 3 tries per gate
      re-perception ambiguous → ask; not found → no correction from the old point
  → hand (open / close / grasp / release) with tactile gates C3–C5, C7, C8
  → task_complete
```

Every retry must change something; an identical request is refused, and repeated identical failures escalate (R12).
Every gate verdict is logged to `<run>/gate_verdicts.jsonl` (R13). After each step, Claude gets a short text state
(R3), failures come back as structured explanations (R6), and history is summarized to keep the context small (R10).
The research behind R1–R13 (GaP, BT/GaP local recovery, Inner Monologue, HERO, Being-0, REFLECT, Text2Motion /
AutoTAMP, DoReMi / Code-as-Monitor, KnowNo, CaP-X, verifier rule, retry guard, gate log) is mapped to code in
`src/agentic_humanoids/taskloop/README.md`.

## 2. Who does what

| Component | Role | Code |
|---|---|---|
| Claude (or the backend in `configs/llm.yaml`) | declares and revises the plan graph; picks tools from a fixed catalogue; ranks explore hypotheses from the first camera look | `taskloop/brain.py`, `taskloop/catalogue.py`, `agent/llm/backends.py` |
| Code | runs every tool, every gate, every limit, every retry; Claude never runs free code | `taskloop/loop.py`, `taskloop/steps.py`, `taskloop/graph.py`, `taskloop/gates.py` |
| Perception | locate in `robot_base`, extents, ambiguity, hypotheses, visual diff, C0/C1/C2 | `taskloop/perceive/` |
| DreamControl (live) | every whole-body motion: reaches, explore postures, walks when chosen | `taskloop/motion/generator.py`, `motion/backends.py` (API-1 local or over ssh) |
| Own IK | small corrections at the Inspire palm point (< 10 cm) | `taskloop/motion/ik.py` |
| SONIC | tracks the streamed reference on the robot; its planner walks | `taskloop/motion/executor.py`, `motion/transport.py` |
| Monitors | tilt, force, tracking during playback | `taskloop/motion/monitor.py` |
| Head LiDAR (Livox MID-360) | the `lidar` tool and a walk's measured displacement; receive-only UDP, no SDK build | `taskloop/lidar.py`, `perception/sensors/livox.py`, `perception/sensors/lidar.py` |
| The user | approves every motion (the only gate); answers ask_user questions | approval cards in the live UI |

Approval policy: only an executed motion needs approval (`details["moves_robot"] = True`, never auto-approved).
Perception, sensors and planning have no gates. There is no sim gate in the task loop.

## 3. Settings

| File | What |
|---|---|
| `configs/taskloop.yaml` | shared numbers: HERO window, standoff rule, explore caps, retries, monitors, generation host |
| `configs/taskloop_perceive.yaml` | camera mount, frame / state freshness, locate thresholds, explore texts (not calibrated) |
| `configs/taskloop_motion.yaml` | API-1 server, prompts per motion kind, export, IK pacing, feasibility, stream, monitors (not calibrated) |
| `configs/taskloop_loop.yaml` | Claude turn budgets, tactile gate thresholds, walk bounds, `robot_io.lidar` |
| `library/sensors.yaml` `lidar.real` | LiDAR address and port, receive route (`auto`: this computer, else PC2 over ssh), read window, mount (not measured), own-body box, walk corridor |
| `configs/llm.yaml` (+ git-ignored `configs/llm.secrets.env`) | which LLM: `claude_cli` (default), `anthropic_api`, `openai_api` |
| `configs/ui.yaml` | live UI, bring-up (`real.bringup`), Plan panel (`plan`) |

## 4. The live UI

Top bar:
- **Init** runs every start procedure concurrently over one ssh master, with logs: `bringup.log` and
  `commands.jsonl`.
  - Checks: hosts, lowstate, head camera, hands, perception models, live DreamControl (server up + warm-up), locomotion
    mode, controller.
  - Stand needs an approval card; the last step opens both Inspire hands (its own approval card; the card shows the
    measured angles, 1000 = open), so the hands are never left closed from an earlier session.
- **Home** puts the robot in its default position: standing straight at the SONIC planner's default height (IDLE,
  0.789 m) with both hands fully open. One approval card ("Home: stand straight + open both hands"), then
  `sonic_planner.py release && sonic_planner.py idle` on the robot (the same stand-straight commands the loop uses
  after a DreamControl stream) and `[1000] * 6` to each hand over Modbus TCP. The chat shows the measured pelvis height
  (one `rt/lowstate` read, foot-sole FK) and each hand's measured angles. It needs a running controller (it does not
  re-run Init: with none it says "press Init first" and sends nothing) and is disabled / refused (409) during a run.
  Code: `real/robot_home.py`, `real/hand_open.py`, `POST /api/home`.
- **Soft stop.**
- The LLM in use, and the head camera with its frame age ("NO LIVE FRAME" when stale).

**Chat** (kept as the main interaction): typed tasks, questions, Claude's turns, tool cards, approval cards.

**Plan panel** (above the chat, shown only when a task produces a plan). Its design is adapted from `plan_graph_html.py` on
`feat/touch-harness-encoder-offsets`.
- Each plan-graph node is a column. Under it, every attempt is a stack of stages: locate, explore, feasibility,
  generate, IK, export, approval, stream, monitors, verify, hand. Each stage shows its status (ok / warn / fail /
  skip / running / pending), chips for what did the work, and its numbers on click.
- A retry is labelled with why it happened and what changed. Earlier attempts fold to one line.
- An approval stage scrolls to its card.
- Built by `ui/plan_view.py` from the run's events plus `gate_verdicts.jsonl`, served by `GET /api/run/<run>/plan`,
  drawn by `static/plan.js`.
- Optional explicit events `plan_graph` / `plan_stage` (`taskloop/trace.py`) give exact node ids and retry reasons.
  Without them the panel reads the loop's own events.

## 5. Measured so far (no robot)

- **Live DreamControl on the Legion GPU (RTX 5060 8 GB):** reach "the bottle at (0.35, −0.15, 0.85), right hand,
  power grasp".
  - First request: 137.5 s, including server start and the one-time JAX compile.
  - Warm: 41 s.
  - Export checks passed: peak joint speed 1.48 / 3.0 rad/s, 0 limit violations, CoM margin 0.064 m.
  - About 0.8 GB of GPU on top of the UI's models.
- **Synthetic frames:** the locator puts the object within 1 cm of its true centre.
- **Known gaps:**
  - "look lower" cannot be generated yet (every candidate rejected for ground penetration).
  - "turn 30°" clips turn only 2–4°, and the whole-body check refuses them.
  - Both need a different route (section 7).

## 6. Known measurement bias: ankle encoder offsets

`feat/touch-harness-encoder-offsets` (`docs/touch_harness/README.md` there) shows the G1's ankle encoders read
−4.0° (left) and −1.3° (right) pitch when standing flat. SONIC then stands about 5 cm back on its heels, and the hand
comes short. Another team owns that fix (a controller patch plus calibration each session).

For this loop: the camera pose and the palm positions both come from leg FK. They carry part of that bias, which
mostly cancels in the palm-versus-target error but not in absolute positions. When that fix lands, the FK readers
should apply the same offsets (`encoder_offsets.corrected`).

## 7. Open work (in order)

1. **Done:** the live classes are wired (`taskloop/wiring.py`).
   - State: `real/lowstate_stream.py` with robot side `scripts/real/robot/lowstate_stream.py`. It is read-only and
     installed by `g1_task.sh setup`; rerun setup once.
   - Hands: `taskloop/hands.py`, on by default (`robot_io.hands_command: true`, every command behind its card). The
     address → wrist mapping (left `.210`, right `.211`) was confirmed on 2026-12-07: a handle across the left palm made
     `.210` report HELD, across the right palm `.211` (`docs/inspire_hands.md` section 8). Seen once in that test: the
     right middle finger reported status 7 (actuator fault) while holding; watch for it.
2. **Done:** the executor monitors every streamed motion on the state reader. The GateLog writer writes NaN as null.
3. **Done:** Init's `generation` check (`taskloop/motion/warm.py`) starts the API-1 server if needed, waits for its
   models, and submits one warm-up reach without waiting for it. It runs once per server process, so the JAX compile
   happens while you get ready.
4. **Explore moves on the SONIC planner (done in sim; robot check next):**
   - steps (back / forward / sidestep): the planner walk, already used on the robot;
   - turns: planner turn in place in discrete <= 30 deg facing steps, closed loop on the IMU yaw;
   - look lower / stand tall: SONIC's squat mode, held on the robot by a small holder process; stand = IDLE.
   - Details and settings: `taskloop/motion/README.md`. Measured in the MuJoCo sim2sim probe (`scripts/real/sim_planner_probe.sh`, same deploy binary and planner model as
the robot, closed loop on the sim's rt/lowstate; 2026-12-11, one run): turns asked +30 / -60 / +90 / -90 / +45 deg
came out +34.1 / -65.6 / +90.9 / -92.7 / +45.4 deg (sim ground truth), each with one correction (the first facing step
stops 10-16 deg short) and no fall; a 0.3 m walk after them went along the new heading (0.42 m forward, 0.008 m
sideways; the walk's usual overshoot); squat to 0.60 m held the pelvis at 0.622 m (leg FK said 0.588 m) for 8 s and
release stood it back to 0.787 m. An earlier controller that ramped the facing continuously (a replan every message)
made the robot fall in 4 of 5 turns: keep the discrete steps. Not yet checked on the robot.
   - Before the robot test: `g1_task.sh setup` (copies the new `sonic_planner.py`).
5. **Head LiDAR (code done, robot read pending):** `perception/sensors/livox.py` parses the MID-360's UDP point
   packets (Livox SDK2 format) in Python; Init's network check adds the point count; the task loop has the `lidar`
   tool and the walk's LiDAR-measured displacement. Not yet read on the robot (the Legion's wired link was down on
   2026-12-10). First live read, read-only, from a machine on the robot network:
   `.envs/sonic/bin/python scripts/real/lidar_probe.py --reads 5 --lowstate`. Expect about 200 000 points/s and floor
   z about 0 for the configured mount (roll pi); if roll 0 gives about 0 instead, set `mount_rpy_rad[0]` to 0. If no
   packets arrive on either route, the LiDAR sends to another host or its port is owned by a driver on PC2 (check
   `ss -ulpn` there); then set `receive_on` / `reuse_port` accordingly.
6. **Optionally emit `plan_graph` / `plan_stage`** from `taskloop/loop_events.py` for exact Plan panel nodes.
7. **Deploy to the Legion live UI and test on the robot:** Init → "reach the bottle" with the E-stop in hand, then land
   on `main`.
