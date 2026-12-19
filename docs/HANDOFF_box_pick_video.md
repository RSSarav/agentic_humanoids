# Handoff: end-to-end "pick up the box" video (sim G1 + Inspire hands, Legion)

Written 2026-12-18 ~18:35 for the next agent. Read all of it before acting.

## 1. The goal (user's words, binding)

The final deliverable is one video of the **live UI**:
- The user types **"pick up the box"**.
- The simulated Unitree G1 with Inspire hands then:
  1. searches for the box,
  2. locates it,
  3. plans a grasp,
  4. walks to it,
  5. reaches,
  6. grasps it,
  7. lifts it.
- The UI also shows a third-person (scene) camera, the head camera, and the agent harness: chat, Plan graph, gate verdicts and approval cards.

Deliver two videos:
- the **uncut real-time** recording;
- a sped-up copy where only the waiting is sped up, with an "×N" label.

**No successful pick video exists yet.** Every recording so far ended without a grasp. This is the only thing that matters now.

## 2. User decisions (do not re-ask)

**The box**
- Box: 5.5 cm cube, 0.15 kg, friction 0.6. The grasp is a one-hand side pinch at mid-height, planned from perception. The top grasp was refused by measurement.
- **Floor first; if the floor doesn't work, use a table. Never leave the box floating.**
  - The floor reach currently misses by about 29 cm (see §5).
  - So the active plan is the **table at 0.70 m** (the box centre sits at z 0.727).
- At start the box is about 2 m away and out of the head camera's view: the robot searches, then walks.

**Physics and motion**
- Contacts: **elliptic cone, impratio 10** is the scene default (decided). The standing creep (about 1 cm and −1.6° per minute) is accepted and must be disclosed.
- No hard-coded motion, gravity tricks, welds or assumed grasps:
  - The grasp is planned from perception and verified by contact force plus lift.
  - Motions come from **DreamControl → SONIC**, plus IK correction (C2/HERO) and Shamak/Justin's reach servo (origin/feat/press-point-skill, `real/reach_servo.py`) where needed.
  - Never `press_point.py` (it plays a scripted sequence).
- The hand gravity bias stays on (`real/hand_weight.py`). It is untuned; report it.

**Models**
- **claude-fable-5-2** for the robot planner and all agents.
- The UI reads `runs/real/llm_choice.json`, which should contain `{"provider": "claude_cli", "model": "claude-fable-5-2"}`.

**UI**
- Layout:
  - left: chat (about 60%) above the Plan graph;
  - right: scene camera above the head camera;
  - no 3D model panel.
- The red CoM marker shows only in the scene camera, with a caption.
- Approval cards are auto-approved but visible (sim only, `AH_SIM_AUTO_APPROVE=1`).

**Agent autonomy**
- The agent never asks questions (`ask_user` off).
- It never stops on a failure: it does a strategy reset instead.
- If it fails, diagnose the harness defect from `events.jsonl`.

**Working with the user**
- Post short progress lines with visuals (images and videos in `sim_shots/`).
- Ask before real design decisions.
- Run only targeted tests, never the full suite.
- Never say "baseline"; call it a "sort run".
- No licence or release work.

## 3. Hard constraints

- Legion SSH: `ssh -o HostKeyAlias=it26000350-tailscale-ssh sharpa@100.121.78.69`.
  - The Legion has no GitHub access: sync with `git bundle`, then scp, then `git fetch <bundle>`.
- Never save passwords or tokens. LLM tokens live only in `configs/llm.secrets.env`, which must never be printed or committed.
- Never commit `runs/` or `logs/`. Never force-push. Never delete branches. Never touch `submodules/`.
- No `pkill` / `pgrep -f`: stop only processes you started, by PID or tmux session.
- Don't touch `ah_liveui`, henry-policy, Sastry-UMI or Sharpa_Head on the Legion.
- **One sim at a time:** check and write `~/Desktop/AH/SIM_LOCK` (`none` = free), and set it back to `none` when you finish.
- Commit identity: `git -c user.name="Raj Saravanan" -c user.email="rajsarav@Mac.lan"`.
- Show the dry-run red placeholder frame to nobody.
- Real-robot motion only with the user present; "assume approval" applies to the sim only.

## 4. Where everything is

- Mac repo: `~/Desktop/0.Research/Sastry/agentic_humanoids/agentic_humanoids_old` (main).
- **Integration branch: `wave9/table-pick`** (Mac worktree `../ah_wt_tablepick`, Legion `~/Desktop/AH/ah_tablepick`, head 0bf3745). It merges:
  - `wave9/legion-sim`: sim bring-up by agent A, closed-loop walk fix d0d17fa, elliptic default; it already includes `wave9/fp-grasp`;
  - `wave9/fp-loop`: autonomy fix b987315 and a80e4e8;
  - `wave9/thirdcam-ui`: layout and scene camera, 8bad435;
  - plus ea6b688: `AH_SIM_TABLE_HEIGHT` sets the table height.
- **Not merged:** `wave9/fp-reach`, the floor reach (ground_reach / rise motion kinds). It's still being built, and its hand misses the box.
- Videos and images: `~/Desktop/0.Research/Sastry/agentic_humanoids/sim_shots/`. Most relevant:
  - `thirdcam_ui_uncut_final.mp4`: the latest UI run. It failed: walk didn't move, stance band, ask_user.
  - `floor_reach_attempt.mp4`: the floor reach, hand 29 cm short.
  - `legion_contacts_compare.mp4`
  - `grasp_rig.mp4`
- A background workflow (wf_afa5e313-fd4) is still building fp-reach / fp-loop. Its later phases (integrate, sim rounds, audit) overlap this work. The branch `wave9/table-pick` is the shortcut to a video now.

## 5. Status of each piece (measured)

| Piece | State |
|---|---|
| **Sim stands free on the Legion** | **Works.** rtf 1.00 with both cameras; pelvis 0.787 m. |
| **UI layout + scene camera + Fable planner** | **Works** (C's final recording). |
| **Perception** | **Works.** `locate` found the box at conf 0.53–0.58 (OWLv2 score; the gate needs ≥ 0.15). |
| **Walk** (fixed by A, merged up to c138cc6). Proof under elliptic, asked → truth: 0.15→0.201, 0.30→0.297, 0.50→0.470, -0.20→-0.186, 0.10→0.129 m; +15→14.2°, -30→-31.6°. Error 0.3-5.1 cm. Sideways is broken (0.2 m left gave 0.32 m left, 0.10 m back) | SONIC takes no step below ~0.2 m/s, so the old 0.12 m/s "committed" short walks moved 0 m. Leg odometry hysteresis was also wrong. Now every walk is a closed-loop drive with a 0.5 s kick, tolerance 3 cm. **Sideways walking is still bad:** turn toward the box and walk forward instead. A's proof video `legion_walk_fixed.mp4` is waiting for the sim lock. |
| **Grasp** (`wave9/fp-grasp`; loop wiring 4ec7379 merged in b49b74b: pinch point, pre-shape, measured squeeze, C3/C4 read after the squeeze) | Side pinch, squeeze_closure 0.18, grip about 8.45 N against 5.89 N needed. Elliptic contacts held 29/32. **Open items for the loop:** evaluate C3 (contact) *after* the squeeze, not right after the contact stop (it fails 32/32 there); call `squeeze_targets` / write `force_set_registers`; C5 (lift) needs the camera/depth check as well as force. |
| **Agent loop autonomy** (merged) | ask_user off, strategy reset instead of "infeasible", recovery nodes run only on failure, gate verdicts in the prompt. Replay of the failed run: 0 questions. **Not yet tested live.** |
| **Stance band** | Standing reach needs the grasp z within 0.55–1.20 m above the feet (`configs/taskloop.yaml` stance). A floor box (z 0.03) can never pass, which is why the table is at 0.70 m. |
| **Floor reach** (`wave9/fp-reach`) | DreamControl `pick_ground` + planting + balance squats correctly (pelvis 0.50 m), but the hand gets no closer than 29 cm to the box. The pipeline's own checks refuse it ("palm misses grasp by 449 mm"), so it's honest but not working. |
| **Lidar** | Still offered and planned in the sim (`taskloop/catalogue.py:128`, `loop.py:210`), although the sim has no lidar. Withhold it when `AH_ROBOT_KIND=sim`. |
| **Minor UI items** | The chat input's example text still says "can you see the bottle?"; detection boxes fade after 8 s. |

## 6. Exactly where I stopped (do this next)

On the Legion, in `~/Desktop/AH/ah_tablepick`:

**1. Start the sim UI.** I stopped my run so agent A could record its walk-fix proof, and set `SIM_LOCK` back to `none`.
- Wait for the lock to be `none`, then write your own label into it.
- Start the sim with the box on the table:
  ```bash
  AH_SIM_TABLE_HEIGHT=0.70 scripts/real/sim/sim_ui.sh up
  ```
  This uses tmux session `ah_simui` and serves the UI on 127.0.0.1:8202. The status line should show box_z 0.727 and rtf 1.00; I checked both.
- `runs/real/llm_choice.json` is already set to Fable.

**2. Recorder Python, solved by agent A.** Use the Playwright install in `~/Desktop/AH/ah_simpick`:
```bash
PY="env PLAYWRIGHT_BROWSERS_PATH=../ah_simpick/.tmp/pw_browsers ../ah_simpick/.tmp/pw_venv/bin/python"
```
Wait 10-30 s after `sim_ui.sh up` for the UI to answer.

**3. Init, then the task, recorded** (pin the recorder to cores 14–23, away from the sim):
```bash
PY=<python with playwright>
$PY scripts/real/sim/sim_shots.py --out logs/tp_shots --shot-dir logs/sim_robot/shots --name init \
   --click '#btn-bringup' --every 0 --duration 180 --until 'init: robot standing' --cpus 14-23
$PY scripts/real/sim/sim_shots.py --out logs/tp_shots --shot-dir logs/sim_robot/shots --name pick \
   --say 'pick up the box' --every 10 --duration 1500 --until 'Task done|Task failed' --tail 15 \
   --video logs/tp_video/pick_uncut.mp4 --video-fps 15 --cpus 14-23
```

**4. Read** `runs/real/ui_*/events.jsonl` and `gate_verdicts.jsonl`, plus the video.
- Fix the first real defect in a minimal commit on `wave9/table-pick`, rerun, and repeat until 3 picks in a row succeed (contact + lift verified by the gates, not assumed).
- Expected first defects:
  - lidar in the sim;
  - C3 evaluated before the squeeze (move it after);
  - whether `pick_side_table` reaches z 0.73 at x 0.25–0.55;
  - the table may obstruct the walk: the planner must stop at the stance band.

**5. Copy the uncut video and a sped-up copy to `sim_shots/`.**
- Make the sped-up copy by speeding up only the idle (planning / waiting) spans with ffmpeg, and burn in an "×N" label.
- Show the user a frame sheet.

**6. Then** ask the user before merging `wave9/table-pick` to main (`main` is 8d074ff on origin). Report each merge.

## 7. Agents still running at handoff

- **A** (sim bring-up, task id adda5ebc8aba8cf1e): its walk proof video waits for SIM_LOCK. It may push more walk commits to `wave9/legion-sim`; merge those into table-pick.
- **Workflow wf_afa5e313-fd4:** reach / loop tracks (Fable agents) are still building. Its integrate phase may create `wave9/floor-pick`. Don't let two sims run: the lock protocol is in its prompt.
