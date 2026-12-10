# `agentic_humanoids.sim.cameras`

Isaac RTX cameras for **every video of an Isaac run** (wave 2, "use the Isaac camera for all videos") and for the agent
UI (ticket M0c, `docs/plan_generalist_mvp.md` section 4), with a labelled MuJoCo EGL replica as the fallback where RTX
cannot render. Configuration: `configs/ui.yaml` `video`.

## Run videos (what every Isaac run records)

Both Isaac runtimes (`orchestrator.pick.runtime.IsaacPickRuntime`, `orchestrator.isaac_runtime.IsaacButtonRuntime`) can own
a `VideoSession` (`session.py`; built by `orchestrator.video.make_video_session`). They record only when asked
(`video="auto"` or a session; the default `video=None` adds no cameras and changes no Kit setting). The recording
scripts (`pick_run.py`, `run_play_motion.py`, `run_nl_demo.py`) opt in, and each run is written to `<run>/video/`:

| File | Content |
|---|---|
| `world_camera.mp4` | third-person world camera, 1280x720 |
| `closeup_camera.mp4` | fixed workspace close-up (table + basket), 1280x720; only where the preset defines one (pick / place scenes) |
| `hand_camera.mp4` | camera that FOLLOWS the grasping palm (`video.hand_camera`, `follow: palm`: `eye_m` / `target_m` are offsets from the palm point, re-applied before every capture), 1280x720; Isaac RTX only (the replica fallback records the fixed cameras only); pick / place scenes |
| `composite.mp4` | both side by side (2560x720) |
| `frames/<camera>/f<step>.jpg` | the frames (banner burned in); deleted after a clean encode unless `video.record.keep_frames: true` (one M0b cell: 542 MB of q95 JPEGs next to 35 MB of mp4s) |
| `index.jsonl` | per-capture timing / labels |
| `provenance.json` | `source` (`isaac_rtx` or `mujoco_egl`), `reason`, `physics`, `label`, cameras, encoder, RTX settings applied, recorder timing |

* **Source.** Decided before Kit starts (`settings.resolve_source` / `rtx_available`): `isaac_rtx` when
  `video.source: isaac_rtx`, the job runs inside `AH_ISOLATE=bwrap` (`video.rtx.require_isolate`) and the NVIDIA driver is
  not in `video.rtx.blocked_driver_prefixes` (595.x segfaults in Kit's RTX plugin; a segfault cannot be caught, hence the
  pre-check). Otherwise `video.fallback_source` (`mujoco_egl`): the runtime stores the robot / object state at every
  capture step and `VideoSession.stop` renders it with the MuJoCo replica; every such frame carries a red
  `KINEMATIC REPLAY - no physics` line and the provenance says so. `AH_VIDEO_SOURCE=mujoco_egl` forces the replica.
* **Off switch.** `video.record.enabled: false`, or `--no-video` on `pick_run.py`, `run_nl_demo.py`,
  `run_play_motion.py`, or `video=None` (the default) when constructing a runtime.
* **Perception runs.** A runtime that carries perception's RTX torso camera gets no session unless
  `video.record.with_perception: true` (`orchestrator.video.runtime_video`). `attach` would otherwise apply
  `video.rtx` (global Kit settings: DLAA, 4 direct-lighting samples per pixel, DLSS mode; the v5 provenance shows them
  changed from Kit's 1 spp / no AA), which changes the perception images, and the render gate would starve the torso
  camera. With `with_perception: true` the session is ungated and leaves Kit's settings alone (`apply_rtx=False`). Its
  cost and its effect on perception results have not been measured.
* **Quality.** 1280x720 per camera; one frame every `every_n_steps: 2` control steps (50 Hz) = 25 fps, played at 25 fps =
  sim real time; JPEG q95 4:4:4 intermediates (`record.frame_format: png` for lossless); libx264 CRF 16, `medium`,
  yuv420p, `+faststart`, streamed through ffmpeg (no run is held in memory). After launch `apply_rtx_settings` sets
  `video.rtx.antialiasing` (DLAA) and `video.rtx.carb_settings` (DLSS quality model, 4 direct-lighting samples per pixel).
  Crops of the same frame (`frames/*/f000300.jpg` of `runs/ui/video_cost/kit_default/vid_r0` vs `v1/vid_r0`) show Kit's default leaves the contact shadows and floor
  texture slightly blotchy, and DLAA + 4 spp smooths them. They cost 55-58 ms per render, against 38.6 ms with Kit's
  defaults (`video.rtx.antialiasing: null`, `carb_settings: {}` turns them off).
* **Framing.** `video.presets` holds per-scene-family overrides of `world_camera` / `closeup_camera`;
  `video.scene_presets` maps a scene kind to a preset (pick tasks: their `scene`, `table` / `ball_basket` -> `tabletop`;
  `IsaacButtonRuntime` -> `button`). `tests/unit/test_run_video.py` builds the table, the basket (floor to rim) and the
  cube strip from `configs/orchestrator_pick.yaml` and checks that the `tabletop` world camera sees them and the robot
  from its spawn to its pick stance, and that the close-up sees the cubes and the whole basket (floor to rim, at least
  20 px from every edge, floor not hidden by the table top), that every strip cube's projected bounding box is at least
  80 px on its smaller side, and that the held cube stays in frame (8 px margin) and below the banner. The held-cube
  box is the path measured in Isaac (`a1_closeup_B2` telemetry: x 0.631-0.698, y -0.277..-0.150, z 0.942-1.147 m
  while lifted, `logs/afx_closeup_measure_B2.log`), mirrored in y for left-hand picks, as the box x 0.62-0.71,
  |y| 0.14-0.29, z 0.94-1.16 m (it contains the measured range) plus the 3 cm half cube; "below the banner" means below the rows a real 3-line banner (`run`, `last` and `ATTACHED` set)
  draws on a 1280x720 frame (92 px). The `tabletop` close-up is an overhead workspace view: eye (0.64, 0.04, 2.25) m,
  target (0.74, 0.0, 0.58) m, 43.5 deg. Earlier close-ups cut off the held cube (`t_sort_video_v2`), clipped the
  basket (`t_sort_video_v5`) or were wide shots with ~28-38 px cubes (`t_sort_video_v6`, eye (2.0, -1.4, 2.6), 62 deg).
* **Close-up choice (A-fixes).** Three candidates were run in Isaac on `t_sort_probe` s0 under `AH_ISOLATE=bwrap`
  (`logs/a1_closeup_{A2,B2,D2}.log`, `runs/orchestrator/pick/a1_closeup_{A2,B2,D2}/`): all three `pick_success` then
  `place:drop`, 924 frames per camera at 25 fps, `source isaac_rtx`, no errors. Cube sizes are measured by
  `scripts/ui/measure_closeup.py` (`logs/afx_closeup_measure_{A2,B2,D2}.log`): close-up frame at t = 8 s (1280x720),
  colour mask = the cube's channel exceeds the others by 15 (the lit top faces render pale, e.g. red top
  (245, 211, 207)), connected component nearest the cube's projected telemetry position (the projected centre lies 0.3-0.5 px from a
  mask pixel in all nine cases, consistent with `world_camera.project` modelling Isaac's camera). Bounding boxes (w x h px, red /
  green / blue): A (eye (0.47, 0.25, 2.25), 50 deg) 80x84 / 82x82 / 86x90; B (eye (0.41, 0.04, 2.37) -> (0.56, 0,
  0.58), 38.3 deg) 98x104 / 118x110 / 120x114; D (front view looking back at the robot) 102x102 / 114x116 / 122x110.
  B was chosen first, but the same script showed the lifted cube's projected box reaching v = -25 px in B (top edge,
  under the banner: the frame at t = 26 s shows the cube behind a 2-line banner for the ~6 s lift hold). The preset
  was then moved to the pose above by a grid search over eye x/z, target x and field of view against the test's checks
  (largest strip cubes with the held box clear of the banner). **Isaac check of this final pose** (`afx_closeup_v4`,
  `t_sort_probe` L0 s0, Isaac RTX, pick + place succeeded; `scripts/ui/measure_closeup.py`): strip cubes 92x86 /
  108x106 px at t = 8 s, each within 0.3 px of its projected centre; the held cube's image box over pick + place is
  u 848-1272, v 181-459 px, so it stays below the 92 px banner, but its right edge reaches the 8 px frame margin
  (1272 of 1280 px) during the carry to the basket. That carry goes further than the box the test checks (measured
  held cube y -0.442..-0.164 m, z 0.941-1.242 m, against the test's |y| <= 0.32 m, z <= 1.147 m): the test covers the
  lift, not the whole carry.
* **Hand camera** (place-fix review: the earlier wide close-up showed the held cube at about 20 px). A
  third camera, `video.hand_camera` with `follow: palm`, is re-placed before every capture at the grasping palm point
  plus `eye_m` (tabletop preset: 0.55 m ahead, 0.30 m above, looking back at the palm, hfov 50 deg)
  (`world_camera.follow_pose`, `VideoSession.follow_now`, fed by the runtime's `_video_follow_point`; the pick runtime
  gives the grasping hand's palm point). `tests/unit/test_run_video.py` checks that the palm is the image centre and a
  6 x 6 x 10 cm cube beside it stays >= 80 px inside the frame at the grasp and over the basket. `video.record.hand:
  false` turns it off. The composite is then world | close-up | hand.
* **Gating.** Kit renders only when the recorder captures (`RenderGate`, enabled at `VideoSession.attach` and kept on).
  Gating cuts the camera cost but does not remove it: M0c v4 measured a median 8.2 % at N = 5 (6.2-18.4 %) for one
  640x480 camera, against 26.5-35.4 % ungated (see "Probe (M0c)" below). One render serves both cameras. Runtimes that
  carry perception's torso camera do not build a video session at all (see "Off switch").
* **Banner** (`overlay.py`), per frame, top-left: sim time, labels (`skill`: set by `execute_pick_skill` /
  `run_nl_demo.py`; `phase`: the runtime's current segment name; `run`/`case`; `last`: the outcome of the previous
  skill, e.g. `pick_side_table(cube_red) TASK_FAILED (drift)`, set by `execute_pick_skill`), and while the attachment grasp holds
  an object `ATTACHED: <object> (sim weld, not a physical grasp)` in yellow; bottom-right the source
  (`Isaac Sim RTX camera - physics simulation`). Other code adds lines with an **overlay hook**:
  `rt.add_video_overlay(lambda ctx: [f"lift {h:.2f} m"])` (`ctx = {step, t_sim, camera}`; return `str` or
  `BannerLine(text, style)`; a hook that raises is skipped and logged in `provenance.json`). Lines wider than the camera image are
  wrapped (`overlay.wrap_lines`: at the 3-space field separators first, then at spaces; the style is kept), so the
  banner fits each panel of `composite.mp4` (each panel is one camera's frame with its own banner). Before wave3 the
  first line ran past a 1280 px panel once `run` and `last` were set (v6: `... last: pick_side_table(cube_red)
  SUCCEEDED` reached the panel's right edge at 24 px). With the automatic font size (`record.font_px: 0`) the font
  shrinks (to `font_min_px`) only when a single word is wider than the image; an explicit `font_px` > 0 is always
  honoured (such a word is clipped at the edge). Wrapped pieces are stripped of separator spaces. The source tag
  shrinks to fit the same way.

```python
rt = IsaacPickRuntime(ocfg, pcfg, spec, tracker_overrides={"gpu": 0},
                      video=make_video_session("ball_basket"))       # cameras added at launch when RTX is available
rt.reset(0, (-0.5, 0.0, 0.0)); rt.start_video("runs/x/cell/video", run="cell")
execute_pick_skill(req, rt_wrapper)                                  # banner: skill pick_side_table(cube_red), phases
v = rt.stop_video()        # {"mp4": {"world": ..., "closeup": ..., "composite": ...}, "source": "isaac_rtx", "fps": 25.0}
```

```python
>>> from agentic_humanoids.sim.cameras import VideoSession, load_video_config
>>> s = VideoSession(load_video_config(), preset="tabletop", env={"AH_ISOLATE": "bwrap"}, driver="570.133.07")
>>> s.source, sorted(s.cams), s.describe()["fps"], s.tracker_overrides()
('isaac_rtx', ['closeup', 'hand', 'world'], 25.0, {'enable_cameras': True})
```

### Measured (clifford, RTX 3090, driver 570.133.07, `AH_ISOLATE=bwrap`, 2026-12-09)

**Cost of the defaults** (world + close-up at 1280x720, every 2 steps, gated, banner, DLAA + 4 spp), measured with
`probe_world_camera.py --preset tabletop --conditions ref:0g vid:2r --repeats 3` (`logs/wave2_video_cost_v1.log`,
`runs/ui/video_cost/v1/`). Each run is the 1480-step macarena clip, and the order is shuffled within each round.

| round | camera off (`ref`, gated, never captured) | recording (`vid`) | cost |
|---|---|---|---|
| 0 | 12.21 | 6.23 | 49.0 % |
| 1 | 12.07 | 6.65 | 44.9 % |
| 2 | 12.48 | 6.57 | 47.4 % |

Median cost is **47.4 %** (44.9-49.0) in steps/s; 50 steps/s is real time. Per capture: render 55.1-58.3 ms
(one render serves both cameras) and GPU read 14.6-15.5 ms for both cameras. The writer queue wait is 0.3 ms
(writing never blocked the loop), and draining the writers at the end took 0.002 s. Render plus read accounts for
about 54 s of the ~104 s that recording adds per clip. The rest was not broken down further: it includes the JPEG and banner
work in the writer threads, which share the CPU with the sim loop. Encoding afterwards (three mp4s from 2 x 740 JPEGs)
took 38.9 s and is not in the steps/s figures. A camera-off-only process at the same time
(`logs/wave2_video_off_v1.log`) ran 11.32-13.83 steps/s. With Kit's default render settings (`logs/wave2_video_kitdefault.log`, 8 s
sim cut) recording ran at 6.87 steps/s with 38.6 ms renders. To trade quality for speed, use `every_n_steps: 4`
(12.5 fps), `record.closeup: false`, or a smaller size. The output videos are 740 frames = 29.60 s at 25 fps for a
29.6 s sim clip, in every file (`world_camera.mp4`, `closeup_camera.mp4`, `composite.mp4`).

**M0b pick -> place with cameras on** (`pick_run.py --task t_sort_probe --limit 2`, `logs/wave2_pick_video_v5.log`,
`runs/orchestrator/pick/t_sort_video_v5/t_sort_probe_L0_s{0,1}/video/`):

* Outcomes: s0 picked the cube (`pick_success`), then the place failed (`place:drop`). The video shows the place
  reference was not tracked to the basket: from 31.5 s to the release the hand stays at the table's front edge, never
  over the basket, and the released cube falls to the floor under the table, not into or beside the basket. The
  row's `release_from_centre_mm` (0.3 mm) is the **planned** release offset (FK of the place reference's last frame,
  `pick/execute.py`), not where the cube was released; a measured release position is the place-fix ticket's job.
  s1 failed `pick:drift`. 0/2 tasks
  succeeded. The 6 cm cube baseline without cameras was pick 4/9 and place 1/4 given a pick. Runs v2 and v4 gave the
  same outcomes and the same frame counts. They had an empty walk-bank index cache in the cluster worktree, so v5,
  with the real bank, is the reference run. Wall time per cell was 371 s (s1) and 476 s (s0).
* Videos were encoded in the run (`provenance.json`: `source isaac_rtx`, `physics true`, no errors). s0 has 924 frames
  (36.96 s) and s1 has 677 frames (27.08 s), the same in `world_camera.mp4`, `closeup_camera.mp4` (1280x720) and
  `composite.mp4` (2560x720), so playback runs in sim real time.
* Stills checked by eye (`video/stills/composite_t*.png`): the banner is legible. The skill and phase read
  `pick_side_table(cube_red)` / `approach0`, `settle0`, `generation_hold`, `pick`, then `place(basket)` /
  `place_plan_hold`, `place`, `after_place`. The yellow `ATTACHED: cube_red (sim weld, not a physical grasp)` line
  shows from the grasp to the release. The world view keeps the table, the three cubes, the basket and the robot in
  frame throughout, including the cube held at head height. The v5 close-up kept the held cube in frame but clipped
  the basket at its bottom-left corner; the preset was re-framed afterwards (see "Framing" and run v6 below).

**Run v6 (after the review fixes: opt-in sessions, re-framed close-up, `keep_frames: false`)**, same command with
`--out runs/orchestrator/pick/t_sort_video_v6` (`logs/wave2_pick_video_v6.log`):

* Same outcomes as v5: s0 `pick_success` then `place:drop`, s1 `pick:drift`; 0/2. Wall 478.6 s (s0) and 378.1 s (s1).
* 924 and 677 frames per mp4 (world, close-up, composite), `source isaac_rtx`, no errors. Render 51.6 / 50.6 ms and
  read 13.2 / 13.4 ms per capture (both cameras), in-run encode 44.5 / 34.6 s.
* `frames/` was deleted after the encode: the `video/` folder is 48 MB (s0) and 35 MB (s1), against 542 MB of frames
  alone for v5 s0.
* Stills checked by eye (`rv_*.png` in each cell folder): the close-up now shows the whole basket; the table top hides
  its far corner from this viewpoint. The `last:` line shows each skill's outcome, e.g.
  `last: pick_side_table(cube_red) SUCCEEDED` during the place, and `last: place(basket) ERROR (not_holding)` after s1's
  place was called without a held cube.

**Button runtime (`IsaacButtonRuntime`, preset `button`)**, `run_play_motion.py --clips squat_001__A359 --seeds 0 --dr off`
under `AH_ISOLATE=bwrap` (`logs/wave2_play_video_v1.log`, `runs/orchestrator/play_motion/wave2_video_v1/`): the clip
succeeded; `world_camera.mp4` has 262 frames (10.48 s), `source isaac_rtx`, render 35.6 ms + read 6.7 ms per capture
(one camera), no errors. The process did not exit after `close()` (same as `pick_run.py` under bwrap); it was killed
10 min after `done`, and `run_play_motion.py` / `run_nl_demo.py` now take `--hard-exit` like `pick_run.py`.
`run_nl_demo.py` itself (and the camera app hook chained with the live-perception scene patch, which
`with_perception: false` now avoids) was not run on GPU in this ticket.

**Replica fallback on GPU**, same command with `AH_VIDEO_SOURCE=mujoco_egl MUJOCO_GL=egl`
(`logs/wave2_play_replica_v1.log`, `runs/orchestrator/play_motion/wave2_replica_v1/`): 262 frames, `source mujoco_egl`,
`physics false`, the red `KINEMATIC REPLAY - no physics` line and the replay source tag on every frame (checked on a
still at t = 5 s). The replica path on a host without bwrap or with a blocked driver goes through the same code (only
the source decision differs) and was not run separately.

MuJoCo renders that remain (debug only) label themselves: `render.overlay` `REPLAY_LABEL` for replays of recorded runs
(`scripts/orchestrator/pick_render_clip.py`, `render_press_clip.py`, `render_play_motion_clip.py`, the fallback of
`render_nl_demo.py`), `PREVIEW_LABEL` for DreamControl reference previews (`scripts/motiongen/*`), and a generic
`MuJoCo kinematic render - no physics` for everything else (`render.core.render_frames` default).

## The M0c world camera

One camera pose (`configs/ui.yaml` `video.world_camera`: `eye_m`, `target_m`, `up`, size, `hfov_deg`) feeds two video
sources:

* `isaac_rtx`: an Isaac Lab `CameraCfg` (RGB only, OpenCV/`ros` convention) added to SONIC's scene as
  `scene["ui_world_camera"]` by an app hook, moved after launch to `eye_m + tracker.origin` by `place_world_camera`
  (SONIC's env origin comes from the terrain, measured (-20, -76, 0.004) on clifford, and the env prim is not
  translated: the spawn offset alone left the camera looking at empty ground in run `camera_v1`), and recorded to JPEG
  every N control steps by `WorldCameraRecorder` (a `SonicTracker` step callback);
* `mujoco_egl`: the render module's MuJoCo scene placed at the same eye/target (`mujoco_orbit`), rendering recorded
  tracker state (`render_replica`), so it can run in another process with no Isaac.

```python
>>> from agentic_humanoids.sim.cameras import load_video_config, look_at_quat, project
>>> vc = load_video_config(); wc = vc.world_camera
>>> project(wc, [wc.target_m]).round(1).tolist()          # the look-at point is the image centre
[[640.0, 360.0]]
>>> [round(v, 3) for v in look_at_quat([0.0, -3.0, 1.0], [0.0, 0.0, 1.0])]   # wxyz, OpenCV optical
[0.707, -0.707, 0.0, 0.0]
```

Isaac use (sonic env, GPU; on clifford inside `AH_ISOLATE=bwrap`):

```python
tr = SonicTracker(TrackerConfig.load(overrides={"enable_cameras": True, "props": [table_prop(vc.probe.table)]}),
                  app_hooks=[world_camera_app_hook(wc)])
tr.reset(seed=0); place_world_camera(tr.isaac_scene[CAMERA_KEY], wc, tr.origin)
rec = WorldCameraRecorder(tr.isaac_scene[CAMERA_KEY], "runs/ui/x", every_n=wc.every_n_steps)
tr.add_step_callback(rec); tr.execute(motion); rec.close()
assemble_mp4("runs/ui/x/frames", "runs/ui/x/world_camera.mp4", 50 / wc.every_n_steps)
```

Isaac Lab renders the whole RTX scene **every control step** as soon as one RTX sensor exists, whatever N is (N only
saves the GPU->CPU read and the JPEG encode). `RenderGate` makes the env's `sim.render()` a no-op so Kit renders only on
capture steps ("gated" conditions of the probe; `renders_per_capture` real renders before each read).

## Files

| File | Purpose |
|---|---|
| `world_camera.py` | `VideoConfig` / `WorldCameraConfig` (`configs/ui.yaml` `video`), `camera_set` (presets), `follow_pose` (palm-following camera), look-at rotation/quaternion, intrinsics, projection, MuJoCo orbit, capture schedule, probe table prop, Isaac `CameraCfg` + app hooks (`cameras_app_hook`, `world_camera_app_hook`) |
| `settings.py` | `RecordConfig` (`video.record`), `RtxConfig` (`video.rtx`), `rtx_available` / `resolve_source` (RTX or replica, decided before launch), `apply_rtx_settings` |
| `session.py` | `VideoSession` (one per Isaac process: launch overrides + app hooks, `attach`, `start` / `stop` one run), `ReplicaRecorder` (fallback), `attachment_hook` |
| `run_video.py` | `RunVideoRecorder` (multi-camera, gated, banner + writer threads), `finalize_run_video` (mp4s + composite + provenance), `encode_frames`, `encode_composite`, `StreamWriter`, `decode_mp4` |
| `overlay.py` | banner: `base_lines`, `BannerLine`, `attached_text`, `wrap_lines` (lines wider than the panel wrap, so the composite panels do not cut the banner off), `burn_banner`, overlay-hook type |
| `recorder.py` | M0c `WorldCameraRecorder` (step callback -> `frames/f<step>.jpg` + `index.jsonl`), `RenderGate`, `assemble_mp4` |
| `replica.py` | MuJoCo EGL replica of the same views: `render_replica` (M0c) and `render_replica_states` (run-video fallback, labelled) |
| `timing.py` | probe run order (`condition_schedule`: rounds, seeded shuffle) and same-round paired cost (`paired_costs`) |

## Environment

`world_camera.py` (except `make_world_camera_cfg` / the app hooks), `recorder.py`, `timing.py`, `overlay.py`, `settings.py` (except
`apply_rtx_settings`) and `run_video.py` are numpy + pydantic + Pillow (+ `imageio_ffmpeg` to encode; any env).
`session.py` attaches Isaac sensors (sonic env) but builds and tests without Kit. The Isaac parts need the sonic env; `replica.py` needs `mujoco` (sonic env) with `MUJOCO_GL=egl`.

## Probe (M0c) and measured results

`scripts/ui/probe_world_camera.py` (see its docstring for the exact commands). It tracks `macarena_001__A545`
(27.5 s clip + 1 s lead-in + 1 s hold = 1480 control steps, 29.6 s sim), seed 0, DR off; steps/s = 1480 / wall time of
`SonicTracker.execute` (real time is 50). Host: clifford, RTX 3090, driver 570.133.07, every job inside
`AH_ISOLATE=bwrap`. Other users' jobs share the host, so the host load (1-min load average, logged per run) moves
during a run.

### Run v4: interleaved, repeated, paired (the numbers to use)

One Isaac process (RTX Kit, camera present) runs four conditions in 3 rounds; each round has every condition once, in
a fresh seeded random order (`timing.condition_schedule`, `video.probe.repeats/order/order_seed`). The baseline
`ref:0g` is the camera in the same Kit with rendering gated and never requested, so Kit never renders: the
in-process "camera off". Each run's cost is taken against `ref` **of the same round** (`timing.paired_costs`). No
other job of ours ran during v4.

| condition | steps/s, rounds 0 / 1 / 2 | cost vs `ref`, same round | median cost |
|---|---|---|---|
| `ref` (camera never rendered) | 13.69 / 14.05 / 12.46 | 0 | 0 |
| N = 10 gated | 13.87 / 13.27 / 11.30 | -1.3 % / 5.6 % / 9.3 % | 5.6 % |
| N = 5 gated (the configured default) | 12.84 / 12.90 / 10.17 | 6.2 % / 8.2 % / 18.4 % | 8.2 % |
| N = 5 ungated | 10.06 / 10.02 / 8.05 | 26.5 % / 28.7 % / 35.4 % | 28.7 % |

Run order: `n10g ref n5g n5 | ref n5g n5 n10g | ref n10g n5g n5`. Host load rose from 10-17 in rounds 0-1 to 18-34
in round 2, which is where the largest costs are. Physics-only Kit (`--mode off`, a separate process started right
after v4, nothing else of ours running): 12.93, 11.90, 11.88 steps/s at load 20-27. That is a different process at a
different load, so it is not a controlled comparison with `ref`, and no cost is derived from it; both lie in
11.9-14.1 steps/s.

* **The camera works.** Every Isaac run with runtime placement (v2-v4) recorded the robot and table at 640x480:
  296 JPEGs at N = 5, 148 at N = 10, plus an mp4 assembled from them. The spawn offset alone put the camera at Isaac
  world (-1.3, -2.4, 1.8) while SONIC's env 0 origin is (-20, -76, 0.004), so v1 shows only the floor.
  `place_world_camera` fixes that.
* **Ungated cost.** Once an RTX sensor exists, Isaac Lab renders every control step, whatever N is. Ungated N = 5
  costs 26.5-35.4 % of steps/s in v4 (19-36 % in v1-v3, see below). Per frame: GPU read 4.1-5.3 ms, JPEG write
  2.3-2.8 ms (the render itself is spread over every step).
* **Gating cuts the cost but does not remove it.** Gated (Kit renders only on capture steps), the cost falls to a
  median of 8.2 % at N = 5 (6.2-18.4 %) and 5.6 % at N = 10 (-1.3-9.3 %). Each captured frame costs one Kit render plus
  read, 25.3-39.7 ms (mean per run), plus a 2.5-3.5 ms JPEG write. That matches the arithmetic: v4 N = 5 round 0
  spends 296 x (25.97 + 2.61) ms = 8.5 s of its 115.2 s, 7.3 %, against a measured 6.2 %. With
  `renders_per_capture: 2` a capture costs about 61 ms (v3).
* **Gated frames show the current step.** Mean absolute pixel difference in a robot crop (190x300 px, 0-255, v3).
  Ungated frames of the same step from two runs differ by 1.91 (RTX noise floor), and frames 5 steps apart by 5.91. A
  gated frame differs from the ungated frame of the same step by 2.95 (2.63 with 2 renders), and from the frame 5 steps
  earlier by 6.59. For N = 10: 3.31 vs 9.16. The small excess over the noise floor is consistent with RTX temporal
  accumulation carried over from the last render.
* **Tracking is unchanged.** `mpjpe_l` is 25.67 mm in every RTX-kit condition and 25.77 mm in every physics-only
  condition. The two Kit experiences differ slightly; the camera and gating do not change it.
* **MuJoCo EGL replica** (same eye/target, from telemetry, run after the clip, v3): 306 frames per clip at
  1.6-2.2 ms render + 1.9-2.8 ms JPEG per frame, off the sim loop. It works on any EGL host.
* **Kit start-up:** 41.0-88.3 s with the camera (shader cache warm after the first run), 33.4-79.2 s without.
* **bwrap:** every run used it. No run without it was attempted, because without the namespace Kit's Vulkan renderer
  enumerates every GPU on the shared host (the reason `run_job.sh` has `AH_ISOLATE=bwrap`). On bluesclues
  (driver 595.91) RTX rendering segfaults (docs/reproduce.md), so the UI must use `fallback_source` there.

### Runs v1-v3: sequential conditions (superseded for timing)

Each condition ran once, in a fixed order, and each camera job ran beside a physics-only camera-off job on another
GPU. **These numbers do not measure the gated cost:** the gated conditions always ran last, after the jobs beside them
had finished (v3: `off_v3` ended 09:00:43, `camera_v3_rpc2` 09:02:19, the gated `n5g` and `n10g` ran about
09:03-09:07), so in v3 they look faster than camera off. In v1 and v2, which had the same order, gated N = 5 was 6-22 %
slower than camera off. The ungated cost (19-36 %) is large enough to survive the confound and agrees with v4.

| run | camera off | camera, never read | N = 5 | N = 10 | N = 5 gated | N = 10 gated |
|---|---|---|---|---|---|---|
| v1 (markers on, spawn pose only: frames show empty ground) | 14.58, 14.40 | 9.97 | 9.78 | 9.52 | 11.38 | 11.79 |
| v2 (markers on, runtime placement) | 12.77, 11.96, 12.00 | 8.90 | 8.20, 8.81 | 8.73 | 11.26 | 12.16 |
| v3 (markers hidden, runtime placement) | 11.52, 11.70, 11.98 | 8.10 | 8.33 | 9.36 | 12.37 | 12.41 |
| v3, `renders_per_capture: 2` (third concurrent job) | | | 8.54 | | 10.11 | 11.85 |

Default set from this for M0c: `video.source: isaac_rtx`, `fallback_source: mujoco_egl`, `every_n_steps: 5`,
`gate_rendering: true`, `hide_debug_markers: true`. Frames and mp4s on the cluster: `runs/ui/m0c/camera_v4/<cond>_r<k>/`
of the branch worktree (`scripts/cluster/ah_remote.sh fetch runs/ui/m0c/camera_v4/...`), and the replica in
`runs/ui/m0c/camera_v3/replica/`.
The run-video defaults now record 1280x720 every 2 steps (see "Run videos"). To reproduce the M0c rows, add
`--set video.world_camera.width=640 video.world_camera.height=480 video.world_camera.hfov_deg=60`, and use the `N` of each
condition.

```bash
AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/m0c_camera_v4.log env PYTHONPATH=src \
    .envs/sonic/bin/python scripts/ui/probe_world_camera.py --mode camera --out runs/ui/m0c/camera_v4 \
    --conditions ref:0g n5g:5g n10g:10g n5:5 --repeats 3                     # ~28 min
AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/m0c_off_v4.log env PYTHONPATH=src \
    .envs/sonic/bin/python scripts/ui/probe_world_camera.py --mode off --out runs/ui/m0c/off_v4 \
    --conditions off:0 --repeats 3                                            # ~7 min, run after (not beside) v4
```

`PYTHONPATH=src` is needed only in a cluster worktree, because the envs' editable install points at the main checkout.

## Tests

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_world_camera.py tests/unit/test_run_video.py --doctest-modules src/agentic_humanoids/sim/cameras
```

Part of the [`sim` module](../README.md).
