# `agentic_humanoids.sim.cameras`

Isaac RTX cameras for **every video of an Isaac run** (wave 2, "use the Isaac camera for all videos") and for the agent
UI (ticket M0c, `docs/plan_generalist_mvp.md` section 4), with a labelled MuJoCo EGL replica as the fallback where RTX
cannot render. Configuration: `configs/ui.yaml` `video`.

## Run videos (what every Isaac run records)

Both Isaac runtimes (`orchestrator.pick.runtime.IsaacPickRuntime`, `orchestrator.isaac_runtime.IsaacButtonRuntime`) own a
`VideoSession` (`session.py`; built by `orchestrator.video.make_video_session`) and record each run into
`<run>/video/`:

| File | Content |
|---|---|
| `world_camera.mp4` | third-person world camera, 1280x720 |
| `closeup_camera.mp4` | fixed workspace close-up (table + basket), 1280x720; only where the preset defines one (pick / place scenes) |
| `composite.mp4` | both side by side (2560x720) |
| `frames/<camera>/f<step>.jpg`, `index.jsonl` | the frames (banner burned in) and per-capture timing / labels |
| `provenance.json` | `source` (`isaac_rtx` or `mujoco_egl`), `reason`, `physics`, `label`, cameras, encoder, RTX settings applied, recorder timing |

* **Source.** Decided before Kit starts (`settings.resolve_source` / `rtx_available`): `isaac_rtx` when
  `video.source: isaac_rtx`, the job runs inside `AH_ISOLATE=bwrap` (`video.rtx.require_isolate`) and the NVIDIA driver is
  not in `video.rtx.blocked_driver_prefixes` (595.x segfaults in Kit's RTX plugin; a segfault cannot be caught, hence the
  pre-check). Otherwise `video.fallback_source` (`mujoco_egl`): the runtime stores the robot / object state at every
  capture step and `VideoSession.stop` renders it with the MuJoCo replica; every such frame carries a red
  `KINEMATIC REPLAY - no physics` line and the provenance says so. `AH_VIDEO_SOURCE=mujoco_egl` forces the replica.
* **Off switch.** `video.record.enabled: false`, or `--no-video` on `pick_run.py`, `run_nl_demo.py`,
  `run_play_motion.py`, or `video=None` when constructing a runtime.
* **Quality.** 1280x720 per camera; one frame every `every_n_steps: 2` control steps (50 Hz) = 25 fps, played at 25 fps =
  sim real time; JPEG q95 4:4:4 intermediates (`record.frame_format: png` for lossless); libx264 CRF 16, `medium`,
  yuv420p, `+faststart`, streamed through ffmpeg (no run is held in memory). After launch `apply_rtx_settings` sets
  `video.rtx.antialiasing` (DLAA) and `video.rtx.carb_settings` (DLSS quality model, 4 direct-lighting samples per pixel).
  Crops of the same frame (`frames/*/f000300.jpg` of `runs/ui/video_cost/kit_default/vid_r0` vs `v1/vid_r0`) show Kit's default leaves the contact shadows and floor
  texture slightly blotchy, and DLAA + 4 spp smooths them. They cost 55-58 ms per render, against 38.6 ms with Kit's
  defaults (`video.rtx.antialiasing: null`, `carb_settings: {}` turns them off).
* **Framing.** `video.presets` holds per-scene-family overrides of `world_camera` / `closeup_camera`;
  `video.scene_presets` maps a scene kind to a preset (pick tasks: their `scene`, `table` / `ball_basket` -> `tabletop`;
  `IsaacButtonRuntime` -> `button`). `tests/unit/test_run_video.py` checks that the `tabletop` world camera sees the
  table, the cubes, the basket and the robot from its spawn to its pick stance, and the close-up sees the cubes, the
  basket opening and the held cube at lift height (1.15-1.45 m) below the banner. That last check was added after the
  first close-up (eye 1.8 m high, target 0.5 m) cut the held cube off at the top of the frame in run `t_sort_video_v2`.
* **Gating.** Kit renders only when the recorder captures (`RenderGate`, enabled at `VideoSession.attach` and kept on,
  so steps between recordings cost nothing). One render serves both cameras. Not gated when another RTX sensor needs
  every step (perception's torso camera: `gate_ok=False`).
* **Banner** (`overlay.py`), per frame, top-left: sim time, labels (`skill`: set by `execute_pick_skill` /
  `run_nl_demo.py`; `phase`: the runtime's current segment name; `run`/`case`; `last`: the outcome of the previous
  skill, e.g. `pick_side_table(cube_red) TASK_FAILED (drift)`, set by `execute_pick_skill`), and while the attachment grasp holds
  an object `ATTACHED: <object> (sim weld, not a physical grasp)` in yellow; bottom-right the source
  (`Isaac Sim RTX camera - physics simulation`). Other code adds lines with an **overlay hook**:
  `rt.add_video_overlay(lambda ctx: [f"lift {h:.2f} m"])` (`ctx = {step, t_sim, camera}`; return `str` or
  `BannerLine(text, style)`; a hook that raises is skipped and logged in `provenance.json`).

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
('isaac_rtx', ['closeup', 'world'], 25.0, {'enable_cameras': True})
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

* Outcomes: s0 picked the cube (`pick_success`), then the cube missed the basket (`place:drop`; release 0.3 mm from the
  basket centre; the cube lies on the floor next to the basket in the video). s1 failed `pick:drift`. 0/2 tasks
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
  frame throughout, including the cube held at head height. The close-up keeps the held cube in frame with the
  current preset; the first preset cut it off (v2).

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
| `world_camera.py` | `VideoConfig` / `WorldCameraConfig` (`configs/ui.yaml` `video`), `camera_set` (presets), look-at rotation/quaternion, intrinsics, projection, MuJoCo orbit, capture schedule, probe table prop, Isaac `CameraCfg` + app hooks (`cameras_app_hook`, `world_camera_app_hook`) |
| `settings.py` | `RecordConfig` (`video.record`), `RtxConfig` (`video.rtx`), `rtx_available` / `resolve_source` (RTX or replica, decided before launch), `apply_rtx_settings` |
| `session.py` | `VideoSession` (one per Isaac process: launch overrides + app hooks, `attach`, `start` / `stop` one run), `ReplicaRecorder` (fallback), `attachment_hook` |
| `run_video.py` | `RunVideoRecorder` (multi-camera, gated, banner + writer threads), `finalize_run_video` (mp4s + composite + provenance), `encode_frames`, `encode_composite`, `StreamWriter`, `decode_mp4` |
| `overlay.py` | banner: `base_lines`, `BannerLine`, `attached_text`, `burn_banner`, overlay-hook type |
| `recorder.py` | M0c `WorldCameraRecorder` (step callback -> `frames/f<step>.jpg` + `index.jsonl`), `RenderGate`, `assemble_mp4` |
| `replica.py` | MuJoCo EGL replica of the same views: `render_replica` (M0c) and `render_replica_states` (run-video fallback, labelled) |
| `timing.py` | randomized-round schedule and same-round paired cost of the timing probes |

## Environment

`world_camera.py` (except `make_world_camera_cfg` / the app hooks), `recorder.py`, `overlay.py`, `settings.py` (except
`apply_rtx_settings`) and `run_video.py` are numpy + pydantic + Pillow (+ `imageio_ffmpeg` to encode; any env).
`session.py` attaches Isaac sensors (sonic env) but builds and tests without Kit. The Isaac parts need the sonic env; `replica.py` needs `mujoco` (sonic env) with `MUJOCO_GL=egl`.

## Probe (M0c) and measured results

`scripts/ui/probe_world_camera.py` (see its docstring for the exact commands). One Isaac process per mode tracks
`macarena_001__A545` (27.5 s clip + 1 s lead-in + 1 s hold = 1480 control steps, 29.6 s sim) once per condition,
seed 0, DR off; steps/s = 1480 / wall time of `SonicTracker.execute`. Host: clifford, RTX 3090, driver 570.133.07,
every job inside `AH_ISOLATE=bwrap`. Each camera job ran at the same time as its camera-off job on another GPU, and
other users' jobs were running on the host, so compare a camera row with the camera-off rows of the same run.

| run | camera off | camera, never read | N = 5 | N = 10 | N = 5 gated | N = 10 gated |
|---|---|---|---|---|---|---|
| v1 (markers on, spawn pose only: frames show empty ground) | 14.58, 14.40 | 9.97 | 9.78 | 9.52 | 11.38 | 11.79 |
| v2 (markers on, runtime placement) | 12.77, 11.96, 12.00 | 8.90 | 8.20, 8.81 | 8.73 | 11.26 | 12.16 |
| v3 (markers hidden, runtime placement; the configured default) | 11.52, 11.70, 11.98 | 8.10 | 8.33 | 9.36 | 12.37 | 12.41 |
| v3, `renders_per_capture: 2` (third concurrent job) | | | 8.54 | | 10.11 | 11.85 |

(control steps per wall-clock second; real time is 50.)

* **The camera works.** Every Isaac run (v2, v3) recorded the robot and table at 640x480: 296 JPEGs at N = 5, 148 at
  N = 10, plus an mp4 assembled from them. The spawn offset alone put the camera at Isaac world (-1.3, -2.4, 1.8)
  while SONIC's env 0 origin is (-20, -76, 0.004), so v1 shows only the floor. `place_world_camera` fixes that.
* **Cost.** Once an RTX sensor exists, Isaac Lab renders every control step. The ungated camera runs at 8.1-10.0
  steps/s against 11.5-14.6 steps/s with the camera off in the same run (19-36 % fewer steps/s). N barely
  matters. Per frame: GPU read 4.6-5.2 ms, JPEG write 2.6-3.1 ms.
* **Gating removes the cost.** Gated (Kit renders only on capture steps), N = 5 ran at 12.37 and N = 10 at 12.41
  steps/s, against 11.5-12.0 for the v3 camera-off job. One render plus read costs 28-34 ms per frame. With 2 renders
  per capture it costs about 61 ms and N = 5 drops to 10.11 steps/s.
* **Gated frames show the current step.** Mean absolute pixel difference in a robot crop (190x300 px, 0-255). Ungated
  frames of the same step from two runs differ by 1.91 (RTX noise floor), and frames 5 steps apart by 5.91. A gated
  frame differs from the ungated frame of the same step by 2.95 (2.63 with 2 renders), and from the frame 5 steps
  earlier by 6.59. For N = 10: 3.31 vs 9.16. The small excess over the noise floor is consistent with RTX temporal
  accumulation carried over from the last render.
* **Tracking is unchanged.** `mpjpe_l` is 25.67 mm in every RTX-kit condition and 25.77 mm in every physics-only
  condition. The two Kit experiences differ slightly; the camera and gating do not change it.
* **MuJoCo EGL replica** (same eye/target, from telemetry, run after the clip): 306 frames per clip at
  1.6-2.2 ms render + 1.9-2.8 ms JPEG per frame, off the sim loop. It works on any EGL host.
* **Kit start-up:** 47.7-88.3 s with the camera (shader cache warm after the first run), 50.4-79.2 s without.
* **bwrap:** every run used it. No run without it was attempted, because without the namespace Kit's Vulkan renderer
  enumerates every GPU on the shared host (the reason `run_job.sh` has `AH_ISOLATE=bwrap`). On bluesclues
  (driver 595.91) RTX rendering segfaults (docs/reproduce.md), so the UI must use `fallback_source` there.

Default set from this at the time: `video.source: isaac_rtx`, `fallback_source: mujoco_egl`, `every_n_steps: 5`,
`gate_rendering: true`, `hide_debug_markers: true`, 640x480. The run-video defaults now record 1280x720 every 2 steps
(see "Run videos"). To reproduce these M0c rows, add `--set video.world_camera.width=640 video.world_camera.height=480
video.world_camera.hfov_deg=70`, and use the `N` of each condition. Frames and mp4s: `runs/ui/m0c/camera_v3/{n5,n10,n5g,n10g}/` and
`runs/ui/m0c/camera_v3/replica/` on the cluster (`scripts/cluster/ah_remote.sh fetch runs/ui/m0c/camera_v3/...`).

```bash
AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/m0c_camera_v3.log env PYTHONPATH=src \
    .envs/sonic/bin/python scripts/ui/probe_world_camera.py --mode camera --out runs/ui/m0c/camera_v3 \
    --conditions cam_noread:0 n5:5 n10:10 n5g:5g n10g:10g --replica 5          # ~15 min
AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/m0c_off_v3.log env PYTHONPATH=src \
    .envs/sonic/bin/python scripts/ui/probe_world_camera.py --mode off --out runs/ui/m0c/off_v3 \
    --conditions off1:0 off2:0 off3:0                                           # ~8 min
```

`PYTHONPATH=src` is needed only in a cluster worktree, because the envs' editable install points at the main checkout.

## Tests

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_world_camera.py tests/unit/test_run_video.py --doctest-modules src/agentic_humanoids/sim/cameras
```

Part of the [`sim` module](../README.md).
