# `agentic_humanoids.sim.cameras`

World-fixed third-person RGB camera for the agent UI (ticket M0c, `docs/plan_generalist_mvp.md` section 4). One camera
pose (`configs/ui.yaml` `video.world_camera`: `eye_m`, `target_m`, `up`, 640x480, `hfov_deg`) feeds two video sources:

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
[[320.0, 240.0]]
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
| `world_camera.py` | `VideoConfig` / `WorldCameraConfig` (`configs/ui.yaml` `video`), look-at rotation/quaternion, intrinsics, projection, MuJoCo orbit, capture schedule, probe table prop, Isaac `CameraCfg` + app hook |
| `recorder.py` | `WorldCameraRecorder` (step callback -> `frames/f<step>.jpg` + `index.jsonl`), `RenderGate`, `assemble_mp4` |
| `replica.py` | MuJoCo EGL replica of the same view from `SonicTracker.telemetry_arrays()` |
| `timing.py` | probe run order (`condition_schedule`: rounds, seeded shuffle) and same-round paired cost (`paired_costs`) |

## Environment

`world_camera.py` (except `make_world_camera_cfg` / `world_camera_app_hook`), `recorder.py` and `timing.py` are numpy + pydantic +
Pillow (any env). The Isaac parts need the sonic env; `replica.py` needs `mujoco` (sonic env) with `MUJOCO_GL=egl`.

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

Default set from this: `video.source: isaac_rtx`, `fallback_source: mujoco_egl`, `every_n_steps: 5`,
`gate_rendering: true`, `hide_debug_markers: true`. Frames and mp4s on the cluster: `runs/ui/m0c/camera_v4/<cond>_r<k>/`
of the branch worktree (`scripts/cluster/ah_remote.sh fetch runs/ui/m0c/camera_v4/...`), and the replica in
`runs/ui/m0c/camera_v3/replica/`.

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
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_world_camera.py --doctest-modules src/agentic_humanoids/sim/cameras
```

Part of the [`sim` module](../README.md).
