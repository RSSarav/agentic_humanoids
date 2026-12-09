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

## Environment

`world_camera.py` (except `make_world_camera_cfg` / `world_camera_app_hook`) and `recorder.py` are numpy + pydantic +
Pillow (any env). The Isaac parts need the sonic env; `replica.py` needs `mujoco` (sonic env) with `MUJOCO_GL=egl`.

## Probe (M0c) and measured results

`scripts/ui/probe_world_camera.py` (see its docstring for the exact commands). Results: see "M0c results" below.

## Tests

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_world_camera.py --doctest-modules src/agentic_humanoids/sim/cameras
```

Part of the [`sim` module](../README.md).
