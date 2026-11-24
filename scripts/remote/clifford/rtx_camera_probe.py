"""Isaac Sim 5.1 RTX camera probe: render real frames on ONE GPU and check pixels.

Follow-up to ``03_rtx_probe.sh``. On the GPU host (driver 570.133.07) that probe got
past RTX start-up (``rtx.scenedb.plugin`` initialised, which segfaults on
another host' driver 595.91) but stopped at ``import isaacsim.sensors.camera``
because the headless rendering experience does not enable that extension.
This probe enables it, renders a lit test scene (ground plane + red cube) with
a camera at the perception spec resolution (640x480 by default), saves the
frames as PNG and prints pixel statistics so a black or empty image counts as
a failure, not a pass.

Run inside the one-GPU bwrap namespace (the GPU is ordinal 0 there):

  AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh 1 logs/rtx_camera_probe_gpu1.log \
      .envs/sonic/bin/python scripts/remote/clifford/rtx_camera_probe.py \
      --experience .envs/sonic/lib/python3.11/site-packages/isaaclab/apps/isaaclab.python.headless.rendering.kit \
      --vulkan-gpu 0 --out runs/clifford/rtx_camera_probe

Example output (last lines of the log):
  RTX_FRAME rgb shape=(480, 640, 3) mean=97.4 std=41.2 red_px=0.061 png=runs/.../frame_rgb.png
  RTX_FRAME_TIME mean_ms=21.3 over 30 frames
  RTX_CAMERA_PROBE: PASS
"""

import argparse
import os
import sys
import time

_PASS = "RTX_CAMERA_PROBE: PASS"
_FAIL = "RTX_CAMERA_PROBE: FAIL"


def _parse_args() -> argparse.Namespace:
  """Parses the command line.

  Example:
    >>> # python rtx_camera_probe.py --vulkan-gpu 0 --out runs/clifford/rtx_camera_probe
    >>> # -> Namespace(experience='', vulkan_gpu=0, width=640, height=480, warmup=30,
    >>> #              timed=30, out='runs/clifford/rtx_camera_probe')
  """
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--experience", default="", help="Kit experience file.")
  parser.add_argument("--vulkan-gpu", type=int, default=None,
                      help="Vulkan index of the render GPU (0 inside bwrap).")
  parser.add_argument("--width", type=int, default=640)
  parser.add_argument("--height", type=int, default=480)
  parser.add_argument("--warmup", type=int, default=30,
                      help="Render steps before the saved frame.")
  parser.add_argument("--timed", type=int, default=30,
                      help="Render steps timed for the frame-time number.")
  parser.add_argument("--out", default="runs/clifford/rtx_camera_probe",
                      help="Output folder for PNGs (created).")
  return parser.parse_args()


def look_at_quat_wxyz(position, target):
  """Returns the world-frame quaternion (w, x, y, z) of a camera at `position`
  looking at `target`, in Isaac Sim's "world" camera axes (+X forward, +Z up).

  Example:
    >>> import numpy as np
    >>> q = look_at_quat_wxyz(np.array([-3.0, 0.0, 0.0]), np.zeros(3))
    >>> [round(float(v), 3) for v in q]   # already looking along +X: identity
    [1.0, 0.0, 0.0, 0.0]
  """
  import numpy as np  # pylint: disable=g-import-not-at-top
  fwd = np.asarray(target, float) - np.asarray(position, float)
  fwd /= np.linalg.norm(fwd)
  left = np.cross([0.0, 0.0, 1.0], fwd)
  left /= np.linalg.norm(left)
  up = np.cross(fwd, left)
  rot = np.stack([fwd, left, up], axis=1)  # columns = camera x, y, z in world
  w = np.sqrt(max(1e-12, 1.0 + rot[0, 0] + rot[1, 1] + rot[2, 2])) / 2.0
  x = (rot[2, 1] - rot[1, 2]) / (4.0 * w)
  y = (rot[0, 2] - rot[2, 0]) / (4.0 * w)
  z = (rot[1, 0] - rot[0, 1]) / (4.0 * w)
  q = np.array([w, x, y, z])
  return q / np.linalg.norm(q)


def image_stats(rgb):
  """Summarises an RGB uint8 image so an empty/black frame is detectable.

  Example:
    >>> import numpy as np
    >>> img = np.zeros((2, 2, 3), np.uint8); img[0, 0] = (200, 10, 10)
    >>> s = image_stats(img); (s["mean"], s["red_px"], s["nonblack_px"])
    (18.3, 0.25, 0.25)
  """
  import numpy as np  # pylint: disable=g-import-not-at-top
  rgb = np.asarray(rgb)
  r, g, b = (rgb[..., i].astype(int) for i in range(3))
  red = (r > 120) & (r > g + 60) & (r > b + 60)
  return {
      "mean": round(float(rgb.mean()), 1),
      "std": round(float(rgb.std()), 1),
      "red_px": round(float(red.mean()), 3),
      "nonblack_px": round(float((rgb.max(axis=-1) > 8).mean()), 3),
  }


def main() -> int:
  """Boots Kit, renders the probe scene, writes PNGs and prints the verdict.

  Example:
    >>> # main() -> 0 and prints "RTX_CAMERA_PROBE: PASS" when a lit frame
    >>> # with the red cube in view comes back; 1 and "... FAIL <reason>" otherwise.
  """
  args = _parse_args()
  from isaacsim import SimulationApp  # pylint: disable=g-import-not-at-top

  config = {"headless": True, "physics_gpu": 0, "multi_gpu": False,
            "max_gpu_count": 1}
  if args.vulkan_gpu is not None:
    config["active_gpu"] = args.vulkan_gpu
  app = SimulationApp(config, experience=args.experience)

  # pylint: disable=g-import-not-at-top
  import imageio.v2 as imageio
  import numpy as np
  from isaacsim.core.utils.extensions import enable_extension
  enable_extension("isaacsim.sensors.camera")
  app.update()
  from isaacsim.core.api import World
  from isaacsim.core.api.objects import VisualCuboid
  from isaacsim.sensors.camera import Camera
  import omni.usd
  from pxr import Gf, UsdLux
  # pylint: enable=g-import-not-at-top

  os.makedirs(args.out, exist_ok=True)
  world = World(device="cuda:0", backend="torch")
  world.scene.add_default_ground_plane()
  world.scene.add(VisualCuboid(prim_path="/World/red_cube", name="red_cube",
                               position=np.array([0.0, 0.0, 0.25]),
                               scale=np.array([0.5, 0.5, 0.5]),
                               color=np.array([1.0, 0.0, 0.0])))
  stage = omni.usd.get_context().get_stage()
  light = UsdLux.DistantLight.Define(stage, "/World/sun")
  light.CreateIntensityAttr(3000.0)
  light.AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 0.0, 30.0))
  UsdLux.DomeLight.Define(stage, "/World/sky").CreateIntensityAttr(500.0)

  cam_pos = np.array([2.0, 1.5, 1.2])
  camera = Camera(prim_path="/World/probe_camera", position=cam_pos,
                  resolution=(args.width, args.height),
                  orientation=look_at_quat_wxyz(cam_pos, np.array([0.0, 0.0, 0.25])))
  world.reset()
  camera.initialize()
  camera.add_distance_to_image_plane_to_frame()
  for _ in range(args.warmup):
    world.step(render=True)

  rgba = camera.get_rgba()
  ok = rgba is not None and getattr(rgba, "ndim", 0) == 3 and rgba.shape[0] == args.height
  verdict_reason = ""
  if ok:
    rgb = np.asarray(rgba)[..., :3].astype(np.uint8)
    png = os.path.join(args.out, "frame_rgb.png")
    imageio.imwrite(png, rgb)
    stats = image_stats(rgb)
    print(f"RTX_FRAME rgb shape={rgb.shape} mean={stats['mean']} std={stats['std']}"
          f" red_px={stats['red_px']} nonblack_px={stats['nonblack_px']} png={png}",
          flush=True)
    depth = camera.get_depth()
    if depth is not None and np.size(depth):
      d = np.asarray(depth, float)
      finite = np.isfinite(d) & (d > 0)
      print(f"RTX_DEPTH finite_px={finite.mean():.3f}"
            f" min={d[finite].min() if finite.any() else float('nan'):.3f}"
            f" max={d[finite].max() if finite.any() else float('nan'):.3f} m", flush=True)
      if finite.any():
        vis = np.zeros(d.shape, np.uint8)
        vis[finite] = (255 * (1 - (d[finite] - d[finite].min()) /
                              max(1e-6, np.ptp(d[finite])))).astype(np.uint8)
        imageio.imwrite(os.path.join(args.out, "frame_depth.png"), vis)
    if stats["nonblack_px"] < 0.5 or stats["std"] < 3.0:
      ok, verdict_reason = False, "frame is black/flat"
    elif stats["red_px"] < 0.005:
      ok, verdict_reason = False, "red cube not visible"
  else:
    verdict_reason = f"bad rgba: {getattr(rgba, 'shape', None)}"

  t0 = time.perf_counter()
  for _ in range(args.timed):
    world.step(render=True)
  dt_ms = 1000.0 * (time.perf_counter() - t0) / max(1, args.timed)
  print(f"RTX_FRAME_TIME mean_ms={dt_ms:.1f} over {args.timed} frames"
        f" at {args.width}x{args.height}", flush=True)
  print(_PASS if ok else f"{_FAIL} {verdict_reason}", flush=True)
  app.close()
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
