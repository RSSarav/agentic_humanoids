"""Headless Isaac Sim boot test for a single, pre-selected GPU.

Boots Isaac Sim, steps a ground-plane scene with PhysX on the GPU and,
optionally, renders one camera frame to verify the RTX (Vulkan) path.

Run with exactly one GPU visible, e.g.:

  CUDA_VISIBLE_DEVICES=8 CUDA_DEVICE_ORDER=PCI_BUS_ID OMNI_KIT_ACCEPT_EULA=YES \
      python scripts/sim/smoke_test_isaacsim.py --experience <kit file> \
      --vulkan-gpu 8

Works with Isaac Sim 4.5 (dreamcontrol env) and 5.1 (sonic env).
"""

import argparse
import sys

_SUCCESS_MARKER = "SMOKE_OK"


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument(
      "--experience",
      default="",
      help="Kit experience file. Empty uses Isaac Sim's default experience.",
  )
  parser.add_argument(
      "--vulkan-gpu",
      type=int,
      default=None,
      help=(
          "Physical (Vulkan) index of the render GPU. Unlike CUDA ordinals,"
          " this ignores CUDA_VISIBLE_DEVICES."
      ),
  )
  parser.add_argument(
      "--steps", type=int, default=200, help="Physics steps to run."
  )
  parser.add_argument(
      "--render",
      action="store_true",
      help="Also render a camera frame (exercises the RTX renderer).",
  )
  return parser.parse_args()


def main() -> int:
  args = _parse_args()

  # Isaac Sim requires SimulationApp to exist before any omni/isaacsim import.
  from isaacsim import SimulationApp  # pylint: disable=g-import-not-at-top

  config = {
      "headless": True,
      "physics_gpu": 0,  # CUDA ordinal; the only visible GPU.
      "multi_gpu": False,
      "max_gpu_count": 1,
  }
  if args.vulkan_gpu is not None:
    config["active_gpu"] = args.vulkan_gpu
  app = SimulationApp(config, experience=args.experience)

  # pylint: disable=g-import-not-at-top
  import torch
  from isaacsim.core.api import World
  # pylint: enable=g-import-not-at-top

  world = World(device="cuda:0", backend="torch")
  world.scene.add_default_ground_plane()
  world.reset()
  for _ in range(args.steps):
    world.step(render=args.render)

  if args.render:
    # pylint: disable=g-import-not-at-top
    import numpy as np
    from isaacsim.sensors.camera import Camera
    # pylint: enable=g-import-not-at-top

    camera = Camera(
        prim_path="/World/smoke_camera",
        position=np.array([3.0, 3.0, 2.0]),
        resolution=(320, 240),
    )
    camera.initialize()
    camera.set_world_pose(
        position=np.array([3.0, 3.0, 2.0]),
        orientation=np.array([0.88, -0.11, 0.25, 0.39]),
    )
    for _ in range(20):
      world.step(render=True)
    rgba = camera.get_rgba()
    print(f"render: frame shape={getattr(rgba, 'shape', None)}", flush=True)

  # SimulationApp.close() can hard-exit, so flush before closing.
  print(
      f"{_SUCCESS_MARKER} torch={torch.__version__}"
      f" gpu={torch.cuda.get_device_name(0)} render={args.render}",
      flush=True,
  )
  app.close()
  return 0


if __name__ == "__main__":
  sys.exit(main())
