"""Builds one DreamControl G1 task in Isaac Lab and steps it with zero actions.

Unlike upstream scripts/environments/zero_agent.py (which loops forever), this
runs a fixed number of steps, prints a one-line verdict and exits, so it can
be scripted. It verifies that Isaac Sim boots, the G1 robot and task scene
spawn, the reference trajectories load into the motion library, and PhysX
steps on the GPU.

Must be run from DreamControl/Training (all asset paths are cwd-relative):

  cd submodules/DreamControl/Training
  CUDA_VISIBLE_DEVICES=8 python <this file> --task Isaac-Motion-Tracking-Pick-v0 \
      --num_envs 8 --headless
"""

import argparse
import sys

from isaaclab.app import AppLauncher

_SUCCESS_MARKER = "TASK_SMOKE_OK"


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--task", required=True, help="Gym task id.")
  parser.add_argument("--num_envs", type=int, default=8)
  parser.add_argument("--steps", type=int, default=100)
  parser.add_argument(
      "--ref-motions-path",
      default=None,
      help=(
          "Override the task's reference-trajectory folder (a directory of"
          " *_n.pkl files, e.g. a regenerated <Task>_sim2). Relative paths"
          " resolve against DreamControl/Training."
      ),
  )
  AppLauncher.add_app_launcher_args(parser)
  return parser.parse_args()


def main() -> int:
  args = _parse_args()
  app_launcher = AppLauncher(args)
  simulation_app = app_launcher.app

  # Isaac Lab modules may only be imported after the app is launched.
  # pylint: disable=g-import-not-at-top
  import gymnasium as gym
  import torch
  import isaaclab_tasks  # pylint: disable=unused-import  # Registers tasks.
  from isaaclab_tasks.utils import parse_env_cfg
  # pylint: enable=g-import-not-at-top

  env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
  if args.ref_motions_path:
    env_cfg.ref_motions_path = args.ref_motions_path
  env = gym.make(args.task, cfg=env_cfg)
  unwrapped = env.unwrapped

  env.reset()
  with torch.inference_mode():
    actions = torch.zeros(env.action_space.shape, device=unwrapped.device)
    for _ in range(args.steps):
      env.step(actions)

  root_height = unwrapped.scene["robot"].data.root_pos_w[:, 2].mean().item()
  print(
      f"{_SUCCESS_MARKER} task={args.task}"
      f" motions={unwrapped.motion_lib._num_unique_motions}"  # pylint: disable=protected-access
      f" ref={getattr(env_cfg, 'ref_motions_path', None)}"
      f" obs={env.observation_space['policy'].shape}"
      f" act={env.action_space.shape} steps={args.steps}"
      f" device={unwrapped.device} mean_root_z={root_height:.3f}",
      flush=True,
  )
  env.close()
  simulation_app.close()
  return 0


if __name__ == "__main__":
  sys.exit(main())
