"""Summarizes and sanity-checks DreamControl G1 reference trajectories.

Reads every `*_n.pkl` in one or more `<Task>_sim2` folders and reports, per
folder: trajectory count, frame count, root-height range, joint-limit
violations against the 27-DoF G1 URDF, the largest per-frame joint jump, and
the task-target key. Use it to compare a regenerated run with the shipped
data.

Run in the `trajgen` env (unpickling needs jax, jaxlie and torch):

  JAX_PLATFORMS=cpu .envs/trajgen/bin/python \
      scripts/dreamcontrol/summarize_trajectories.py \
      --urdf submodules/DreamControl/Training/HumanoidVerse/humanoidverse/data/robots/g1/g1_27dof.urdf \
      submodules/DreamControl/TrajGen/sample/Pick_sim2 runs/trajgen/baseline/TrajGen/sample/Pick_sim2
"""

import argparse
import dataclasses
import pathlib
import pickle
import sys

import numpy as np
import yourdfpy

_TARGET_KEYS = ("grab_pos", "hit_pos", "kick_pos", "sit_pos")
# Joint-limit tolerance (rad) to ignore floating-point overshoot.
_LIMIT_TOLERANCE = 1e-3
# Frame rate of DreamControl reference trajectories.
_FPS = 20


@dataclasses.dataclass(frozen=True)
class FolderSummary:
  """Aggregate statistics for one trajectory folder."""

  folder: str
  count: int
  frames: str
  root_z_range: str
  limit_violation_frac: float
  max_joint_step: float
  target_key: str


def _to_numpy(value) -> np.ndarray:
  """Converts a torch tensor or array-like to a numpy array."""
  if hasattr(value, "detach"):
    return value.detach().cpu().numpy()
  return np.asarray(value)


def _joint_limits(urdf_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
  """Returns (lower, upper) limits for the URDF's actuated joints, in order."""
  robot = yourdfpy.URDF.load(str(urdf_path), load_meshes=False)
  lower, upper = [], []
  for name in robot.actuated_joint_names:
    limit = robot.joint_map[name].limit
    lower.append(limit.lower)
    upper.append(limit.upper)
  return np.array(lower), np.array(upper)


def summarize_folder(
    folder: pathlib.Path, lower: np.ndarray, upper: np.ndarray
) -> FolderSummary:
  """Computes statistics over all `*_n.pkl` trajectories in `folder`.

  Args:
    folder: A `<Task>_sim2` directory.
    lower: Per-joint lower limits (rad), in URDF actuated-joint order.
    upper: Per-joint upper limits (rad), same order.

  Returns:
    The folder's aggregate statistics (count 0 if it has no trajectories).

  Raises:
    ValueError: If a trajectory's joint count differs from the URDF's.
  """
  files = sorted(folder.glob("*_n.pkl"))
  if not files:
    return FolderSummary(str(folder), 0, "-", "-", float("nan"),
                         float("nan"), "-")
  frame_counts, root_z, violations, steps, total = [], [], 0, [], 0
  target_key = "-"
  for path in files:
    with path.open("rb") as f:
      traj = pickle.load(f)
    joints = _to_numpy(traj["joints"])
    if joints.shape[1] != lower.shape[0]:
      raise ValueError(
          f"{path}: {joints.shape[1]} joints, URDF has {lower.shape[0]}."
      )
    position = _to_numpy(traj["global_position"])
    frame_counts.append(joints.shape[0])
    root_z.append(position[:, 2])
    out_of_range = (joints < lower - _LIMIT_TOLERANCE) | (
        joints > upper + _LIMIT_TOLERANCE)
    violations += int(out_of_range.any(axis=1).sum())
    total += joints.shape[0]
    steps.append(np.abs(np.diff(joints, axis=0)).max())
    target_key = next((k for k in _TARGET_KEYS if k in traj), target_key)
  all_z = np.concatenate(root_z)
  return FolderSummary(
      folder=str(folder),
      count=len(files),
      frames=f"{min(frame_counts)}-{max(frame_counts)}",
      root_z_range=f"{all_z.min():.2f}-{all_z.max():.2f}",
      limit_violation_frac=violations / total,
      max_joint_step=float(np.max(steps)),
      target_key=target_key,
  )


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--urdf", type=pathlib.Path, required=True,
                      help="27-DoF G1 URDF (joint limits).")
  parser.add_argument("folders", type=pathlib.Path, nargs="+",
                      help="<Task>_sim2 folders to summarize.")
  args = parser.parse_args()

  lower, upper = _joint_limits(args.urdf)
  print(f"| folder | trajs | frames (@{_FPS} Hz) | root z (m) | frames outside "
        "joint limits | max joint step (rad/frame) | target |")
  print("|---|---|---|---|---|---|---|")
  for folder in args.folders:
    s = summarize_folder(folder, lower, upper)
    print(f"| {s.folder} | {s.count} | {s.frames} | {s.root_z_range} |"
          f" {s.limit_violation_frac:.1%} | {s.max_joint_step:.3f} |"
          f" {s.target_key} |")
  return 0


if __name__ == "__main__":
  sys.exit(main())
