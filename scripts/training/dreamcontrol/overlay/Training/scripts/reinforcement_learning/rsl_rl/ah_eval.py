"""Success rate of a policy on a DreamControl task in Isaac Lab, without video.

Upstream ``play_eval.py`` only stops when it records a video, and it can only load rsl_rl
training checkpoints. This script runs one fixed-length rollout, prints the success rate and
exits; it loads either an rsl_rl checkpoint (``--checkpoint``) or a TorchScript policy as
shipped in ``Sim2Real/deploy/policies`` (``--jit``).

Success is DreamControl's own count: an environment succeeds if its task success condition
(for the pick tasks: object above the lift threshold while the reference hand is closed) held
on at least one step. The environment only counts it when ``--num_envs`` is at most 1000.

Run from ``DreamControl/Training`` (asset paths are relative to it)::

    python scripts/reinforcement_learning/rsl_rl/ah_eval.py --headless --num_envs 1000 \
        --task Isaac-Motion-Tracking-Pick-UB-Real-v0 \
        --jit ../Sim2Real/deploy/policies/Pick_UB.pt --object-pos-only
    # last line: AH_EVAL_RESULT {"task": "...", "num_envs": 1000, "success_rate": 0.87, ...}
    # (0.87 is a format example, not a measured value)
"""

import argparse
import json

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", required=True, help="Gym task id.")
parser.add_argument("--num_envs", type=int, default=1000, help="At most 1000 (see above).")
parser.add_argument("--jit", default=None, help="TorchScript policy file (obs -> actions).")
parser.add_argument(
    "--steps", type=int, default=None, help="Rollout length; default: one episode minus a step."
)
parser.add_argument(
    "--object-pos-only",
    action="store_true",
    help="Observe the object position without the identity quaternion (the deploy layout).",
)
parser.add_argument("--seed", type=int, default=None, help="Environment seed.")
parser.add_argument("--keep-noise", action="store_true", help="Keep observation noise on.")
parser.add_argument("--export-dir", default=None, help="Export the checkpoint as policy.pt here.")
parser.add_argument("--out", default=None, help="Also write the result JSON to this file.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if (args_cli.jit is None) == (args_cli.checkpoint is None):
    parser.error("give exactly one of --jit and --checkpoint")
if args_cli.num_envs > 1000:
    parser.error("--num_envs must be at most 1000: the environment counts successes only then")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: E402, F401
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, export_policy_as_jit  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402


def main() -> dict:
    """Runs the rollout and returns the result dictionary."""
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env_cfg.observations.policy.enable_corruption = args_cli.keep_noise
    if args_cli.object_pos_only:
        env_cfg.observations.policy.rel_pose_object.params["only_pos"] = True
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed

    env = RslRlVecEnvWrapper(
        gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions
    )
    unwrapped = env.unwrapped
    obs, _ = env.get_observations()

    if args_cli.jit:
        policy = torch.jit.load(args_cli.jit, map_location=unwrapped.device)
        policy.eval()
        source = args_cli.jit
    else:
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=unwrapped.device)
        source = args_cli.checkpoint
        if args_cli.export_dir:
            network = getattr(runner.alg, "policy", None) or runner.alg.actor_critic
            export_policy_as_jit(
                network, runner.obs_normalizer, path=args_cli.export_dir, filename="policy.pt"
            )

    steps = args_cli.steps if args_cli.steps is not None else unwrapped.max_episode_length - 1
    resets = 0
    reward_sum = torch.zeros(unwrapped.num_envs, device=unwrapped.device)
    with torch.inference_mode():
        for _ in range(steps):
            obs, reward, dones, _ = env.step(policy(obs).clone())
            reward_sum += reward
            resets += int(dones.sum().item())
    successes = int((unwrapped.n_successes > 0).sum().item())
    result = {
        "task": args_cli.task,
        "policy": source,
        "num_envs": unwrapped.num_envs,
        "steps": steps,
        "seconds_simulated": round(steps * unwrapped.step_dt, 3),
        "obs_dim": int(obs.shape[1]),
        "successes": successes,
        "success_rate": successes / unwrapped.num_envs,
        "early_resets": resets,
        "mean_reward_per_step": float(reward_sum.mean().item() / steps),
    }
    print("AH_EVAL_RESULT " + json.dumps(result), flush=True)
    if args_cli.out:
        with open(args_cli.out, "w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    env.close()
    return result


if __name__ == "__main__":
    main()
    simulation_app.close()
