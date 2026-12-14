"""Play the frozen multi_power checkpoint through the two-agent skeleton task."""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True, help="Final humanoid multi_power skrl checkpoint.")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=0, help="Stop after this many control steps; 0 runs continuously.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--show_heading_marker", action=argparse.BooleanOptionalAction, default=None)
parser.add_argument("--show_goal_marker", action=argparse.BooleanOptionalAction, default=None)
parser.add_argument("--show_exo_torque_marker", action=argparse.BooleanOptionalAction, default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab_exo_rl.tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg


def main():
    task = "Exo-Skeleton-MAPPO-Direct"
    cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
    cfg.human_checkpoint = str(Path(args.checkpoint).expanduser().resolve())
    cfg.human_residual_scale = 0.0
    cfg.exo_effort_scale = 0.0
    cfg.seed = args.seed
    for name in ("show_heading_marker", "show_goal_marker", "show_exo_torque_marker"):
        if getattr(args, name) is not None:
            setattr(cfg, name, getattr(args, name))
    cfg.log_dir = str(Path(cfg.human_checkpoint).parent.parent / "exo_baseline")
    env = gym.make(task, cfg=cfg)
    try:
        obs, _ = env.reset()
        zero_actions = {
            agent: torch.zeros((env.unwrapped.num_envs, size), device=env.unwrapped.device)
            for agent, size in cfg.action_spaces.items()
        }
        print("[INFO] Zero human residual and zero assistance; frozen checkpoint mean actions.")
        print("[INFO] Observations:", {agent: tuple(value.shape) for agent, value in obs.items()})
        step = 0
        with torch.inference_mode():
            while simulation_app.is_running() and (args.steps == 0 or step < args.steps):
                obs, _, _, _, _ = env.step(zero_actions)
                step += 1
        print(f"[INFO] Completed {step} baseline control steps.")
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
