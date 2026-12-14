# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

"""Train or validate MAPPO+AMP for the skeleton/exoskeleton task.

Isaac Sim's live window is controlled by ``--headless``. Optional trajectory
recording is controlled separately by ``--record_motion`` and can be browsed
later with ``scripts/viser_replay.py``; this script does not launch Viser.
"""

import argparse
import os
import random
import sys
from datetime import datetime

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Train the humanoid/exoskeleton MAPPO+AMP task.")
parser.add_argument("--task", type=str, default="Exo-Skeleton-MAPPO-Direct", help="Name of the exoskeleton task.")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--human_checkpoint", type=str, default=None, help="Final multi_power AMP checkpoint; overrides env cfg.")
parser.add_argument(
    "--checkpoint", type=str, default=None, help="Resume a checkpoint produced by this MAPPO+AMP runner."
)
parser.add_argument(
    "--human_residual_scale", type=float, default=None,
    help="Scale for the latent human residual action (default: 0 in validation, 0.05 in training).",
)
parser.add_argument(
    "--exo_effort_scale", type=float, default=None,
    help="Maximum absolute assistance torque in Nm (default: 0 in validation, 5 in training).",
)
parser.add_argument(
    "--validate-only", action="store_true",
    help="Build the environment and learner, collect a few transitions, and exit without any optimizer updates.",
)
parser.add_argument("--validate_steps", type=int, default=2)
parser.add_argument("--show_heading_marker", action=argparse.BooleanOptionalAction, default=None)
parser.add_argument("--show_goal_marker", action=argparse.BooleanOptionalAction, default=None)
parser.add_argument("--show_exo_torque_marker", action=argparse.BooleanOptionalAction, default=None)
parser.add_argument(
    "--record_motion", action="store_true",
    help="After each checkpoint, record the selected training environment for offline Viser replay (default: off).",
)
parser.add_argument(
    "--record_motion_frames", type=int, default=150,
    help="Control steps recorded after each checkpoint, sampled at up to 30 Hz (not the saved frame count).",
)
parser.add_argument("--record_motion_env_id", type=int, default=0, help="Environment index to record.")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.record_motion_frames < 1 or args_cli.record_motion_env_id < 0:
    parser.error("Recording requires positive frames and a nonnegative environment index.")
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import skrl
from packaging import version

from isaaclab.envs import DirectMARLEnv
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config

import isaaclab_exo_rl.tasks  # noqa: F401
from isaaclab_exo_rl.tasks.direct.exo_skeleton_mappo.agents.runner import ExoAMPRunner


if version.parse(skrl.__version__) < version.parse("1.4.3"):
    raise RuntimeError(f"skrl >= 1.4.3 is required, found {skrl.__version__}.")


@hydra_task_config(args_cli.task, "skrl_mappo_amp_cfg_entry_point")
def main(env_cfg, agent_cfg):
    human_checkpoint = args_cli.human_checkpoint or env_cfg.human_checkpoint
    if not human_checkpoint:
        raise ValueError("Set env.human_checkpoint or --human_checkpoint to the final multi_power checkpoint.")
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.human_checkpoint = retrieve_file_path(human_checkpoint)
    for name in ("show_heading_marker", "show_goal_marker", "show_exo_torque_marker"):
        if getattr(args_cli, name) is not None:
            setattr(env_cfg, name, getattr(args_cli, name))
    for name in ("human_residual_scale", "exo_effort_scale"):
        value = getattr(args_cli, name)
        if value is not None:
            setattr(env_cfg, name, value)
        elif args_cli.validate_only:
            setattr(env_cfg, name, 0.0)
    if args_cli.validate_only:
        agent_cfg["motion_dataset"]["memory_size"] = min(1024, agent_cfg["motion_dataset"]["memory_size"])
        if args_cli.validate_steps < 1:
            raise ValueError("--validate_steps must be positive.")

    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)
    seed = args_cli.seed if args_cli.seed is not None else agent_cfg["seed"]
    agent_cfg["seed"] = seed
    env_cfg.seed = seed
    if args_cli.max_iterations is not None:
        agent_cfg["trainer"]["timesteps"] = args_cli.max_iterations * agent_cfg["agent"]["rollouts"]

    log_root = os.path.abspath(os.path.join("logs", "skrl", agent_cfg["agent"]["experiment"]["directory"]))
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_mappo_amp"
    agent_cfg["agent"]["experiment"]["directory"] = log_root
    agent_cfg["agent"]["experiment"]["experiment_name"] = run_name
    log_dir = os.path.join(log_root, run_name)
    env_cfg.log_dir = log_dir
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    env = gym.make(args_cli.task, cfg=env_cfg)
    if not isinstance(env.unwrapped, DirectMARLEnv):
        raise TypeError(f"{args_cli.task} did not create a DirectMARLEnv.")
    wrapped_env = SkrlVecEnvWrapper(env, ml_framework="torch")
    runner = ExoAMPRunner(wrapped_env, agent_cfg)
    if args_cli.checkpoint:
        runner.agent.load(retrieve_file_path(args_cli.checkpoint))
    else:
        runner.agent.initialize_from_human_checkpoint(env_cfg.human_checkpoint)
        print("[INFO] Initialized AMP discriminator/scaler and human residual observation scaler from the baseline.")

    recorder = None
    if args_cli.record_motion and not args_cli.validate_only:
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "viser_replay.py"
        spec = importlib.util.spec_from_file_location("exo_viser_replay", path)
        replay = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(replay)
        recorder = replay.attach_recorder(
            wrapped_env, runner.agent, log_dir, args_cli.task,
            frames=args_cli.record_motion_frames, env_id=args_cli.record_motion_env_id,
        )

    try:
        if args_cli.validate_only:
            states, infos = wrapped_env.reset()
            shared_states = wrapped_env.state()
            with torch.no_grad():
                for timestep in range(args_cli.validate_steps):
                    actions = runner.agent.act(states, timestep, args_cli.validate_steps)[0]
                    next_states, rewards, terminated, truncated, infos = wrapped_env.step(actions)
                    shared_next_states = wrapped_env.state()
                    infos["shared_states"] = shared_states
                    infos["shared_next_states"] = shared_next_states
                    runner.agent.record_transition(
                        states=states,
                        actions=actions,
                        rewards=rewards,
                        next_states=next_states,
                        terminated=terminated,
                        truncated=truncated,
                        infos=infos,
                        timestep=timestep,
                        timesteps=args_cli.validate_steps,
                    )
                    if infos["amp_obs"].shape[-1] != env.unwrapped.amp_observation_size:
                        raise AssertionError("AMP feature size does not match the task history configuration.")
                    states, shared_states = next_states, shared_next_states
            print(
                "MAPPO+AMP validation passed: "
                f"agents={wrapped_env.possible_agents}, "
                f"state={tuple(shared_states.shape)}, "
                f"amp={tuple(infos['amp_obs'].shape)}, "
                f"human_action={tuple(actions['human'].shape)}, "
                f"exo_action={tuple(actions['exo'].shape)}. No optimizer update was run."
            )
        else:
            runner.run()
    finally:
        if recorder is not None:
            recorder.close()
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
