# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Script to train RL agent with skrl.

Visit the skrl documentation (https://skrl.readthedocs.io) to see the examples structured in
a more user-friendly way.
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with skrl.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--record_motion", action="store_true", help="Save lightweight trajectories after checkpoints (no cameras).")
parser.add_argument("--record_motion_frames", type=int, default=150, help="Control steps per recording window; poses are saved at up to 30 Hz.")
parser.add_argument("--record_motion_env_id", type=int, default=0, help="Record only this environment.")
parser.add_argument(
    "--record_motion_asset", default="robot",
    help=("Articulation name in env.scene.articulations; the explicit skeleton exo task also records "
          "both exoskeletons when selecting robot."),
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent",
    type=str,
    default=None,
    help=(
        "Name of the RL agent configuration entry point. Defaults to None, in which case the argument "
        "--algorithm is used to determine the default agent configuration entry point."
    ),
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint to resume training.")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--export_io_descriptors", action="store_true", default=False, help="Export IO descriptors.")
parser.add_argument(
    "--ml_framework",
    type=str,
    default="torch",
    choices=["torch", "jax", "jax-numpy"],
    help="The ML framework used for training the skrl agent.",
)
parser.add_argument(
    "--algorithm",
    type=str,
    default="PPO",
    choices=["AMP", "PPO", "IPPO", "MAPPO"],
    help="The RL algorithm used for training the skrl agent.",
)

# 阶段型权重AMP命令参数
parser.add_argument(
    "--stage",
    action="store_true",
    default=False,
    help="Enable staged AMP style/task reward weight schedule"
)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
if args_cli.record_motion and (args_cli.record_motion_frames < 1 or args_cli.record_motion_env_id < 0):
    parser.error("Motion recording needs positive frames and a nonnegative environment index.")
if args_cli.record_motion and args_cli.ml_framework != "torch":
    parser.error("Motion recording currently supports the torch training backend.")
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import random
from datetime import datetime

import omni
import skrl
from packaging import version

# check for minimum supported skrl version
SKRL_VERSION = "1.4.3"
if version.parse(skrl.__version__) < version.parse(SKRL_VERSION):
    skrl.logger.error(
        f"Unsupported skrl version: {skrl.__version__}. "
        f"Install supported version using 'pip install skrl>={SKRL_VERSION}'"
    )
    exit()

if args_cli.ml_framework.startswith("torch"):
    from skrl.utils.runner.torch import Runner
elif args_cli.ml_framework.startswith("jax"):
    from skrl.utils.runner.jax import Runner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml

from isaaclab_rl.skrl import SkrlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

import isaaclab_exo_rl.tasks  # noqa: F401

# config shortcuts
if args_cli.agent is None:
    algorithm = args_cli.algorithm.lower()
    agent_cfg_entry_point = "skrl_cfg_entry_point" if algorithm in ["ppo"] else f"skrl_{algorithm}_cfg_entry_point"
else:
    agent_cfg_entry_point = args_cli.agent
    algorithm = agent_cfg_entry_point.split("_cfg")[0].split("skrl_")[-1].lower()


def _attach_exo_amp_tensorboard_logging(agent):
    """Log exoskeleton task metrics and the actual AMP update rewards."""
    import torch

    original_record_transition = agent.record_transition
    agent._exo_env_log_sums = {}
    agent._exo_env_log_count = 0

    def record_transition(*args, **kwargs):
        infos = kwargs.get("infos", args[6] if len(args) > 6 else {})
        for name, values in infos.get("log", {}).items():
            if isinstance(values, torch.Tensor):
                mean_value = values.detach().mean()
                if name in agent._exo_env_log_sums:
                    agent._exo_env_log_sums[name] = agent._exo_env_log_sums[name] + mean_value
                else:
                    agent._exo_env_log_sums[name] = mean_value
        if agent._exo_env_log_sums:
            agent._exo_env_log_count += 1
        return original_record_transition(*args, **kwargs)

    agent.record_transition = record_transition

    original_update = agent._update

    def update(*args, **kwargs):
        captured = {}
        discriminator = agent.discriminator
        original_act = discriminator.act

        def capture_style_logits(*act_args, **act_kwargs):
            output = original_act(*act_args, **act_kwargs)
            role = act_kwargs.get("role", act_args[1] if len(act_args) > 1 else None)
            if role == "discriminator" and not torch.is_grad_enabled() and "logits" not in captured:
                captured["logits"] = output[0].detach()
            return output

        discriminator.act = capture_style_logits
        try:
            result = original_update(*args, **kwargs)
        finally:
            discriminator.act = original_act

        if "logits" in captured:
            task_rewards = agent.memory.get_tensor_by_name("rewards")
            style_rewards = -torch.log(
                torch.clamp(1.0 - torch.sigmoid(captured["logits"]), min=1.0e-4)
            ) * agent._discriminator_reward_scale
            style_rewards = style_rewards.reshape_as(task_rewards)
            combined_rewards = (
                agent._task_reward_weight * task_rewards
                + agent._style_reward_weight * style_rewards
            )
            agent.track_data("AMP / Task reward", task_rewards.mean().item())
            agent.track_data("AMP / Style reward", style_rewards.mean().item())
            agent.track_data("AMP / Combined reward", combined_rewards.mean().item())

        if agent._exo_env_log_count:
            for name, total in agent._exo_env_log_sums.items():
                agent.track_data(
                    f"Info / {name}",
                    (total / agent._exo_env_log_count).item(),
                )
            agent._exo_env_log_sums.clear()
            agent._exo_env_log_count = 0
        return result

    agent._update = update


@hydra_task_config(args_cli.task, agent_cfg_entry_point)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: dict):
    """Train with skrl agent."""
    # override configurations with non-hydra CLI arguments
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # multi-gpu training config
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
    # max iterations for training
    if args_cli.max_iterations:
        agent_cfg["trainer"]["timesteps"] = args_cli.max_iterations * agent_cfg["agent"]["rollouts"]
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    # configure the ML framework into the global skrl variable
    if args_cli.ml_framework.startswith("jax"):
        skrl.config.jax.backend = "jax" if args_cli.ml_framework == "jax" else "numpy"

    # randomly sample a seed if seed = -1
    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    # set the agent and environment seed from command line
    # note: certain randomization occur in the environment initialization so we set the seed here
    agent_cfg["seed"] = args_cli.seed if args_cli.seed is not None else agent_cfg["seed"]
    env_cfg.seed = agent_cfg["seed"]

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "skrl", agent_cfg["agent"]["experiment"]["directory"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{algorithm}_{args_cli.ml_framework}"
    # The Ray Tune workflow extracts experiment name using the logging line below, hence, do not change it (see PR #2346, comment-2819298849)
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg["agent"]["experiment"]["experiment_name"]:
        log_dir += f'_{agent_cfg["agent"]["experiment"]["experiment_name"]}'
    # set directory into agent config
    agent_cfg["agent"]["experiment"]["directory"] = log_root_path
    agent_cfg["agent"]["experiment"]["experiment_name"] = log_dir
    # update log_dir
    log_dir = os.path.join(log_root_path, log_dir)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # get checkpoint path (to resume training)
    resume_path = retrieve_file_path(args_cli.checkpoint) if args_cli.checkpoint else None

    # set the IO descriptors export flag if requested
    if isinstance(env_cfg, ManagerBasedRLEnvCfg):
        env_cfg.export_io_descriptors = args_cli.export_io_descriptors
    else:
        omni.log.warn(
            "IO descriptors are only supported for manager based RL environments. No IO descriptors will be exported."
        )

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv) and algorithm in ["ppo"]:
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for skrl
    env = SkrlVecEnvWrapper(env, ml_framework=args_cli.ml_framework)  # same as: `wrap_env(env, wrapper="auto")`

    # configure and instantiate the skrl runner
    # https://skrl.readthedocs.io/en/latest/api/utils/runner.html
    runner = Runner(env, agent_cfg)
    if args_cli.task in {
        "Humanoid-Exo-AMP-Skeleton-Direct",
        "Humanoid-Exo-Explicit-AMP-Skeleton-Direct",
    } and hasattr(runner.agent, "_discriminator_reward_scale"):
        _attach_exo_amp_tensorboard_logging(runner.agent)

    # load checkpoint (if specified)
    if resume_path:
        print(f"[INFO] Loading model checkpoint from: {resume_path}")
        runner.agent.load(resume_path)
    elif getattr(env_cfg, "human_checkpoint", None):
        from isaaclab_exo_rl.tasks.direct.humanoid_exo_amp_skeleton.checkpoint_utils import (
            initialize_from_human_checkpoint,
        )

        human_checkpoint = retrieve_file_path(env_cfg.human_checkpoint)
        initialize_from_human_checkpoint(runner.agent, human_checkpoint, action_dim=env_cfg.action_space)
    


    # -----------------------------
    # HY: 阶段型权重AMP reward-weight scheduling hook
    # -----------------------------
    if args_cli.stage:
        agent = runner.agent
        if hasattr(agent, "_style_reward_weight") and hasattr(agent, "_task_reward_weight"):
            STAGES = 20

            def stage_index(timestep: int, timesteps: int, stages: int = STAGES) -> int:
                """Return stage id in [0, stages-1] based on current timestep and total timesteps."""
                timesteps = max(1, int(timesteps))  # 总训练步数
                stages = max(1, int(stages))  # 总阶段
                stage_len = max(1, timesteps // stages)
                return min(int(timestep) // stage_len, stages - 1)  # 当前阶段索引[0,9]

            # 指数下降
            def style_weight_from_stage(k: int,
                                        stages: int = STAGES) -> float:
                """Fixed log-uniform (exponential) weights across stages."""
                k = max(0, min(int(k), stages - 1))
                return float(1.0 * (0.95 ** k ))

            orig_post_interaction = agent.post_interaction

            def patched_post_interaction(timestep: int, timesteps: int, *args, **kwargs):
                k = stage_index(timestep, timesteps)
                w_style = style_weight_from_stage(k)
                w_task = 1.0 - w_style

                agent._style_reward_weight = w_style
                agent._task_reward_weight = w_task

                # 记录 stage 和权重
                agent.track_data("AMP / stage", k)
                agent.track_data("AMP / style_reward_weight", w_style)
                agent.track_data("AMP / task_reward_weight", w_task)

                return orig_post_interaction(timestep, timesteps, *args, **kwargs)  # 保留原始的功能

            agent.post_interaction = patched_post_interaction
            print(f"[INFO] AMP stage schedule enabled (stages={STAGES})")
        else:
            print("[INFO] AMP schedule skipped (agent is not AMP or missing fields)")
    
    else:
        print("[INFO] AMP stage schedule not enabled (use --stage to enable)")



    # Optional standalone replay recorder; keep task and AMP implementations unchanged.
    recorder = None
    if args_cli.record_motion and int(os.environ.get("RANK", "0")) == 0:
        import importlib.util
        from pathlib import Path

        replay_path = Path(__file__).resolve().parents[1] / "viser_replay.py"
        spec = importlib.util.spec_from_file_location("isaaclab_standalone_replay", replay_path)
        replay = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(replay)
        recorder_kwargs = {}
        if (
            args_cli.task == "Humanoid-Exo-Explicit-AMP-Skeleton-Direct"
            and args_cli.record_motion_asset == "robot"
        ):
            recorder_kwargs["asset_names"] = ["robot", "exo_r", "exo_l"]
        recorder = replay.attach_recorder(
            env, runner.agent, log_dir, args_cli.task,
            frames=args_cli.record_motion_frames, env_id=args_cli.record_motion_env_id,
            asset_name=args_cli.record_motion_asset,
            **recorder_kwargs,
        )

    # run training and finish any partial clip before closing the simulator
    try:
        runner.run()
    finally:
        try:
            if recorder is not None:
                recorder.close()
        finally:
            env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
