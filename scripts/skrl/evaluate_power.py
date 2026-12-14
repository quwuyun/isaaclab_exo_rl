# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate skeleton policies' mechanical power without training.

Each seed runs --episodes complete episodes, with a fixed quota per parallel env.
Power is sum_j(1.2 * max(tau_j * omega_j, 0) + 0.25 * max(-tau_j * omega_j, 0)).
All 17 human joints are included, without the reward's anatomical joint weights.
Exo power uses both knees' delivered effort commands, including DR effects.
Implicit-actuator human torques are estimates, as in the task's power reward.

A successful walk survives to timeout, completes at least one target cycle,
reaches every completed target, and has a nonzero pelvis XY path length.
An unfinished target at episode timeout is censored, not counted as a miss.
Successful-walk energy per metre is total human energy / total path length of
these episodes, not displacement and not an average including failed episodes.

Example:
    python scripts/skrl/evaluate_power.py --task Exo-Skeleton-MAPPO-Diffstate-DR-Direct \
        --checkpoint /path/checkpoints/agent.pt --seeds 101 102 103 --episodes 100
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from datetime import datetime
from pathlib import Path

import torch


TASKS = (
    "Humanoid-AMP-Skeleton-Multi-Power-Walk-Direct",
    "Exo-Skeleton-MAPPO-Direct",
    "Exo-Skeleton-MAPPO-Diffstate-Direct",
    "Exo-Skeleton-MAPPO-Diffstate-DR-Direct",
)
CONFIG_FIELDS = (
    "human_checkpoint", "human_residual_scale", "exo_effort_scale", "exo_joint_names",
    "episode_length_s", "decimation", "early_termination", "termination_height",
    "motion_files", "motion_weights", "motion_reset_weight", "motion_mjcf_file", "reference_body",
    "reset_strategy", "goal_tolerance", "target_min_distance", "target_max_distance",
    "target_reset_half_angle", "target_change_interval", "target_reached_delay",
    "target_speed", "target_slowdown_distance",
    "exo_assistance_gain_range", "exo_torque_noise_std", "exo_delay_steps",
    "ground_static_friction_range", "ground_dynamic_friction_range", "ground_elasticity_range",
    "exo_joint_pos_noise_std", "exo_joint_vel_noise_std", "exo_foot_pos_noise_std",
    "exo_pelvis_orientation_noise_std", "exo_pelvis_ang_vel_noise_std",
)


def weighted_power(torque: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    """Convert per-joint signed power into the requested nonnegative total (W)."""
    power = torque * velocity
    return (1.2 * power.clamp_min(0.0) + 0.25 * (-power).clamp_min(0.0)).sum(dim=-1)


class PowerStats:
    """Accumulate physics samples and finalize episodes before automatic reset."""

    def __init__(self, env, episodes: int, seed: int):
        self.env, self.episodes, self.seed = env, episodes, seed
        self.is_exo = hasattr(env, "exo_effort")
        indices = torch.arange(env.num_envs, device=env.device)
        self.remaining = episodes // env.num_envs + (indices < episodes % env.num_envs).long()
        self.episode_numbers = torch.zeros_like(indices)
        self.duration = torch.zeros(env.num_envs, dtype=torch.float64, device=env.device)
        self.distance = torch.zeros_like(self.duration)
        self.energy = torch.zeros((env.num_envs, 2), dtype=torch.float64, device=env.device)
        self.peak = torch.zeros_like(self.energy)
        self.previous_xy = env.robot.data.root_pos_w[:, :2].clone()
        self.goal_reached = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.goal_count = torch.zeros_like(indices)
        self.reached_count = torch.zeros_like(indices)
        self.rows: list[dict] = []

    def sample(self, dt: float):
        active = self.remaining > 0
        velocity = self.env.robot.data.joint_vel
        human = weighted_power(self.env._get_human_torques(), velocity)
        exo = (
            weighted_power(self.env.exo_effort, velocity[:, self.env.exo_joint_indices])
            if self.is_exo else torch.zeros_like(human)
        )
        power = torch.stack((human, exo), dim=-1)
        self.energy += power * (active * dt)[:, None]
        self.peak = torch.maximum(self.peak, power * active[:, None])
        self.duration += active * dt
        xy = self.env.robot.data.root_pos_w[:, :2]
        self.distance += (xy - self.previous_xy).norm(dim=-1) * active
        self.previous_xy.copy_(xy)

    def observe(self, terminated: torch.Tensor, truncated: torch.Tensor):
        env = self.env
        active = self.remaining > 0
        ended = active & (terminated | truncated)
        position = env.robot.data.body_pos_w[:, env.ref_body_index, :2]
        goal_distance = (env.goal_positions_w[:, :2] - position).norm(dim=-1)
        reached = active & ~terminated & (goal_distance < env.cfg.goal_tolerance)
        self.goal_reached |= reached

        # Match the reward's arrival-triggered timer shortening, before it changes targets.
        timer = torch.where(
            reached, env.goal_time_left.clamp_max(env.cfg.target_reached_delay), env.goal_time_left
        )
        expired = active & (timer <= env.step_dt)
        resolved = expired | (ended & terminated)
        censored = ended & ~terminated & ~expired
        self.goal_count += resolved.long()
        self.reached_count += (resolved & self.goal_reached).long()

        ids = ended.nonzero(as_tuple=False).squeeze(-1)
        if ids.numel():
            survived = ~terminated[ids]
            success = (
                survived & (self.goal_count[ids] > 0)
                & (self.goal_count[ids] == self.reached_count[ids]) & (self.distance[ids] > 1e-6)
            )
            self.episode_numbers[ids] += 1
            columns = {
                "env_id": ids,
                "episode": self.episode_numbers[ids],
                "survived": survived,
                "successful_walk": success,
                "duration_s": self.duration[ids],
                "distance_m": self.distance[ids],
                "goals_resolved": self.goal_count[ids],
                "goals_reached": self.reached_count[ids],
                "goals_censored": censored[ids],
                "human_energy_j": self.energy[ids, 0],
                "human_mean_power_w": self.energy[ids, 0] / self.duration[ids],
                "human_peak_power_w": self.peak[ids, 0],
            }
            if self.is_exo:
                columns.update({
                    "exo_energy_j": self.energy[ids, 1],
                    "exo_mean_power_w": self.energy[ids, 1] / self.duration[ids],
                    "exo_peak_power_w": self.peak[ids, 1],
                })
            for values in torch.stack(list(columns.values()), dim=-1).cpu().tolist():
                row = dict(zip(columns, values))
                for key in (
                    "env_id", "episode", "survived", "successful_walk",
                    "goals_resolved", "goals_reached", "goals_censored",
                ):
                    row[key] = int(row[key])
                row["seed"] = self.seed
                row["human_success_energy_per_m_j"] = (
                    row["human_energy_j"] / row["distance_m"] if row["successful_walk"] else None
                )
                self.rows.append(row)
            self.remaining[ids] -= 1
            self.duration[ids] = 0.0
            self.distance[ids] = 0.0
            self.energy[ids] = 0.0
            self.peak[ids] = 0.0
            self.goal_count[ids] = 0
            self.reached_count[ids] = 0
        self.goal_reached[resolved | ended] = False

    @property
    def complete(self) -> bool:
        return len(self.rows) == self.episodes

    def install(self):
        self._original_update = self.env.scene.update
        self._original_dones = self.env._get_dones
        self._original_reset = self.env._reset_idx

        def update(dt):
            self._original_update(dt)
            self.sample(dt)

        def dones():
            flags = self._original_dones()
            self.observe(*(value["human"] if isinstance(value, dict) else value for value in flags))
            return flags

        def reset(env_ids):
            result = self._original_reset(env_ids)
            ids = slice(None) if env_ids is None else env_ids
            # Root pose writes update this cache immediately; exclude reset teleports.
            self.previous_xy[ids] = self.env.robot.data.root_pos_w[ids, :2]
            return result

        self.env.scene.update = update
        self.env._get_dones = dones
        self.env._reset_idx = reset

    def uninstall(self):
        self.env.scene.update = self._original_update
        self.env._get_dones = self._original_dones
        self.env._reset_idx = self._original_reset
        del self._original_update, self._original_dones, self._original_reset


def summarize(rows: list[dict], label: str) -> dict:
    duration = sum(row["duration_s"] for row in rows)
    goals = sum(row["goals_resolved"] for row in rows)
    successful = [row for row in rows if row["successful_walk"]]
    distance = sum(row["distance_m"] for row in successful)
    summary = {
        "seed": label,
        "episodes": len(rows),
        "survival_rate": sum(row["survived"] for row in rows) / len(rows),
        "goal_arrival_rate": sum(row["goals_reached"] for row in rows) / goals if goals else None,
        "goals_resolved": goals,
        "goals_censored": sum(row["goals_censored"] for row in rows),
        "successful_walks": len(successful),
        "successful_distance_m": distance,
        "human_mean_power_w": sum(row["human_energy_j"] for row in rows) / duration,
        "human_peak_power_w": max(row["human_peak_power_w"] for row in rows),
        "human_success_energy_per_m_j": (
            sum(row["human_energy_j"] for row in successful) / distance if distance else None
        ),
    }
    if "exo_energy_j" in rows[0]:
        summary["exo_mean_power_w"] = sum(row["exo_energy_j"] for row in rows) / duration
        summary["exo_peak_power_w"] = max(row["exo_peak_power_w"] for row in rows)
    return summary


def print_summary(summary: dict):
    def number(key, unit=""):
        value = summary[key]
        return f"{value:.3f}{unit}" if value is not None else "N/A"

    print(f"\n[RESULT] seed={summary['seed']}, episodes={summary['episodes']}")
    print(f"存活率：{summary['survival_rate']:.2%}")
    arrival = summary["goal_arrival_rate"]
    print(f"目标到达率：{arrival:.2%}" if arrival is not None else "目标到达率：N/A")
    print(f"已结算目标：{summary['goals_resolved']}；超时截尾目标：{summary['goals_censored']}")
    print(f"人体平均/峰值功率：{number('human_mean_power_w', ' W')} / {number('human_peak_power_w', ' W')}")
    print(f"成功行走回合：{summary['successful_walks']}；总路程：{summary['successful_distance_m']:.3f} m")
    print(f"成功行走人体单位路程能耗：{number('human_success_energy_per_m_j', ' J/m')}")
    if "exo_mean_power_w" in summary:
        print(f"外骨骼平均/峰值助力功率：{number('exo_mean_power_w', ' W')} / {number('exo_peak_power_w', ' W')}")


def restore_settings(cfg, path: Path):
    """Read scalar/list task settings, accepting tuples but no arbitrary Python objects."""
    import yaml

    class SettingsLoader(yaml.SafeLoader):
        pass

    SettingsLoader.add_constructor(
        "tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node))
    )
    saved = yaml.load(path.read_text(), Loader=SettingsLoader)
    for name in CONFIG_FIELDS:
        if name in saved and hasattr(cfg, name):
            setattr(cfg, name, saved[name])
    if "dt" in saved.get("sim", {}):
        cfg.sim.dt = saved["sim"]["dt"]
    cfg.sim.render_interval = cfg.decimation


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args, simulation_app):
    import gymnasium as gym
    from isaacsim.core.utils.stage import create_new_stage
    from isaaclab_tasks.utils import parse_env_cfg

    import isaaclab_exo_rl.tasks  # noqa: F401
    from isaaclab_exo_rl.tasks.direct.exo_skeleton_mappo.utils.frozen_human_policy import FrozenHumanPolicy

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    settings = (
        Path(args.env_config).expanduser().resolve()
        if args.env_config else checkpoint.parent.parent / "params" / "env.yaml"
    )
    output = (
        Path(args.output_dir).expanduser().resolve() if args.output_dir
        else checkpoint.parent.parent / "evaluation_power" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    output.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Output: {output}")
    print("[INFO] 人体全部17关节；正功×1.2、负功绝对值×0.25；不使用奖励关节权重。")
    print("[INFO] 隐式执行器人体力矩采用环境中的PD估计；功率按每个物理步采样。")
    print("[INFO] 成功行走：存活至超时、至少结算一个目标、已结算目标全部到达且路程非零。")
    all_rows, summaries = [], []
    for seed in args.seeds:
        # Rebuild the scene so DR's startup-only contact materials vary across seeds.
        create_new_stage()
        cfg = parse_env_cfg(args.task, device=args.device, num_envs=min(args.num_envs, args.episodes))
        if settings.is_file():
            restore_settings(cfg, settings)
            print(f"[INFO] Task settings: {settings}")
        elif args.env_config:
            raise FileNotFoundError(settings)
        else:
            print("[INFO] No params/env.yaml found; using current task settings.")
        for name in ("human_checkpoint", "human_residual_scale", "exo_effort_scale", "reset_strategy"):
            if getattr(args, name) is not None and hasattr(cfg, name):
                setattr(cfg, name, getattr(args, name))
        cfg.seed = seed
        cfg.show_heading_marker = cfg.show_goal_marker = False
        if hasattr(cfg, "show_exo_torque_marker"):
            cfg.show_exo_torque_marker = False
        cfg.log_dir = str(output)
        env = gym.make(args.task, cfg=cfg)
        base = env.unwrapped
        stats = None
        try:
            # The evaluator records episode aggregates, not the environment's per-step CSV.
            base.log_torque = False
            if base.torque_log_file is not None:
                base.sim.remove_physics_callback("torque_log_callback")
                base.torque_log_file.close()
                base.torque_log_file = base.torque_writer = None
            is_exo = hasattr(base, "exo_effort")
            if is_exo:
                policies = {
                    uid: FrozenHumanPolicy(str(checkpoint), base.device, cfg.observation_spaces[uid], size, agent=uid)
                    for uid, size in cfg.action_spaces.items()
                }

                def actions_for(obs):
                    return {uid: policy(obs[uid]) for uid, policy in policies.items()}
            else:
                policy = FrozenHumanPolicy(str(checkpoint), base.device, observation_size=cfg.observation_space)

                def actions_for(obs):
                    return policy(obs["policy"])

            metadata = {
                "task": args.task, "checkpoint": str(checkpoint), "seed": seed,
                "env_config": str(settings) if settings.is_file() else None,
                "num_envs": base.num_envs, "episodes": args.episodes,
                "physics_dt": base.physics_dt, "joint_names": list(base.robot.data.joint_names),
                "settings": {name: getattr(cfg, name) for name in CONFIG_FIELDS if hasattr(cfg, name)},
            }
            (output / f"settings_seed_{seed}.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
            with torch.inference_mode():
                obs, _ = env.reset()
                stats = PowerStats(base, args.episodes, seed)
                stats.install()
                while simulation_app.is_running() and not stats.complete:
                    obs, _, _, _, _ = env.step(actions_for(obs))
            if stats.rows:
                all_rows.extend(stats.rows)
                result = summarize(stats.rows, str(seed))
                summaries.append(result)
                print_summary(result)
                write_csv(output / "episodes.csv", all_rows)
                write_csv(output / "summary.csv", summaries)
            if not stats.complete:
                print("[INFO] Simulator closed early; only completed episodes were saved.")
                break
        finally:
            if stats is not None:
                stats.uninstall()
            env.close()
        del stats, base, env
        gc.collect()
    if all_rows:
        aggregate = summarize(all_rows, "all")
        summaries.append(aggregate)
        print_summary(aggregate)
        write_csv(output / "summary.csv", summaries)


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=TASKS, default=TASKS[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--human_checkpoint", default=None, help="Override the frozen human baseline for exo tasks.")
    parser.add_argument("--human_residual_scale", type=float, default=None)
    parser.add_argument("--exo_effort_scale", type=float, default=None)
    parser.add_argument("--env_config", help="Shared test settings YAML; defaults to checkpoint's params/env.yaml.")
    parser.add_argument("--reset_strategy", choices=["default", "random", "random-start"], default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105])
    parser.add_argument(
        "--episodes", type=int, default=100, help="Complete episodes per seed, across all parallel envs."
    )
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--output_dir", help="Default: checkpoint run's evaluation_power/<timestamp>.")
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True)
    args = parser.parse_args()
    if args.episodes < 1 or args.num_envs < 1:
        parser.error("--episodes and --num_envs must be positive.")
    for name in ("checkpoint", "human_checkpoint", "env_config"):
        value = getattr(args, name)
        if value is not None and not Path(value).expanduser().is_file():
            parser.error(f"{name} file does not exist: {value}")
    simulation_app = AppLauncher(args).app
    try:
        run(args, simulation_app)
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
