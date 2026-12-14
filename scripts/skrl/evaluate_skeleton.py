# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate skeleton human/exoskeleton policies without rendering or training.

Example:
    python scripts/skrl/evaluate_skeleton.py --checkpoint /path/agent.pt \
        --seeds 42 43 44 --episodes 100 --num_envs 32

Episode counts are per seed. A target resolves when its timer expires or the
human falls. An unfinished target at episode timeout is reported as censored.
"""

import argparse
from pathlib import Path

import numpy as np
from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Humanoid-AMP-Skeleton-Multi-Walk-Direct", choices=[
    "Humanoid-AMP-Skeleton-Multi-Walk-Direct", "Humanoid-AMP-Skeleton-Multi-Power-Walk-Direct",
    "Exo-Skeleton-MAPPO-Direct",
])
parser.add_argument("--checkpoint", help="AMP checkpoint, or a two-agent checkpoint for the exo task.")
parser.add_argument("--human_checkpoint", help="Frozen human baseline; required for the exo task.")
parser.add_argument("--baseline", action="store_true", help="Exo task with zero residual/assistance, no MAPPO checkpoint.")
parser.add_argument("--human_residual_scale", type=float, default=None)
parser.add_argument("--exo_effort_scale", type=float, default=None)
parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Evaluate each seed independently.")
parser.add_argument("--episodes", type=int, default=100, help="Completed episodes per seed.")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--stop_speed", type=float, default=0.2, help="XY speed threshold for low-speed arrival (m/s).")
parser.add_argument("--early_failure_time", type=float, default=1.0, help="Initial-fall time threshold (seconds).")
parser.add_argument("--reset_strategy", choices=["default", "random", "random-start"], default=None)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
args = parser.parse_args()
if args.episodes < 1 or args.num_envs < 1 or args.stop_speed < 0.0 or args.early_failure_time < 0.0:
    parser.error("Episode/environment counts must be positive; speed/time thresholds must be non-negative.")
is_exo = args.task == "Exo-Skeleton-MAPPO-Direct"
if args.baseline and not is_exo:
    parser.error("--baseline applies only to the exoskeleton task.")
if (not args.baseline and not args.checkpoint) or (is_exo and not args.human_checkpoint):
    parser.error("Use --checkpoint; the exo task also requires --human_checkpoint (--baseline skips --checkpoint).")
for name in ("checkpoint", "human_checkpoint"):
    if getattr(args, name):
        path = Path(getattr(args, name)).expanduser().resolve()
        if not path.is_file():
            parser.error(f"Checkpoint does not exist: {path}")
        setattr(args, name, str(path))
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab_exo_rl.tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

from isaaclab_exo_rl.tasks.direct.exo_skeleton_mappo.utils.frozen_human_policy import FrozenHumanPolicy


ANALYSIS_COLUMNS = ("resolved", "reached", "missed", "falls", "fall_misses", "censored")
ANGLE_BINS = ("0–45°", "45–90°", "90–135°", "135–180°")
TURN_BINS = (*ANGLE_BINS, "首个目标", "上一目标已在容差内")
MOTION_FAMILIES = ("walk", "long_walk", "start_stop", "turn", "uturn", "other", "default_pose")
MOTION_PHASES = ("walking", "starting", "stopping", "stationary", "default_pose", "unknown")
MOTION_PHASE_LABELS = ("行走", "起步/加速", "减速/停止", "静止", "默认站姿", "未知")


def _motion_family(name: str) -> str:
    name = name.lower()
    if "uturn" in name or "u_turn" in name:
        return "uturn"
    if "start_stop" in name or "start-stop" in name:
        return "start_stop"
    if any(token in name for token in ("turn_left", "turn_right", "turnleft", "turnright")):
        return "turn"
    if "long_walk" in name:
        return "long_walk"
    if "walk" in name:
        return "walk"
    return "other"


def _quat_yaw(quat: torch.Tensor) -> torch.Tensor:
    """Yaw of a wxyz quaternion, using pelvis local +X as forward."""
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))


def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _bin_codes(values: torch.Tensor, edges: tuple[float, ...]) -> torch.Tensor:
    boundaries = torch.tensor(edges, dtype=values.dtype, device=values.device)
    return torch.bucketize(values.contiguous(), boundaries)


class EvaluationStats:
    """Observe terminal physics state before Isaac Lab automatically resets it."""

    def __init__(self, env, episodes: int, stop_speed: float, early_failure_time: float):
        self.env = env
        self.stop_speed = stop_speed
        self.early_failure_time = early_failure_time
        self.goal_tolerance = float(getattr(env.cfg, "goal_tolerance", 0.0))
        self.distance_bin_names = (
            f"≤{self.goal_tolerance:.3f} m (初始已在容差内)",
            f"{self.goal_tolerance:.3f}–2 m",
            "2–4 m",
            "4–6 m",
            "6–8+ m",
        )
        device, count = env.device, env.num_envs
        indices = torch.arange(count, device=device)
        # Fixed quotas avoid preferentially counting episodes that fail quickly.
        self.remaining = episodes // count + (indices < episodes % count).long()
        self.goal_reached = torch.zeros(count, dtype=torch.bool, device=device)
        self.goal_slow = torch.zeros_like(self.goal_reached)
        self.episode_goals = torch.zeros(count, dtype=torch.long, device=device)
        self.episode_misses = torch.zeros_like(self.episode_goals)
        self.episode_reached = torch.zeros_like(self.goal_reached)
        self.totals = torch.zeros(11, dtype=torch.float64, device=device)

        motion_lib = getattr(env, "_motion_lib", None)
        self.motion_files = list(getattr(motion_lib, "motion_files", []))
        self.motion_clip_names = [Path(path).stem for path in self.motion_files] + ["default_pose", "unknown"]
        self.init_motion_clip = torch.full((count,), len(self.motion_files), dtype=torch.long, device=device)
        self.init_motion_family = torch.full(
            (count,), MOTION_FAMILIES.index("default_pose"), dtype=torch.long, device=device
        )
        self.init_motion_phase = torch.full(
            (count,), MOTION_PHASES.index("default_pose"), dtype=torch.long, device=device
        )
        self.resetting = torch.zeros(count, dtype=torch.bool, device=device)
        self.reset_heading_yaw = torch.zeros(count, dtype=torch.float32, device=device)
        self.goal_context_active = torch.zeros(count, dtype=torch.bool, device=device)
        self.has_previous_goal = torch.zeros(count, dtype=torch.bool, device=device)
        self.goal_distance_bin = torch.zeros(count, dtype=torch.long, device=device)
        self.goal_heading_bin = torch.zeros(count, dtype=torch.long, device=device)
        self.goal_change_bin = torch.full((count,), len(ANGLE_BINS), dtype=torch.long, device=device)

        # EMA speeds distinguish transient starts/stops from steady walking.
        # A fall is attributed to the phase from the preceding control step so
        # the final impact velocity does not turn every fall into a "walk".
        self.phase_fast_speed = torch.zeros(count, dtype=torch.float32, device=device)
        self.phase_slow_speed = torch.zeros_like(self.phase_fast_speed)
        self.runtime_phase = torch.full(
            (count,), MOTION_PHASES.index("unknown"), dtype=torch.long, device=device
        )
        self.runtime_phase_alpha_fast = 1.0 - np.exp(-env.step_dt / 0.25)
        self.runtime_phase_alpha_slow = 1.0 - np.exp(-env.step_dt / 0.75)

        self.target_stats = {
            "distance": self._new_event_counter(len(self.distance_bin_names), device),
            "relative_heading": self._new_event_counter(len(ANGLE_BINS), device),
            "target_change": self._new_event_counter(len(TURN_BINS), device),
            "motion_family": self._new_event_counter(len(MOTION_FAMILIES), device),
            "motion_clip": self._new_event_counter(len(self.motion_clip_names), device),
            "init_phase": self._new_event_counter(len(MOTION_PHASES), device),
            "runtime_phase": self._new_event_counter(len(MOTION_PHASES), device),
        }
        self.turn_phase_stats = self._new_event_counter(len(TURN_BINS) * len(MOTION_PHASES), device)
        self.episode_stats = {
            "motion_family": self._new_episode_counter(len(MOTION_FAMILIES), device),
            "motion_clip": self._new_episode_counter(len(self.motion_clip_names), device),
            "init_phase": self._new_episode_counter(len(MOTION_PHASES), device),
        }

    @staticmethod
    def _new_event_counter(rows: int, device) -> torch.Tensor:
        return torch.zeros((rows, len(ANALYSIS_COLUMNS)), dtype=torch.long, device=device)

    @staticmethod
    def _new_episode_counter(rows: int, device) -> torch.Tensor:
        return torch.zeros((rows, 5), dtype=torch.float64, device=device)

    @staticmethod
    def _scatter_columns(counter: torch.Tensor, codes: torch.Tensor, columns: list[torch.Tensor]) -> None:
        column_ids = torch.arange(counter.shape[1], dtype=torch.long, device=counter.device)
        flat_ids = (codes[:, None] * counter.shape[1] + column_ids).reshape(-1)
        values = torch.stack(columns, dim=1).reshape(-1).to(counter.dtype)
        counter.view(-1).scatter_add_(0, flat_ids, values)

    def set_init_motion(self, env_ids: torch.Tensor, motion_ids, phase_names: list[str]) -> None:
        ids = env_ids.to(device=self.totals.device, dtype=torch.long)
        motion_ids = [int(value) for value in motion_ids]
        clip_codes, family_codes, phase_codes = [], [], []
        for motion_id, phase in zip(motion_ids, phase_names):
            if 0 <= motion_id < len(self.motion_files):
                family = _motion_family(Path(self.motion_files[motion_id]).stem)
                clip_code = motion_id
            else:
                family, clip_code = "default_pose", len(self.motion_files)
            clip_codes.append(clip_code)
            family_codes.append(MOTION_FAMILIES.index(family))
            phase_codes.append(MOTION_PHASES.index(phase) if phase in MOTION_PHASES else MOTION_PHASES.index("unknown"))
        self.init_motion_clip[ids] = torch.tensor(clip_codes, dtype=torch.long, device=ids.device)
        self.init_motion_family[ids] = torch.tensor(family_codes, dtype=torch.long, device=ids.device)
        self.init_motion_phase[ids] = torch.tensor(phase_codes, dtype=torch.long, device=ids.device)
        self.runtime_phase[ids] = torch.tensor(phase_codes, dtype=torch.long, device=ids.device)

    def set_default_motion(self, env_ids: torch.Tensor, root_state: torch.Tensor) -> None:
        ids = env_ids.to(device=self.totals.device, dtype=torch.long)
        self.init_motion_clip[ids] = len(self.motion_files)
        self.init_motion_family[ids] = MOTION_FAMILIES.index("default_pose")
        self.init_motion_phase[ids] = MOTION_PHASES.index("default_pose")
        self.runtime_phase[ids] = MOTION_PHASES.index("stationary")
        self.set_reset_heading(ids, root_state[:, 3:7])
        self.reset_runtime_phase(ids, root_state[:, 7:9])

    def set_reset_heading(self, env_ids: torch.Tensor, root_quat: torch.Tensor) -> None:
        ids = env_ids.to(device=self.totals.device, dtype=torch.long)
        self.reset_heading_yaw[ids] = _quat_yaw(root_quat.to(device=ids.device))

    def reset_runtime_phase(self, env_ids: torch.Tensor, planar_velocity: torch.Tensor) -> None:
        ids = env_ids.to(device=self.totals.device, dtype=torch.long)
        speed = torch.linalg.vector_norm(planar_velocity.to(device=ids.device), dim=-1)
        self.phase_fast_speed[ids] = speed
        self.phase_slow_speed[ids] = speed

    def set_goal_context(
        self,
        env,
        env_ids: torch.Tensor,
        current_xy: torch.Tensor,
        previous_goal_vector: torch.Tensor,
        previous_goal_distance: torch.Tensor,
    ) -> None:
        ids = env_ids.to(device=self.totals.device, dtype=torch.long)
        current_xy = current_xy.to(device=ids.device)
        goal_vector = env.goal_positions_w[ids, :2] - current_xy
        distance = torch.linalg.vector_norm(goal_vector, dim=-1)
        bearing = torch.atan2(goal_vector[:, 1], goal_vector[:, 0])

        robot_quat = env.robot.data.body_quat_w[ids, env.ref_body_index]
        current_yaw = _quat_yaw(robot_quat)
        yaw = torch.where(self.resetting[ids], self.reset_heading_yaw[ids], current_yaw)
        relative_degrees = torch.rad2deg(torch.abs(_wrap_angle(bearing - yaw)))
        previous_goal_vector = previous_goal_vector.to(device=ids.device)
        previous_goal_distance = previous_goal_distance.to(device=ids.device)
        previous_bearing = torch.atan2(previous_goal_vector[:, 1], previous_goal_vector[:, 0])
        change_degrees = torch.rad2deg(torch.abs(_wrap_angle(bearing - previous_bearing)))

        self.goal_distance_bin[ids] = _bin_codes(
            distance, (self.goal_tolerance, 2.0, 4.0, 6.0)
        )
        self.goal_heading_bin[ids] = _bin_codes(relative_degrees, (45.0, 90.0, 135.0))
        change_bin = _bin_codes(change_degrees, (45.0, 90.0, 135.0))
        initial_target = torch.full_like(change_bin, len(ANGLE_BINS))
        old_reached = torch.full_like(change_bin, len(ANGLE_BINS) + 1)
        has_previous = self.has_previous_goal[ids] & ~self.resetting[ids]
        changed_target = torch.where(previous_goal_distance > self.goal_tolerance, change_bin, old_reached)
        self.goal_change_bin[ids] = torch.where(has_previous, changed_target, initial_target)
        self.has_previous_goal[ids] = True
        self.goal_context_active[ids] = True
        self.goal_reached[ids] = False
        self.goal_slow[ids] = False

    def _update_runtime_phase(self, active: torch.Tensor, terminated: torch.Tensor) -> torch.Tensor:
        previous_phase = self.runtime_phase.clone()
        speed = torch.linalg.vector_norm(
            self.env.robot.data.body_lin_vel_w[:, self.env.ref_body_index, :2], dim=-1
        )
        update = active & ~terminated
        fast = self.phase_fast_speed + self.runtime_phase_alpha_fast * (speed - self.phase_fast_speed)
        slow = self.phase_slow_speed + self.runtime_phase_alpha_slow * (speed - self.phase_slow_speed)
        self.phase_fast_speed[update] = fast[update]
        self.phase_slow_speed[update] = slow[update]

        accelerating = (fast - slow > 0.08) & (fast > 0.12)
        decelerating = (slow - fast > 0.08) & (speed < 0.55)
        stationary = (fast < 0.10) & (slow < 0.12)
        walking = ~(accelerating | decelerating | stationary)
        phase = torch.full_like(self.runtime_phase, MOTION_PHASES.index("unknown"))
        phase[walking] = MOTION_PHASES.index("walking")
        phase[accelerating] = MOTION_PHASES.index("starting")
        phase[decelerating] = MOTION_PHASES.index("stopping")
        phase[stationary] = MOTION_PHASES.index("stationary")
        self.runtime_phase[update] = phase[update]
        # A terminal frame can contain a large fall/impact velocity. Use the
        # previous valid control state when associating a fall with a phase.
        return torch.where(terminated, previous_phase, self.runtime_phase)

    def _record_target_group(
        self,
        counter: torch.Tensor,
        codes: torch.Tensor,
        resolved: torch.Tensor,
        reached: torch.Tensor,
        missed: torch.Tensor,
        falls: torch.Tensor,
        fall_misses: torch.Tensor,
        censored: torch.Tensor,
    ) -> None:
        self._scatter_columns(counter, codes, [resolved, reached, missed, falls, fall_misses, censored])

    def _record_target_events(
        self, resolved: torch.Tensor, falls: torch.Tensor, censored: torch.Tensor
    ) -> None:
        resolved = resolved & self.goal_context_active
        censored = censored & self.goal_context_active
        target_reached = resolved & self.goal_reached
        target_missed = resolved & ~self.goal_reached
        target_falls = resolved & falls
        target_fall_misses = target_missed & falls
        groups = (
            ("distance", self.goal_distance_bin),
            ("relative_heading", self.goal_heading_bin),
            ("target_change", self.goal_change_bin),
            ("motion_family", self.init_motion_family),
            ("motion_clip", self.init_motion_clip),
            ("init_phase", self.init_motion_phase),
        )
        for name, codes in groups:
            self._record_target_group(
                self.target_stats[name], codes, resolved, target_reached, target_missed,
                target_falls, target_fall_misses, censored
            )
        self._record_target_group(
            self.target_stats["runtime_phase"],
            self.runtime_phase_for_event,
            resolved,
            target_reached,
            target_missed,
            target_falls,
            target_fall_misses,
            censored,
        )
        cross_code = self.goal_change_bin * len(MOTION_PHASES) + self.runtime_phase_for_event
        self._record_target_group(
            self.turn_phase_stats,
            cross_code,
            resolved,
            target_reached,
            target_missed,
            target_falls,
            target_fall_misses,
            censored,
        )
        self.goal_context_active[resolved | censored] = False

    def _record_episode_events(
        self, ended: torch.Tensor, terminated: torch.Tensor, duration: torch.Tensor
    ) -> None:
        survived = ended & ~terminated
        early = ended & terminated & (duration <= self.early_failure_time)
        columns = [ended, terminated & ended, survived, early, torch.where(ended, duration, 0.0)]
        for name, codes in (
            ("motion_family", self.init_motion_family),
            ("motion_clip", self.init_motion_clip),
            ("init_phase", self.init_motion_phase),
        ):
            self._scatter_columns(self.episode_stats[name], codes, columns)

    def observe(self, terminated: torch.Tensor, truncated: torch.Tensor):
        active = self.remaining > 0
        ended = (terminated | truncated) & active
        self.runtime_phase_for_event = self._update_runtime_phase(active, terminated)
        resolved = torch.zeros_like(active)
        if hasattr(self.env, "goal_positions_w"):
            reference = self.env.ref_body_index
            position = self.env.robot.data.body_pos_w[:, reference]
            speed = ((position[:, :2] - self.env.previous_reference_pos_w[:, :2]) / self.env.step_dt).norm(dim=-1)
            distance = (self.env.goal_positions_w[:, :2] - position[:, :2]).norm(dim=-1)
            reached = active & ~terminated & (distance < self.env.cfg.goal_tolerance)
            self.goal_reached |= reached
            self.goal_slow |= reached & (speed <= self.stop_speed)
            self.episode_reached |= reached

            # This hook runs before reward/target updates and automatic resets.
            expired = active & (self.env.goal_time_left <= self.env.step_dt)
            resolved = expired | (ended & terminated)
            censored = ended & ~terminated & ~expired
            resolved &= self.goal_context_active
            censored &= self.goal_context_active
            self._record_target_events(resolved, ended & terminated, censored)
            self.episode_goals += resolved.long()
            self.episode_misses += (resolved & ~self.goal_reached).long()
            self.totals[6] += resolved.sum()
            self.totals[7] += (resolved & self.goal_reached).sum()
            self.totals[8] += (resolved & self.goal_slow).sum()
            self.totals[9] += censored.sum()

        duration = self.env.episode_length_buf * self.env.step_dt
        survived = ended & ~terminated
        self.totals[0] += ended.sum()
        self.totals[1] += survived.sum()
        self.totals[2] += (ended & terminated).sum()
        self.totals[3] += (ended & terminated & (duration <= self.early_failure_time)).sum()
        self.totals[4] += duration[ended].sum()
        goals_at_end = self.episode_goals
        misses_at_end = self.episode_misses
        self.totals[5] += (survived & (goals_at_end > 0) & (misses_at_end == 0)).sum()
        self.totals[10] += (ended & self.episode_reached).sum()
        self._record_episode_events(ended, terminated, duration)
        self.remaining -= ended.long()
        self.goal_reached[resolved | ended] = False
        self.goal_slow[resolved | ended] = False
        self.episode_reached[ended] = False
        self.episode_goals[ended] = 0
        self.episode_misses[ended] = 0

    @property
    def complete(self) -> bool:
        return not bool(torch.any(self.remaining > 0))


def print_results(label: str, totals: torch.Tensor):
    episodes, survived, falls, early, duration, tracked, goals, reached, slow, interrupted, any_goal = totals.tolist()

    def rate(count: float, total: float) -> str:
        return f"{100.0 * count / total:.2f}% ({int(count)}/{int(total)})" if total else "N/A (0/0)"

    print(f"\n===== {label} =====")
    print(f"整回合存活率：{rate(survived, episodes)}")
    print(f"跌倒率：{rate(falls, episodes)}")
    print(f"初始化后 {args.early_failure_time:g} 秒内跌倒率：{rate(early, episodes)}")
    print(f"至少到达一次目标的回合比例：{rate(any_goal, episodes)}")
    print(f"整回合跟踪成功率：{rate(tracked, episodes)}")
    print(f"目标到达率：{rate(reached, goals)}")
    print(f"目标未到达率：{rate(goals - reached, goals)}")
    print(f"低速到达率（XY速度 ≤ {args.stop_speed:g} m/s）：{rate(slow, goals)}")
    print(f"平均回合时长：{duration / episodes:.2f} 秒" if episodes else "平均回合时长：N/A")
    print(f"回合超时截尾的未结束目标周期：{int(interrupted)}（不计入目标到达率分母；跌倒目标计入）")


def install_eval_hooks(env, stats_ref: list[EvaluationStats | None]) -> None:
    """Capture reset-motion and target-generation metadata without editing the task env."""
    original_reset_idx = env._reset_idx
    original_sample_goals = env._sample_goals
    motion_lib = getattr(env, "_motion_lib", None)

    if motion_lib is not None and hasattr(env, "_reset_strategy_random"):
        original_random_reset = env._reset_strategy_random

        def tracked_random_reset(env_ids, start: bool = False):
            stats = stats_ref[0]
            sampled = {}
            original_sample_motions = motion_lib.sample_motions
            original_sample_reset_motion = getattr(motion_lib, "sample_reset_motion", None)
            original_sample_times = motion_lib.sample_times
            previous_motions_override = motion_lib.__dict__.get("sample_motions")
            previous_reset_override = motion_lib.__dict__.get("sample_reset_motion")
            previous_times_override = motion_lib.__dict__.get("sample_times")

            def capture_motions(num_samples):
                result = original_sample_motions(num_samples)
                sampled["motion_ids"] = result.copy()
                return result

            def capture_reset_motions(num_samples, *args, **kwargs):
                result = original_sample_reset_motion(num_samples, *args, **kwargs)
                sampled["motion_ids"] = result.copy()
                return result

            def capture_times(ids, *args, **kwargs):
                result = original_sample_times(ids, *args, **kwargs)
                sampled["times"] = result.copy()
                return result

            motion_lib.sample_motions = capture_motions
            if original_sample_reset_motion is not None:
                motion_lib.sample_reset_motion = capture_reset_motions
            motion_lib.sample_times = capture_times
            try:
                reset_state = original_random_reset(env_ids, start)
            finally:
                if previous_motions_override is None:
                    del motion_lib.sample_motions
                else:
                    motion_lib.sample_motions = previous_motions_override
                if original_sample_reset_motion is not None:
                    if previous_reset_override is None:
                        del motion_lib.sample_reset_motion
                    else:
                        motion_lib.sample_reset_motion = previous_reset_override
                if previous_times_override is None:
                    del motion_lib.sample_times
                else:
                    motion_lib.sample_times = previous_times_override

            if stats is not None:
                ids = sampled.get("motion_ids")
                if ids is not None:
                    times = sampled.get("times")
                    if times is None:
                        times = np.zeros(len(ids), dtype=np.float64)
                    root_state = reset_state[0]
                    current_speed = torch.linalg.vector_norm(root_state[:, 7:9], dim=-1)
                    future_times = np.minimum(times + 0.4, motion_lib.motion_lengths[ids])
                    future_sample = motion_lib.sample(ids, future_times)
                    future_velocity = future_sample[4][:, env.motion_pelvis_body_index, :2]
                    future_speed = torch.linalg.vector_norm(future_velocity, dim=-1)
                    speed_values = current_speed.detach().cpu().tolist()
                    future_speed_values = future_speed.detach().cpu().tolist()
                    phases = []
                    for speed, future in zip(speed_values, future_speed_values):
                        if (speed < 0.12 and future > 0.20) or (future - speed > 0.15 and speed < 0.5):
                            phases.append("starting")
                        elif (speed > 0.20 and future < 0.12) or (speed - future > 0.15 and future < 0.5):
                            phases.append("stopping")
                        elif max(speed, future) < 0.12:
                            phases.append("stationary")
                        else:
                            phases.append("walking")
                    stats.set_init_motion(env_ids, ids, phases)
                    stats.set_reset_heading(env_ids, root_state[:, 3:7])
                    stats.reset_runtime_phase(env_ids, root_state[:, 7:9])
            return reset_state

        env._reset_strategy_random = tracked_random_reset

    if hasattr(env, "_reset_strategy_default"):
        original_default_reset = env._reset_strategy_default

        def tracked_default_reset(env_ids):
            reset_state = original_default_reset(env_ids)
            if stats_ref[0] is not None:
                stats_ref[0].set_default_motion(env_ids, reset_state[0])
            return reset_state

        env._reset_strategy_default = tracked_default_reset

    def tracked_reset_idx(env_ids=None):
        stats = stats_ref[0]
        if stats is None:
            return original_reset_idx(env_ids)
        if env_ids is None:
            ids = torch.arange(env.num_envs, device=env.device)
        else:
            ids = env_ids.to(device=env.device, dtype=torch.long)
        stats.resetting[ids] = True
        stats.goal_context_active[ids] = False
        stats.has_previous_goal[ids] = False
        stats.phase_fast_speed[ids] = 0.0
        stats.phase_slow_speed[ids] = 0.0
        stats.runtime_phase[ids] = MOTION_PHASES.index("unknown")
        try:
            return original_reset_idx(env_ids)
        finally:
            stats.resetting[ids] = False

    env._reset_idx = tracked_reset_idx

    def tracked_sample_goals(env_ids, current_xy):
        stats = stats_ref[0]
        ids = env_ids.to(device=env.device, dtype=torch.long)
        old_goal_vector = env.goal_positions_w[ids, :2] - current_xy.to(device=ids.device)
        old_goal_distance = torch.linalg.vector_norm(old_goal_vector, dim=-1)
        result = original_sample_goals(env_ids, current_xy)
        if stats is not None:
            stats.set_goal_context(env, env_ids, current_xy, old_goal_vector, old_goal_distance)
        return result

    env._sample_goals = tracked_sample_goals

    if hasattr(env, "_sample_reset_goals"):
        original_sample_reset_goals = env._sample_reset_goals

        def tracked_sample_reset_goals(env_ids, root_state):
            result = original_sample_reset_goals(env_ids, root_state)
            stats = stats_ref[0]
            if stats is not None:
                ids = env_ids.to(device=env.device, dtype=torch.long)
                current_xy = root_state[:, :2]
                stats.set_goal_context(
                    env, ids, current_xy, torch.zeros_like(current_xy), torch.zeros_like(current_xy[:, 0])
                )
            return result

        env._sample_reset_goals = tracked_sample_reset_goals


def _merged_counter(stats_list: list[EvaluationStats], group: str) -> torch.Tensor:
    counters = [stats.target_stats[group] for stats in stats_list]
    return torch.stack(counters).sum(dim=0).cpu()


def _print_target_table(label: str, names: tuple[str, ...] | list[str], counter: torch.Tensor) -> None:
    rows = counter.tolist()
    print(f"\n{label}（目标周期：到期或跌倒时结算；超时未结束另列截尾）")
    print("分组 | 已结算 | 到达 | 未到达(率) | 其中跌倒漏目标 | 跌倒关联(率) | 截尾 | 到达率")
    for name, row in zip(names, rows):
        resolved, reached, missed, falls, fall_misses, censored = (int(value) for value in row)
        if resolved + censored == 0:
            continue
        rate = f"{100.0 * reached / resolved:.1f}%" if resolved else "N/A"
        miss_rate = f"{100.0 * missed / resolved:.1f}%" if resolved else "N/A"
        fall_rate = f"{100.0 * falls / resolved:.1f}%" if resolved else "N/A"
        print(
            f"{name} | {resolved} | {reached} | {missed} ({miss_rate}) | {fall_misses} | "
            f"{falls} ({fall_rate}) | {censored} | {rate}"
        )


def _print_episode_table(label: str, names: tuple[str, ...] | list[str], episodes: torch.Tensor, targets: torch.Tensor):
    episode_rows, target_rows = episodes.tolist(), targets.tolist()
    print(f"\n{label}（回合统计同时关联该回合初始化 motion）")
    print("分组 | 回合数 | 跌倒 | 跌倒率 | 早期跌倒 | 超时 | 平均时长(s) | 结算目标 | 到达率 | 漏目标")
    for name, episode, target in zip(names, episode_rows, target_rows):
        count, falls, timeouts, early, duration = episode
        resolved, reached, missed, _, fall_misses, censored = target
        if count + resolved + censored == 0:
            continue
        fall_rate = f"{100.0 * falls / count:.1f}%" if count else "N/A"
        early_rate = f"{int(early)} ({100.0 * early / count:.1f}%)" if count else "N/A"
        mean_duration = f"{duration / count:.2f}" if count else "N/A"
        reach_rate = f"{100.0 * reached / resolved:.1f}%" if resolved else "N/A"
        print(
            f"{name} | {int(count)} | {int(falls)} | {fall_rate} | {early_rate} | {int(timeouts)} | {mean_duration} | "
            f"{int(resolved)} (+{int(censored)} 截尾) | {reach_rate} | {int(missed)} (跌倒 {int(fall_misses)})"
        )


def print_diagnostics(label: str, stats_list: list[EvaluationStats]) -> None:
    print(f"\n===== {label}：失败分组诊断 =====")
    print(
        "[口径] 未到达表示目标整个周期内从未进入容差；跌倒关联表示该目标在跌倒时结算，"
        "因此可能与未到达重叠。回合超时未结束的目标周期单列截尾，不算漏目标。"
    )
    print("[口径] 初始化阶段按 reset motion 的采样帧及未来 0.4 秒速度变化近似分类；事件阶段按运行时骨盆 XY 速度平滑趋势分类。")
    _print_target_table(
        "按目标生成时距离",
        stats_list[0].distance_bin_names,
        _merged_counter(stats_list, "distance"),
    )
    _print_target_table(
        "按目标生成时相对骨盆朝向角",
        ANGLE_BINS,
        _merged_counter(stats_list, "relative_heading"),
    )
    _print_target_table(
        "按切换瞬间旧、新目标方向夹角（同一骨盆位置计算）",
        TURN_BINS,
        _merged_counter(stats_list, "target_change"),
    )
    _print_target_table(
        "按目标结算时运动阶段",
        MOTION_PHASE_LABELS,
        _merged_counter(stats_list, "runtime_phase"),
    )
    _print_episode_table(
        "按初始化 motion 类型",
        MOTION_FAMILIES,
        torch.stack([stats.episode_stats["motion_family"] for stats in stats_list]).sum(0).cpu(),
        _merged_counter(stats_list, "motion_family"),
    )
    clip_names = stats_list[0].motion_clip_names
    _print_episode_table(
        "按初始化 motion 片段",
        clip_names,
        torch.stack([stats.episode_stats["motion_clip"] for stats in stats_list]).sum(0).cpu(),
        _merged_counter(stats_list, "motion_clip"),
    )
    _print_episode_table(
        "按初始化瞬时运动阶段",
        MOTION_PHASE_LABELS,
        torch.stack([stats.episode_stats["init_phase"] for stats in stats_list]).sum(0).cpu(),
        _merged_counter(stats_list, "init_phase"),
    )

    cross = torch.stack([stats.turn_phase_stats for stats in stats_list]).sum(0).cpu()
    print("\n目标切换角度 × 事件发生时运动阶段（区分大角度转向下的起步、行走、减速或静止）")
    print("目标方向变化 | 事件时运动阶段 | 已结算 | 到达 | 未到达(跌倒漏目标) | 跌倒关联 | 截尾")
    for turn_index, turn_name in enumerate(TURN_BINS):
        for phase_index, phase_name in enumerate(MOTION_PHASES):
            row = cross[turn_index * len(MOTION_PHASES) + phase_index].tolist()
            resolved, reached, missed, falls, fall_misses, censored = (int(value) for value in row)
            if resolved + censored:
                phase_label = MOTION_PHASE_LABELS[phase_index]
                print(
                    f"{turn_name} | {phase_label} | {resolved} | {reached} | {missed} "
                    f"(跌倒 {fall_misses}) | {falls} | {censored}"
                )


def main():
    task = args.task
    cfg = parse_env_cfg(task, device=args.device, num_envs=min(args.num_envs, args.episodes))
    cfg.seed = args.seeds[0]
    cfg.show_goal_marker = False
    if hasattr(cfg, "show_heading_marker"):
        cfg.show_heading_marker = False
    if args.reset_strategy is not None:
        cfg.reset_strategy = args.reset_strategy
    if is_exo:
        cfg.human_checkpoint = args.human_checkpoint
        saved_cfg = {}
        if args.checkpoint:
            config_path = Path(args.checkpoint).parent.parent / "params" / "env.yaml"
            if config_path.is_file():
                import yaml
                saved_cfg = yaml.load(config_path.read_text(), Loader=yaml.BaseLoader)
        for name in ("human_residual_scale", "exo_effort_scale"):
            value = getattr(args, name)
            setattr(cfg, name, 0.0 if args.baseline else float(
                value if value is not None else saved_cfg.get(name, getattr(cfg, name))
            ))
    env = gym.make(task, cfg=cfg)
    base = env.unwrapped
    try:
        # The environment retains its normal CSV feature; this evaluator turns
        # it off locally so even a one-environment run has no per-frame file I/O.
        base.log_torque = False
        if base.torque_log_file is not None:
            base.torque_writer = None
            base.torque_log_file.close()
            base.torque_log_file = None
            base.sim.remove_physics_callback("torque_log_callback")
        if not is_exo:
            policy = FrozenHumanPolicy(args.checkpoint, base.device, observation_size=cfg.observation_space)
            def actions_for(obs):
                return policy(obs["policy"])
        elif args.baseline:
            zero_actions = {
                uid: torch.zeros((base.num_envs, size), device=base.device)
                for uid, size in cfg.action_spaces.items()
            }
            def actions_for(obs):
                return zero_actions
        else:
            policies = {
                uid: FrozenHumanPolicy(args.checkpoint, base.device, cfg.observation_spaces[uid], size, agent=uid)
                for uid, size in cfg.action_spaces.items()
            }
            def actions_for(obs):
                return {uid: policies[uid](obs[uid]) for uid in policies}
        original_get_dones = base._get_dones
        stats_ref: list[EvaluationStats | None] = [None]

        def observe_dones():
            flags = original_get_dones()
            if stats_ref[0] is not None:
                stats_ref[0].observe(*(value["human"] if isinstance(value, dict) else value for value in flags))
            return flags

        base._get_dones = observe_dones
        install_eval_hooks(base, stats_ref)
        aggregate = torch.zeros(11, dtype=torch.float64)
        all_stats = []
        print(f"[INFO] {task}; reset={cfg.reset_strategy}; checkpoint={args.checkpoint or args.human_checkpoint}.")
        if hasattr(cfg, "goal_tolerance"):
            print(f"[INFO] Goal tolerance={cfg.goal_tolerance:.3f} m; 初始目标已在容差内也算到达。")
            print("[INFO] 整回合跟踪成功：存活至超时，且至少完成一个目标周期、每个完整周期都曾到达目标。")
            print("[INFO] 低速到达仅要求在目标范围内达到速度阈值一次，不要求持续停稳。")
        with torch.inference_mode():
            for seed in args.seeds:
                stats = EvaluationStats(base, args.episodes, args.stop_speed, args.early_failure_time)
                stats_ref[0] = stats
                obs, _ = env.reset(seed=seed)
                while simulation_app.is_running() and not stats.complete:
                    obs, _, _, _, _ = env.step(actions_for(obs))
                if not stats.complete:
                    print("[INFO] Simulator closed before the requested episode count was completed.")
                totals = stats.totals.cpu()
                aggregate += totals
                all_stats.append(stats)
                print_results(f"seed={seed}", totals)
                print_diagnostics(f"seed={seed}", [stats])
                if not simulation_app.is_running():
                    break
        if len(args.seeds) > 1:
            print_results("全部种子汇总", aggregate)
            print_diagnostics("全部种子汇总", all_stats)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
