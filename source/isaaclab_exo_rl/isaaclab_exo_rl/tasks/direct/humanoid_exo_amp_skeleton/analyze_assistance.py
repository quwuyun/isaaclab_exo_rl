#!/usr/bin/env python3
"""Analyze knee assistance and mechanical power for the two AMP tasks.

Replay mode reads Viser recordings; legacy recordings contain commanded torque
only. Rollout mode also reads back the effort submitted to PhysX, separately
from human PD torque. Results are grouped in implicit/ and explicit/.

Run from the repository root:
    python source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_exo_amp_skeleton/analyze_assistance.py --mode replay
    python source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_exo_amp_skeleton/analyze_assistance.py --mode rollout --steps 2400
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

TASKS = {
    "torque": "Humanoid-Exo-AMP-Skeleton-Direct",
    "explicit": "Humanoid-Exo-Explicit-AMP-Skeleton-Direct",
}
REPO_ROOT = Path(__file__).resolve().parents[6]
DEFAULT_OUTPUT = REPO_ROOT / "logs/skrl/humanoid_exo_amp_skeleton/analysis_data"
DEFAULT_CHECKPOINTS = {
    "torque": REPO_ROOT / "logs/skrl/humanoid_exo_amp_skeleton/torque_walk/2026-12-03_21-57-24_amp_torch/checkpoints/agent_160000.pt",
    "explicit": REPO_ROOT / "logs/skrl/humanoid_exo_amp_skeleton/explicit_torque_walk/2026-12-03_14-04-18_amp_torch/checkpoints/agent_160000.pt",
}
DEFAULT_REPLAYS = {
    "torque": REPO_ROOT / "logs/skrl/humanoid_exo_amp_skeleton/torque_walk/2026-12-03_21-57-24_amp_torch/replay/checkpoint_000144000.npz",
    "explicit": REPO_ROOT / "logs/skrl/humanoid_exo_amp_skeleton/explicit_torque_walk/2026-12-03_14-04-18_amp_torch/replay/checkpoint_000144000.npz",
}
KNEE_INDICES = (9, 10)
KNEE_LABELS = ("right", "left")
MODEL_DIRS = {"torque": "implicit", "explicit": "explicit"}
MODEL_TITLES = {"torque": "Implicit (equivalent torque)", "explicit": "Explicit exoskeleton"}
HUMAN_POWER_KEYS = ("human_signed_power", "human_positive_power", "human_abs_power", "human_reward_power")
MOTOR_READBACK_DESCRIPTION = (
    "PhysX get_dof_actuation_forces: direct actuation effort readback, excluding "
    "implicit PD drive and constraint reaction; simulation signal, not a physical sensor measurement. "
    "The equivalent-torque model has no separate motor body."
)


def _gradient_by_segments(values: np.ndarray, dt: float, reset: np.ndarray) -> np.ndarray:
    """Differentiate without connecting samples on opposite sides of a reset."""
    result = np.zeros_like(values, dtype=np.float64)
    reset_samples = np.flatnonzero(reset).tolist()
    starts, ends = [0] + [i + 1 for i in reset_samples], reset_samples + [len(reset)]
    for start, end in zip(starts, ends):
        if end - start == 1:
            result[start:end] = 0.0
        elif end > start:
            result[start:end] = np.gradient(values[start:end], dt, axis=0, edge_order=1)
    return result


def _find_peaks(values: np.ndarray, distance: int, prominence: float) -> np.ndarray:
    if len(values) < 3:
        return np.empty(0, dtype=np.int64)
    candidates = np.flatnonzero(
        (values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:])
    ) + 1
    selected: list[int] = []
    for index in candidates:
        lo, hi = max(0, int(index) - distance), min(len(values), int(index) + distance + 1)
        if values[index] - np.min(values[lo:hi]) < prominence:
            continue
        if selected and index - selected[-1] < distance:
            if values[index] > values[selected[-1]]:
                selected[-1] = int(index)
        else:
            selected.append(int(index))
    return np.asarray(selected, dtype=np.int64)


def _segments(reset: np.ndarray, minimum: int = 20) -> list[tuple[int, int]]:
    # A marked sample is the post-reset pose; omit it from statistics and start
    # the next uninterrupted segment at the following sample.
    reset_samples = np.flatnonzero(reset).tolist()
    starts, ends = [0] + [i + 1 for i in reset_samples], reset_samples + [len(reset)]
    return [(a, b) for a, b in zip(starts, ends) if b - a >= minimum]


def _extract_cycles(data: dict, dt: float, count: int = 2) -> tuple[list[tuple[int, int]], bool]:
    segments = _segments(np.asarray(data["reset"], dtype=bool))
    if not segments:
        segments = _segments(np.asarray(data["reset"], dtype=bool), minimum=8)
    if not segments:
        return [], True
    start, end = max(segments, key=lambda item: item[1] - item[0])
    angle = data["knee_angle"][start:end, 0]
    # Same-side knee flexion peaks recur about once per full gait cycle. Ignore
    # smaller local rebounds that can occur during stance or reset recovery.
    distance = max(4, int(round(0.9 / dt)))
    prominence = max(float(np.ptp(angle)) * 0.15, 0.05)
    peaks = _find_peaks(angle, distance, prominence)
    if len(peaks) < 3:
        peaks = _find_peaks(-angle, distance, prominence)
    fallback = False
    if len(peaks) < 2:
        fallback = True
        period = max(distance * 2, len(angle) // max(count + 1, 2))
        peaks = np.arange(0, len(angle) - period + 1, period, dtype=np.int64)
    if len(peaks) < 2:
        return ([(start, end)] if end - start >= 8 else []), True
    pairs = [(int(peaks[i]), int(peaks[i + 1])) for i in range(len(peaks) - 1)]
    pairs.sort(key=lambda pair: pair[0])
    return [(start + a, start + b) for a, b in pairs[:count] if b - a >= 8], fallback


def _load_replay(path: Path, label: str) -> dict:
    with np.load(path, allow_pickle=False) as npz:
        metadata = json.loads(str(npz["metadata"].item()))
        dt = float(metadata.get("dt", 1.0 / 30.0))
        joint_positions = np.asarray(npz["joint_positions"], dtype=np.float64)
        joint_names = npz["joint_names"].tolist()
        q = joint_positions[:, :17]
        torque = np.asarray(npz["exo_torques"], dtype=np.float64)
        motor_output = (
            np.asarray(npz["motor_output_torques"], dtype=np.float64)
            if "motor_output_torques" in npz else None
        )
        reset = np.asarray(npz.get("reset", np.zeros(len(q), dtype=bool)), dtype=bool)
    velocity = _gradient_by_segments(q[:, list(KNEE_INDICES)], dt, reset)
    if label == "explicit":
        exo_indices = [joint_names.index("exo_r/exo_knee_y_r"), joint_names.index("exo_l/exo_knee_y_l")]
        exo_velocity = _gradient_by_segments(joint_positions[:, exo_indices], dt, reset)
    else:
        exo_velocity = velocity.copy()
    return {
        "human_joint_names": joint_names[:17], "label": label, "time": np.arange(len(q), dtype=np.float64) * dt, "dt": dt,
        "knee_angle": q[:, list(KNEE_INDICES)], "knee_velocity": velocity,
        "exo_velocity": exo_velocity, "assistance_torque": torque, "reset": reset,
        "motor_output_torque": motor_output,
        "motor_output_status": (
            "recorded output (see replay metadata)" if motor_output is not None
            else "unavailable: legacy replay records commanded exo_torques only"
        ),
        "human_torque": None, "human_signed_power": None, "human_positive_power": None,
        "human_abs_power": None, "human_reward_power": None,
        "human_knee_power": None,
        "human_power_status": "unavailable: legacy replay has no human target or actuator torque",
        "source": {"mode": "replay", "task": TASKS[label], "replay": str(path.resolve()),
                   "replay_metadata": metadata,
                   "note": "Training replay following the checkpoint named in the NPZ; not a fresh final-checkpoint test."},
    }


def _collect_rollout(
    task_key: str, checkpoint: Path, log_dir: Path, steps: int, device: str, num_envs: int
) -> dict:
    import gymnasium as gym
    import torch
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from skrl.utils.runner.torch import Runner

    task = TASKS[task_key]
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.scene.num_envs = num_envs
    cfg.sim.device = device
    cfg.seed = 42
    cfg.reset_strategy = "random-start"
    cfg.show_heading_marker = False
    cfg.log_dir = str(log_dir)
    agent_cfg = load_cfg_from_registry(task, "skrl_amp_cfg_entry_point")
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["agent"]["experiment"]["write_interval"] = 0
    agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
    # AMP expert/replay memories train the discriminator. Evaluation only calls
    # act(), so avoid filling 200k expert frames and allocating training replay.
    agent_cfg["motion_dataset"] = None
    agent_cfg["reply_buffer"] = None
    agent_cfg["memory"]["memory_size"] = 1
    print(f"[INFO] {MODEL_TITLES[task_key]}: creating {num_envs} environments", flush=True)
    env = gym.make(task, cfg=cfg)
    base = env.unwrapped
    # The inherited environment writes a diagnostic torque row every physics
    # step. Analysis already samples the required signals and does not need it.
    base.log_torque = False
    if hasattr(base.sim, "remove_physics_callback"):
        try:
            base.sim.remove_physics_callback("torque_log_callback")
        except (KeyError, RuntimeError, ValueError):
            pass
    torque_file = getattr(base, "torque_log_file", None)
    if torque_file is not None:
        torque_file.close()
        base.torque_log_file = None
        base.torque_writer = None
    wrapped = SkrlVecEnvWrapper(env, ml_framework="torch")
    print(f"[INFO] {task_key}: initializing inference runner", flush=True)
    runner = Runner(wrapped, agent_cfg)
    print(f"[INFO] {task_key}: loading {checkpoint}", flush=True)
    runner.agent.load(str(checkpoint))
    runner.agent.set_running_mode("eval")
    obs, _ = wrapped.reset()
    keys = (
        "time", "knee_angle", "knee_velocity", "exo_velocity", "assistance_torque", "motor_output_torque",
        "human_torque", "human_signed_power", "human_positive_power", "human_abs_power",
        "human_reward_power", "human_knee_power", "reset",
    )
    rows = {key: [] for key in keys}
    knee_ids = torch.as_tensor(KNEE_INDICES, device=base.device)
    dt = float(base.step_dt)
    human_joint_names = list(base.robot.data.joint_names)
    # PhysX exposes submitted feed-forward effort separately from its implicit
    # PD drives. applied_torque on the human would mix both contributions.
    if base.cfg.explicit_exoskeleton:
        nonzero_pd = any(
            torch.any(exo.data.joint_stiffness != 0).item() or torch.any(exo.data.joint_damping != 0).item()
            for exo in base.exo_robots.values()
        )
        if nonzero_pd:
            wrapped.close()
            raise ValueError("Motor output analysis requires pure effort exo actuators (stiffness=damping=0)")
    sampled = {}
    original_get_rewards = base._get_rewards

    def capture_pre_reset_state():
        reward = original_get_rewards()
        q_all = base.robot.data.joint_pos[0]
        dq_all = base.robot.data.joint_vel[0]
        pd = base.human_kp * (base.human_target[0] - q_all) - base.human_kd * dq_all
        pd = torch.clamp(pd, -base.human_torque_limits, base.human_torque_limits)
        joint_power = pd * dq_all
        cost = 1.2 * torch.clamp_min(joint_power, 0.0) + 0.25 * torch.clamp_min(-joint_power, 0.0)
        if base.cfg.explicit_exoskeleton:
            exo_velocity = torch.stack(
                [base.exo_robots[side].data.joint_vel[0, 0] for side in ("r", "l")]
            )
            motor_output = torch.stack([
                base.exo_robots[side].root_physx_view.get_dof_actuation_forces()[0, 0].clone()
                for side in ("r", "l")
            ])
        else:
            exo_velocity = dq_all[knee_ids]
            motor_output = base.robot.root_physx_view.get_dof_actuation_forces()[0, knee_ids].clone()
        sampled.update({
            "knee_angle": q_all[knee_ids].clone(),
            "knee_velocity": dq_all[knee_ids].clone(),
            "exo_velocity": exo_velocity.clone(),
            "assistance_torque": base.assistance_torque[0].clone(),
            "motor_output_torque": motor_output,
            "human_torque": pd.clone(),
            "human_signed_power": joint_power.sum().clone(),
            "human_positive_power": torch.clamp_min(joint_power, 0.0).sum().clone(),
            "human_abs_power": torch.abs(joint_power).sum().clone(),
            "human_reward_power": (base.power_joint_scale * cost).sum().clone(),
            "human_knee_power": joint_power[knee_ids].clone(),
        })
        return reward

    base._get_rewards = capture_pre_reset_state
    try:
        with torch.inference_mode():
            for step in range(steps):
                outputs = runner.agent.act(obs, timestep=step, timesteps=steps)
                actions = outputs[-1].get("mean_actions", outputs[0])
                obs, _, terminated, truncated, _ = wrapped.step(actions)
                rows["time"].append((step + 1) * dt)
                for key in (
                    "knee_angle", "knee_velocity", "exo_velocity", "assistance_torque", "motor_output_torque",
                    "human_torque", "human_signed_power", "human_positive_power",
                    "human_abs_power", "human_reward_power", "human_knee_power",
                ):
                    rows[key].append(sampled[key])
                rows["reset"].append((terminated | truncated)[0].clone())
                if (step + 1) % 100 == 0 or step + 1 == steps:
                    print(f"[INFO] {task_key}: sampled {step + 1}/{steps} steps (env 0)", flush=True)
    finally:
        base._get_rewards = original_get_rewards
        wrapped.close()
    result = {
        key: (
            torch.stack(value).detach().cpu().numpy()
            if key != "time" else np.asarray(value, dtype=np.float64)
        )
        for key, value in rows.items()
    }
    # Rollout rows hold the terminal pre-reset state. Mark the following
    # post-reset sample so shared segmentation logic can exclude that pose.
    # skrl returns termination tensors shaped (num_envs, 1).
    done_samples = np.asarray(result["reset"], dtype=bool).reshape(-1)
    reset_markers = np.zeros_like(done_samples)
    reset_markers[1:] = done_samples[:-1]
    result["reset"] = reset_markers
    result["episode_done"] = done_samples
    result.update({
        "label": task_key, "dt": dt, "human_joint_names": human_joint_names,
        "human_power_status": "rollout PD torque estimate (same formula as task reward)",
        "motor_output_status": MOTOR_READBACK_DESCRIPTION,
        "source": {"mode": "rollout", "task": task, "checkpoint": str(checkpoint.resolve()),
                   "seed": 42, "env_id": 0, "num_envs": num_envs,
                   "policy": "deterministic mean actions", "steps": steps,
                   "sampling": "end of each control step, before automatic reset"},
    })
    return result


def _power_torque(data: dict) -> np.ndarray:
    output = data["motor_output_torque"]
    return data["assistance_torque"] if output is None else output


def _write_timeseries(path: Path, data: dict, start: int = 0, end: int | None = None, *, cycle: bool = False) -> None:
    """Full data and cycle extracts share columns and original sample indices."""
    n = len(data["time"])
    if end is None:
        end = n
    columns = {"sample_index": np.arange(n), "time_s": data["time"]}
    if cycle:
        phase = np.full(n, np.nan)
        phase[start:end] = np.linspace(0.0, 100.0, end - start)
        columns["phase_percent"] = phase
    for key, unit in (
        ("knee_angle", "rad"), ("knee_velocity", "rad_s"), ("exo_velocity", "rad_s"),
        ("assistance_torque", "nm"), ("motor_output_torque", "nm"),
        ("human_knee_power", "w"), ("exo_power", "w"),
    ):
        value = data[key]
        for side, label in enumerate(KNEE_LABELS):
            columns[f"{key}_{label}_{unit}"] = np.full(n, np.nan) if value is None else value[:, side]
    for key in HUMAN_POWER_KEYS:
        columns[f"{key}_w"] = np.full(n, np.nan) if data[key] is None else data[key]
    for side, label in enumerate(KNEE_LABELS):
        columns[f"command_power_{label}_w"] = data["assistance_torque"][:, side] * data["exo_velocity"][:, side]
    for index, name in enumerate(data.get("human_joint_names", [])):
        value = data["human_torque"]
        columns[f"human_pd_torque_{name}_nm"] = np.full(n, np.nan) if value is None else value[:, index]
    columns["reset"] = data["reset"]
    columns["episode_done"] = data.get("episode_done", np.zeros(n, dtype=bool))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for i in range(start, end):
            writer.writerow(["" if np.issubdtype(np.asarray(value[i]).dtype, np.floating) and not np.isfinite(value[i])
                             else value[i] for value in columns.values()])


def _torque_metrics(torque: np.ndarray, prefix: str) -> dict:
    return {
        f"{prefix}_peak_abs_nm": float(np.max(np.abs(torque))),
        f"{prefix}_mean_abs_nm": float(np.mean(np.abs(torque))),
        f"{prefix}_signed_mean_nm": float(np.mean(torque)),
        f"{prefix}_rms_nm": float(np.sqrt(np.mean(torque * torque))),
    }


def _cycle_metrics(data: dict, cycles: list[tuple[int, int]]) -> list[dict]:
    rows = []
    for cycle_id, (start, end) in enumerate(cycles, 1):
        for side, label in enumerate(KNEE_LABELS):
            torque = _power_torque(data)[start:end, side]
            velocity = data["knee_velocity"][start:end, side]
            power = data["exo_power"][start:end, side]
            row = {
                "cycle": cycle_id, "side": label, "start_index": start, "end_index_exclusive": end,
                "duration_s": float((end - start) * data["dt"]),
                "torque_source": data["power_torque_source"],
                **_torque_metrics(torque, "torque"),
                **_torque_metrics(data["assistance_torque"][start:end, side], "command_torque"),
                "knee_velocity_peak_abs_rad_s": float(np.max(np.abs(velocity))),
                "exo_signed_power_mean_w": float(np.mean(power)),
                "exo_positive_power_mean_w": float(np.mean(np.maximum(power, 0.0))),
                "exo_abs_power_mean_w": float(np.mean(np.abs(power))),
                "exo_power_peak_abs_w": float(np.max(np.abs(power))),
            }
            motor = data["motor_output_torque"]
            row.update({key: None for key in _torque_metrics(torque, "motor_output_torque")}
                       if motor is None else _torque_metrics(motor[start:end, side], "motor_output_torque"))
            for key in HUMAN_POWER_KEYS:
                row[f"{key}_mean_w"] = None if data[key] is None else float(np.mean(data[key][start:end]))
            rows.append(row)
    return rows


def _write_dict_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else ["no_complete_cycles"])
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _write_summary(results: dict[str, dict], output: Path) -> dict:
    summary = {"models": {}, "output_dir": str(output)}
    for label, data in results.items():
        model_dir = output / MODEL_DIRS[label]
        model_dir.mkdir(parents=True, exist_ok=True)
        data["power_torque_source"] = "motor_output_readback" if data["motor_output_torque"] is not None else "command_estimate"
        data["exo_power"] = _power_torque(data) * data["exo_velocity"]
        cycles, fallback = _extract_cycles(data, float(data["dt"]))
        data["cycles"], data["cycle_fallback"] = cycles, fallback
        metrics = _cycle_metrics(data, cycles)
        _write_timeseries(model_dir / "timeseries.csv", data)
        for number, (start, end) in enumerate(cycles, 1):
            _write_timeseries(model_dir / f"cycle_{number}.csv", data, start, end, cycle=True)
        for number in range(len(cycles) + 1, 3):
            (model_dir / f"cycle_{number}.csv").unlink(missing_ok=True)
        _write_dict_csv(model_dir / "cycle_metrics.csv", metrics)
        valid = ~np.asarray(data["reset"], dtype=bool)
        if not np.any(valid):
            raise ValueError(f"{label}: no non-reset samples available")
        joint_power = data["exo_power"][valid]
        overall = {
            "exo_signed_power_mean_w": float(np.mean(joint_power.sum(axis=1))),
            "exo_positive_power_mean_w": float(np.mean(np.maximum(joint_power, 0.0).sum(axis=1))),
            "exo_negative_power_abs_mean_w": float(np.mean(np.maximum(-joint_power, 0.0).sum(axis=1))),
            "exo_abs_power_mean_w": float(np.mean(np.abs(joint_power).sum(axis=1))),
            "command_torque_peak_abs_nm": np.max(np.abs(data["assistance_torque"][valid]), axis=0).tolist(),
            "command_torque_mean_abs_nm": np.mean(np.abs(data["assistance_torque"][valid]), axis=0).tolist(),
        }
        motor = data["motor_output_torque"]
        for name, operation in (("peak_abs", np.max), ("mean_abs", np.mean)):
            overall[f"motor_output_torque_{name}_nm"] = (
                None if motor is None else operation(np.abs(motor[valid]), axis=0).tolist()
            )
        overall["motor_vs_command_max_abs_error_nm"] = (
            None if motor is None else float(np.max(np.abs(motor[valid] - data["assistance_torque"][valid])))
        )
        for key in HUMAN_POWER_KEYS:
            overall[f"{key}_mean_w"] = None if data[key] is None else float(np.mean(data[key][valid]))
        metadata = {
            "model": MODEL_DIRS[label], "model_description": MODEL_TITLES[label],
            "source": data["source"], "dt_s": float(data["dt"]), "samples": int(len(data["time"])),
            "time_range_s": [float(data["time"][0]), float(data["time"][-1])],
            "complete_timeseries_csv": "timeseries.csv", "side_order": list(KNEE_LABELS),
            "human_power_status": data["human_power_status"],
            "motor_output_status": data["motor_output_status"], "power_torque_source": data["power_torque_source"],
            "command_torque_columns": "assistance_torque_{right,left}_nm",
            "motor_output_columns": "motor_output_torque_{right,left}_nm",
            "human_torque_columns": "human_pd_torque_<joint>_nm (estimated, excludes assistance)",
            "cycle_fallback": fallback,
            "cycles": [{"file": f"cycle_{i}.csv", "start_index": a, "end_index_exclusive": b,
                        "time_start_s": float(data["time"][a]), "time_end_exclusive_s": float(data["time"][b - 1] + data["dt"])}
                       for i, (a, b) in enumerate(cycles, 1)],
        }
        model_summary = {**metadata, "cycle_metrics": metrics, "overall": overall}
        _write_json(model_dir / "metadata.json", metadata)
        _write_json(model_dir / "summary.json", model_summary)
        summary["models"][MODEL_DIRS[label]] = model_summary
    return summary


def _masked_curve(value: np.ndarray, reset: np.ndarray) -> np.ndarray:
    value = value.copy()
    value[np.asarray(reset, dtype=bool)] = np.nan
    return value


def _plot_model(data: dict, output: Path) -> None:
    import matplotlib.pyplot as plt

    label = data["label"]
    model_dir = output / MODEL_DIRS[label]
    title = MODEL_TITLES[label]
    motor = data["motor_output_torque"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for side, ax in enumerate(axes):
        if motor is not None:
            ax.plot(data["time"], _masked_curve(motor[:, side], data["reset"]), label="output effort (PhysX readback)", lw=1.6)
        ax.plot(data["time"], _masked_curve(data["assistance_torque"][:, side], data["reset"]),
                "--", color="tab:orange", label="command", lw=1.0)
        if motor is None:
            ax.text(0.02, 0.93, "Output not recorded in this replay; dashed curve is command only",
                    transform=ax.transAxes, va="top", fontsize=9)
        ax.set_ylabel(f"{KNEE_LABELS[side]} torque (Nm)")
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(f"{title}: motor output torque (direct actuation effort)")
    fig.tight_layout()
    fig.savefig(model_dir / "motor_output_torque.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, squeeze=False)
    for col in range(2):
        for side in range(2):
            ax = axes[side, col]
            if col >= len(data["cycles"]):
                ax.text(0.5, 0.5, "No complete cycle", ha="center", transform=ax.transAxes)
                continue
            start, end = data["cycles"][col]
            phase = np.linspace(0, 100, end - start)
            if motor is not None:
                ax.plot(phase, motor[start:end, side], label="output effort (readback)")
            ax.plot(phase, data["assistance_torque"][start:end, side], "--", color="tab:orange", label="command")
            ax.set_title(f"cycle {col + 1} - {KNEE_LABELS[side]}")
            ax.set_ylabel("motor torque (Nm)")
            ax.grid(alpha=0.25)
            if side == 1:
                ax.set_xlabel("gait phase (%)")
            if side == 0 and col == 0:
                ax.legend()
    suffix = "" if motor is not None else " (output unavailable; command only)"
    fig.suptitle(title + ": motor output torque cycles" + suffix)
    fig.tight_layout()
    fig.savefig(model_dir / "motor_output_torque_cycles.png", dpi=160)
    plt.close(fig)

    curves = [("knee_velocity", "knee angular velocity (rad/s)"),
              ("motor_output_torque" if motor is not None else "assistance_torque", "output torque (Nm)" if motor is not None else "command torque (Nm)"),
              ("exo_power", "exo mechanical power (W)")]
    if data["human_knee_power"] is not None:
        curves.append(("human_knee_power", "human knee power (W, PD estimate)"))
    fig, axes = plt.subplots(len(curves), 2, figsize=(12, 3 * len(curves)), sharex=True, squeeze=False)
    for col, (start, end) in enumerate(data["cycles"][:2]):
        phase = np.linspace(0, 100, end - start)
        for row, (key, ylabel) in enumerate(curves):
            ax = axes[row, col]
            for side in range(2):
                ax.plot(phase, data[key][start:end, side], label=KNEE_LABELS[side])
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
            if row == 0:
                ax.set_title(f"cycle {col + 1}")
                ax.legend()
            if row == len(curves) - 1:
                ax.set_xlabel("gait phase (%)")
    fig.suptitle(f"{title}: knee kinematics and power ({data['power_torque_source']})")
    fig.tight_layout()
    fig.savefig(model_dir / "knee_kinematics_power.png", dpi=160)
    plt.close(fig)

    human_available = data["human_signed_power"] is not None
    fig, axes = plt.subplots(2 if human_available else 1, 1, figsize=(12, 7 if human_available else 4), sharex=True, squeeze=False)
    p = data["exo_power"]
    for name, curve in (("net", p.sum(axis=1)), ("positive", np.maximum(p, 0).sum(axis=1)), ("absolute", np.abs(p).sum(axis=1))):
        axes[0, 0].plot(data["time"], _masked_curve(curve, data["reset"]), label=name)
    axes[0, 0].set_ylabel("total exo power (W)")
    if human_available:
        for key, name in (("human_signed_power", "net"), ("human_positive_power", "positive"), ("human_abs_power", "absolute")):
            axes[1, 0].plot(data["time"], _masked_curve(data[key], data["reset"]), label=name)
        axes[1, 0].set_ylabel("total human power (W, PD estimate)")
    for ax in axes[:, 0]:
        ax.grid(alpha=0.25)
        ax.legend()
    axes[-1, 0].set_xlabel("time (s)")
    fig.suptitle(f"{title}: mechanical power ({data['power_torque_source']})")
    fig.tight_layout()
    fig.savefig(model_dir / "mechanical_power.png", dpi=160)
    plt.close(fig)


def _plot_results(results: dict[str, dict], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")

    for data in results.values():
        _plot_model(data, output)


def _export_results(results: dict[str, dict], output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    summary = _write_summary(results, output)
    _plot_results(results, output)
    return summary


def _finish_analysis(results: dict[str, dict], output: Path) -> None:
    _export_results(results, output)
    for label, result in results.items():
        print(f"[INFO] {MODEL_TITLES[label]} complete data: {output / MODEL_DIRS[label] / 'timeseries.csv'}", flush=True)
        print(f"[INFO] Motor output: {result['motor_output_status']}", flush=True)
    print(f"[INFO] Analysis files written to {output}", flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("rollout", "replay"), default="rollout")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--torque_checkpoint", type=Path, default=DEFAULT_CHECKPOINTS["torque"])
    parser.add_argument("--explicit_checkpoint", type=Path, default=DEFAULT_CHECKPOINTS["explicit"])
    parser.add_argument("--torque_replay", type=Path, default=DEFAULT_REPLAYS["torque"])
    parser.add_argument("--explicit_replay", type=Path, default=DEFAULT_REPLAYS["explicit"])
    return parser


def main() -> None:
    preliminary = _parser()
    preliminary_args, _ = preliminary.parse_known_args()
    if preliminary_args.steps < 20:
        preliminary.error("--steps must be at least 20")
    if preliminary_args.num_envs < 1:
        preliminary.error("--num_envs must be positive")
    if preliminary_args.mode == "rollout":
        from isaaclab.app import AppLauncher

        parser = _parser()
        AppLauncher.add_app_launcher_args(parser)
        parser.set_defaults(headless=True)
        args = parser.parse_args()
        simulation_app = AppLauncher(args).app
        try:
            import isaaclab_exo_rl.tasks  # noqa: F401

            output = args.output_dir.expanduser().resolve()
            output.mkdir(parents=True, exist_ok=True)
            import gc
            from isaacsim.core.utils.stage import create_new_stage

            results = {}
            for label in TASKS:
                # DirectRLEnv.close clears the simulation singleton, but Isaac
                # Sim 4.5 retains the USD stage. Start a fresh stage per model.
                gc.collect()
                create_new_stage()
                # Environment diagnostic files are temporary; only the two
                # model result folders are written to the analysis directory.
                with tempfile.TemporaryDirectory(prefix=f"exo_analysis_{label}_") as log_dir:
                    results[label] = _collect_rollout(
                        label, getattr(args, f"{label}_checkpoint"), Path(log_dir),
                        args.steps, args.device, args.num_envs,
                    )
            # Kit shutdown can terminate Python. Finish all CSV/plot writes
            # while the application is alive.
            _finish_analysis(results, output)
        except BaseException:
            # Kit can exit during shutdown and mask a pending Python exception.
            import traceback
            traceback.print_exc()
            raise
        finally:
            simulation_app.close()
        return
    else:
        args = preliminary.parse_args()
        output = args.output_dir.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        results = {
            "torque": _load_replay(args.torque_replay, "torque"),
            "explicit": _load_replay(args.explicit_replay, "explicit"),
        }
    _finish_analysis(results, output)


if __name__ == "__main__":
    main()
