# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check NPZ/PKL loader body poses against FK of the actual humanoid AMP USD.

Run with the IsaacLab Python environment. By default, checks the official walk
NPZ using original integer frames, then plays a display-only interpolated view.
Use --mode loader to exercise the actual reader, including interpolation;
PKLs use MotionLoaderPKL. No physics stepping.
See ../tests/README.md for usage and interpretation.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np


MOTIONS_DIR = Path(__file__).resolve().parent
TASK_DIR = MOTIONS_DIR.parent
ARRAY_DIMS = {
    "dof_positions": ("dof",),
    "dof_velocities": ("dof",),
    "body_positions": ("body", 3),
    "body_rotations": ("body", 4),
    "body_linear_velocities": ("body", 3),
    "body_angular_velocities": ("body", 3),
}


@dataclass
class Motion:
    path: Path
    fps: float
    dof_names: list[str]
    body_names: list[str]
    arrays: dict[str, np.ndarray]
    source_format: str = "npz"
    loader_options: dict[str, object] = field(default_factory=dict)
    loader: object | None = field(default=None, repr=False)

    @property
    def num_frames(self) -> int:
        return self.arrays["dof_positions"].shape[0]


def loader_class(source_format: str):
    """Import this task's real reader without importing Isaac task registrations."""
    filename = "motion_loader_pkl.py" if source_format == "pkl" else "motion_loader.py"
    spec = importlib.util.spec_from_file_location(
        f"humanoid_amp_checked_{source_format}_loader", MOTIONS_DIR / filename
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MotionLoaderPKL if source_format == "pkl" else module.MotionLoader


def validate_arrays(path, dof_names, body_names, arrays, n):
    """Validate raw or sampled states, including all six outputs of the loader."""
    sizes = {"dof": len(dof_names), "body": len(body_names)}
    for key, dimensions in ARRAY_DIMS.items():
        expected = (n,) + tuple(sizes[value] if isinstance(value, str) else value for value in dimensions)
        if arrays[key].shape != expected or not np.isfinite(arrays[key]).all():
            raise ValueError(f"{path}: {key} must be finite with shape {expected}, got {arrays[key].shape}")
    if n:
        norm_error = np.max(np.abs(np.linalg.norm(arrays["body_rotations"], axis=-1) - 1.0))
        if norm_error > 1e-3:
            raise ValueError(f"{path}: body quaternion norm error {norm_error:.3g} exceeds 1e-3")


def load_motion(
    path: Path, *, fixed_neck: bool = False, reference_npz: Path | None = None, fps: float | None = None
) -> Motion:
    """Read NPZ arrays or adapt a supported PKL in memory, without Isaac or file writes."""
    path = path.expanduser().resolve()
    source_format = path.suffix.lower().lstrip(".")
    loader, options = None, {}
    if source_format == "pkl":
        requested_fps = fps
        loader = loader_class("pkl")(
            str(path), device="cpu", fixed_neck=fixed_neck, reference_npz=reference_npz, fps=fps
        )
        fps = float(loader.fps)
        dof_names, body_names = loader.dof_names, loader.body_names
        arrays = {
            key: getattr(loader, key).detach().cpu().numpy().astype(np.float64) for key in ARRAY_DIMS
        }
        options = {
            "fixed_neck": fixed_neck, "reference_npz": loader.reference_npz,
            "requested_fps": requested_fps, "loop_mode": loader.loop_mode,
        }
    elif source_format == "npz":
        with np.load(path, allow_pickle=False) as data:
            missing = set(ARRAY_DIMS).union({"fps", "dof_names", "body_names"}) - set(data.files)
            if missing:
                raise ValueError(f"{path}: missing keys {sorted(missing)}")
            if data["fps"].size != 1:
                raise ValueError(f"{path}: fps must be a scalar")
            fps = float(data["fps"].item())
            for key in ("dof_names", "body_names"):
                if data[key].ndim != 1 or not len(data[key]):
                    raise ValueError(f"{path}: {key} must be a nonempty 1D array")
            dof_names = data["dof_names"].astype(str).tolist()
            body_names = data["body_names"].astype(str).tolist()
            arrays = {key: np.asarray(data[key], dtype=np.float64) for key in ARRAY_DIMS}
    else:
        raise ValueError(f"Unsupported motion suffix {path.suffix!r}; expected .npz or supported MimicKit .pkl")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"{path}: invalid fps {fps}")
    for label, names in (("DOF", dof_names), ("body", body_names)):
        if len(set(names)) != len(names):
            raise ValueError(f"{path}: duplicate {label} names")
    if arrays["dof_positions"].ndim != 2 or len(arrays["dof_positions"]) < 2:
        raise ValueError(f"{path}: expected at least two motion frames")
    n = len(arrays["dof_positions"])
    validate_arrays(path, dof_names, body_names, arrays, n)
    return Motion(path, fps, dof_names, body_names, arrays, source_format, options, loader)


def name_order(source: list[str], target: list[str], label: str) -> list[int]:
    missing = [name for name in target if name not in source]
    if missing:
        raise ValueError(f"Motion is missing USD {label} names: {missing}")
    return [source.index(name) for name in target]


def sample_frames(n: int, start: int, stride: int, maximum: int, mode: str, offsets: list[float]) -> np.ndarray:
    """Return source frame coordinates; fractional samples never cross clip ends."""
    if start >= n:
        raise ValueError(f"start-frame {start} is outside this {n}-frame motion")
    anchors = np.arange(start, n, stride, dtype=np.float64)
    if maximum:
        anchors = anchors[:maximum]
    if mode == "frames":
        return anchors
    frames = (anchors[:, None] + np.asarray(sorted(set(offsets)))[None, :]).reshape(-1)
    return frames[frames <= n - 1]


def quaternion_error_deg(reference: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Geodesic SO(3) error, invariant to quaternion sign, for wxyz arrays."""
    reference = reference / np.linalg.norm(reference, axis=-1, keepdims=True)
    actual = actual / np.linalg.norm(actual, axis=-1, keepdims=True)
    # Sign-aligned chord length is more accurate near zero than acos(dot).
    sign = np.where(np.sum(reference * actual, axis=-1, keepdims=True) < 0, -1.0, 1.0)
    chord = np.linalg.norm(reference - sign * actual, axis=-1)
    return np.rad2deg(4.0 * np.arcsin(np.clip(chord / 2.0, 0.0, np.sqrt(0.5))))


def rotate_vectors(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    twice_cross = 2.0 * np.cross(quat[..., 1:], vector)
    return vector + quat[..., :1] * twice_cross + np.cross(quat[..., 1:], twice_cross)


def sampled_arrays(motion: Motion, frames: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if mode == "frames":
        indices = frames.astype(np.int64)
        return tuple(motion.arrays[key][indices] for key in ("dof_positions", "body_positions", "body_rotations"))
    if motion.loader is None:
        motion.loader = loader_class(motion.source_format)(str(motion.path), device="cpu")
    values = motion.loader.sample(len(frames), times=frames / motion.fps)
    if len(values) != len(ARRAY_DIMS):
        raise ValueError(f"{motion.path}: expected six loader state tensors, got {len(values)}")
    arrays = {key: value.detach().cpu().numpy().astype(np.float64) for key, value in zip(ARRAY_DIMS, values)}
    validate_arrays(motion.path, motion.dof_names, motion.body_names, arrays, len(frames))
    return tuple(arrays[key] for key in ("dof_positions", "body_positions", "body_rotations"))


def display_keyframes(motion: Motion) -> tuple[np.ndarray, int]:
    """Recognize uniformly repeated poses, preserving their original timestamps.

    The official 60-Hz clip repeats each 30-Hz pose twice. Only a uniform run
    length is collapsed; irregular holds and static clips are left untouched.
    This affects the smooth GUI view only, never the data or checked samples.
    """
    changed = np.zeros(motion.num_frames - 1, dtype=bool)
    for name in ("dof_positions", "body_positions", "body_rotations"):
        values = motion.arrays[name]
        changed |= np.any(values[1:] != values[:-1], axis=tuple(range(1, values.ndim)))
    starts = np.r_[0, np.flatnonzero(changed) + 1]
    lengths = np.diff(np.r_[starts, motion.num_frames])
    if len(starts) > 1 and lengths[0] > 1 and np.all(lengths == lengths[0]):
        return np.unique(np.r_[starts, motion.num_frames - 1]), int(lengths[0])
    return np.arange(motion.num_frames), 1


def interpolate_pose_arrays(keys, q, positions, rotations, frame):
    """Display-only linear q/position interpolation and shortest-path wxyz SLERP."""
    right = int(np.clip(np.searchsorted(keys, frame, side="right"), 1, len(keys) - 1))
    left = right - 1
    weight = float(np.clip((frame - keys[left]) / (keys[right] - keys[left]), 0.0, 1.0))
    q0, q1 = rotations[left], rotations[right]
    q0 = q0 / np.linalg.norm(q0, axis=-1, keepdims=True)
    q1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True)
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    angle = np.arccos(np.clip(np.abs(dot), 0.0, 1.0))
    sine = np.sin(angle)
    denominator = np.maximum(sine, 1e-12)
    spherical = (np.sin((1 - weight) * angle) * q0 + np.sin(weight * angle) * q1) / denominator
    linear = (1 - weight) * q0 + weight * q1
    rotation = np.where(sine < 1e-6, linear, spherical)
    rotation /= np.linalg.norm(rotation, axis=-1, keepdims=True)
    return (
        (1 - weight) * q[left] + weight * q[right],
        (1 - weight) * positions[left] + weight * positions[right],
        rotation,
    )


def write_pose(robot, sim, joint_pos, reference_pos, reference_quat):
    """Write a pose and obtain the actual USD FK without physics integration."""
    import torch

    root_pose = np.concatenate((reference_pos[0], reference_quat[0])).copy()
    root_pose[3:] /= np.linalg.norm(root_pose[3:])
    joints = torch.as_tensor(joint_pos[None], device=robot.device, dtype=torch.float32)
    robot.write_root_link_pose_to_sim(torch.as_tensor(root_pose[None], device=robot.device, dtype=torch.float32))
    robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
    sim.forward()
    pose = robot.data.body_link_pose_w[0].detach().cpu().numpy().astype(np.float64).copy()
    if not np.isfinite(pose).all():
        raise ValueError("USD FK returned NaN/Inf")
    return pose


class PoseMarkers:
    """Green reference spheres and magenta USD crosses, visible even at zero error."""

    def __init__(self, body_names: list[str], axes_bodies: list[str]):
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        missing = set(axes_bodies) - set(body_names)
        if missing:
            raise ValueError(f"Unknown axes body names: {sorted(missing)}")
        self.axis_ids = [body_names.index(name) for name in axes_bodies]
        self.length = 0.12
        green, magenta = (0.1, 1.0, 0.2), (1.0, 0.1, 0.8)
        prototypes = {"reference": sim_utils.SphereCfg(
            radius=0.012,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=green, emissive_color=green),
        )}
        for axis in range(3):
            size = [0.004] * 3
            size[axis] = 0.05
            prototypes[f"usd_{axis}"] = sim_utils.CuboidCfg(
                size=tuple(size),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=magenta, emissive_color=magenta),
            )
        self.points = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/World/Check/Points", markers=prototypes))
        prototypes = {}
        for group, colors in (
            ("reference", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
            ("usd", ((1.0, 0.55, 0.55), (0.55, 1.0, 0.55), (0.55, 0.55, 1.0))),
        ):
            for axis, color in enumerate(colors):
                size = [0.004 if group == "reference" else 0.002] * 3
                size[axis] = self.length
                prototypes[f"{group}_{axis}"] = sim_utils.CuboidCfg(
                    size=tuple(size),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, emissive_color=color),
                )
        self.axes = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/World/Check/Axes", markers=prototypes))

    def update(self, ref_pos, ref_quat, actual_pos, actual_quat):
        n = len(ref_pos)
        self.points.visualize(
            translations=np.concatenate((ref_pos, actual_pos, actual_pos, actual_pos)),
            marker_indices=[0] * n + [1] * n + [2] * n + [3] * n,
        )
        translations, orientations, indices = [], [], []
        for group, (positions, quats) in enumerate(((ref_pos, ref_quat), (actual_pos, actual_quat))):
            for body in self.axis_ids:
                for axis in range(3):
                    offset = np.eye(3)[axis] * (self.length / 2)
                    translations.append(positions[body] + rotate_vectors(quats[body], offset))
                    orientations.append(quats[body] / np.linalg.norm(quats[body]))
                    indices.append(group * 3 + axis)
        self.axes.visualize(
            translations=np.asarray(translations), orientations=np.asarray(orientations), marker_indices=indices
        )


def render_until(sim, app, deadline: float) -> None:
    while app.is_running() and time.perf_counter() < deadline:
        started = time.perf_counter()
        sim.render()
        time.sleep(max(0.0, min(deadline - time.perf_counter(), 1 / 60 - (time.perf_counter() - started))))


def play_motion(motion, robot, sim, app, args, markers, frames, joint_order, body_order, checked):
    """Render on a separate clock; presentation poses never enter error reports."""
    times = np.r_[0.0, np.cumsum(np.abs(np.diff(frames)) / motion.fps)]
    keys, repeat = display_keyframes(motion)
    if args.playback == "smooth" and args.mode == "frames":
        print(f"[INFO] Display-only interpolation: source={motion.fps:g} Hz, pose keys={motion.fps / repeat:g} Hz, "
              f"display cap={args.playback_fps:g} FPS, speed={args.playback_speed:g}x")
        print("[INFO] GUI intermediate poses are not checked source frames; CSV errors use the original samples.")
        source = tuple(motion.arrays[key][keys] for key in ("dof_positions", "body_positions", "body_rotations"))
    elif args.playback == "smooth":
        print("[INFO] Live loader playback: actual sample() outputs, including any interpolation artifacts.")
    else:
        print("[INFO] Sample playback: selected checked poses held without display interpolation.")
    started = time.perf_counter()
    tick = 0
    while app.is_running() and not sim.is_stopped():
        elapsed = min((time.perf_counter() - started) * args.playback_speed, times[-1])
        frame = float(np.interp(elapsed, times, frames))
        if args.playback == "samples" or len(frames) == 1:
            index = min(int(np.searchsorted(times, elapsed, side="right")) - 1, len(frames) - 1)
            q, ref_pos, ref_quat = (values[index] for values in checked)
        else:
            if args.mode == "loader":
                values = sampled_arrays(motion, np.asarray([frame]), "loader")
                q, ref_pos, ref_quat = (value[0] for value in values)
            else:
                q, ref_pos, ref_quat = interpolate_pose_arrays(keys, *source, frame)
            q, ref_pos, ref_quat = q[joint_order], ref_pos[body_order], ref_quat[body_order]
        pose = write_pose(robot, sim, q, ref_pos, ref_quat)
        markers.update(ref_pos, ref_quat, pose[:, :3], pose[:, 3:])
        sim.render()
        if elapsed >= times[-1]:
            break
        # Absolute deadlines avoid adding render/FK latency to every source frame.
        tick = max(tick + 1, int((time.perf_counter() - started) * args.playback_fps) + 1)
        time.sleep(max(0.0, started + tick / args.playback_fps - time.perf_counter()))
    render_until(sim, app, time.perf_counter() + args.hold_seconds)


def evaluate(motion, robot, sim, app, args, markers, output_dir, prefix):
    frames = (
        np.asarray(args.sample_times, dtype=np.float64) * motion.fps if args.sample_times is not None else
        sample_frames(motion.num_frames, args.start_frame, args.frame_stride, args.max_frames, args.mode, args.subframes)
    )
    if not len(frames):
        raise ValueError(f"{motion.path}: no sample times selected")
    q, reference_pos, reference_quat = sampled_arrays(motion, frames, args.mode)
    joint_order = name_order(motion.dof_names, robot.joint_names, "joint")
    body_order = name_order(motion.body_names, robot.body_names, "body")
    q = q[:, joint_order]
    reference_pos, reference_quat = reference_pos[:, body_order], reference_quat[:, body_order]
    root_name = robot.body_names[0]
    print(f"\n[INFO] Checking {motion.path}: {motion.num_frames} frames, {motion.fps:g} Hz")
    print(f"[INFO] Mode={args.mode}, selected={len(frames)} samples, root={root_name}")
    print(f"[INFO] Source={motion.source_format}; loader={type(motion.loader).__name__ if motion.loader else 'bypassed'}")
    print(f"[INFO] Joint mapping (USD -> motion): {dict(zip(robot.joint_names, joint_order))}")
    if markers is not None:
        center = reference_pos.mean(axis=(0, 1))
        distance = max(2.5, float(np.ptp(reference_pos[:, 0, :], axis=0).max()) * 1.2)
        sim.set_camera_view(center + [distance, -distance, distance * 0.7], center)
    limits = robot.data.joint_pos_limits[0].cpu().numpy()
    violations = (q < limits[:, 0] - 1e-5) | (q > limits[:, 1] + 1e-5)
    outside_limits = {
        name: int(violations[:, i].sum())
        for i, name in enumerate(robot.joint_names)
        if violations[:, i].any()
    }
    if outside_limits:
        print(f"[WARNING] Samples outside USD hard joint limits (not clipped): {outside_limits}")
    position_errors, rotation_errors = [], []
    detail_path = output_dir / f"{prefix}_frames.csv"
    with detail_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "sample_index", "source_frame", "time_s", "body", "position_error_mm", "rotation_error_deg",
            "npz_x_m", "npz_y_m", "npz_z_m", "usd_x_m", "usd_y_m", "usd_z_m",
            "npz_qw", "npz_qx", "npz_qy", "npz_qz", "usd_qw", "usd_qx", "usd_qy", "usd_qz",
        ])
        for index, frame in enumerate(frames):
            if not app.is_running() or sim.is_stopped():
                break
            # No sim.step(), env.step(), PD tracking, lift, or joint-angle clipping.
            pose = write_pose(robot, sim, q[index], reference_pos[index], reference_quat[index])
            p_error = np.linalg.norm(pose[:, :3] - reference_pos[index], axis=-1) * 1000
            r_error = quaternion_error_deg(reference_quat[index], pose[:, 3:])
            position_errors.append(p_error)
            rotation_errors.append(r_error)
            for body_id, body in enumerate(robot.body_names):
                writer.writerow([
                    index, float(frame), float(frame / motion.fps), body, float(p_error[body_id]),
                    float(r_error[body_id]), *reference_pos[index, body_id], *pose[body_id, :3],
                    *reference_quat[index, body_id], *pose[body_id, 3:],
                ])
            if markers is not None and index % 32 == 0:
                markers.update(reference_pos[index], reference_quat[index], pose[:, :3], pose[:, 3:])
                sim.render()
    if not position_errors:
        raise RuntimeError("No poses were evaluated; check that the application is running")
    p_errors, r_errors = np.asarray(position_errors), np.asarray(rotation_errors)
    summaries = []
    print(
        f"{'body':20} {'pos mean/mm':>12} {'pos P95/mm':>12} {'pos max/mm':>12}"
        f" {'rot mean/deg':>13} {'rot max/deg':>12}"
    )
    for body_id, body in enumerate(robot.body_names):
        record = {"body": body}
        for label, errors in (("position_mm", p_errors[:, body_id]), ("rotation_deg", r_errors[:, body_id])):
            record.update({
                f"{label}_mean": float(errors.mean()),
                f"{label}_p95": float(np.percentile(errors, 95)),
                f"{label}_max": float(errors.max()),
            })
        summaries.append(record)
        print(
            f"{body:20} {record['position_mm_mean']:12.3f} {record['position_mm_p95']:12.3f}"
            f" {record['position_mm_max']:12.3f} {record['rotation_deg_mean']:13.3f}"
            f" {record['rotation_deg_max']:12.3f}"
        )
    summary_path = output_dir / f"{prefix}_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    complete = len(position_errors) == len(frames)
    status = 'Complete' if complete else 'PARTIAL'
    print(f"[INFO] {status}: {len(position_errors)}/{len(frames)} samples; {summary_path}")
    if markers is not None and complete:
        play_motion(motion, robot, sim, app, args, markers, frames, joint_order, body_order,
                    (q, reference_pos, reference_quat))
    _, repeat = display_keyframes(motion)
    return {
        "file": str(motion.path), "fps": motion.fps, "mode": args.mode,
        "source_format": motion.source_format,
        "loader_class": type(motion.loader).__name__ if motion.loader is not None else None,
        "loader_options": motion.loader_options,
        "display": {
            "enabled": markers is not None, "playback": args.playback,
            "fps_cap": args.playback_fps, "speed": args.playback_speed,
            "uniform_pose_repeat": repeat, "pose_key_fps": motion.fps / repeat,
            "intermediate_display_poses_in_report": False,
        },
        "checks": {"body_pose": True, "joint_limits": True, "velocity": False, "dynamics": False},
        "selected_samples": len(frames), "evaluated_samples": len(position_errors), "complete": complete,
        "joint_mapping_usd_to_npz": dict(zip(robot.joint_names, joint_order)),
        "body_mapping_usd_to_npz": dict(zip(robot.body_names, body_order)),
        "hard_limit_violation_counts": outside_limits, "body_errors": summaries,
        "frames_csv": str(detail_path), "summary_csv": str(summary_path),
    }


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", type=Path, nargs="+", default=[MOTIONS_DIR / "humanoid_walk.npz"],
                        help="NPZs or supported MimicKit PKLs; default: official humanoid_walk.npz only.")
    parser.add_argument("--mode", choices=("frames", "loader"), default="frames")
    parser.add_argument("--fixed-neck", action="store_true", help="PKL only: fix neck x/y/z to zero throughout the clip.")
    parser.add_argument("--reference-npz", type=Path, help="PKL target-skeleton reference (default: official humanoid_walk.npz).")
    parser.add_argument("--fps", type=float, help="PKL output FPS; omitted preserves source rate.")
    parser.add_argument("--sample-times", type=float, nargs="+",
                        help="Explicit sample times in seconds, including negative/beyond-end times; loader mode only.")
    parser.add_argument("--subframes", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75],
                        help="Within-frame offsets in [0, 1), used only in loader mode.")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument(
        "--max-frames", type=int, default=0, help="Limit source anchor frames; 0 checks the whole clip."
    )
    parser.add_argument("--output-dir", type=Path, help="Default: motions/logs/motion_usd_check/<unique timestamp> in this task.")
    parser.add_argument("--playback", choices=("smooth", "samples"), default="smooth",
                        help="GUI only: continuous source interpolation, or hold exact checked samples.")
    parser.add_argument("--playback-fps", type=float, default=60.0,
                        help="GUI refresh rate cap, independent of the motion FPS (default: 60).")
    parser.add_argument(
        "--playback-speed", type=float, default=0.25, help="GUI playback speed; ignored in headless mode."
    )
    parser.add_argument("--hold-seconds", type=float, default=3.0, help="GUI hold on the last pose of each clip.")
    parser.add_argument(
        "--robot-opacity", type=float, default=0.35, help="Display material opacity; does not change FK."
    )
    parser.add_argument("--axes-bodies", nargs="+", default=["torso", "right_foot", "left_foot"])
    return parser


def main() -> None:
    from isaaclab.app import AppLauncher

    parser = make_parser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.start_frame < 0 or args.frame_stride < 1 or args.max_frames < 0:
        parser.error("start-frame/max-frames must be nonnegative; frame-stride must be positive")
    if (
        not np.isfinite(args.playback_speed) or args.playback_speed <= 0
        or not np.isfinite(args.playback_fps) or args.playback_fps < 1
        or not np.isfinite(args.hold_seconds) or args.hold_seconds < 0
    ):
        parser.error("playback-speed must be finite and positive; playback-fps must be >= 1; "
                     "hold-seconds must be finite and nonnegative")
    if not 0 < args.robot_opacity <= 1 or any(not np.isfinite(t) or not 0 <= t < 1 for t in args.subframes):
        parser.error("robot-opacity must be in (0, 1]; subframes must be finite and in [0, 1)")
    if args.sample_times is not None and (args.mode != "loader" or not np.isfinite(args.sample_times).all()):
        parser.error("sample-times must be finite and requires --mode loader")
    motions = [
        load_motion(path, fixed_neck=args.fixed_neck, reference_npz=args.reference_npz, fps=args.fps)
        for path in args.file
    ]
    if args.fps is not None and any(m.source_format == "npz" for m in motions):
        print("[WARNING] --fps applies only to PKL conversion; NPZ keeps its stored FPS. "
              "Use --playback-fps for GUI refresh or --playback-speed for motion speed.")
    for motion in motions:
        if args.sample_times is None and args.start_frame >= motion.num_frames:
            parser.error(f"start-frame is outside {motion.path.name}")
    launcher = AppLauncher(args)
    app = launcher.app
    try:
        import torch

        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation

        # Use the actual task config. Do not substitute the exo_amp asset.
        from isaaclab_exo_rl.tasks.direct.humanoid_amp.humanoid_amp_env_cfg import HumanoidAmpWalkEnvCfg

        env_cfg = HumanoidAmpWalkEnvCfg()
        # One FK-only articulation does not need the 4096-env GPU contact buffers.
        sim_cfg = sim_utils.SimulationCfg(dt=env_cfg.sim.dt, device=args.device)
        sim = sim_utils.SimulationContext(sim_cfg)
        robot_cfg = env_cfg.robot.copy().replace(prim_path="/World/Robot")
        if not args.headless:
            robot_cfg.spawn.visual_material = sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.6, 0.6, 0.6), opacity=args.robot_opacity
            )
            light = sim_utils.DomeLightCfg(intensity=2500.0)
            light.func("/World/Light", light)
            ground = sim_utils.CuboidCfg(
                size=(100.0, 100.0, 0.02),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.15, 0.15)),
            )
            ground.func("/World/VisualGround", ground, translation=(0.0, 0.0, -0.01))
        robot = Articulation(robot_cfg)
        sim.reset()
        sim.forward()
        if robot.is_fixed_base:
            raise ValueError("Expected the same floating-base humanoid USD used by humanoid_amp")
        root_link_path = robot.root_physx_view.link_paths[0][0]
        print(f"[INFO] USD: {robot_cfg.spawn.usd_path}")
        print(f"[INFO] Actual root: {robot.body_names[0]} ({root_link_path})")
        print(f"[INFO] USD joints: {robot.joint_names}\n[INFO] USD bodies: {robot.body_names}")
        if not torch.allclose(robot.data.root_link_pose_w, robot.data.body_link_pose_w[:, 0], atol=1e-5):
            raise RuntimeError("Body index 0 is not the root link pose; inspect this USD before comparing")
        markers = None if args.headless else PoseMarkers(robot.body_names, args.axes_bodies)
        output_dir = args.output_dir or MOTIONS_DIR / "logs/motion_usd_check" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Reports: {output_dir}")
        print("[INFO] Pure FK: no physics steps, IK, policy, reset lift, or velocity/contact/slip validation.")
        print("[INFO] Root pose is prescribed, so its small error alone does not validate the other links.")
        if args.mode == "loader":
            print("[INFO] Loader mode includes interpolation effects; compare original integer frames first.")
        else:
            print("[INFO] Integer-frame mode uses raw arrays (PKL conversion only); it bypasses sample().")
        if markers is not None:
            print("[INFO] Green spheres=motion; magenta crosses=USD (both visible when aligned). "
                  "RGB axes=motion; pastel RGB axes=USD.")
        results = []
        for index, motion in enumerate(motions):
            if not app.is_running() or sim.is_stopped():
                break
            prefix = f"{index:02d}_{motion.path.stem}_{args.mode}"
            results.append(evaluate(motion, robot, sim, app, args, markers, output_dir, prefix))
            metadata = {
                "usd_path": str(robot_cfg.spawn.usd_path), "root_body": robot.body_names[0],
                "root_link_path": root_link_path, "physics_steps_during_checks": 0,
                "requested_files": [str(m.path) for m in motions],
                "all_complete": len(results) == len(motions) and all(result["complete"] for result in results),
                "results": results,
            }
            with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
                json.dump(metadata, stream, ensure_ascii=False, indent=2, allow_nan=False)
        if len(results) < len(motions) or not all(result["complete"] for result in results):
            print("[WARNING] Check interrupted; inspect all_complete and evaluated_samples in summary.json.")
    finally:
        app.close()


if __name__ == "__main__":
    main()
