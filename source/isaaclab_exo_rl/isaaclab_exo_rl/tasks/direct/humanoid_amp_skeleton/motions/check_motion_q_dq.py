# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Check Humanoid28 q/dq conventions using the task's actual USD and PhysX.

Unlike check_motion_usd.py, this script really steps physics. It runs isolated
signed-axis probes at zero and mixed-axis poses, then tests selected NPZ/PKL
states. No task, policy, AMP buffer, or training configuration is modified.
See ../tests/README.md for commands and interpretation.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

# Load the sibling directly: importing the task package before AppLauncher
# would register Isaac tasks and import simulation modules too early.
_spec = importlib.util.spec_from_file_location(
    "humanoid_amp_q_dq_usd_check", Path(__file__).with_name("check_motion_usd.py")
)
_usd_check = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _usd_check
_spec.loader.exec_module(_usd_check)
ARRAY_DIMS, TASK_DIR, MOTIONS_DIR = _usd_check.ARRAY_DIMS, _usd_check.TASK_DIR, _usd_check.MOTIONS_DIR
load_motion, loader_class, name_order = _usd_check.load_motion, _usd_check.loader_class, _usd_check.name_order
quaternion_error_deg = _usd_check.quaternion_error_deg
rotate_vectors, validate_arrays = _usd_check.rotate_vectors, _usd_check.validate_arrays


def multiply(a, b):
    """Hamilton product, wxyz; supports NumPy broadcasting."""
    aw, bw = a[..., :1], b[..., :1]
    av, bv = a[..., 1:], b[..., 1:]
    return np.concatenate((aw * bw - np.sum(av * bv, axis=-1, keepdims=True),
                           aw * bv + bw * av + np.cross(av, bv)), axis=-1)


def inverse(q):
    return q * np.asarray([1.0, -1.0, -1.0, -1.0]) / np.sum(q * q, axis=-1, keepdims=True)


def exp(vector):
    angle = np.linalg.norm(vector, axis=-1, keepdims=True)
    return np.concatenate((np.cos(angle / 2), vector * (0.5 * np.sinc(angle / (2 * np.pi)))), axis=-1)


def log(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., :1] < 0, -q, q)
    norm = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    angle = 2 * np.arctan2(norm, q[..., :1])
    scale = np.divide(angle, norm, out=np.full_like(norm, 2.0), where=norm > 1e-12)
    return q[..., 1:] * scale


def local_rate(before, after, dt):
    """Body/right-trivialized angular velocity from actual orientations."""
    return log(multiply(inverse(before), after)) / dt


def vector_metrics(expected, measured):
    expected_norm, measured_norm = np.linalg.norm(expected), np.linalg.norm(measured)
    angle = None
    if expected_norm > 1e-8 and measured_norm > 1e-8:
        angle = float(np.rad2deg(np.arccos(np.clip(np.dot(expected, measured) /
                                                   (expected_norm * measured_norm), -1, 1))))
    return {"error_rad_s": float(np.linalg.norm(measured - expected)),
            "direction_error_deg": angle,
            "magnitude_ratio": float(measured_norm / expected_norm) if expected_norm > 1e-8 else None}


@dataclass
class Joint:
    name: str
    path: str
    body0: int
    body1: int
    local0: np.ndarray
    local1: np.ndarray
    indices: list[int]
    axis: int | None = None

    def vector(self, channels):
        if self.axis is None:
            return np.asarray(channels)[self.indices]
        vector = np.zeros(3)
        vector[self.axis] = channels[self.indices[0]]
        return vector

    def frames(self, pose):
        return (multiply(pose[self.body0, 3:], self.local0),
                multiply(pose[self.body1, 3:], self.local1))

    def relative(self, pose):
        q0, q1 = self.frames(pose)
        return multiply(inverse(q0), q1)


def discover_joints(robot, stage):
    """Use authored body0/body1 frames, never infer parentage from body order."""
    from pxr import Sdf, UsdPhysics

    paths = {str(path): i for i, path in enumerate(robot.root_physx_view.link_paths[0])}
    grouped = {}
    for index, path in enumerate(robot.root_physx_view.dof_paths[0]):
        original = path
        path = Sdf.Path(str(path)).GetPrimPath()
        while path != Sdf.Path.absoluteRootPath and not UsdPhysics.Joint.Get(stage, path):
            path = path.GetParentPath()
        if path == Sdf.Path.absoluteRootPath:
            raise ValueError(f"Cannot resolve runtime DOF path to a USD joint: {original}")
        path = str(path)
        grouped.setdefault(path, []).append(index)
    joints = []
    for path, indices in grouped.items():
        joint = UsdPhysics.Joint.Get(stage, path)
        if not joint:
            raise ValueError(f"Runtime DOF does not resolve to a USD joint: {path}")
        targets = [joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()]
        if any(len(target) != 1 or str(target[0]) not in paths for target in targets):
            raise ValueError(f"Expected two articulation links for joint {path}: {targets}")
        rotations = []
        for attr in (joint.GetLocalRot0Attr(), joint.GetLocalRot1Attr()):
            quat = attr.Get()
            rotations.append(np.asarray([quat.GetReal(), *quat.GetImaginary()], dtype=np.float64))
        axis = None
        if len(indices) == 3:
            prefix = robot.joint_names[indices[0]].rsplit("_", 1)[0]
            by_name = {robot.joint_names[i]: i for i in indices}
            wanted = [f"{prefix}_{a}" for a in "xyz"]
            if set(by_name) != set(wanted):
                raise ValueError(f"Unsupported spherical channels at {path}: {list(by_name)}")
            indices = [by_name[name] for name in wanted]
        elif len(indices) == 1:
            prefix = robot.joint_names[indices[0]]
            if joint.GetPrim().IsA(UsdPhysics.RevoluteJoint):
                axis = "XYZ".index(UsdPhysics.RevoluteJoint(joint.GetPrim()).GetAxisAttr().Get())
            else:
                # Humanoid28 knees/elbows are D6 joints with two angular axes
                # locked, rather than UsdPhysics.RevoluteJoint prims.
                active = []
                for i, letter in enumerate("XYZ"):
                    limit = UsdPhysics.LimitAPI.Get(joint.GetPrim(), f"rot{letter}")
                    low, high = limit.GetLowAttr().Get(), limit.GetHighAttr().Get()
                    # USD D6 encodes a locked axis with low > high.
                    if low is not None and high is not None and low < high:
                        active.append(i)
                if len(active) != 1:
                    raise ValueError(f"Cannot identify unique hinge axis at {path}: {active}")
                axis = active[0]
        else:
            raise ValueError(f"Expected Humanoid28 3-DOF or revolute joint at {path}; got {indices}")
        joints.append(Joint(prefix, path, paths[str(targets[0][0])], paths[str(targets[1][0])],
                            *rotations, indices, axis))
    return joints


def measured_rates(joint, before, after, body_velocity, dt):
    """Finite rotation is primary evidence; PhysX body velocity is a second check."""
    rel0, rel1 = joint.relative(before), joint.relative(after)
    measured = local_rate(rel0, rel1, dt)
    _, child1 = joint.frames(after)
    world_relative = body_velocity[joint.body1, 3:] - body_velocity[joint.body0, 3:]
    end_rate = rotate_vectors(inverse(child1), world_relative)
    return measured, end_rate


def convention_errors(joint, q, dq, pose, measured):
    """Candidate errors are hints, not automatic conversion recommendations."""
    expected = joint.vector(dq)
    rel = joint.relative(pose)
    _, child = joint.frames(pose)
    epsilon = 1e-6
    coordinate_rate = local_rate(exp(joint.vector(q)), exp(joint.vector(q) + epsilon * expected), epsilon)
    alternatives = {
        "child_local": expected,
        "parent_local": rotate_vectors(inverse(rel), expected),
        "world": rotate_vectors(inverse(child), expected),
        "rotvec_coordinate_derivative": coordinate_rate,
        "opposite_child_local": -expected,
    }
    return {f"candidate_{label}_error_rad_s": float(np.linalg.norm(measured - vector))
            for label, vector in alternatives.items()}


class Probe:
    def __init__(self, robot, sim, app):
        from omni.physx import get_physx_simulation_interface

        self.robot, self.sim, self.app = robot, sim, app
        self.steps = 0
        self.physics = get_physx_simulation_interface()
        self.time = sim.current_time

    def write(self, q, dq, root_pose, root_velocity=None):
        import torch

        if not self.app.is_running() or self.sim.is_stopped():
            raise KeyboardInterrupt("Simulation window closed")
        def tensor(value):
            return torch.as_tensor(value, dtype=torch.float32, device=self.robot.device)[None]

        self.robot.reset()
        self.robot.write_root_link_pose_to_sim(tensor(root_pose))
        self.robot.write_joint_state_to_sim(tensor(q), tensor(dq))
        self.robot.write_root_link_velocity_to_sim(tensor(np.zeros(6) if root_velocity is None else root_velocity))
        self.robot.set_joint_position_target(tensor(q))
        self.robot.set_joint_velocity_target(tensor(np.zeros_like(q)))
        self.robot.set_joint_effort_target(tensor(np.zeros_like(q)))
        self.robot.write_data_to_sim()
        self.sim.forward()  # FK only. The following step() is the actual velocity test.
        return self.robot.data.body_link_pose_w[0].detach().cpu().numpy().astype(np.float64).copy()

    def step(self, dt):
        # Same native simulate/fetch pair used by SimulationContext.step(False).
        # Pass the requested h directly: changing USD/timeline dt while tensor
        # views are live can invalidate/block readback in Isaac Sim 4.5. This
        # also avoids its integer-Hz rounding for arbitrary requested steps.
        self.physics.simulate(dt, self.time)
        self.physics.fetch_results()
        self.time += dt
        self.steps += 1
        self.robot.update(dt)
        pose = self.robot.data.body_link_pose_w[0].detach().cpu().numpy().astype(np.float64).copy()
        # This is an actual PhysX query, not the joint_vel buffer written above.
        velocity = self.robot.root_physx_view.get_link_velocities()[0].detach().cpu().numpy().astype(np.float64).copy()
        if not np.isfinite(pose).all() or not np.isfinite(velocity).all():
            raise RuntimeError("Nonfinite state after PhysX step")
        return pose, velocity


def dump_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def vector_columns(prefix, value):
    return {f"{prefix}_{axis}": float(component) for axis, component in zip("xyz", value)}


def status(error, expected, args, *, drift=0):
    if drift > args.velocity_atol:
        return "INCONCLUSIVE"
    return "PASS" if error <= args.velocity_atol + args.velocity_rtol * np.linalg.norm(expected) else "FAIL"


def axis_checks(probe, joints, args, output_dir, tables):
    selected = [joint for joint in joints if args.all_joints or args.joints is None or joint.name in args.joints]
    missing = set(args.joints or []) - {joint.name for joint in joints}
    if not args.all_joints and missing:
        raise ValueError(f"Unknown probe joints {sorted(missing)}; available: {[j.name for j in joints]}")
    q_rows, rows, controls = tables["q_axes"], tables["dq_axes"], tables["zero_controls"]
    for pose_name in ("zero", "mixed"):
        q = np.zeros(len(probe.robot.joint_names))
        if pose_name == "mixed":
            for joint in joints:
                q[joint.indices] = [0.19, -0.31, 0.23] if joint.axis is None else 0.6
        limits = probe.robot.data.joint_pos_limits[0].detach().cpu().numpy()
        limit_risk = bool(args.keep_limits and np.any((q <= limits[:, 0] + 0.02) | (q >= limits[:, 1] - 0.02)))
        for yaw in args.root_yaws:
            root = np.r_[0.0, 0.0, 3.0, exp(np.asarray([0.0, 0.0, np.deg2rad(yaw)]))]
            for dt in (args.dt, args.dt / 2):
                before = probe.write(q, np.zeros_like(q), root)
                after, velocity = probe.step(dt)
                drift = max(np.linalg.norm(local_rate(j.relative(before), j.relative(after), dt)) for j in joints)
                controls.append({"pose": pose_name, "root_yaw_deg": yaw, "dt_s": dt,
                                 "max_relative_drift_rad_s": float(drift),
                                 "status": "PASS" if drift <= args.velocity_atol else "INCONCLUSIVE"})
                for joint in selected:
                    for channel in joint.indices:
                        for sign in (-1, 1):
                            dq = np.zeros_like(q)
                            dq[channel] = sign * args.probe_speed
                            before = probe.write(q, dq, root)
                            expected_quat = exp(joint.vector(q))
                            q_error = float(quaternion_error_deg(expected_quat, joint.relative(before)))
                            after, velocity = probe.step(dt)
                            measured, end_rate = measured_rates(joint, before, after, velocity, dt)
                            expected = joint.vector(dq)
                            metrics = vector_metrics(expected, measured)
                            common = {"pose": pose_name, "root_yaw_deg": yaw, "dt_s": dt,
                                      "joint": joint.name, "channel": probe.robot.joint_names[channel], "sign": sign}
                            q_rows.append({**common, "rotation_error_deg": q_error,
                                           "status": "PASS" if q_error <= args.rotation_tol else "FAIL"})
                            rows.append({**common, **vector_columns("injected_rad_s", expected),
                                         **vector_columns("measured_rad_s", measured),
                                         **vector_columns("physx_end_rad_s", end_rate), **metrics,
                                         "zero_drift_rad_s": float(drift),
                                         "pose_near_or_outside_kept_limits": limit_risk,
                                         **convention_errors(joint, q, dq, before, measured),
                                         "status": "INCONCLUSIVE" if limit_risk else
                                         status(metrics["error_rad_s"], expected, args, drift=drift)})
            print(f"[INFO] Axis probes complete: pose={pose_name}, root yaw={yaw:g} deg")
    for key in ("q_axes", "dq_axes", "zero_controls"):
        dump_csv(output_dir / f"{key}.csv", tables[key])


def motion_samples(motion, args):
    if args.sample_times is not None:
        times = np.asarray(args.sample_times)
    else:
        # Avoid endpoints and seams; fractional loader samples lie inside intervals.
        frames = np.unique(np.linspace(1, motion.num_frames - 2, args.samples).astype(int))
        times = (frames + (0.37 if args.mode == "loader" else 0.0)) / motion.fps
    duration = (motion.num_frames - 1) / motion.fps
    if np.any(times <= 0) or np.any(times >= duration):
        raise ValueError(f"Choose sample times strictly inside (0, {duration:g}) for {motion.path.name}")
    if args.mode == "frames":
        coordinates = times * motion.fps
        if not np.allclose(coordinates, np.rint(coordinates), atol=1e-6, rtol=0):
            raise ValueError("Frame mode requires integer-frame sample times; use --mode loader for fractional times")
        return times, {key: value[np.rint(coordinates).astype(int)] for key, value in motion.arrays.items()}
    if motion.loader is None:
        motion.loader = loader_class(motion.source_format)(str(motion.path), device="cpu")
    values = motion.loader.sample(len(times), times=times)
    arrays = {key: value.detach().cpu().numpy().astype(np.float64) for key, value in zip(ARRAY_DIMS, values)}
    validate_arrays(motion.path, motion.dof_names, motion.body_names, arrays, len(times))
    return times, arrays


def motion_checks(motion, probe, joints, args, output_dir, index, limits):
    times, arrays = motion_samples(motion, args)
    joint_order = name_order(motion.dof_names, probe.robot.joint_names, "joint")
    body_order = name_order(motion.body_names, probe.robot.body_names, "body")
    q, dq = (arrays[key][:, joint_order] for key in ("dof_positions", "dof_velocities"))
    ref_pos, ref_rot, ref_v, ref_w = (arrays[key][:, body_order] for key in (
        "body_positions", "body_rotations", "body_linear_velocities", "body_angular_velocities"))
    com_offsets = probe.robot.data.body_com_pos_b[0].detach().cpu().numpy().astype(np.float64)
    q_rows, dq_rows, body_rows = [], [], []
    for sample, time in enumerate(times):
        root = np.r_[ref_pos[sample, 0] + [0, 0, 3], ref_rot[sample, 0]]
        # Standalone PKL loader returns LINK linear velocities. NPZ convention is
        # user-selectable because its schema alone cannot identify LINK vs COM.
        linear_frame = "link" if motion.source_format == "pkl" else args.npz_linear_frame
        link_v = ref_v[sample].copy()
        if linear_frame == "com":
            link_v -= np.cross(ref_w[sample], rotate_vectors(ref_rot[sample], com_offsets))
        root_velocity = np.r_[link_v[0], ref_w[sample, 0]]
        near_limit = bool(np.any((q[sample] < limits[:, 0] + 0.02) | (q[sample] > limits[:, 1] - 0.02)))
        for dt in (args.dt, args.dt / 2):
            before = probe.write(q[sample], dq[sample], root, root_velocity)
            p_error = np.linalg.norm(before[:, :3] - (ref_pos[sample] + [0, 0, 3]), axis=-1) * 1000
            r_error = quaternion_error_deg(ref_rot[sample], before[:, 3:])
            after, velocity = probe.step(dt)
            # Separate reference body velocities from the direct q/dq contract.
            # Official NPZ body velocities are filtered and need not equal the
            # derivative implied by its joint velocities, even with correct dq.
            fd_v = (after[:, :3] - before[:, :3]) / dt
            fd_w = log(multiply(after[:, 3:], inverse(before[:, 3:]))) / dt
            actual_link_v = velocity[:, :3] - np.cross(velocity[:, 3:], rotate_vectors(after[:, 3:], com_offsets))
            for body, name in enumerate(probe.robot.body_names):
                common = {"sample": sample, "time_s": float(time), "dt_s": dt, "body": name}
                q_rows.append({**common, "position_error_mm": float(p_error[body]),
                               "rotation_error_deg": float(r_error[body]),
                               "status": "PASS" if p_error[body] <= args.position_tol and
                               r_error[body] <= args.rotation_tol else "FAIL"})
                body_rows.append({**common, "comparison": "informational_reference_velocity",
                                  "linear_velocity_frame": linear_frame,
                                  "fd_link_linear_error_m_s": float(np.linalg.norm(fd_v[body] - link_v[body])),
                                  "fd_world_angular_error_rad_s": float(np.linalg.norm(fd_w[body] - ref_w[sample, body])),
                                  "physx_end_link_linear_error_m_s": float(np.linalg.norm(actual_link_v[body] - link_v[body])),
                                  "physx_end_world_angular_error_rad_s": float(np.linalg.norm(velocity[body, 3:] - ref_w[sample, body]))})
            for joint in joints:
                expected = joint.vector(dq[sample])
                measured, end_rate = measured_rates(joint, before, after, velocity, dt)
                metrics = vector_metrics(expected, measured)
                dq_rows.append({"sample": sample, "time_s": float(time), "dt_s": dt, "joint": joint.name,
                                "source_pose_near_original_limit": near_limit,
                                **vector_columns("reference_rad_s", expected),
                                **vector_columns("measured_rad_s", measured),
                                **vector_columns("physx_end_rad_s", end_rate), **metrics,
                                **convention_errors(joint, q[sample], dq[sample], before, measured),
                                "status": "INCONCLUSIVE" if args.keep_limits and near_limit else
                                status(metrics["error_rad_s"], expected, args)})
    prefix = f"{index:02d}_{motion.path.stem}_{args.mode}"
    for label, rows in (("q", q_rows), ("dq", dq_rows), ("body_velocity", body_rows)):
        dump_csv(output_dir / f"{prefix}_{label}.csv", rows)
    return {"file": str(motion.path), "mode": args.mode, "sample_times_s": times.tolist(),
            "loader_options": motion.loader_options, "q": counts(q_rows), "dq": counts(dq_rows),
            "max_position_error_mm": max(row["position_error_mm"] for row in q_rows),
            "max_rotation_error_deg": max(row["rotation_error_deg"] for row in q_rows),
            "max_joint_velocity_error_rad_s": max(row["error_rad_s"] for row in dq_rows),
            "reports_prefix": prefix, "body_velocity_comparison_is_informational": True}


def counts(rows):
    return {label: sum(row["status"] == label for row in rows) for label in ("PASS", "FAIL", "INCONCLUSIVE")}


def joint_summary(rows):
    """Summarize mixed poses at the finer step, where conventions are distinguishable."""
    summaries = []
    if not rows:
        return summaries
    finest = min(row["dt_s"] for row in rows)
    for name in dict.fromkeys(row["joint"] for row in rows):
        selected = [row for row in rows if row["joint"] == name and row["pose"] == "mixed" and row["dt_s"] == finest]
        if not selected:
            continue
        candidates = {key: float(np.mean([row[key] for row in selected]))
                      for key in selected[0] if key.startswith("candidate_")}
        best = min(candidates, key=candidates.get)
        primary = candidates["candidate_child_local_error_rad_s"]
        summaries.append({"joint": name, "dt_s": finest, **counts(selected),
                          "mean_child_local_error_rad_s": primary,
                          "best_candidate": best.removeprefix("candidate_").removesuffix("_error_rad_s"),
                          "best_candidate_mean_error_rad_s": candidates[best],
                          "alternative_convention_hint": bool(any(row["status"] == "FAIL" for row in selected)
                                                              and candidates[best] < primary * 0.5)})
    return summaries


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", type=Path, nargs="+", default=[MOTIONS_DIR / "humanoid_walk.npz"])
    parser.add_argument("--fixed-neck", action="store_true", help="PKL: use zero neck reference for NaN-neck clips.")
    parser.add_argument("--reference-npz", type=Path)
    parser.add_argument("--mode", choices=("frames", "loader"), default="frames",
                        help="frames: test stored states; loader: test actual sample() at fractional times.")
    parser.add_argument("--samples", type=int, default=8, help="Interior motion samples per file (default: 8).")
    parser.add_argument("--sample-times", type=float, nargs="+")
    parser.add_argument("--joints", nargs="+", help="Signed-axis probe groups; omitted tests all joints.")
    parser.add_argument("--all-joints", action="store_true", help="Run signed-axis probes on all DOFs.")
    parser.add_argument("--root-yaws", type=float, nargs="+", default=[0.0, 90.0], help="Probe root headings, degrees.")
    parser.add_argument("--probe-speed", type=float, default=1.0, help="Signed-axis injection magnitude, rad/s.")
    parser.add_argument("--dt", type=float, default=0.001, help="Test one step at dt and dt/2 (default: 1 ms).")
    parser.add_argument("--keep-limits", action="store_true", help="Keep original hard limits; may cause limit impulses.")
    parser.add_argument("--npz-linear-frame", choices=("link", "com"), default="link",
                        help="NPZ stored linear velocity convention; affects body velocity comparison and root injection.")
    parser.add_argument("--rotation-tol", type=float, default=0.1, help="q orientation tolerance, degrees.")
    parser.add_argument("--position-tol", type=float, default=1.0, help="q position tolerance, mm.")
    parser.add_argument("--velocity-atol", type=float, default=0.03, help="dq absolute vector tolerance, rad/s.")
    parser.add_argument("--velocity-rtol", type=float, default=0.05, help="dq relative vector tolerance.")
    parser.add_argument("--output-dir", type=Path, help="Default: motions/logs/motion_q_dq_check/<unique timestamp> in this task.")
    return parser


def main():
    from isaaclab.app import AppLauncher

    parser = make_parser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    for name in ("dt", "probe_speed", "rotation_tol", "position_tol", "velocity_atol", "velocity_rtol"):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"{name.replace('_', '-')} must be finite and positive")
    if args.dt > 1:
        parser.error("dt must be at most 1 second")
    if args.samples < 1 or not np.isfinite(args.root_yaws).all():
        parser.error("samples must be positive and root-yaws finite")
    if args.sample_times is not None and not np.isfinite(args.sample_times).all():
        parser.error("sample-times must be finite")
    motions = [load_motion(path, fixed_neck=args.fixed_neck, reference_npz=args.reference_npz) for path in args.file]
    if any(motion.num_frames < 3 for motion in motions):
        parser.error("Need at least three frames for interior motion tests")
    output_dir = (args.output_dir or MOTIONS_DIR / "logs/motion_q_dq_check" /
                  datetime.now().strftime("%Y%m%d_%H%M%S_%f")).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"all_complete": False, "results": [], "output_dir": str(output_dir)}
    tables = {key: [] for key in ("q_axes", "dq_axes", "zero_controls")}
    app = AppLauncher(args).app
    probe = sim = None
    try:
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation
        from isaaclab_exo_rl.tasks.direct.humanoid_amp.humanoid_amp_env_cfg import HumanoidAmpWalkEnvCfg

        env_cfg = HumanoidAmpWalkEnvCfg()
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=args.dt, device=args.device))
        cfg = env_cfg.robot.copy().replace(prim_path="/World/Robot")
        cfg.spawn.rigid_props.disable_gravity = True
        cfg.spawn.rigid_props.linear_damping = 0.0
        cfg.spawn.rigid_props.angular_damping = 0.0
        cfg.spawn.rigid_props.enable_gyroscopic_forces = False
        cfg.spawn.rigid_props.sleep_threshold = 0.0
        # Instanceable collision shapes cannot be edited by spawn's recursive
        # collision override. No ground/other collider is created, and disabling
        # articulation self-collisions below removes the remaining contacts.
        cfg.spawn.collision_props = None
        cfg.spawn.articulation_props.enabled_self_collisions = False
        cfg.spawn.articulation_props.sleep_threshold = 0.0
        cfg.spawn.articulation_props.stabilization_threshold = 0.0
        for actuator in cfg.actuators.values():
            actuator.stiffness, actuator.damping, actuator.friction = 0.0, 0.0, 0.0
        robot = Articulation(cfg)
        sim.reset()
        sim.forward()
        # Initialize native readback tensors before parameter edits/state resets.
        robot.root_physx_view.get_root_transforms()
        robot.root_physx_view.get_dof_velocities()
        robot.root_physx_view.get_link_transforms()
        robot.root_physx_view.get_link_velocities()
        if robot.is_fixed_base:
            raise ValueError("Expected the floating-base Humanoid28 used by the current task")
        robot.write_joint_stiffness_to_sim(0.0)
        robot.write_joint_damping_to_sim(0.0)
        robot.write_joint_friction_coefficient_to_sim(0.0)
        limits = robot.data.joint_pos_limits[0].detach().cpu().numpy().astype(np.float64).copy()
        if not args.keep_limits:
            # Diagnostic robot only: prevent near-limit corrections masquerading
            # as coordinate errors. Training USD/configuration is never edited.
            relaxed = torch.empty_like(robot.data.joint_pos_limits)
            # PhysX spherical limits must remain strictly inside [-pi, pi].
            relaxed[..., 0], relaxed[..., 1] = -np.pi + 0.001, np.pi - 0.001
            robot.write_joint_position_limit_to_sim(relaxed)
        sim.render()  # Flush setup changes before the first prescribed state.
        joints = discover_joints(robot, sim.stage)
        probe = Probe(robot, sim, app)
        report.update({"usd_path": str(cfg.spawn.usd_path), "root_body": robot.body_names[0],
                       "joint_names": robot.joint_names, "body_names": robot.body_names,
                       "settings": {"gravity": False, "contacts": False, "drives": False,
                                    "dt_s": [args.dt, args.dt / 2], "original_hard_limits_kept": args.keep_limits,
                                    "diagnostic_limits_rad": None if args.keep_limits else [-np.pi + 0.001, np.pi - 0.001],
                                    "velocity_atol_rad_s": args.velocity_atol, "velocity_rtol": args.velocity_rtol,
                                    "position_tol_mm": args.position_tol, "rotation_tol_deg": args.rotation_tol},
                       "runtime_dof_paths": [str(path) for path in robot.root_physx_view.dof_paths[0]],
                       "original_limits_rad": limits.tolist(),
                       "actual_limits_rad": robot.root_physx_view.get_dof_limits()[0].detach().cpu().tolist(),
                       "joint_frames": [{"name": joint.name, "usd_joint": joint.path,
                                         "body0": robot.body_names[joint.body0], "body1": robot.body_names[joint.body1],
                                         "localRot0_wxyz": joint.local0.tolist(), "localRot1_wxyz": joint.local1.tolist(),
                                         "channels": [robot.joint_names[i] for i in joint.indices]} for joint in joints]})
        print(f"[INFO] USD: {cfg.spawn.usd_path}; articulation root: {robot.body_names[0]}")
        print(f"[INFO] Reports: {output_dir}")
        print("[INFO] Real PhysX steps; gravity, contacts, drives and damping disabled.")
        print(f"[INFO] Original hard limits {'KEPT' if args.keep_limits else 'RELAXED on diagnostic robot only'}.")
        axis_checks(probe, joints, args, output_dir, tables)
        for index, motion in enumerate(motions):
            result = motion_checks(motion, probe, joints, args, output_dir, index, limits)
            report["results"].append(result)
            print(f"[RESULT] {motion.path.name}: q={result['q']}; dq={result['dq']}")
        report["all_complete"] = True
    except KeyboardInterrupt:
        report["interrupted"] = True
        print("[WARNING] Interrupted; report is partial.")
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            report["physics_steps"] = probe.steps if probe is not None else 0
            report["axis_checks"] = {key: counts(rows) for key, rows in tables.items()}
            report["axis_joint_summary"] = joint_summary(tables["dq_axes"])
            for key, rows in tables.items():
                dump_csv(output_dir / f"{key}.csv", rows)
            dump_csv(output_dir / "dq_axes_summary.csv", report["axis_joint_summary"])
            with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            print(f"[RESULT] Axis checks: {report['axis_checks']}")
            for joint in report["axis_joint_summary"]:
                if joint["alternative_convention_hint"]:
                    print(f"[HINT] {joint['joint']}: {joint['best_candidate']} is closer than child-local; "
                          "inspect dq_axes_summary.csv and both step sizes before changing the loader.")
            print(f"[INFO] Summary: {output_dir / 'summary.json'}")
        finally:
            try:
                if sim is not None:
                    sim.clear_all_callbacks()
                    sim.clear_instance()
            finally:
                # No capture writer is created; do not wait for Replicator.
                app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
