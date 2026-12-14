from __future__ import annotations

import argparse
import pickle
from collections.abc import Mapping
from pathlib import Path

import numpy as np


MIMIC_DOF_NAMES = (
    "abdomen_x", "abdomen_y", "abdomen_z",
    "neck_x", "neck_y", "neck_z",
    "right_shoulder_x", "right_shoulder_y", "right_shoulder_z", "right_elbow",
    "left_shoulder_x", "left_shoulder_y", "left_shoulder_z", "left_elbow",
    "right_hip_x", "right_hip_y", "right_hip_z", "right_knee",
    "right_ankle_x", "right_ankle_y", "right_ankle_z",
    "left_hip_x", "left_hip_y", "left_hip_z", "left_knee",
    "left_ankle_x", "left_ankle_y", "left_ankle_z",
)

MIMIC_BODY_NAMES = (
    "pelvis", "torso", "head",
    "right_upper_arm", "right_lower_arm", "right_hand",
    "left_upper_arm", "left_lower_arm", "left_hand",
    "right_thigh", "right_shin", "right_foot",
    "left_thigh", "left_shin", "left_foot",
)

PARENTS = (-1, 0, 1, 1, 3, 4, 1, 6, 7, 0, 9, 10, 0, 12, 13)
LOCAL_TRANSLATIONS = np.asarray(
    (
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.236151),
        (0.0, 0.0, 0.223894),
        (-0.02405, -0.18311, 0.24350),
        (0.0, -0.274788, 0.0),
        (0.0, -0.258947, 0.0),
        (-0.02405, 0.18311, 0.24350),
        (0.0, 0.274788, 0.0),
        (0.0, 0.258947, 0.0),
        (0.0, -0.084887, 0.0),
        (0.0, 0.0, -0.421546),
        (0.0, 0.0, -0.409870),
        (0.0, 0.084887, 0.0),
        (0.0, 0.0, -0.421546),
        (0.0, 0.0, -0.409870),
    ),
    dtype=np.float64,
)

BODY_JOINTS = (
    None,
    ("abdomen", "spherical"),
    ("neck", "spherical"),
    ("right_shoulder", "spherical"),
    ("right_elbow", "hinge_y"),
    None,
    ("left_shoulder", "spherical"),
    ("left_elbow", "hinge_y"),
    None,
    ("right_hip", "spherical"),
    ("right_knee", "hinge_y"),
    ("right_ankle", "spherical"),
    ("left_hip", "spherical"),
    ("left_knee", "hinge_y"),
    ("left_ankle", "spherical"),
)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def expmap_to_quat(expmap: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(expmap, axis=-1, keepdims=True)
    half = 0.5 * angle
    scale = np.divide(np.sin(half), angle, out=np.full_like(angle, 0.5), where=angle > 1e-10)
    return quat_normalize(np.concatenate((np.cos(half), expmap * scale), axis=-1))


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.concatenate((q[..., :1], -q[..., 1:]), axis=-1)


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = q[..., 1:]
    t = 2.0 * np.cross(qv, v)
    return v + q[..., :1] * t + np.cross(qv, t)


def quat_to_expmap(q: np.ndarray) -> np.ndarray:
    """Return the principal rotation vector of wxyz quaternions.

    Humanoid28 spherical-joint positions use an exponential map, not serial
    XYZ Euler angles. Choosing the shortest quaternion arc also makes q and
    -q equivalent, apart from the unavoidable axis ambiguity at exactly pi.
    """
    q = np.asarray(q, dtype=np.float64)
    if q.ndim < 1 or q.shape[-1] != 4:
        raise ValueError("Expected wxyz quaternions with shape (..., 4)")
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.isfinite(q).all() or np.any(norms < 1e-12):
        raise ValueError("Quaternions must be finite and nonzero")
    q = q / norms
    q = np.where(q[..., :1] < 0.0, -q, q)
    vector_norm = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(vector_norm, np.clip(q[..., :1], 0.0, 1.0))
    scale = np.divide(angle, vector_norm, out=np.full_like(angle, 2.0), where=vector_norm > 1e-10)
    return q[..., 1:] * scale


def mimic_spherical_to_target_quat(prefix: str, rotvec: np.ndarray) -> np.ndarray:
    """Change arm link frames from MimicKit's sideways zero pose to target -Z.

    R_target = R_source * C, where C maps the target link vector (0, 0, -L)
    to the source link vector (0, -L, 0) on the right and (0, L, 0) on the
    left. This is a frame change, not an added world-space shoulder rotation.
    The same conversion must be used for joint angles and body-state FK.
    """
    quat = expmap_to_quat(rotvec)
    if prefix in ("right_shoulder", "left_shoulder"):
        sign = -1.0 if prefix == "right_shoulder" else 1.0
        correction = expmap_to_quat(np.asarray([sign * np.pi / 2.0, 0.0, 0.0]))
        quat = quat_multiply(quat, correction)
    return quat


def mimic_dofs_to_isaac(mimic_q: np.ndarray, target_names: list[str]) -> np.ndarray:
    source = {name: mimic_q[:, i] for i, name in enumerate(MIMIC_DOF_NAMES)}
    isaac = {}
    for prefix in (
        "abdomen", "neck", "right_shoulder", "left_shoulder",
        "right_hip", "left_hip", "right_ankle", "left_ankle",
    ):
        rotvec = np.stack((source[f"{prefix}_x"], source[f"{prefix}_y"], source[f"{prefix}_z"]), axis=-1)
        quat = mimic_spherical_to_target_quat(prefix, rotvec)
        # The joint is still defined pelvis -> torso even when torso is the
        # articulation root. Re-rooting the FK must not invert its DOF rotation.
        target_rotvec = quat_to_expmap(quat)
        for axis, component in zip("xyz", range(3)):
            isaac[f"{prefix}_{axis}"] = target_rotvec[:, component]
    for name in ("right_elbow", "left_elbow", "right_knee", "left_knee"):
        isaac[name] = source[name]
    isaac["right_elbow"] = -source["right_elbow"]
    missing = [name for name in target_names if name not in isaac]
    extra = sorted(set(isaac) - set(target_names))
    if missing or extra:
        raise ValueError(f"Joint name mismatch; missing={missing}, extra={extra}")
    return np.stack([isaac[name] for name in target_names], axis=-1)


def compute_dof_velocities(dof_positions: np.ndarray, dof_names: list[str], dt: float) -> np.ndarray:
    """Export velocities using the official AMP motion's local-joint convention.

    For a spherical joint, Log(Q[t]^-1 Q[t+1]) / dt is the relative angular
    velocity in the current child joint frame. It is not the time derivative
    of the three rotation-vector coordinates. Single-axis joints use scalar
    angle differences. The final frame repeats the preceding interval.
    """
    positions = np.asarray(dof_positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[0] < 2 or positions.shape[1] != len(dof_names):
        raise ValueError("Expected at least two DOF frames with one column per name")
    if not np.isfinite(positions).all() or not np.isfinite(dt) or dt <= 0:
        raise ValueError("DOF positions must be finite and dt must be positive")
    velocities = np.empty_like(positions)
    # Scalar hinge angles may wrap; never unwrap rotation-vector components.
    for name in ("right_elbow", "left_elbow", "right_knee", "left_knee"):
        index = dof_names.index(name)
        velocities[:-1, index] = np.diff(np.unwrap(positions[:, index])) / dt
    for spec in BODY_JOINTS:
        if spec is None or spec[1] != "spherical":
            continue
        prefix = spec[0]
        indices = [dof_names.index(f"{prefix}_{axis}") for axis in "xyz"]
        quats = expmap_to_quat(positions[:, indices])
        delta = quat_multiply(quat_conjugate(quats[:-1]), quats[1:])
        velocities[:-1, indices] = quat_to_expmap(delta) / dt
    velocities[-1] = velocities[-2]
    return velocities


def forward_kinematics(
    root_pos: np.ndarray,
    root_quat: np.ndarray,
    mimic_q: np.ndarray,
    local_translations: np.ndarray,
):
    """Compute target link states with target offsets, shoulder frames and elbow axes."""
    dofs = {name: mimic_q[:, i] for i, name in enumerate(MIMIC_DOF_NAMES)}
    joint_quats = np.zeros((len(mimic_q), len(MIMIC_BODY_NAMES), 4), dtype=np.float64)
    joint_quats[..., 0] = 1.0
    for body_id, spec in enumerate(BODY_JOINTS):
        if spec is None:
            continue
        name, kind = spec
        if kind == "spherical":
            rotvec = np.stack((dofs[f"{name}_x"], dofs[f"{name}_y"], dofs[f"{name}_z"]), axis=-1)
            joint_quats[:, body_id] = mimic_spherical_to_target_quat(name, rotvec)
        else:
            axis_id = 1 if kind == "hinge_y" else 2
            rotvec = np.zeros((len(mimic_q), 3), dtype=np.float64)
            angle = -dofs[name] if name == "right_elbow" else dofs[name]
            rotvec[:, axis_id] = angle
            joint_quats[:, body_id] = expmap_to_quat(rotvec)

    positions = [root_pos]
    rotations = [root_quat]
    for body_id in range(1, len(MIMIC_BODY_NAMES)):
        parent = PARENTS[body_id]
        offset = np.broadcast_to(local_translations[body_id], positions[parent].shape)
        positions.append(positions[parent] + quat_apply(rotations[parent], offset))
        rotations.append(quat_multiply(rotations[parent], joint_quats[:, body_id]))
    return np.stack(positions, axis=1), quat_normalize(np.stack(rotations, axis=1))


def quat_sequence_angular_velocity(quaternions: np.ndarray, dt: float) -> np.ndarray:
    q = quat_normalize(quaternions.copy())
    for frame in range(1, len(q)):
        flip = np.sum(q[frame - 1] * q[frame], axis=-1) < 0.0
        q[frame, flip] *= -1.0

    angular = np.empty(q.shape[:-1] + (3,), dtype=np.float64)
    if len(q) == 1:
        angular.fill(0.0)
        return angular
    for i in range(len(q)):
        if i == 0:
            q0, q1, span = q[0], q[1], dt
        elif i == len(q) - 1:
            q0, q1, span = q[-2], q[-1], dt
        else:
            q0, q1, span = q[i - 1], q[i + 1], 2.0 * dt
        delta = quat_normalize(quat_multiply(q1, quat_conjugate(q0)))
        delta = np.where(delta[..., :1] < 0.0, -delta, delta)
        vector_norm = np.linalg.norm(delta[..., 1:], axis=-1, keepdims=True)
        angle = 2.0 * np.arctan2(vector_norm, np.clip(delta[..., :1], -1.0, 1.0))
        scale = np.divide(angle, vector_norm, out=np.full_like(angle, 2.0), where=vector_norm > 1e-10)
        angular[i] = delta[..., 1:] * scale / span
    return angular


def load_reference_names(path: Path) -> tuple[list[str], list[str]]:
    with np.load(path, allow_pickle=False) as reference:
        dof_names = reference["dof_names"].astype(str).tolist()
        body_names = reference["body_names"].astype(str).tolist()
    if len(dof_names) != 28 or len(set(dof_names)) != 28:
        raise ValueError(f"Expected 28 unique target DOF names in {path}, got {dof_names}")
    if len(body_names) != len(MIMIC_BODY_NAMES) or set(body_names) != set(MIMIC_BODY_NAMES):
        raise ValueError(f"Reference body names do not match the MimicKit humanoid body set: {body_names}")
    return dof_names, body_names


def load_target_local_translations(path: Path, body_names: list[str]) -> np.ndarray:
    """Recover fixed link offsets from the existing target-skeleton NPZ.

    MimicKit and the Humanoid28 asset use different forearm/hand link frames.
    Reusing the offsets recorded in the target NPZ keeps the generated body
    positions compatible with the asset that the current environment loads.
    """
    with np.load(path, allow_pickle=False) as reference:
        reference_names = reference["body_names"].astype(str).tolist()
        positions = reference["body_positions"].astype(np.float64)
        rotations = quat_normalize(reference["body_rotations"].astype(np.float64))
    if set(reference_names) != set(body_names):
        raise ValueError("Reference body names do not match the converter body set")
    reorder = [reference_names.index(name) for name in MIMIC_BODY_NAMES]
    positions = positions[:, reorder]
    rotations = rotations[:, reorder]
    local = np.zeros((len(MIMIC_BODY_NAMES), 3), dtype=np.float64)
    for body_id, parent in enumerate(PARENTS):
        if parent < 0:
            continue
        relative = quat_apply(
            quat_conjugate(rotations[:, parent]),
            positions[:, body_id] - positions[:, parent],
        )
        local[body_id] = np.median(relative, axis=0)
        spread = np.max(np.abs(relative - local[body_id]), axis=0)
        if np.max(spread) > 2e-3:
            raise ValueError(
                f"Reference link offset for {MIMIC_BODY_NAMES[body_id]} is not fixed; max spread={spread}"
            )
    return local


def convert(
    input_path: Path,
    output_path: Path,
    reference_path: Path,
    output_fps: int,
    *,
    fixed_neck: bool = False,
) -> dict[str, np.ndarray]:
    with input_path.open("rb") as stream:
        source = pickle.load(stream)
    result = convert_data(source, reference_path, output_fps, fixed_neck=fixed_neck)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **result)
    return result


def convert_data(
    source: Mapping,
    reference_path: Path,
    output_fps: float,
    *,
    fixed_neck: bool = False,
) -> dict[str, np.ndarray]:
    """Build target AMP arrays in memory from the supported MimicKit humanoid schema.

    Shared by the NPZ exporter and PKL loader so the two paths use exactly the
    same joint mapping, FK and velocity conventions. No file is written and
    the input mapping/arrays are not modified.
    """
    if not isinstance(source, Mapping):
        raise ValueError("Expected a MimicKit humanoid dictionary with frames, fps and loop_mode")
    for key in ("frames", "fps", "loop_mode"):
        if key not in source:
            raise ValueError(f"Missing MimicKit PKL key: {key}")

    frames = np.array(source["frames"], dtype=np.float64, copy=True)
    source_fps = float(source["fps"])
    if frames.ndim != 2 or frames.shape[1] != 34 or len(frames) < 2:
        raise ValueError(f"Expected frames with shape (N, 34), got {frames.shape}")
    if not np.isfinite(source_fps) or source_fps <= 0:
        raise ValueError(f"Invalid source fps: {source_fps}")
    loop_mode = int(source["loop_mode"])
    if loop_mode not in (0, 1):
        raise ValueError(f"Unsupported MimicKit loop_mode: {loop_mode}")

    neck_columns = [6 + MIMIC_DOF_NAMES.index(name) for name in ("neck_x", "neck_y", "neck_z")]
    invalid = ~np.isfinite(frames)
    invalid_non_neck = invalid.copy()
    invalid_non_neck[:, neck_columns] = False
    if invalid_non_neck.any():
        bad = np.argwhere(invalid_non_neck)[:10].tolist()
        raise ValueError(f"Source contains non-finite values outside neck DOFs (first indices: {bad})")
    if invalid[:, neck_columns].any():
        if not fixed_neck:
            bad = np.argwhere(invalid[:, neck_columns])[:10].tolist()
            raise ValueError(
                "Source neck DOFs contain non-finite values; pass fixed_neck=True to set neck_x/y/z to zero "
                f"for every frame (first neck-column indices: {bad})"
            )
    if fixed_neck:
        frames[:, neck_columns] = 0.0

    if not np.isfinite(output_fps) or output_fps <= 0:
        raise ValueError("Output fps must be an integer divisor of source fps")
    stride = source_fps / output_fps
    rounded_stride = int(round(stride))
    if not np.isclose(stride, rounded_stride) or rounded_stride < 1:
        raise ValueError("Output fps must be an integer divisor of source fps")

    dof_names, body_names = load_reference_names(reference_path)
    local_translations = load_target_local_translations(reference_path, body_names)
    sampled = frames[::rounded_stride]
    if len(sampled) < 2:
        raise ValueError("Output motion must contain at least two frames")
    root_pos = sampled[:, :3]
    root_quat = expmap_to_quat(sampled[:, 3:6])
    mimic_q = sampled[:, 6:]
    dof_positions = mimic_dofs_to_isaac(mimic_q, dof_names)
    mimic_body_positions, mimic_body_rotations = forward_kinematics(
        root_pos, root_quat, mimic_q, local_translations
    )
    body_order = [MIMIC_BODY_NAMES.index(name) for name in body_names]
    body_positions = mimic_body_positions[:, body_order]
    body_rotations = mimic_body_rotations[:, body_order]

    dt = 1.0 / output_fps
    dof_velocities = compute_dof_velocities(dof_positions, dof_names, dt)
    body_linear_velocities = np.gradient(body_positions, dt, axis=0, edge_order=2 if len(sampled) > 2 else 1)
    body_angular_velocities = quat_sequence_angular_velocity(body_rotations, dt)

    result = {
        "fps": np.asarray(output_fps, dtype=np.int64 if float(output_fps).is_integer() else np.float64),
        "dof_names": np.asarray(dof_names, dtype="U"),
        "body_names": np.asarray(body_names, dtype="U"),
        "dof_positions": dof_positions.astype(np.float32),
        "dof_velocities": dof_velocities.astype(np.float32),
        "body_positions": body_positions.astype(np.float32),
        "body_rotations": body_rotations.astype(np.float32),
        "body_linear_velocities": body_linear_velocities.astype(np.float32),
        "body_angular_velocities": body_angular_velocities.astype(np.float32),
    }
    validate_arrays(result)
    return result


def validate_arrays(data: dict[str, np.ndarray]) -> None:
    n = data["dof_positions"].shape[0]
    expected = {
        "dof_positions": (n, 28),
        "dof_velocities": (n, 28),
        "body_positions": (n, 15, 3),
        "body_rotations": (n, 15, 4),
        "body_linear_velocities": (n, 15, 3),
        "body_angular_velocities": (n, 15, 3),
    }
    for name, shape in expected.items():
        if data[name].shape != shape:
            raise ValueError(f"{name} has shape {data[name].shape}; expected {shape}")
        if not np.isfinite(data[name]).all():
            raise ValueError(f"{name} contains non-finite values")
    quat_norms = np.linalg.norm(data["body_rotations"], axis=-1)
    max_quat_error = float(np.max(np.abs(quat_norms - 1.0)))
    if max_quat_error > 1e-4:
        raise ValueError(f"Body quaternions are not normalized; max norm error={max_quat_error:g}")
    if data["fps"].size != 1 or not np.isfinite(data["fps"]).all() or float(data["fps"]) <= 0:
        raise ValueError("Invalid output fps")


def main() -> None:
    motions_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Convert one MimicKit humanoid PKL to the IsaacLab AMP NPZ schema")
    parser.add_argument(
        "--input",
        type=Path,
        default=motions_dir / "humanoid_walk_120hz.pkl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=motions_dir / "humanoid_walk_60hz.npz",
    )
    parser.add_argument("--reference-npz", type=Path, default=motions_dir / "humanoid_walk.npz")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument(
        "--fixed-neck",
        action="store_true",
        help="Set neck_x/y/z to 0 rad for every frame; permits NaNs in those three source columns only.",
    )
    args = parser.parse_args()
    result = convert(args.input, args.output, args.reference_npz, args.fps, fixed_neck=args.fixed_neck)
    frames = result["dof_positions"].shape[0]
    print(f"Wrote {args.output}")
    print(f"FPS: {int(result['fps'])}, frames: {frames}, duration: {(frames - 1) / int(result['fps']):.6f} s")
    print(f"DOFs: {len(result['dof_names'])}, bodies: {len(result['body_names'])}")
    with args.input.open("rb") as stream:
        source_loop_mode = int(pickle.load(stream)["loop_mode"])
    print(f"Source loop_mode: {source_loop_mode} (not represented by the NPZ schema)")
    if args.fixed_neck:
        print("Neck DOFs fixed to 0 rad for all frames")
    for name in ("right_knee", "left_knee"):
        index = result["dof_names"].tolist().index(name)
        q = np.rad2deg(result["dof_positions"][:, index])
        print(f"{name}: range={q.min():.2f}..{q.max():.2f} deg, max |velocity|={np.abs(result['dof_velocities'][:, index]).max():.3f} rad/s")


if __name__ == "__main__":
    main()
