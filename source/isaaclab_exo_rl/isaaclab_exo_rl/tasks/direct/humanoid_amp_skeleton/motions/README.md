# Motion files

## GMR skeleton17 motion visualization

Run `motion_viewer_skeleton.py` from this directory to preview the GMR NPZ files:

```bash
python motion_viewer_skeleton.py --file walk2_subject4_120hz.npz
python motion_viewer_skeleton.py --file walk3_subject4_120hz.npz --render-scene
```

For future motions generated with the same skeleton17 model and NPZ format,
replace `--file` with the new path. The viewer uses the FPS stored in each file.
If the generating MJCF changes, pass its matching path with `--mjcf PATH.xml`.
The default MJCF is
`/home/hy/workspace/humanoid-exo_model/mjcf/walk_skeleton_body_usd_collision.xml`.

The supported GMR fields are `fps`, `root_pos`, `root_rot` (xyzw), `dof_pos`,
`local_body_pos`, and `link_body_list`. The matching model must remain compatible
with `MotionLoaderSkeleton` (21 source hinge columns, four locked knee X/Z axes,
17 active DOFs). The viewer shows world-space body-origin points with a ground
plane, using NumPy, PyTorch and Matplotlib; it does not require Isaac Sim or MuJoCo.
Use `--matplotlib-backend QtAgg` to select another installed interactive backend.

## Official NPZ format

The motion files are in NumPy-file format that contains data from the skeleton DOFs and bodies that perform the motion.

The data (accessed by key) is described in the following table, where:

* `N` is the number of motion frames recorded
* `D` is the number of skeleton DOFs
* `B` is the number of skeleton bodies

| Key | Dtype | Shape | Description |
| --- | ---- | ----- | ----------- |
| `fps` | int64 | () | FPS at which motion was sampled |
| `dof_names` | unicode string | (D,) | Skeleton DOF names |
| `body_names` | unicode string | (B,) | Skeleton body names |
| `dof_positions` | float32 | (N, D) | Skeleton DOF positions |
| `dof_velocities` | float32 | (N, D) | Skeleton DOF velocities |
| `body_positions` | float32 | (N, B, 3) | Skeleton body positions |
| `body_rotations` | float32 | (N, B, 4) | Skeleton body rotations (as `wxyz` quaternion) |
| `body_linear_velocities` | float32 | (N, B, 3) | Skeleton body linear velocities |
| `body_angular_velocities` | float32 | (N, B, 3) | Skeleton body angular velocities |

## Motion visualization

The `motion_viewer.py` file allows to visualize the skeleton motion recorded in a motion file.

Open an terminal in the `motions` folder and run the following command.

```bash
python motion_viewer.py --file MOTION_FILE_NAME.npz
```

See `python motion_viewer.py --help` for available arguments.

## MimicKit PKL input

`motion_loader_pkl.py` provides the same public sampling interface as the NPZ
loader for the known MimicKit Humanoid28 dictionary format:
`fps`, `loop_mode`, and `frames` shaped `(N, 34)`. Each frame contains pelvis
world position (3), pelvis rotation vector (3), and 28 joint parameters in the
converter's `MIMIC_DOF_NAMES` order. It does not accept arbitrary GMR/robot PKLs.

The loader converts once in memory using the corrected converter in this directory,
`convert_mimickit_pkl.py`; no intermediate NPZ is written.
The bundled official `humanoid_walk.npz` supplies target body/DOF names and fixed
link offsets. Use `reference_npz` to select another compatible reference.
This mapping targets the current Humanoid28 conventions; replacing the reference
alone does not implement retargeting to a different skeleton.

The humanoid environment selects its loader by `.npz` or `.pkl` suffix. To use
the bundled short PKL, set these fields in `HumanoidAmpWalkEnvCfg`:

```python
motion_file = os.path.join(MOTIONS_DIR, "humanoid_walk_120hz.pkl")
motion_fixed_neck = True
```

That clip has missing neck data. `motion_fixed_neck=True` sets all neck channels
to zero for the entire clip; other non-finite values are rejected. For complete
clips, leave it `False`. Optional `motion_fps` preserves the source rate when
`None`, or performs integer-divisor downsampling; `motion_reference_npz=None`
selects the bundled official reference. The existing NPZ loader is unchanged.

From this `motions` directory, run the PKL point viewer with:

```bash
python motion_viewer_pkl.py --file humanoid_walk_120hz.pkl --fixed-neck
```

Use `--reference-npz`, `--fps`, or `--matplotlib-backend` as needed. This displays
converted body origins. `check_motion_usd.py` can check NPZ or PKL
directly against the actual target USD; for this PKL use
`--file PATH.pkl --fixed-neck --mode loader`. See [../tests/README.md](../tests/README.md) for details.
A point viewer does not validate joint/body consistency, contacts, or dynamics.

The two checkers save reports under this directory, independently of the working
directory: `logs/motion_usd_check/<timestamp>/` and
`logs/motion_q_dq_check/<timestamp>/`. Use `--output-dir PATH` to override.

To export the bundled PKL from this directory:

```bash
python convert_mimickit_pkl.py --fixed-neck
```

Defaults: input `humanoid_walk_120hz.pkl`, target reference `humanoid_walk.npz`,
output `humanoid_walk_60hz.npz`, 60 Hz. Use `--input`, `--output`,
`--reference-npz`, and `--fps 120` to choose other paths or preserve 120 Hz.
The bundled PKL needs `--fixed-neck` because its neck channels contain NaNs.

This loader handles one file at a time. `loop_mode=1` follows MimicKit's
periodic sampling: negative and positive times wrap, while each cycle adds the
clip's horizontal pelvis displacement. This supports the existing environment's
`[t, t-step_dt, ...]` reference history without changing AMP/reset code.
`loop_mode=0` clamps endpoint poses and returns zero velocity outside the clip.

Pelvis translation and hinge scalars use linear interpolation; pelvis and local
spherical rotations use shortest-arc SLERP. The target skeleton's FK generates
body poses and propagates link-origin velocities from the same sampled motion.
DOF angular velocities are child-local angular velocities for spherical joints,
and scalar derivatives for limited hinges. No IK or simulation runs in the loader.

The optional `body_com_offsets` mapping contains each target body's COM position
in its own link frame. The environment passes this from the actual articulation
at load time. The loader then returns COM linear velocity using
`v_com = v_link + omega_world × R_link_world(offset_local)`, matching the existing
`body_lin_vel_w` observation and root-COM reset interface. Link poses and angular
velocities do not change. Standalone loader/viewer use without this mapping
returns link-origin velocities. The NPZ path ignores this option and is unchanged.

The current environment's observation, AMP history, reference times, and reset
methods retain their original implementation. Only the motion-load call passes
the model's COM offsets. CPU tests cover the loader and this unchanged reference
history interface; they do not establish policy quality or physical contact.
