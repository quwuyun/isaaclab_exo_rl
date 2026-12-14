"""Select a motion reader without modifying the existing NPZ implementation."""

from pathlib import Path

try:
    from .motion_loader import MotionLoader
    from .motion_loader_pkl import MotionLoaderPKL
except ImportError:
    from motion_loader import MotionLoader  # NPZ
    from motion_loader_pkl import MotionLoaderPKL  # PKL


def load_motion(motion_file, device="cpu", *, reference_npz=None, fixed_neck=False, fps=None, body_com_offsets=None):
    suffix = Path(motion_file).suffix.lower()
    if suffix == ".npz":
        return MotionLoader(motion_file=str(motion_file), device=device)
    if suffix == ".pkl":
        return MotionLoaderPKL(
            str(motion_file), device, reference_npz=reference_npz, fixed_neck=fixed_neck, fps=fps,
            body_com_offsets=body_com_offsets,
        )
    raise ValueError(f"Unsupported motion file suffix {suffix!r}; expected .npz or .pkl")
