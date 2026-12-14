# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Point viewer for supported MimicKit PKLs, mapped to the target Humanoid28.

Uses the same in-memory adapter as training. Like the NPZ point viewer, this
shows stored/computed body origins, not a USD FK or contact validation.
"""

from __future__ import annotations

import argparse

import matplotlib
import numpy as np

try:
    from .motion_loader_pkl import MotionLoaderPKL
    from .motion_viewer import MotionViewer
except ImportError:
    from motion_loader_pkl import MotionLoaderPKL
    from motion_viewer import MotionViewer


class MotionViewerPKL(MotionViewer):
    """Reuse the existing point drawing and playback with a PKL-backed loader."""

    def __init__(
        self,
        motion_file,
        device="cpu",
        render_scene=False,
        *,
        reference_npz=None,
        fixed_neck=False,
        fps=None,
    ):
        self._figure = None
        self._figure_axes = None
        self._render_scene = render_scene
        self._motion_loader = MotionLoaderPKL(
            motion_file, device, reference_npz=reference_npz, fixed_neck=fixed_neck, fps=fps
        )
        self._num_frames = self._motion_loader.num_frames
        self._current_frame = 0
        self._body_positions = self._motion_loader.body_positions.cpu().numpy()
        print("\nTarget body origins (point visualization; no USD or dynamics):")
        for index, name in enumerate(self._motion_loader.body_names):
            minimum = np.min(self._body_positions[:, index], axis=0).round(2)
            maximum = np.max(self._body_positions[:, index], axis=0).round(2)
            print(f"  [{name}] minimum={minimum}, maximum={maximum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True, help="MimicKit humanoid PKL (frames/fps/loop_mode)")
    parser.add_argument("--reference-npz", help="Known-good target skeleton NPZ; default: bundled official walk")
    parser.add_argument("--fixed-neck", action="store_true", help="Set neck x/y/z to zero for the entire clip")
    parser.add_argument("--fps", type=float, help="Output fps; default: source fps; integer-divisor downsampling only")
    parser.add_argument("--render-scene", action="store_true")
    parser.add_argument("--matplotlib-backend", default="TkAgg")
    args = parser.parse_args()
    matplotlib.use(args.matplotlib_backend)
    viewer = MotionViewerPKL(
        args.file, render_scene=args.render_scene, reference_npz=args.reference_npz,
        fixed_neck=args.fixed_neck, fps=args.fps,
    )
    viewer.show()


if __name__ == "__main__":
    main()
