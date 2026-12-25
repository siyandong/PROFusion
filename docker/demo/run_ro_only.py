"""Ablation "RO": run_profusion.py unchanged, but the network's relative poses are replaced by the identity."""
import runpy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
import pose_regression.run as regression  # noqa: E402


def identity_poses(_model, frames):
    return [np.eye(4) for _ in frames[1:]]


regression.run_relative_pose_regression = identity_poses
runpy.run_path("run_profusion.py", run_name="__main__")
