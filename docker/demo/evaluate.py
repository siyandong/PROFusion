#!/usr/bin/env python3
"""ATE RMSE (rigid alignment, no scale) and frame-to-frame errors of a PROFusion trajectory."""
import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation


def load(path):
    return np.loadtxt(path, comments="#", ndmin=2)


def nearest(stamps, reference, limit=0.02):
    """Index of the nearest reference time for each stamp, and whether it is within the limit."""
    right = np.clip(np.searchsorted(reference, stamps), 1, len(reference) - 1)
    index = np.where(stamps - reference[right - 1] < reference[right] - stamps, right - 1, right)
    return index, np.abs(reference[index] - stamps) <= limit


def align(source, target):
    """Least-squares rotation and translation (Horn/Umeyama without scale)."""
    mean_s, mean_t = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((target - mean_t).T @ (source - mean_s))
    rot = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    return rot, mean_t - rot @ mean_s


def matrices(rows):
    out = np.tile(np.eye(4), (len(rows), 1, 1))
    out[:, :3, :3] = Rotation.from_quat(rows[:, 4:8]).as_matrix()
    out[:, :3, 3] = rows[:, 1:4]
    return out


def evaluate(estimate, stamps, truth):
    """estimate: rows 'index tx ty tz qx qy qz qw' (one per frame); stamps: time of each frame."""
    if len(estimate) != len(stamps):
        raise ValueError(f"{len(estimate)} poses for {len(stamps)} frames")
    if not np.isfinite(estimate).all():
        raise ValueError("trajectory contains non-finite poses")
    index, valid = nearest(stamps, truth[:, 0])
    est, ref = estimate[valid], truth[index[valid]]
    rot, trans = align(est[:, 1:4], ref[:, 1:4])
    error = np.linalg.norm(est[:, 1:4] @ rot.T + trans - ref[:, 1:4], axis=1)

    # consecutive frames that both have ground truth
    pairs = np.flatnonzero(valid[:-1] & valid[1:])
    est_m, ref_m = matrices(estimate), matrices(truth[index])
    rel_est = np.linalg.inv(est_m[pairs]) @ est_m[pairs + 1]
    rel_ref = np.linalg.inv(ref_m[pairs]) @ ref_m[pairs + 1]
    delta = np.linalg.inv(rel_ref) @ rel_est
    rpe_t = np.linalg.norm(delta[:, :3, 3], axis=1) * 100
    rpe_r = np.degrees(Rotation.from_matrix(delta[:, :3, :3]).magnitude())
    motion = np.linalg.norm(rel_ref[:, :3, 3], axis=1) * 100
    return {
        "frames": int(len(estimate)), "matched": int(valid.sum()),
        "ate_rmse_cm": float(np.sqrt((error ** 2).mean()) * 100), "ate_max_cm": float(error.max() * 100),
        "rpe_t_median_cm": float(np.median(rpe_t)), "rpe_t_min_cm": float(rpe_t.min()),
        "rpe_t_max_cm": float(rpe_t.max()), "rpe_r_median_deg": float(np.median(rpe_r)),
        "rpe_r_max_deg": float(rpe_r.max()), "motion_max_cm": float(motion.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("estimate")
    parser.add_argument("stamps", help="text file, one frame time per line")
    parser.add_argument("groundtruth")
    args = parser.parse_args()
    print(json.dumps(evaluate(load(args.estimate), load(args.stamps)[:, 0], load(args.groundtruth)), indent=1))


if __name__ == "__main__":
    main()
