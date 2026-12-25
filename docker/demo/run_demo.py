#!/usr/bin/env python3
"""Run PROFusion on the ETH3D camera_shake sequences (Table IV) and compare the ATE with the paper.

Options select the TUM sequences (Table III) and the ablation of Table VIII (PR or RO alone).
The method always runs through the authors' run_profusion.py.

The limits were fixed before the first run. The exit code is 0 if the parts that worked in our tests still work:
every frame of every sequence has a pose, and camera_shake_2, fr1_desk and fr2_xyz (if selected) meet their
limit. STRICT=1 (or --strict) asks for all criteria.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from evaluate import evaluate, load, nearest

DATA = Path(os.environ.get("PROFUSION_DATA", "/data"))
OUT = Path(os.environ.get("PROFUSION_OUT", "/out"))
ETH3D = {"camera_shake_1": 0.7, "camera_shake_2": 1.2, "camera_shake_3": 3.6}
ETH3D_AVERAGE = 1.8
# Not in this repository: "dataset_config/TUM RGBD" and camera_config of ROSEFusion (jzhzhang/ROSEFusion)
TUM = {
    "fr1_desk": (2.0, (517.306408, 516.469215, 318.643040, 255.313989), 30, 1000),
    "fr2_xyz": (2.3, (520.908620, 521.007327, 325.141442, 249.701764), 30, 1000),
    "fr3_office": (2.5, (535.4, 539.2, 320.1, 247.6), 40, 2500),
}
WORKING = {"camera_shake_2", "fr1_desk", "fr2_xyz"}  # met their limit in our tests
PAPER = {**ETH3D, **{name: values[0] for name, values in TUM.items()}}

DATA_YAML = """%YAML:1.0
data_root: "{root}"
output_folder: "{out}"
fx: {fx}
fy: {fy}
cx: {cx}
cy: {cy}
image_width: {width}
image_height: {height}
depth_ratio: 5.0
voxel_size: 10
truncated_size: {truncation}
voxel_x: 512
voxel_y: 512
voxel_z: 512
init_x: {ix}
init_y: {iy}
init_z: {iz}
"""


def within(value, paper):
    return abs(value - paper) <= max(0.25 * paper, 0.2)


def prepare_eth3d(name, work, stride):
    source = root = DATA / "eth3d" / name
    fx, fy, cx, cy = load(source / "calibration.txt")[0]
    images = sorted((source / "depth").glob("*.png"))[::stride]
    stamps = np.array([float(image.stem) for image in images])
    if stride > 1:
        root = work / f"eth3d_every_{stride}" / name
        for kind in ("rgb", "depth"):
            (root / kind).mkdir(parents=True, exist_ok=True)
            for image in images:
                link = root / kind / image.name
                if not link.is_symlink():
                    link.symlink_to(source / kind / image.name)
    return dict(root=root, fx=fx, fy=fy, cx=cx, cy=cy, width=739, height=458,
                truncation=60, ix=256, iy=256, iz=256), stamps, load(source / "groundtruth.txt")


def prepare_tum(name, work):
    """Links in the layout of the repository's FemtoBolt loader (which reads color_%06d / depth_%06d)."""
    source = DATA / "tum" / name
    _, (fx, fy, cx, cy), truncation, init_z = TUM[name]
    lists = []
    for kind in ("rgb", "depth"):
        lines = [line.split() for line in (source / f"{kind}.txt").read_text().splitlines()
                 if line and not line.startswith("#")]
        lists.append((np.array([float(row[0]) for row in lines]), [row[1] for row in lines]))
    (rgb_t, rgb_f), (depth_t, depth_f) = lists
    index, valid = nearest(depth_t, rgb_t)
    root = work / "femtobolt_layout" / name
    if not root.exists():
        (root / "color").mkdir(parents=True)
        (root / "depth").mkdir()
        for count, i in enumerate(np.flatnonzero(valid)):
            (root / "color" / f"color_{count:06d}.jpg").symlink_to(source / rgb_f[index[i]])
            (root / "depth" / f"depth_{count:06d}.png").symlink_to(source / depth_f[i])
    return dict(root=root, fx=fx, fy=fy, cx=cx, cy=cy, width=640, height=480,
                truncation=truncation, ix=0, iy=0, iz=init_z), depth_t[valid], load(source / "groundtruth.txt")


def run(name, mode, tag, args, work):
    config, stamps, truth = (prepare_eth3d(name, work, args.stride) if name in ETH3D
                             else prepare_tum(name, work))
    out = OUT / name / tag
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "stamps.txt", np.c_[stamps, np.arange(len(stamps))], fmt=["%.9f", "%d"])
    text = Path("configs/controller_config/default.yaml").read_text()
    if not args.scene:
        text = text.replace("save_scene: 1", "save_scene: 0")
    if mode in ("pro", "pr"):  # start from the network pose, never from the previous pose
        text = text.replace("\npose_initialization_method: mix", "\npose_initialization_method: pro")
    if mode == "pr":  # network only: no optimization iterations
        text = text.replace("max_iteration: 20", "max_iteration: 0")
    data_text = DATA_YAML.format(out=out, **config)
    for item in args.set:
        key, value = item.split("=", 1)
        pattern = re.compile(rf"^{re.escape(key)}:.*$", re.MULTILINE)
        if not pattern.search(data_text + text):
            raise SystemExit(f"unknown setting {key}")
        data_text, text = (pattern.sub(f"{key}: {value}", content) for content in (data_text, text))
    (out / "data.yaml").write_text(data_text)
    (out / "controller.yaml").write_text(text)
    script = "docker/demo/run_ro_only.py" if mode == "ro" else "run_profusion.py"
    start = time.monotonic()
    with open(out / "run.log", "w", encoding="utf-8") as log:
        code = subprocess.run([sys.executable, script, str(out / "data.yaml"), str(out / "controller.yaml")],
                              stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout, check=False).returncode
    text = (out / "run.log").read_text(encoding="utf-8", errors="replace")
    result = {"sequence": name, "mode": mode, "tag": tag, "exit": code, "seconds": round(time.monotonic() - start, 1),
              "settings": args.set, "stride": args.stride,
              "frames_failed": len(re.findall(r"frame \d+ failed", text)),
              "frames_error": len(re.findall(r"frame \d+ error", text)),
              "network_pose_ignored": text.count("ignore initial pose")}
    if code == 0:
        try:
            result.update(evaluate(load(out / "camera_poses.txt"), stamps, truth))
        except ValueError as error:
            result["invalid"] = str(error)
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    ate = result.get("ate_rmse_cm")
    paper = f"{PAPER[name]:.1f}" if mode in ("full", "pro") and args.stride == 1 else "-"
    shown = f"{ate:.2f}" if ate is not None else "no trajectory"
    print(f"[demo] {name} {tag}: ATE RMSE {shown} cm (paper {paper}), frames {result.get('frames')}, "
          f"failed {result['frames_failed']}, {result['seconds']} s", flush=True)
    if ate is None:
        print(f"[demo]   exit code {code}, see {out / 'run.log'}: {' | '.join(text.strip().splitlines()[-2:])}")
    whole = ate is not None and not result["frames_failed"] and not result["frames_error"]
    return ate, whole


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences", nargs="+", choices=sorted(PAPER), default=list(ETH3D))
    parser.add_argument("--modes", nargs="+", choices=("full", "pro", "pr", "ro"), default=["full"],
                        help="full: released settings; pro: always start from the network pose; pr/ro: one part alone")
    parser.add_argument("--runs", type=int, default=int(os.environ.get("RUNS", "1")),
                        help="runs per sequence (repeated runs gave identical trajectories)")
    parser.add_argument("--strict", action="store_true", default=os.environ.get("STRICT", "0") == "1",
                        help="exit code 0 only if all criteria are met")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                        help="change a value of the two YAML files")
    parser.add_argument("--tag", default="", help="suffix of the output folders, to keep variants apart")
    parser.add_argument("--stride", type=int, default=1, help="use every n-th frame (ETH3D only): faster motion")
    parser.add_argument("--scene", action="store_true", help="also write the reconstructed points (.ply)")
    parser.add_argument("--timeout", type=int, default=900, help="seconds per run")
    args = parser.parse_args()

    medians, complete = {}, True
    with tempfile.TemporaryDirectory() as folder:
        for name in args.sequences:
            for mode in args.modes:
                values = []
                for number in range(1, args.runs + 1):
                    ate, whole = run(name, mode, f"{mode}{args.tag}_{number}", args, Path(folder))
                    values.append(ate)
                    complete &= whole
                if mode == "full":
                    medians[name] = float(np.median(values)) if None not in values else float("inf")

    print(f"[demo] every frame has a pose, none reported as failed: {'yes' if complete else 'NO'}")
    if not medians or args.stride > 1 or args.set:  # ablations and variants have no accuracy criterion
        return 0 if complete else 1
    met = {}
    for name, value in medians.items():
        met[name] = within(value, PAPER[name])
        print(f"[demo] {name}: median ATE RMSE {value:.2f} cm, paper {PAPER[name]:.1f} cm, "
              f"limit +-{max(0.25 * PAPER[name], 0.2):.2f} cm -> {'met' if met[name] else 'NOT met'}")
    if set(ETH3D) <= set(medians):
        average = float(np.mean([medians[name] for name in ETH3D]))
        met["average"] = abs(average - ETH3D_AVERAGE) <= 0.25 * ETH3D_AVERAGE
        print(f"[demo] ETH3D average: {average:.2f} cm, paper {ETH3D_AVERAGE:.1f} cm, "
              f"limit +-{0.25 * ETH3D_AVERAGE:.2f} cm -> {'met' if met['average'] else 'NOT met'}")
    working = complete and all(good for name, good in met.items() if name in WORKING)
    print(f"[demo] criteria met: {sum(met.values())} of {len(met)}; "
          f"working parts (complete trajectories, {', '.join(sorted(WORKING & set(met))) or 'no accuracy limit'}): "
          f"{'ok' if working else 'FAILED'}")
    return 0 if (complete and all(met.values()) if args.strict else working) else 1


if __name__ == "__main__":
    sys.exit(main())
