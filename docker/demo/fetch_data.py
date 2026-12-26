#!/usr/bin/env python3
"""Download the released weights and the public sequences used by the demo.

Usage: python3 docker/demo/fetch_data.py <data> [--tum]

ETH3D SLAM camera_shake_1..3 (0.7 GB) and the weights (2.2 GB) are always fetched; --tum adds the
three TUM RGB-D sequences of Table III (4 GB). No account is needed. Interrupted downloads resume.
"""
import argparse
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

ETH3D = "https://www.eth3d.net/data/slam/datasets"
TUM = "https://cvg.cit.tum.de/rgbd/dataset"
WEIGHTS = "https://huggingface.co/siyan824/profusion_pr/resolve/main"
TUM_SEQS = {
    "fr1_desk": "freiburg1/rgbd_dataset_freiburg1_desk",
    "fr2_xyz": "freiburg2/rgbd_dataset_freiburg2_xyz",
    "fr3_office": "freiburg3/rgbd_dataset_freiburg3_long_office_household",
}


def download(url, target):
    if target.exists():
        return
    part = target.with_name(target.name + ".part")
    subprocess.run(["curl", "-fL", "--retry", "10", "--retry-delay", "5", "--retry-connrefused",
                    "-C", "-", "-o", str(part), url], check=True)
    part.rename(target)


def inside(root, name):
    return (root / name).resolve().is_relative_to(root.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--tum", action="store_true", help="also fetch the TUM RGB-D sequences")
    args = parser.parse_args()
    downloads = args.data / "downloads"
    for folder in (downloads, args.data / "weights", args.data / "eth3d", args.data / "tum"):
        folder.mkdir(parents=True, exist_ok=True)

    for name in ("config.json", "model.safetensors"):
        download(f"{WEIGHTS}/{name}", args.data / "weights" / name)

    for index in (1, 2, 3):
        for kind in ("mono", "rgbd"):
            name = f"camera_shake_{index}_{kind}.zip"
            download(f"{ETH3D}/{name}", downloads / name)
            with zipfile.ZipFile(downloads / name) as archive:
                for member in archive.namelist():
                    archive.extract(member, args.data / "eth3d")  # zipfile drops absolute paths and ".."

    if args.tum:
        for name, remote in TUM_SEQS.items():
            target = args.data / "tum" / name
            if target.exists():
                continue
            download(f"{TUM}/{remote}.tgz", downloads / f"{name}.tgz")
            unpacked = args.data / "tum" / f"{name}.unpack"
            unpacked.mkdir(exist_ok=True)
            with tarfile.open(downloads / f"{name}.tgz") as archive:
                for member in archive:
                    if (member.isfile() or member.isdir()) and inside(unpacked, member.name):
                        archive.extract(member, unpacked)
            shutil.move(str(unpacked / Path(remote).name), str(target))
            unpacked.rmdir()
    print("data ready in", args.data)


if __name__ == "__main__":
    main()
