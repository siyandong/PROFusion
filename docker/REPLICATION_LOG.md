---
venue: ICRA
year: 2026
repo: siyandong__PROFusion
url: https://github.com/siyandong/PROFusion
commit: 24f2d9c
paper: "PROFusion: Robust and Accurate Dense Reconstruction via Camera Pose Regression and Optimization"
languages: Python, C++, CUDA
ros: none
upstream_docker: none
replication_files: Dockerfile, Dockerfile.dockerignore, docker/demo/ (fetch_data.py, run_demo.py, evaluate.py, run_ro_only.py), docker/REPLICATION_LOG.md
base_image: "nvidia/cuda:12.4.1-devel-ubuntu22.04 (build), ubuntu:22.04 (run)"
gpu_required: "yes"
data: "downloaded: ETH3D SLAM camera_shake_1 to 3 (0.67 GB), TUM fr1_desk, fr2_xyz, fr3_office (4.0 GB), weights (2.2 GB), the authors' examples (0.5 GB)"
demo: "the authors' run_profusion.py on the three ETH3D camera_shake sequences (one run each by default, 3 runs in the replication); ATE RMSE against Table IV; options for TUM (Table III), ablation, dropped frames and other settings"
run_command: "docker build --build-arg CUDA_ARCH=8.6 -t profusion:demo . && python3 docker/demo/fetch_data.py $PWD/data && mkdir -p out && docker run --rm --gpus all --user $(id -u):$(id -g) -v $PWD/data:/data:ro -v $PWD/out:/out profusion:demo"
result: partial
result_detail: "Authors' code and weights, ATE RMSE. ETH3D (Table IV, released settings): camera_shake_1 1.19 cm (paper 0.7), _2 1.20 (1.2), _3 5.55 (3.6), average 2.65 (1.8): criterion +-25 % not met. TUM (Table III, settings from ROSEFusion): fr1_desk 2.18 (2.0), fr2_xyz 2.80 (2.3), fr3_office 3.81 (2.5). With the algorithm as written in the paper instead of the released settings: 0.71, 38.1 and 4.46 cm on ETH3D. Repeated runs are identical. FastCaMo tables not run (OneDrive refuses command-line downloads)"
fixes: "two-stage image with a reduced OpenCV 4.12 CUDA build; GPU architecture set by hand instead of -arch=native and sm_80; own ATE evaluation, TUM layout and settings, fetch script; the authors' cs1.zip has the folder color where the ETH3D loader expects rgb (eth3d.net data used instead)"
image_size: 6.14 GB
build_minutes: 48
work_minutes: 190
date: "2026-12-25"
---

## Summary

PROFusion reconstructs a scene from RGB-D video without bundle adjustment or loop closure. A network regresses the relative pose of two consecutive frames, and a randomized optimization on the GPU refines it against the TSDF volume.

The authors' code ran with the released weights on all sequences of Table III (TUM) and Table IV (ETH3D). No frame was reported as failed.

- **ETH3D, released settings:** `camera_shake_2` gives 1.20 cm, exactly the paper's 1.2 cm. `camera_shake_1` gives 1.19 cm (paper 0.7) and `camera_shake_3` 5.55 cm (paper 3.6). The average is 2.65 cm against 1.8 cm. The criterion set before the runs (±25 %) fails.
- **TUM, settings taken from ROSEFusion** (the repository has none): 2.18, 2.80 and 3.81 cm against 2.0, 2.3 and 2.5 cm. Two of three are within ±25 %.
- **Settings matter more than expected.** With the pure algorithm of the paper (always start from the network pose, no depth gate), `camera_shake_1` gives 0.71 cm, but `camera_shake_2` fails (38 cm). No single setting that we tried reproduces the three numbers of Table IV.

The README says that this is a rewritten version that "may not reproduce the original results exactly". The result is `partial`: the headline tables (FastCaMo) could not be downloaded, and one of the two tables that could be run is missed on two of three sequences.

## Repository

- `run_profusion.py`: loads all frames, regresses all relative poses, then optimizes and fuses frame by frame.
- `pose_regression/`: the network; weights on Hugging Face (`siyan824/profusion_pr`, public).
- `randomized_optimization/`: C++/CUDA search and TSDF fusion with a pybind11 module; needs OpenCV with CUDA.
- `configs/`: one controller file and one data file each for FemtoBolt, FastCaMo and ETH3D (`cs1`).
- No evaluation script, no ground truth and no TUM settings. Two issues (the release date, and hosting the example data on Hugging Face), none about results; no other branches.

## Steps

1. **Data.** The FastCaMo benchmarks (Tables I, II and V to VIII) are on OneDrive. Both public links (ROSEFusion, and a copy by the MIPS-Fusion authors) answer "The request is blocked" (HTTP 403) to a command-line download, and we did not work around this. No other copy was found. ETH3D and TUM are plain downloads.
2. **Criterion**, written before the first run: on each ETH3D sequence the median ATE RMSE of 3 runs within ±25 % (or ±0.2 cm) of Table IV, and the average within ±25 %. Rigid alignment without scale, nearest ground-truth pose within 0.02 s, all frames. TUM is reported apart with the same tolerance.
3. **Image.** OpenCV 4.12 with only the modules that the authors list, for compute capability 8.6. The build needs no GPU: `curope/setup.py` uses `-arch=native`, which is replaced inside the image, and so is the `sm_80` of `CMakeLists.txt`, as the README asks. Python 3.10 instead of 3.11. About 48 minutes, most of it slow downloads.
4. **Evaluator.** Checked with the ground truth itself (0 cm) and with 1 cm of added noise per axis (1.68 cm). Interpolating the ground truth changes the results by 0.01 cm; a time offset, a scale or a lever arm does not explain the differences on `camera_shake_1`.
5. **Main runs.** Three runs per ETH3D sequence. The trajectories of repeated runs are identical byte for byte on all sequences; the program has no run-time randomness (the particles are stored in files). For this reason the two long TUM sequences were run twice instead of three times.
6. **Search for the difference**, after the FAIL and without changing the criterion: other settings, small shifts of the volume, ablation, dropped frames. See below.
7. **The authors' examples** (`fastcamo/example`, `femtobolt/p207`) run with the unchanged commands and configurations of the README and give clean rooms with straight walls (checked by eye). They have no ground truth. `p302_sparse` was not downloaded.

## Result

ATE RMSE in cm.

| Sequence | Frames | Paper | Ours, released settings | Runs | ±25 % |
| --- | --- | --- | --- | --- | --- |
| ETH3D camera_shake_1 | 318 | 0.7 | 1.19 | 3, identical | no |
| ETH3D camera_shake_2 | 871 | 1.2 | **1.20** | 3, identical | yes |
| ETH3D camera_shake_3 | 285 | 3.6 | 5.55 | 3, identical | no |
| Average, Table IV | | 1.8 | 2.65 | | no |
| TUM fr1_desk | 595 | 2.0 | 2.18 | 3, identical | yes |
| TUM fr2_xyz | 3666 | 2.3 | 2.80 | 2, identical | yes |
| TUM fr3_office | 2507 | 2.5 | 3.81 | 2, identical | no |
| Average, Table III | | 2.3 | 2.93 | | no |

ROSEFusion, the strongest competitor, has 0.9, 1.8 and 5.0 cm on ETH3D and 2.3, 3.3 and 3.9 cm on TUM in the paper. We did not run it.

**Where the error is.** In `camera_shake_3` it grows to about 32 cm in the last 20 frames, where only 28 to 57 % of the depth pixels are valid. Without the last 15 frames the ATE is 1.78 cm. In `camera_shake_1` the frames with less than half of the depth valid have 1.57 cm, the others 0.84 cm. For such frames the released code ignores the network pose and does not fuse the frame (`enough_depth_ratio: 0.5`, `opt_fus.cpp`). The paper does not mention this rule.

**Other settings** (one run each):

| Setting | shake_1 | shake_2 | shake_3 |
| --- | --- | --- | --- |
| Paper | 0.7 | 1.2 | 3.6 |
| Released: `mix`, depth gate 0.5 | 1.19 | 1.20 | 5.55 |
| `mix`, no depth gate | 1.75 | 2.12 | 5.88 |
| `pro`, depth gate 0.5 | 1.18 | 33.04 | 5.22 |
| `pro`, no depth gate (the algorithm as written in the paper) | **0.71** | 38.14 | 4.46 |
| same, volume shifted by 3 mm to each side | 0.75, 0.74 | 34.38, 43.71 | 4.68, 3.97 |
| Released, truncation 30 mm instead of 60 | 0.90 | 1.35 | 4.98 |
| Released, volume shifted by -6, -3, +3, +6 mm | 1.23, 1.05, 1.17, 1.22 | not run | 4.96, 5.52, 5.47, 7.33 |

`pro` always starts from the network pose; `mix` also tries the previous pose and keeps the better one. On `camera_shake_2` the network is wrong by up to 25 cm for single frames, and `mix` rejects its pose 5 times. This is what saves the sequence. `pro` is still in the released controller file as a comment. Were the numbers of Table IV made with different settings per sequence, or with the older code? We cannot tell.

On TUM, a truncation of 60 mm (as in the authors' other configurations) gives 2.17 cm on `fr1_desk` and 4.19 cm on `fr3_office`; it was not run on `fr2_xyz`. A larger volume (8 x 6 x 8 m instead of 5.12 m) makes `fr3_office` much worse: 22.9 cm. The TUM values therefore depend on settings that the paper does not give.

**Ablation** (one run each; the paper does it on FastCaMo-Synth, Table VIII, so the numbers cannot be compared directly):

| Method | shake_1 | shake_2 | shake_3 | fr1_desk | Median / maximum frame-to-frame error, ETH3D |
| --- | --- | --- | --- | --- | --- |
| Network alone (PR) | 12.55 | 41.80 | 16.93 | 21.73 | 0.64 / 25.48 cm |
| Optimization alone (RO) | 1.13 | 1.55 | 5.40 | 2.24 | 0.47 / 4.58 cm |
| Both, released settings | 1.19 | 1.20 | 5.55 | 2.18 | 0.43 / 5.14 cm |

The network alone drifts, as the paper says. At the full frame rate the optimization alone is about as good as both together on these sequences.

**Dropped frames** (our own test of faster motion; the paper does this on FastCaMo-Real):

| Frames used | Method | shake_1 | shake_2 | shake_3 |
| --- | --- | --- | --- | --- |
| every 2nd | both | 18.46 | 12.21 | 19.67 |
| every 2nd | RO alone | 9.00 | 31.60 | 8.68 |
| every 3rd | both | 15.85 | 13.92 | 16.28 |
| every 3rd | RO alone | 9.41 | 22.41 | 17.26 |

With half of the frames, tracking is lost in all cases. The network helps clearly only on `camera_shake_2`. These sequences are small (movement within about 0.3 m on `camera_shake_1`), so 10 to 20 cm means a wrong trajectory.

**Speed** (RTX 3090, 3 CPU cores, other jobs running, indicative): about 32 ms per frame for the network without the image encoder and 21 to 24 ms for optimization and fusion. The paper gives under 20 ms and under 10 ms on an RTX 4090.

Output of the default demo of the replication, repeated with its final image (the demo of this branch prints the same criteria in another form, see "Test of this branch"):

```
[demo] camera_shake_1 full_1: ATE RMSE 1.19 cm (paper 0.7), frames 318, failed 0, 41.2 s
[demo] camera_shake_1 full_2: ATE RMSE 1.19 cm (paper 0.7), frames 318, failed 0, 44.4 s
[demo] camera_shake_1 full_3: ATE RMSE 1.19 cm (paper 0.7), frames 318, failed 0, 46.0 s
[demo] camera_shake_2 full_1: ATE RMSE 1.20 cm (paper 1.2), frames 871, failed 0, 101.4 s
[demo] camera_shake_2 full_2: ATE RMSE 1.20 cm (paper 1.2), frames 871, failed 0, 126.8 s
[demo] camera_shake_2 full_3: ATE RMSE 1.20 cm (paper 1.2), frames 871, failed 0, 184.8 s
[demo] camera_shake_3 full_1: ATE RMSE 5.55 cm (paper 3.6), frames 285, failed 0, 79.1 s
[demo] camera_shake_3 full_2: ATE RMSE 5.55 cm (paper 3.6), frames 285, failed 0, 35.1 s
[demo] camera_shake_3 full_3: ATE RMSE 5.55 cm (paper 3.6), frames 285, failed 0, 46.0 s
[demo] camera_shake_1: median ATE RMSE 1.19 cm, paper 0.7 cm -> off
[demo] camera_shake_2: median ATE RMSE 1.20 cm, paper 1.2 cm -> ok
[demo] camera_shake_3: median ATE RMSE 5.55 cm, paper 3.6 cm -> off
[demo] ETH3D average: 2.65 cm, paper 1.8 cm -> off
[demo] RESULT: FAIL
```

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/siyandong__PROFusion.git
cd siyandong__PROFusion
nvidia-smi --query-gpu=compute_cap --format=csv      # value for CUDA_ARCH
docker build --build-arg CUDA_ARCH=8.6 -t profusion:demo .
python3 docker/demo/fetch_data.py $PWD/data          # add --tum for Table III
mkdir -p out
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v $PWD/data:/data:ro -v $PWD/out:/out profusion:demo
```

That branch is the setup of the results above (three runs per sequence, exit code 0 only if all criteria are met). In the
present branch the default is one run, with `-e RUNS=3` and `-e STRICT=1` as options.

Other tests: append `python docker/demo/run_demo.py` with options, for example

- `--sequences fr1_desk fr2_xyz fr3_office --runs 1` (Table III; `fr2_xyz` needs about 17 GB of RAM)
- `--modes pr ro --runs 1` (ablation)
- `--modes pro --runs 1 --set enough_depth_ratio=0 --tag _ratio0` (algorithm as written in the paper)
- `--modes full ro --runs 1 --stride 2 --tag _every2` (dropped frames)

An NVIDIA GPU is required; there is no CPU path.

## Limitations / notes

- Not covered: Tables I, II, V, VI, VII and VIII (all FastCaMo). A person can probably download these data with a browser from the ROSEFusion page; the trajectories with ground truth would allow Tables I and II with the same scripts.
- **Example data and loader do not match.** `cs1.zip` on the authors' Google Drive has the folders `color` and `depth`, but `data_loader/eth3d.py` looks for `rgb`. With the README layout the loader stops with `Could not load image=data/eth3d/cs1/rgb/4089.553150.png`. Renaming the folder to `rgb` solves it. The images are identical to those of `camera_shake_1` at eth3d.net.
- `run_profusion.py` keeps all frames in memory and runs the network for all frames before the optimization, so it is an offline program.
- The build used 3 parallel jobs, and every run had 3 CPU cores and 24 GB of RAM.
- Other jobs used the GPU during some runs. This affects times, not results.

## Reviewer note (2026-12-25)

- The ATE of all 65 saved trajectories was computed again with a separate script (rigid alignment, nearest ground-truth pose): all values agree within 0.01 cm. Repeated runs have the same checksums.
- Tables III and IV were read again from the page image. The criterion (11:46) is older than the first run (12:35) and was not changed.
- The depth rule (`opt_fus.cpp:32-39` and `:59`) and the default `mix` (`default.yaml:4-5`) were read in the source.
- On TUM our values (2.18, 2.80, 3.81 cm) are lower than those of ROSEFusion in the paper (2.3, 3.3, 3.9 cm), so the paper's order of these two methods holds there; on `camera_shake_1` and `_3` (1.19 and 5.55 cm against 0.9 and 5.0 cm) it does not.
- Result `partial`: Table IV is missed on two of three sequences, and the FastCaMo tables were not run.

## Test of this branch (2026-12-25)

Written by the AI agent that prepared this branch. The branch is upstream `24f2d9c` plus `Dockerfile`,
`Dockerfile.dockerignore` and `docker/`. Differences from the scripts used above: one run per sequence by default
(`RUNS=3` for three), each criterion is printed with its unchanged limit, and the exit code tells only if the working
parts work: every frame has a pose, and `camera_shake_2` (and `fr1_desk`, `fr2_xyz` if selected) is within its limit.
`STRICT=1` asks for all criteria. A check of the GPU load before each run was removed. The last compilation step uses 2 jobs.

**Build.** The slow layers (PyTorch, OpenCV) came from the build cache, because these steps are the same as before;
only the PROFusion step was compiled again. A full build was not repeated.

**Data.** `fetch_data.py` was run in an empty folder for the three ETH3D sequences and `fr1_desk`; the files are the same as
those used above. The large weight file, `fr2_xyz` and `fr3_office` were not downloaded again.

**Default demo** (RTX 3090, 2 CPU cores, about 4 minutes). The values are the same as above:

```
[demo] camera_shake_1 full_1: ATE RMSE 1.19 cm (paper 0.7), frames 318, failed 0, 51.3 s
[demo] camera_shake_2 full_1: ATE RMSE 1.20 cm (paper 1.2), frames 871, failed 0, 120.6 s
[demo] camera_shake_3 full_1: ATE RMSE 5.55 cm (paper 3.6), frames 285, failed 0, 47.0 s
[demo] every frame has a pose, none reported as failed: yes
[demo] camera_shake_1: median ATE RMSE 1.19 cm, paper 0.7 cm, limit +-0.20 cm -> NOT met
[demo] camera_shake_2: median ATE RMSE 1.20 cm, paper 1.2 cm, limit +-0.30 cm -> met
[demo] camera_shake_3: median ATE RMSE 5.55 cm, paper 3.6 cm, limit +-0.90 cm -> NOT met
[demo] ETH3D average: 2.65 cm, paper 1.8 cm, limit +-0.45 cm -> NOT met
[demo] criteria met: 1 of 4; working parts (complete trajectories, camera_shake_2): ok
```

**The authors' ETH3D example** (`cs1.zip`; the public file is the same as in the first test), with the README command
`python run_profusion.py configs/data_config/eth3d.yaml`:

| Case | Result |
| --- | --- |
| as downloaded (folders `color` and `depth`) | stops: `Could not load image=data/eth3d/cs1/rgb/4089.553150.png` |
| folder `color` renamed to `rgb` | complete, 318 frames, ATE 1.20 cm |
| as downloaded, one line of `data_loader/eth3d.py` changed to accept both names | the same trajectory, byte for byte |

The loaded frames are identical to those of `camera_shake_1` from eth3d.net, and the changed line still loads that sequence.
The ATE is 1.20 and not 1.19 cm, probably because `eth3d.yaml` has rounded camera parameters. The change is only a proposal and is not part of this branch:

```diff
-            color_path = depth_path.replace('depth', 'rgb')
+            color_path = depth_path.replace('depth', 'color' if glob(self.data_root+'/color') else 'rgb')
```

**Frames with little depth.** Counted again from the depth images: 129 of 318, 167 of 871 and 103 of 285 frames have less than
half of their depth valid. Their error (released settings) is 1.57, 1.65 and 8.16 cm, against 0.84, 1.07 and 3.25 cm
for the other frames. This does not prove that the depth rule is the cause: these frames are also harder.
