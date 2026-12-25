# syntax=docker/dockerfile:1
# PROFusion (ICRA 2026): pose regression network + randomized optimization and TSDF fusion on CUDA.
#
# Build (no GPU needed; set CUDA_ARCH to the compute capability of your card, e.g. 8.6 for RTX 30xx, 8.9 for RTX 40xx;
# `nvidia-smi --query-gpu=compute_cap --format=csv` prints it):
#   docker build --build-arg CUDA_ARCH=8.6 -t profusion:demo .
# Weights (2.2 GB) and the three ETH3D sequences (0.7 GB); add --tum for the TUM RGB-D sequences (4 GB more):
#   python3 docker/demo/fetch_data.py $PWD/data
# Demo (needs an NVIDIA GPU with about 8 GB free): the three camera_shake sequences of Table IV:
#   mkdir -p out && docker run --rm --gpus all --user "$(id -u):$(id -g)" \
#     -v $PWD/data:/data:ro -v $PWD/out:/out profusion:demo
# Options: -e RUNS=3 (runs per sequence), -e STRICT=1 (exit code 0 only if all criteria are met)

############################ builder ############################
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS builder
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG CUDA_ARCH=8.6
ARG JOBS=3
ARG OPENCV_VERSION=4.12.0
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake curl ca-certificates libeigen3-dev libjpeg-turbo8-dev libpng-dev libtiff-dev \
      pkg-config pybind11-dev python3-dev python3-venv zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --retries 20 --timeout 60 \
      torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
RUN /opt/venv/bin/pip install --no-cache-dir --retries 20 \
      numpy==1.26.4 scipy==1.14.1 tqdm==4.67.1 "huggingface-hub==0.27.1" safetensors==0.4.5 "setuptools<75"

# OpenCV with CUDA: only the modules listed in assets/install_from_source.md
WORKDIR /tmp/opencv
RUN curl -fsSL --retry 10 --retry-all-errors -o cv.tgz \
        "https://github.com/opencv/opencv/archive/${OPENCV_VERSION}.tar.gz" \
    && curl -fsSL --retry 10 --retry-all-errors -o contrib.tgz \
        "https://github.com/opencv/opencv_contrib/archive/${OPENCV_VERSION}.tar.gz" \
    && tar -xzf cv.tgz && tar -xzf contrib.tgz && rm cv.tgz contrib.tgz
RUN cmake -S "opencv-${OPENCV_VERSION}" -B build \
      -D CMAKE_BUILD_TYPE=RELEASE -D CMAKE_INSTALL_PREFIX=/opt/opencv -D BUILD_SHARED_LIBS=ON \
      -D WITH_GTK=OFF -D WITH_FFMPEG=OFF -D WITH_OPENEXR=OFF -D WITH_CUDA=ON -D WITH_CUDNN=OFF \
      -D CUDA_ARCH_BIN="${CUDA_ARCH}" -D CUDA_ARCH_PTX= -D ENABLE_FAST_MATH=ON -D CUDA_FAST_MATH=ON \
      -D OPENCV_DNN_CUDA=OFF -D BUILD_TESTS=OFF -D BUILD_PERF_TESTS=OFF -D BUILD_EXAMPLES=OFF \
      -D BUILD_opencv_apps=OFF -D BUILD_JAVA=OFF -D BUILD_opencv_python2=OFF -D BUILD_opencv_python3=ON \
      -D PYTHON3_EXECUTABLE=/opt/venv/bin/python -D PYTHON3_PACKAGES_PATH=/opt/venv/lib/python3.10/site-packages \
      -D PYTHON3_NUMPY_INCLUDE_DIRS=/opt/venv/lib/python3.10/site-packages/numpy/core/include \
      -D OPENCV_EXTRA_MODULES_PATH="/tmp/opencv/opencv_contrib-${OPENCV_VERSION}/modules" \
      -D BUILD_LIST=core,imgproc,imgcodecs,cudev,cudaarithm,cudafilters,cudawarping,cudaimgproc,python3
RUN cmake --build build -j"${JOBS}"
RUN cmake --install build && rm -rf /tmp/opencv

# Optional CUDA kernels for RoPE ("Acceleration" in the README); "-arch=native" would ask the GPU during the build
WORKDIR /opt/PROFusion
COPY pose_regression/modules/pos_embed/curope /tmp/curope
RUN sed -i "s/\"-arch=native\"/'-gencode', 'arch=compute_${CUDA_ARCH/./},code=sm_${CUDA_ARCH/./}'/" /tmp/curope/setup.py \
    && cd /tmp/curope && CUDA_HOME=/usr/local/cuda FORCE_CUDA=1 /opt/venv/bin/python setup.py build_ext --inplace

# PROFusion itself: only the architecture (CMakeLists.txt, line 30) is changed, as the README asks
COPY . /opt/PROFusion
RUN cp /tmp/curope/*.so pose_regression/modules/pos_embed/curope/ \
    && sed "s/compute_80,code=sm_80/compute_${CUDA_ARCH/./},code=sm_${CUDA_ARCH/./}/" CMakeLists.txt > /tmp/CMakeLists.txt \
    && mv /tmp/CMakeLists.txt CMakeLists.txt \
    && CONDA_PREFIX=/usr cmake -S . -B build -D CMAKE_PREFIX_PATH=/opt/opencv \
    && cmake --build build -j2 \
    && find build -mindepth 1 -maxdepth 1 ! -name '*.so' -exec rm -rf {} +
# NPP libraries that OpenCV needs at run time
RUN mkdir -p /opt/npp && cp -a /usr/local/cuda/lib64/libnpp{c,ial,icc,idei,if,ig,im,ist,itc}.so* /opt/npp/

############################ runtime ############################
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      libjpeg-turbo8 libpng16-16 libpython3.10 libtiff5 python3 zlib1g \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/opencv/lib /opt/opencv/lib
COPY --from=builder /opt/npp /opt/npp
COPY --from=builder /opt/PROFusion /opt/PROFusion
ENV PATH=/opt/venv/bin:$PATH \
    LD_LIBRARY_PATH=/opt/opencv/lib:/opt/npp:/opt/venv/lib/python3.10/site-packages/nvidia/cublas/lib:/opt/venv/lib/python3.10/site-packages/nvidia/cufft/lib \
    HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PROFUSION_DATA=/data PROFUSION_OUT=/out
RUN useradd -m demo && mkdir -p /out /opt/PROFusion/siyan824 && chown demo /out \
    && ln -s /data/weights /opt/PROFusion/siyan824/profusion_pr
WORKDIR /opt/PROFusion
USER demo
CMD ["python", "docker/demo/run_demo.py"]
