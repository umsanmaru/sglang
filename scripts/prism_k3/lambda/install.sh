#!/bin/bash
set -eo pipefail
cd ~/k3
t0=$(date +%s); step(){ echo "=== STEP $1 (t+$(( $(date +%s)-t0 ))s) ==="; }
step miniforge
curl -fsSL -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash /tmp/miniforge.sh -b -p $HOME/miniconda3
source $HOME/miniconda3/etc/profile.d/conda.sh
step conda-env
conda create -n prism-k3 --override-channels -c conda-forge python=3.12 -y
conda activate prism-k3
conda install --override-channels -c conda-forge libhwloc numactl libxml2-devel -y
step clone
git clone -b ${SGLANG_BRANCH:-perf/prism-k3-fast-load} https://github.com/umsanmaru/sglang.git sglang-k3
git clone -b prism-orchestration https://github.com/umsanmaru/ktransformers.git ktransformers
(cd ktransformers && git submodule update --init third_party/llama.cpp third_party/pybind11)
git -C sglang-k3 rev-parse HEAD; git -C ktransformers rev-parse HEAD
step sglang
(cd sglang-k3 && SGLANG_BUILD_RUST_EXTS=none pip install -e python)
step kt-kernel
cd ktransformers/kt-kernel
export CPUINFER_USE_CUDA=1
export CUDA_HOME=/usr
export PIP_NO_DEPS=1
export PKG_CONFIG_PATH=$CONDA_PREFIX/lib/pkgconfig
export CMAKE_ARGS="-DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_LIBRARY_PATH=$CONDA_PREFIX/lib -DCMAKE_INCLUDE_PATH=$CONDA_PREFIX/include"
./install.sh build
cd ../..
step verify
python -c "import torch; print(torch.__version__)"
python -c "from kt_kernel import kt_kernel_ext as k; print(k.__cpu_variant__, k.moe.TileK2MXFP4_MOE)"
step INSTALL_OK
