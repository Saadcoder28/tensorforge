#!/usr/bin/env bash
# Installs the CUDA compiler, runtime and cuBLAS into a directory, without root and without a GPU.
# This is enough to build TensorForge's CUDA backend, not to run it: that needs an NVIDIA driver.
#
# usage: tools/install_cuda_toolkit.sh DIRECTORY    (Linux x86-64, about 1.5 GB)
set -euo pipefail

target=${1:?usage: $0 DIRECTORY}
version=12.9
micromamba=micromamba-2.10.0-1.tar.bz2
sha256=ac4e93e4e20c41525042e7c789efc6a3a615a954dfed52afebe83ddafe4199ad

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl -fsSL --retry 3 -o "$work/$micromamba" \
  "https://conda.anaconda.org/conda-forge/linux-64/$micromamba"
echo "$sha256  $work/$micromamba" | sha256sum --check --quiet
tar -xjf "$work/$micromamba" -C "$work" bin/micromamba
MAMBA_ROOT_PREFIX=$work/root "$work/bin/micromamba" create --yes --quiet --prefix "$target" \
  --override-channels --channel conda-forge \
  cuda-nvcc-tools=$version cuda-nvcc-impl=$version cuda-cudart-dev=$version \
  libcublas-dev=$version
echo "Installed. Now run: export PATH=$(cd "$target" && pwd)/bin:\$PATH"
