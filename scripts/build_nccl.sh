#!/bin/bash
# Isolated Linux arm64 build. The library lives inside the release only.
set -euo pipefail
cd /work
test "$(uname -m)" = aarch64
test "$(id -u)" -ne 0
export HOME=/work/home TMPDIR=/work/tmp
mkdir -p "$HOME" "$TMPDIR" release/lib release/share/doc/nccl
printf 'build-stage prerequisites\n'
sha256sum --quiet -c SHA256SUMS
python3 -I -B nccl_ports.py /work/nccl
printf 'build-stage nccl\n'
make -C nccl/src -j4 lib CUDA_HOME=/usr/local/cuda \
    NVCC_GENCODE='-gencode=arch=compute_121,code=sm_121'
cp nccl/LICENSE.txt nccl/ThirdPartyNotices.txt release/share/doc/nccl/
cp -L nccl/build/lib/libnccl.so.2.32.7 release/lib/libnccl.so.2
cd release
sha256sum lib/libnccl.so.2 share/doc/nccl/* >SHA256SUMS
sha256sum --quiet -c SHA256SUMS
printf 'build-stage complete\n'
