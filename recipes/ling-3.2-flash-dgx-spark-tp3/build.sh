#!/usr/bin/env bash
# Build tensorfold-native from this checkout (two levels up) inside the stock NGC PyTorch 26.07 image
# (nvcc 13.x, sm_121) with Zig 0.17.0 from tools/. Output in this folder: out/native/bin/tensorfold-native,
# out/fatbin/*, out/native/lib/libtfgrammar.so. Run on node 0 with no model loaded (nvcc in parallel needs tens of GB
# of RAM).
#   JOBS=16 MEM=80g ./build.sh            # default steps: fatbins native
#   ./build.sh native                     # only the engine binary
# Licensed under the Apache License, Version 2.0 (see LICENSE at the repository root).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
SRC=$(cd ../.. && pwd)
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}
J=${JOBS:-16}; MEM=${MEM:-80g}
steps=${*:-fatbins native}
[[ -f $SRC/build.zig ]] && [[ -x tools/zig-aarch64-linux-0.17.0/zig ]] && [[ -s lib/libtfgrammar.so ]] \
  || { echo "run ./setup.sh first" >&2; exit 1; }
mkdir -p cache out/native/lib
docker rm -f ling-tf-build >/dev/null 2>&1 || true
docker run --rm --name ling-tf-build --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e ZIG_GLOBAL_CACHE_DIR=/work/cache/zig-global -e ZIG_LOCAL_CACHE_DIR=/src/.zig-cache \
  --memory="$MEM" --memory-swap="$MEM" -v "$SRC:/src" -v "$PWD:/work" -w /src --entrypoint bash \
  "$IMAGE" -c "/work/tools/zig-aarch64-linux-0.17.0/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast \
    --prefix /work/out -j$J $steps"
cp lib/libtfgrammar.so out/native/lib/
ls -la out/native/bin out/native/lib
echo "next: ./run.sh secret (once) && ./run.sh start   (or ./serve.sh under a process supervisor)"
