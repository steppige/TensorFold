#!/usr/bin/env bash
# Fetch the tools build.sh needs. Run once on node 0 (aarch64). The engine source is this checkout (branch
# ling-3.2-flash-spark-tp3: ajensenwaud/TensorFold ling-850-f @536eb68b + the Ling TP3/MTP changes), two levels up.
#   tools/zig-...    Zig 0.17.0 for aarch64 (TensorFold's minimum_zig_version)
#   lib/             libtfgrammar.so from the TensorFold 1.3.10 linux-aarch64 release (structured output, tool calls)
# Licensed under the Apache License, Version 2.0 (see LICENSE at the repository root).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
SRC=$(cd ../.. && pwd)
ZIG=0.17.0
TFREL=1.3.10

[[ -f $SRC/build.zig && -f $SRC/zig/src/families/ling/mtp.zig ]] \
  || { echo "$SRC is not the ling-3.2-flash-spark-tp3 checkout (zig/src/families/ling/mtp.zig missing)" >&2; exit 1; }
echo "engine source: $SRC ($(git -C "$SRC" rev-parse --short HEAD 2>/dev/null || echo 'not a git checkout'))"

mkdir -p tools lib
if [[ ! -x tools/zig-aarch64-linux-$ZIG/zig ]]; then
  curl -fL "https://ziglang.org/download/$ZIG/zig-aarch64-linux-$ZIG.tar.xz" | tar -xJ -C tools
fi
tools/zig-aarch64-linux-$ZIG/zig version

if [[ ! -s lib/libtfgrammar.so ]]; then
  t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
  a=tensorfold-$TFREL-linux-aarch64.tar.gz
  (cd "$t" && curl -fLO "https://github.com/ashhart/TensorFold/releases/download/v$TFREL/$a" \
           && curl -fLO "https://github.com/ashhart/TensorFold/releases/download/v$TFREL/$a.sha256" \
           && sha256sum -c "$a.sha256" && tar -xzf "$a")
  cp "$t/tensorfold-$TFREL-linux-aarch64/lib/libtfgrammar.so" lib/
fi
ls -la lib/libtfgrammar.so
echo "next: ./build.sh"
