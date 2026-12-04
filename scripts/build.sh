#!/usr/bin/env bash
# Build the 35B-shaped TensorFold CUDA server from source: upstream TensorFold at the pinned commit + this repo's patches.
# Needs Zig 0.17.0, CUDA 13 (nvcc) and git. Usage: scripts/build.sh [WORKDIR]   (default: ./build)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${1:-$HERE/build}"
BASE=c05d9ff3
ZIG="${ZIG:-zig}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
SM="${SM:-121}"
"$ZIG" version | grep -q '^0\.17\.' || { echo "Zig 0.17.x is required (found: $("$ZIG" version))"; exit 1; }
[ -x "$NVCC" ] || { echo "nvcc not found at $NVCC (set NVCC=...)"; exit 1; }
if [ ! -d "$WORK/TensorFold/.git" ]; then
  mkdir -p "$WORK"
  git clone https://github.com/ashhart/TensorFold.git "$WORK/TensorFold"
fi
cd "$WORK/TensorFold"
if ! git log -1 --format=%s | grep -q -- '--drafter runs a DFlash2 draft'; then
  git checkout -q "$BASE"
  git -c user.name=recipe -c user.email=recipe@localhost am "$HERE"/patches/*.patch
fi
"$ZIG" build native -Doptimize=ReleaseFast -Dnvcc="$NVCC" -Dsm="$SM" -Dflashnext-shape=a3b --prefix zig-out-a3b
mkdir -p "$HERE/bin"
cp zig-out-a3b/native/bin/tensorfold-native "$HERE/bin/tensorfold-native.new"
mv -f "$HERE/bin/tensorfold-native.new" "$HERE/bin/tensorfold-native"
echo "built: $HERE/bin/tensorfold-native"
