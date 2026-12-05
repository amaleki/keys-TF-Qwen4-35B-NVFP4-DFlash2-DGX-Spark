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
# apply the patches the tree does not hold yet: none on a fresh clone, the first four on a v1.0 build tree, the first seven on a v1.1 build tree, all on a current one
PATCHES=("$HERE"/patches/*.patch)
git cat-file -e "$BASE^{commit}" 2>/dev/null || git fetch -q origin
if git merge-base --is-ancestor "$BASE" HEAD 2>/dev/null; then HAVE=$(git rev-list --count "$BASE..HEAD"); else HAVE=-1; fi
if [ "$HAVE" -gt 0 ] && [ "$HAVE" -le "${#PATCHES[@]}" ]; then
  # the tree's last commit must be the patch of that number, or it is not a tree this script made
  WANT="$(sed -n 's/^Subject: \[PATCH [0-9]*\/[0-9]*\] //p' "${PATCHES[$((HAVE - 1))]}" | head -1)"
  case "$(git log -1 --format=%s)" in "$WANT"*) ;; *) HAVE=-1 ;; esac
fi
if [ "$HAVE" -lt 0 ] || [ "$HAVE" -gt "${#PATCHES[@]}" ]; then
  git checkout -q "$BASE"
  HAVE=0
fi
if [ "$HAVE" -lt "${#PATCHES[@]}" ]; then
  git -c user.name=recipe -c user.email=recipe@localhost am "${PATCHES[@]:$HAVE}"
fi
echo "source: $BASE + $(git rev-list --count "$BASE..HEAD") of ${#PATCHES[@]} patches"
"$ZIG" build native -Doptimize=ReleaseFast -Dnvcc="$NVCC" -Dsm="$SM" -Dflashnext-shape=a3b --prefix zig-out-a3b
mkdir -p "$HERE/bin"
cp zig-out-a3b/native/bin/tensorfold-native "$HERE/bin/tensorfold-native.new"
mv -f "$HERE/bin/tensorfold-native.new" "$HERE/bin/tensorfold-native"
echo "built: $HERE/bin/tensorfold-native"
