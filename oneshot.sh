#!/usr/bin/env bash
# One shot on a DGX Spark (GB10, aarch64, NVIDIA driver R580+ / CUDA 13):
#   1. download RadixArk/Qwen4-35B-A3B-NVFP4 (44 GiB) and RadixArk/Qwen4-35B-A3B-Dflash2 (0.75 GiB)
#   2. make the folder the server reads (the shards plus the checkpoint's tokenizer-compat/ tokenizer.json and template)
#   3. install the prebuilt server binary from this repo's release (or --build to compile it)
#   4. start the server with the DFlash2 drafter
# Usage: ./oneshot.sh [--build] [--no-start] [--loop] [--models DIR]
#   --loop   also fetch the Looped-Qwen4 adapter (two 23 MB bundles) and start with it at depth 3 (optional; see README)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO=drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark
TAG=v1.2
BUNDLE=tf-qwen4-35b-a3b-dgx-spark-linux-aarch64-v1.2.tar.gz
BUNDLE_SHA256=e231c2e961c7e863b335ef1e009aed4ff9e24c4cac562f8f6c37a800dfdeed3b
BUILD=0; START=1; LOOP=0; MODELS="${MODELS:-$HERE/models}"
while [ $# -gt 0 ]; do case "$1" in
  --build) BUILD=1 ;; --no-start) START=0 ;; --loop) LOOP=1 ;; --models) MODELS="$2"; shift ;;
  *) sed -n 2,8p "$0"; exit 1 ;; esac; shift; done
command -v hf > /dev/null || { echo "the Hugging Face CLI is needed: pip install -U huggingface_hub"; exit 1; }
[ "$(uname -m)" = aarch64 ] || echo "warning: the prebuilt binary is linux-aarch64 for sm_121 (GB10); use --build elsewhere"
mkdir -p "$MODELS"
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$MODELS/Qwen4-35B-A3B-NVFP4"
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$MODELS/Qwen4-35B-A3B-Dflash2"
if [ "$LOOP" = 1 ]; then
  A="$MODELS/Looped-Qwen4-35B-A3B"
  if [ ! -f "$A/mlx/default_t3/loop_adapter_mlx.safetensors" ] || [ ! -f "$A/mlx/default_t2/loop_adapter_mlx.safetensors" ]; then
    hf download sliderforthewin/Looped-Qwen4-35B-A3B --include "mlx/default_t2/*" --include "mlx/default_t3/*" --local-dir "$A"
  fi
fi
# the folder the server reads: the NVFP4 shards and configs, plus a standard tokenizer.json and chat template
S="$MODELS/serve"; mkdir -p "$S"
for f in "$MODELS"/Qwen4-35B-A3B-NVFP4/*.safetensors "$MODELS"/Qwen4-35B-A3B-NVFP4/*.json; do ln -sfn "$f" "$S/$(basename "$f")"; done
for f in "$MODELS"/Qwen4-35B-A3B-NVFP4/tokenizer-compat/*; do ln -sfn "$f" "$S/$(basename "$f")"; done
if [ "$BUILD" = 1 ]; then
  "$HERE/scripts/build.sh"
else
  T="$(mktemp -d)"
  curl -fL -o "$T/$BUNDLE" "https://github.com/$REPO/releases/download/$TAG/$BUNDLE"
  echo "$BUNDLE_SHA256  $T/$BUNDLE" | sha256sum -c -
  tar -xzf "$T/$BUNDLE" -C "$T"
  mkdir -p "$HERE/bin"
  cp "$T"/tf-qwen4-35b-a3b-dgx-spark/bin/tensorfold-native "$HERE/bin/tensorfold-native.new"
  mv -f "$HERE/bin/tensorfold-native.new" "$HERE/bin/tensorfold-native"
  rm -rf "$T"
fi
"$HERE/bin/tensorfold-native" --version
if [ "$START" = 1 ]; then
  if [ "$LOOP" = 1 ]; then MODELS="$MODELS" "$HERE/scripts/serve.sh" start --loop; else MODELS="$MODELS" "$HERE/scripts/serve.sh" start; fi
fi
