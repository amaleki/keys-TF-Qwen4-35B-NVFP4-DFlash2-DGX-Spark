#!/usr/bin/env bash
# One shot on a DGX Spark (GB10, aarch64, NVIDIA driver R580+ / CUDA 13):
#   1. download RadixArk/Qwen4-35B-A3B-NVFP4 (44 GiB) and RadixArk/Qwen4-35B-A3B-Dflash2 (0.75 GiB)
#   2. make the folder the server reads (the shards plus the checkpoint's tokenizer-compat/ tokenizer.json and template)
#   3. install the prebuilt server binary from this repo's release (or --build to compile it)
#   4. start the server with the DFlash2 drafter
# Usage: ./oneshot.sh [--build] [--no-start] [--models DIR]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO=drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark
TAG=v1.1
BUNDLE=tf-qwen4-35b-a3b-dgx-spark-linux-aarch64-v1.1.tar.gz
BUNDLE_SHA256=1bb41f5459b6e4340d7f89dc3e1ccdc3c8a12b17f17b5b317573955bce291712
BUILD=0; START=1; MODELS="${MODELS:-$HERE/models}"
while [ $# -gt 0 ]; do case "$1" in
  --build) BUILD=1 ;; --no-start) START=0 ;; --models) MODELS="$2"; shift ;;
  *) sed -n 2,7p "$0"; exit 1 ;; esac; shift; done
command -v hf > /dev/null || { echo "the Hugging Face CLI is needed: pip install -U huggingface_hub"; exit 1; }
[ "$(uname -m)" = aarch64 ] || echo "warning: the prebuilt binary is linux-aarch64 for sm_121 (GB10); use --build elsewhere"
mkdir -p "$MODELS"
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$MODELS/Qwen4-35B-A3B-NVFP4"
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$MODELS/Qwen4-35B-A3B-Dflash2"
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
[ "$START" = 1 ] && MODELS="$MODELS" "$HERE/scripts/serve.sh" start
