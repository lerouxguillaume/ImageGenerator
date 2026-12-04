#!/usr/bin/env bash
# Download the default upscaler models into upscalers/ (they are not in git:
# 5 to 70 MB each). Their description files, upscalers/<id>.json, are in git and
# name the source of each file. After this, a build copies them next to the
# binary. docs/10_pipeline/upscaler.md
set -euo pipefail
cd "$(dirname "$0")/../upscalers"
base="https://huggingface.co/baker76/upscale-models/resolve/main"
fetch() {  # fetch <remote name> <local id>
    if [ -s "$2.onnx" ]; then echo "$2.onnx: already there"; return; fi
    echo "$2.onnx: downloading"
    curl -fL --retry 3 -o "$2.onnx.part" "$base/$1"
    mv "$2.onnx.part" "$2.onnx"
}
fetch RealESRGAN_x4plus.onnx   realesrgan_x4plus
fetch RealESRGAN_anime_x4.onnx realesrgan_anime_x4
fetch RealESR_General_x4.onnx  realesr_general_x4
