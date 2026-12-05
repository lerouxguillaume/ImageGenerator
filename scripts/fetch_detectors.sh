#!/usr/bin/env bash
# Download the default detector models into detectors/ (they are not in git:
# 450 MB together). Their description files, detectors/<id>/detector.json, are
# in git and name the source of each file. After this, a build copies them next
# to the binary. docs/10_pipeline/detection.md
set -euo pipefail
cd "$(dirname "$0")/../detectors"
fetch() {  # fetch <detector id> <file name> <url>
    if [ -s "$1/$2" ]; then echo "$1/$2: already there"; return; fi
    echo "$1/$2: downloading"
    curl -fL --retry 3 -o "$1/$2.part" "$3"
    mv "$1/$2.part" "$1/$2"
}
dwpose="https://huggingface.co/yzd-v/DWPose/resolve/main"
fetch dwpose yolox_l.onnx          "$dwpose/yolox_l.onnx"
fetch dwpose dw-ll_ucoco_384.onnx  "$dwpose/dw-ll_ucoco_384.onnx"
fetch depth_anything_v2_small depth_anything_v2_vits.onnx \
    "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
