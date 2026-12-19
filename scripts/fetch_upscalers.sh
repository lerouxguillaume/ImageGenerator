#!/usr/bin/env bash
# Download the default upscaler models into upscalers/ (they are not in git:
# 5 to 70 MB each). Their description files, upscalers/<id>.json, are in git and
# name the source of each file. After this, a build copies them next to the
# binary.
#
# Each is Real-ESRGAN's own file (.pth, a pickle), converted once here to the
# .safetensors file the image engine reads (engine/convert/upscaler.py: read
# with torch's weights_only, no code of the file is run); the .pth is not kept.
#
#   scripts/fetch_upscalers.sh [PYTHON]
#
# PYTHON: one with the app's packages (torch, safetensors, spandrel). Default:
# the app's environment of a build, build-cuda/python_env or build/python_env.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
python="${1:-}"
if [ -z "$python" ]; then
    for candidate in "$root/build-cuda/python_env/bin/python" "$root/build/python_env/bin/python"; do
        if [ -x "$candidate" ]; then python="$candidate"; break; fi
    done
fi
if [ -z "$python" ]; then
    echo "No Python with the app's packages was found: give one as the first argument." >&2
    exit 1
fi
cd "$root/upscalers"
base="https://github.com/xinntao/Real-ESRGAN/releases/download"
fetch() {  # fetch <release/file> <local id>
    if [ -s "$2.safetensors" ]; then echo "$2.safetensors: already there"; return; fi
    echo "$2: downloading $1"
    curl -fL --retry 3 -o "$2.pth.part" "$base/$1"
    mv "$2.pth.part" "$2.pth"
    (cd "$root" && "$python" -m engine.convert.upscaler "upscalers/$2.pth" "upscalers/$2.safetensors")
    chmod 644 "$2.safetensors"
    rm -f "$2.pth"
}
fetch v0.1.0/RealESRGAN_x4plus.pth             realesrgan_x4plus
fetch v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth  realesrgan_anime_x4
fetch v0.2.5.0/realesr-general-x4v3.pth        realesr_general_x4
