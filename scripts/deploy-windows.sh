#!/usr/bin/env bash
# Copy the Windows build (build-windows/, made by scripts/build-windows.sh) to the
# app folder on the share, where it is run and where QA works from.
# Usage:
#   bash scripts/deploy-windows.sh          # what would be copied; copies nothing
#   bash scripts/deploy-windows.sh --go     # the copy, then its checks
#
# The app folder is $DEPLOY_DIR when set, or the path below. It must be there:
# the script makes no folder, so a first install starts with a mkdir by hand.
# The detectors and the upscalers come with the build; the models do not: they
# are imported there, from the window or with the import command.
#
# What is left out is listed here and nowhere else. Until 2026-12-12 the command
# was typed by hand from a note; on 2026-12-11 its list had `config.json` without
# the leading slash, rsync dropped every file of that name (the 10 of
# hf_configs/, now in engine/convert/), every import and training failed and QA pass 35 stopped
# there. A pattern that starts with a slash names one path at the top of the
# build folder; one without names that file or folder wherever it is.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
build="$root/build-windows"
dest="${DEPLOY_DIR:-/mnt/c/Users/guill/Desktop/shared_vm/image-generation}"
tasklist=/mnt/c/Windows/System32/tasklist.exe

go=false
for arg in "$@"; do
    case "$arg" in
        --go) go=true ;;
        *) echo "Unknown option: $arg (known: --go)"; exit 1 ;;
    esac
done

excludes=(
    # The user's own: the app's settings (this one file, not the config.json of
    # engine/convert/hf_configs/), the images made, the models imported.
    --exclude=/config.json
    --exclude=/assets
    --exclude=/models/imported
    --exclude='*.log'
    # The runs' logs and crash dumps (written by the app, never deployed or
    # removed by a deploy).
    --exclude=/logs
    # The build's own files.
    --exclude=/CMakeFiles
    --exclude=/CMakeCache.txt
    --exclude=/Makefile
    --exclude=/cmake_install.cmake
    --exclude=/compile_commands.json
    --exclude=/generated
    --exclude=/.compiler
    # Qt's build files (the QML module's own, moc's, the type registration's).
    --exclude=/.qt
    --exclude=/.rcc
    --exclude=/window_qml
    --exclude='/*_autogen'
    --exclude=/meta_types
    --exclude=/qmltypes
    --exclude='/*.qmltypes'
    --exclude='/*.cpp'
    --exclude='/*.qrc'
    --exclude='/*.a'
    # Made on each machine.
    --exclude=__pycache__
    --exclude='/scripts/golden/goldens/*/*.png'
)

fail() { echo "deploy: $*" >&2; exit 1; }

# ── What is about to be shipped ────────────────────────────────────────────────
[ -f "$build/image_generator.exe" ] || fail "no $build/image_generator.exe (run scripts/build-windows.sh first)"
[ -d "$dest" ] || fail "the app folder is not there: $dest"

built="$(sed -n 's/^#define BUILD_COMMIT "\(.*\)"$/\1/p' "$build/generated/BuildInfo.hpp" 2>/dev/null || true)"
head="$(git -C "$root" rev-parse --short HEAD)"
echo "Build: commit ${built:-unknown}, exe of $(date -r "$build/image_generator.exe" '+%Y-%m-%d %H:%M')"
echo "To:    $dest"
if [ "$built" != "$head" ]; then
    echo "WARNING: the build is of ${built:-an unknown commit}, the repository is at $head."
fi
if [ -n "$(git -C "$root" status --porcelain)" ]; then
    echo "WARNING: uncommitted changes; the build's commit may not say what is in it."
fi

settings_hash() {
    if [ -f "$dest/config.json" ]; then sha256sum "$dest/config.json" | cut -d' ' -f1; else echo none; fi
}

if ! $go; then
    echo
    echo "Dry run: what --go would copy (nothing is copied now)."
    rsync -rt -n --itemize-changes "${excludes[@]}" "$build/" "$dest/"
    echo
    echo "Dry run done. The copy: bash scripts/deploy-windows.sh --go"
    exit 0
fi

# ── The app must be closed ─────────────────────────────────────────────────────
# Running, its DLLs are locked ("Text file busy"), and an import would have its
# scripts replaced under its Python process. Windows tools are not on the WSL
# PATH: without its full path tasklist finds nothing and says so to nobody.
[ -x "$tasklist" ] || fail "cannot tell whether the app runs: $tasklist is not there"
if "$tasklist" /NH /FI "IMAGENAME eq image_generator.exe" | grep -qi image_generator; then
    fail "image_generator.exe is running on Windows: close it first"
fi

# ── The copy ───────────────────────────────────────────────────────────────────
before="$(settings_hash)"
rsync -rt --itemize-changes "${excludes[@]}" "$build/" "$dest/"
# The guide of the features, for an agent that has no source (QA).
cp "$root/docs/feature_guide.md" "$dest/FEATURES.md"

# ── The checks ─────────────────────────────────────────────────────────────────
status=0

after="$(settings_hash)"
if [ "$before" != "$after" ]; then
    echo "FAILED: the app's settings (config.json) changed: $before before, $after after." >&2
    status=1
fi

cmp -s "$build/image_generator.exe" "$dest/image_generator.exe" \
    || { echo "FAILED: the exe on the share is not the one built." >&2; status=1; }

# scripts/ and engine/ compared file by file, without the exclude list above:
# this is the check that would have caught the deploy of 2026-12-11. A file only
# on the share is said and is no failure (nothing is removed there). Logs and
# golden images are left out by the copy on purpose, so their absence is no
# difference.
for folder in scripts engine; do
    differences="$(diff -rq -x __pycache__ -x '*.log' "$build/$folder" "$dest/$folder" \
        | grep -v -E '/scripts/golden/goldens/.*\.png|goldens/[^/]*: [^/]*\.png$' || true)"
    missing="$(printf '%s\n' "$differences" | grep -v -F "Only in $dest" | grep -v '^$' || true)"
    extra="$(printf '%s\n' "$differences" | grep -F "Only in $dest" || true)"
    if [ -n "$missing" ]; then
        echo "FAILED: $folder/ on the share is not the build's:" >&2
        printf '%s\n' "$missing" >&2
        status=1
    fi
    if [ -n "$extra" ]; then
        echo "On the share only (left there):"
        printf '%s\n' "$extra"
    fi
done

if [ "$status" -eq 0 ]; then
    echo "Deployed: commit ${built:-unknown}; settings untouched, exe, scripts/ and engine/ as built."
    echo "Not checked here: that the exe starts (run its --version on Windows)."
fi
exit "$status"
