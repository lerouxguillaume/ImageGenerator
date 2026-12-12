#!/usr/bin/env bash
# qt_probe for Windows, cross-built from Linux: build-qt-probe-windows/dist/ is
# the folder to copy to Windows and start qt_probe.exe from.
#   bash tools/qt_probe/build-windows.sh
# The kits: scripts/fetch_qt.sh. The compiler: docs/build_system.md, "The
# Windows cross-compiler".
set -e
cd "$(dirname "$0")/../.."
QT_VERSION="6.12.1"
QT_ROOT="${QT_ROOT:-$HOME/libs/qt}"
WIN_KIT="$QT_ROOT/$QT_VERSION/mingw_64"
HOST_KIT="$QT_ROOT/$QT_VERSION/gcc_64"
BUILD_DIR="$(pwd)/build-qt-probe-windows"
for kit in "$WIN_KIT" "$HOST_KIT"; do
    [ -d "$kit" ] || { echo "Missing: $kit (run scripts/fetch_qt.sh)"; exit 1; }
done

# Qt's toolchain file adds the kit to what CMake may find, then loads ours
# (the compiler, and a search closed to the Linux system's libraries).
cmake -S tools/qt_probe -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$WIN_KIT/lib/cmake/Qt6/qt.toolchain.cmake" \
    -DQT_CHAINLOAD_TOOLCHAIN_FILE="$(pwd)/cmake/toolchain-mingw64.cmake" \
    -DQT_HOST_PATH="$HOST_KIT"
cmake --build "$BUILD_DIR"
python3 tools/qt_probe/deploy_windows.py \
    "$BUILD_DIR/qt_probe.exe" tools/qt_probe "$WIN_KIT" "$HOST_KIT" "$BUILD_DIR/dist"
