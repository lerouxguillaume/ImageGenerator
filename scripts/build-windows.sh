#!/usr/bin/env bash
# Cross-compile for Windows from Linux using MinGW-w64.
# It asks for MinGW GCC 15 or newer, for Qt's libraries; Ubuntu 24.04's is 13.2
# (docs/build_system.md, "The compilers": which one, and how it was
# installed).
# Usage:
#   bash scripts/build-windows.sh                    # DirectML (default)
#   bash scripts/build-windows.sh --cuda             # CUDA GPU
#   bash scripts/build-windows.sh --genai            # DirectML + LLM prompt enhancer
#   bash scripts/build-windows.sh --cuda --genai     # CUDA + LLM prompt enhancer
#   bash scripts/build-windows.sh --cuda --genai --dml-check
#       the same, then the DirectML build compiled and linked in build-windows-dml/
#       (no zip, never deployed): nobody runs that build for now, and this keeps
#       its code compiling. Without --cuda the build is the DirectML one already.
set -e

# ── Mode selection ─────────────────────────────────────────────────────────────
USE_CUDA_BUILD=false
USE_GENAI_BUILD=false
DML_CHECK=false
for arg in "$@"; do
    case "$arg" in
        --cuda)      USE_CUDA_BUILD=true ;;
        --genai)     USE_GENAI_BUILD=true ;;
        --dml-check) DML_CHECK=true ;;
        *) echo "Unknown option: $arg (known: --cuda, --genai, --dml-check)"; exit 1 ;;
    esac
done

DEPS_DIR="$(pwd)/deps/windows"
BUILD_DIR="$(pwd)/build-windows"
DML_CHECK_DIR="$(pwd)/build-windows-dml"
INSTALL_DIR="$(pwd)/dist-windows"

ONNX_VERSION="1.32.0"
# The CUDA line of the ONNX Runtime package (gpu_cuda12 or gpu_cuda13 in its name):
# the target machine needs the CUDA Toolkit and the cuDNN of that line.
ONNX_CUDA="13"
# The DirectML package (NuGet) has no 1.32.0: that build stays on the last version
# it was built with. DirectML is not a supported build for now.
ONNX_DML_VERSION="1.24.4"
OPENCV_VERSION="4.14.0"
GENAI_VERSION="0.20.0"
# Header-only; a fixed version, so that a new checkout builds with the same file.
JSON_VERSION="3.12.0"
# The two Qt kits (scripts/fetch_qt.sh): the Windows one the window links, and
# the Linux one of the same version, whose tools (moc, the QML tools) run here.
QT_VERSION="6.12.1"
QT_ROOT="${QT_ROOT:-$HOME/libs/qt}"
QT_WIN_KIT="$QT_ROOT/$QT_VERSION/mingw_64"
QT_HOST_KIT="$QT_ROOT/$QT_VERSION/gcc_64"

mkdir -p "$DEPS_DIR" "$BUILD_DIR" "$INSTALL_DIR"

# ── Prerequisites ──────────────────────────────────────────────────────────────
echo "Checking prerequisites..."
for tool in cmake wget unzip gendef; do
    command -v "$tool" >/dev/null || { echo "Missing: $tool. Install with: sudo apt install cmake wget unzip mingw-w64-tools"; exit 1; }
done
# C++20 std::jthread / std::stop_token require the POSIX thread model.
if ! command -v x86_64-w64-mingw32-g++-posix >/dev/null 2>&1; then
    echo "Missing: x86_64-w64-mingw32-g++-posix (POSIX thread model required for C++20)"
    echo "Install with: sudo apt install gcc-mingw-w64-x86-64-posix g++-mingw-w64-x86-64-posix"
    echo "Or set as default: sudo update-alternatives --set x86_64-w64-mingw32-g++ /usr/bin/x86_64-w64-mingw32-g++-posix"
    exit 1
fi
# Qt 6.12's Windows libraries are built with MinGW GCC 15.1 and need a C++
# runtime at least that new.
GCC_MAJOR=$(x86_64-w64-mingw32-g++-posix -dumpversion | cut -d. -f1 | cut -d- -f1)
if [ "$GCC_MAJOR" -lt 15 ]; then
    echo "The cross-compiler here is MinGW GCC $GCC_MAJOR; this build needs 15 or newer."
    echo "See docs/build_system.md, \"The compilers\"."
    exit 1
fi
# Objects of another compiler version are not linked with this one's (the build
# folder was main's, built with MinGW 13).
COMPILER_STAMP="$BUILD_DIR/.compiler"
COMPILER_NOW="$(x86_64-w64-mingw32-g++-posix --version | head -1)"
for dir in "$BUILD_DIR" "$DML_CHECK_DIR"; do
    if [ -d "$dir/CMakeFiles" ] && [ "$(cat "$dir/.compiler" 2>/dev/null)" != "$COMPILER_NOW" ]; then
        echo "$dir was built with another compiler: its objects are removed."
        rm -rf "$dir/CMakeFiles" "$dir"/*.a
    fi
done
echo "$COMPILER_NOW" > "$COMPILER_STAMP"
for kit in "$QT_WIN_KIT" "$QT_HOST_KIT"; do
    [ -d "$kit" ] || { echo "Missing: $kit (run scripts/fetch_qt.sh)"; exit 1; }
done
# Qt's toolchain file adds the kit to what CMake may find, then loads ours (the
# compiler, and a search closed to the Linux system's libraries).
QT_CMAKE_FLAGS=(
    -DCMAKE_TOOLCHAIN_FILE="$QT_WIN_KIT/lib/cmake/Qt6/qt.toolchain.cmake"
    -DQT_CHAINLOAD_TOOLCHAIN_FILE="$(pwd)/cmake/toolchain-mingw64.cmake"
    -DQT_HOST_PATH="$QT_HOST_KIT"
    -DQT_KIT="$QT_WIN_KIT"
)

# ── ONNX Runtime ──────────────────────────────────────────────────────────────
# Helper: generate a MinGW-compatible import library from a DLL.
gen_import_lib() {
    local dll="$1"          # e.g. onnxruntime.dll
    local lib="$2"          # e.g. onnxruntime.lib
    gendef "$dll"
    local def="${dll%.dll}.def"
    [ -f "$def" ] || { echo "gendef failed to produce $def"; exit 1; }
    x86_64-w64-mingw32-dlltool -d "$def" -l "$lib" --as-flags="--64"
    rm -f "$def"
}

# ── ORT DirectML (NuGet) ──────────────────────────────────────────────────────
# Used by the DirectML build and by --dml-check.
DML_ONNX_DIR="$DEPS_DIR/onnxruntime-dml-$ONNX_DML_VERSION"
fetch_dml_ort() {
    # The DirectML provider lives in the NuGet package, not the GitHub GPU release.
    # The .nupkg is a zip; extract and normalize into a layout CMake expects:
    #   include/  ← build/native/include/
    #   lib/      ← onnxruntime.lib + all DLLs
    if [ ! -d "$DML_ONNX_DIR" ]; then
        echo "Downloading ONNX Runtime $ONNX_DML_VERSION (DirectML) from NuGet..."
        wget -q "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/${ONNX_DML_VERSION}" \
             -O "$DEPS_DIR/onnx-dml.nupkg"
        TMP="$DEPS_DIR/onnx-dml-tmp"
        unzip -q "$DEPS_DIR/onnx-dml.nupkg" -d "$TMP"
        rm "$DEPS_DIR/onnx-dml.nupkg"

        mkdir -p "$DML_ONNX_DIR/include" "$DML_ONNX_DIR/lib"
        cp -r "$TMP/build/native/include/." "$DML_ONNX_DIR/include/"
        cp -r "$TMP/runtimes/win-x64/native/." "$DML_ONNX_DIR/lib/"
        rm -rf "$TMP"

        echo "Generating MinGW import library for onnxruntime.dll..."
        pushd "$DML_ONNX_DIR/lib" > /dev/null
        gen_import_lib onnxruntime.dll onnxruntime.lib
        popd > /dev/null
    fi
}

if $USE_CUDA_BUILD; then
    # ── ORT CUDA (GitHub release) ──────────────────────────────────────────────
    # The CUDA package includes onnxruntime.dll, onnxruntime_providers_cuda.dll,
    # and onnxruntime_providers_shared.dll. It does NOT bundle the CUDA runtime
    # (cudart64_*.dll etc.) — those must come from the CUDA toolkit on the target
    # machine (since 1.27 the package carries the CUDA line in its name:
    # gpu_cuda12 or gpu_cuda13; the folder is named after both, so a change of
    # line never reuses the other one's DLLs).
    ONNX_DIR="$DEPS_DIR/onnxruntime-cuda${ONNX_CUDA}-$ONNX_VERSION"
    if [ ! -d "$ONNX_DIR" ]; then
        echo "Downloading ONNX Runtime $ONNX_VERSION (CUDA $ONNX_CUDA) from GitHub..."
        wget -q "https://github.com/microsoft/onnxruntime/releases/download/v${ONNX_VERSION}/onnxruntime-win-x64-gpu_cuda${ONNX_CUDA}-${ONNX_VERSION}.zip" \
             -O "$DEPS_DIR/onnx-cuda.zip"
        TMP="$DEPS_DIR/onnx-cuda-tmp"
        unzip -q "$DEPS_DIR/onnx-cuda.zip" -d "$TMP"
        rm "$DEPS_DIR/onnx-cuda.zip"

        # GitHub release layout: onnxruntime-win-x64-gpu_cuda<line>-X.Y.Z/{include,lib}/
        EXTRACTED=$(find "$TMP" -maxdepth 1 -mindepth 1 -type d | head -1)
        mkdir -p "$ONNX_DIR"
        cp -r "$EXTRACTED/." "$ONNX_DIR/"
        rm -rf "$TMP"

        # Regenerate MinGW-compatible import libraries from each DLL
        echo "Generating MinGW import libraries for CUDA ORT DLLs..."
        pushd "$ONNX_DIR/lib" > /dev/null
        gen_import_lib onnxruntime.dll onnxruntime.lib
        popd > /dev/null
    fi
    ONNX_CMAKE_FLAG="-DUSE_CUDA=ON -DUSE_DML=OFF"
else
    fetch_dml_ort
    ONNX_DIR="$DML_ONNX_DIR"
    ONNX_CMAKE_FLAG="-DUSE_DML=ON -DUSE_CUDA=OFF"
fi

# ── nlohmann/json (header-only) ───────────────────────────────────────────────
JSON_DIR="$DEPS_DIR/nlohmann_json"
if [ ! -f "$JSON_DIR/include/nlohmann/json.hpp" ]; then
    echo "Downloading nlohmann/json $JSON_VERSION..."
    mkdir -p "$JSON_DIR/include/nlohmann"
    wget -q "https://github.com/nlohmann/json/releases/download/v${JSON_VERSION}/json.hpp" -O "$JSON_DIR/include/nlohmann/json.hpp"
fi
if [ ! -f "$JSON_DIR/nlohmann_jsonConfig.cmake" ]; then
    cat > "$JSON_DIR/nlohmann_jsonConfig.cmake" <<'EOF'
add_library(nlohmann_json::nlohmann_json INTERFACE IMPORTED)
set_target_properties(nlohmann_json::nlohmann_json PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}/include")
EOF
fi

# ── OpenCV ────────────────────────────────────────────────────────────────────
# Static libraries of C++ code: one folder per compiler version (the one built
# with MinGW 13 is opencv-$OPENCV_VERSION and stays).
OPENCV_DIR="$DEPS_DIR/opencv-$OPENCV_VERSION-gcc$GCC_MAJOR"
OPENCV_SRC="$DEPS_DIR/opencv-src-$OPENCV_VERSION"
if [ ! -f "$OPENCV_DIR/lib/cmake/opencv4/OpenCVConfig.cmake" ]; then
    echo "Building OpenCV $OPENCV_VERSION for Windows (this takes a while)..."
    rm -rf "$OPENCV_DIR" "$DEPS_DIR/opencv-build" "$OPENCV_SRC"

    wget -q "https://github.com/opencv/opencv/archive/$OPENCV_VERSION.tar.gz" -O "$DEPS_DIR/opencv.tar.gz"
    tar -xzf "$DEPS_DIR/opencv.tar.gz" -C "$DEPS_DIR"
    mv "$DEPS_DIR/opencv-$OPENCV_VERSION" "$OPENCV_SRC"
    rm "$DEPS_DIR/opencv.tar.gz"

    cmake -S "$OPENCV_SRC" -B "$DEPS_DIR/opencv-build" \
        -DCMAKE_TOOLCHAIN_FILE="$(pwd)/cmake/toolchain-mingw64.cmake" \
        -DCMAKE_INSTALL_PREFIX="$OPENCV_DIR" \
        -DBUILD_SHARED_LIBS=OFF \
        -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
        -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_OPENMP=OFF \
        -DWITH_PROTOBUF=OFF -DBUILD_PROTOBUF=OFF \
        -DWITH_ADE=OFF \
        -DBUILD_LIST="core,imgproc,imgcodecs" \
        -DCMAKE_BUILD_TYPE=Release || { echo "OpenCV cmake configure failed"; exit 1; }

    cmake --build "$DEPS_DIR/opencv-build" --target install \
        || { echo "OpenCV build/install failed"; exit 1; }

    rm -rf "$DEPS_DIR/opencv-build" "$OPENCV_SRC"
fi

OPENCV_CMAKE_DIR=$(find "$OPENCV_DIR" -name "OpenCVConfig.cmake" -printf "%h\n" 2>/dev/null | head -1)
if [ -z "$OPENCV_CMAKE_DIR" ]; then
    echo "ERROR: OpenCVConfig.cmake not found under $OPENCV_DIR"
    exit 1
fi

# ── ORT GenAI (optional, for LLM prompt enhancement) ─────────────────────────
GENAI_CMAKE_FLAG="-DUSE_GENAI=OFF"
if $USE_GENAI_BUILD; then
    GENAI_DIR="$DEPS_DIR/ort-genai-$GENAI_VERSION"
    if [ ! -d "$GENAI_DIR" ]; then
        if $USE_CUDA_BUILD; then
            GENAI_URL="https://github.com/microsoft/onnxruntime-genai/releases/download/v${GENAI_VERSION}/onnxruntime-genai-${GENAI_VERSION}-win-x64-cuda.zip"
        else
            GENAI_URL="https://github.com/microsoft/onnxruntime-genai/releases/download/v${GENAI_VERSION}/onnxruntime-genai-${GENAI_VERSION}-win-x64.zip"
        fi
        echo "Downloading ORT GenAI $GENAI_VERSION..."
        echo $GENAI_URL
        wget -q "$GENAI_URL" -O "$DEPS_DIR/ort-genai.zip" || {
            echo "ERROR: Could not download ORT GenAI $GENAI_VERSION."
            echo "  Check available releases at: https://github.com/microsoft/onnxruntime-genai/releases"
            echo "  Then set GENAI_VERSION at the top of this script."
            exit 1
        }
        TMP="$DEPS_DIR/ort-genai-tmp"
        unzip -q "$DEPS_DIR/ort-genai.zip" -d "$TMP"
        rm "$DEPS_DIR/ort-genai.zip"

        # Normalise layout: the zip may or may not have a top-level directory.
        EXTRACTED=$(find "$TMP" -maxdepth 1 -mindepth 1 -type d | head -1)
        if [ -d "$EXTRACTED/lib" ]; then
            mkdir -p "$GENAI_DIR"
            cp -r "$EXTRACTED/." "$GENAI_DIR/"
        else
            # Files are directly at the zip root — wrap them.
            mkdir -p "$GENAI_DIR"
            cp -r "$TMP/." "$GENAI_DIR/"
        fi
        rm -rf "$TMP"

        echo "Generating MinGW import library for onnxruntime-genai.dll..."
        pushd "$GENAI_DIR/lib" > /dev/null
        gen_import_lib onnxruntime-genai.dll onnxruntime-genai.lib
        popd > /dev/null
    fi
    GENAI_CMAKE_FLAG="-DUSE_GENAI=ON -DORT_GENAI_ROOT=$GENAI_DIR"
    echo "ORT GenAI: $GENAI_DIR"
fi

# ── Configure & Build ─────────────────────────────────────────────────────────
LABEL="DirectML"
$USE_CUDA_BUILD  && LABEL="CUDA"
$USE_GENAI_BUILD && LABEL="$LABEL + GenAI"
echo "Configuring ($LABEL)..."

# Remove stale cache so switching between DML and CUDA doesn't bleed over.
rm -f "$BUILD_DIR/CMakeCache.txt"

cmake -S . -B "$BUILD_DIR" \
    "${QT_CMAKE_FLAGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR" \
    -DONNXRUNTIME_ROOT="$ONNX_DIR" \
    -DOpenCV_DIR="$OPENCV_CMAKE_DIR" \
    -Dnlohmann_json_DIR="$JSON_DIR" \
    $ONNX_CMAKE_FLAG \
    $GENAI_CMAKE_FLAG

echo "Building..."
cmake --build "$BUILD_DIR"

# What the window runs with, beside the exe: Qt's QML modules (qml/), its
# plugins (plugins/) and every DLL these and the exe import. windeployqt, Qt's
# tool for this, is a Windows program.
echo "Adding Qt's files..."
python3 tools/deploy_qt_windows.py \
    "$BUILD_DIR/image_generator.exe" src/window/qml "$QT_WIN_KIT" "$QT_HOST_KIT" "$BUILD_DIR"
# Ubuntu's MinGW runtime DLLs carry their debug information (libstdc++-6.dll
# is 30 MB with it): the copies of the build folder go without.
for dll in libstdc++-6.dll libgcc_s_seh-1.dll libwinpthread-1.dll; do
    [ -f "$BUILD_DIR/$dll" ] && x86_64-w64-mingw32-strip --strip-debug "$BUILD_DIR/$dll"
done

echo "Syncing runtime scripts and the engine..."
cmake -E copy_directory "$(pwd)/scripts" "$BUILD_DIR/scripts"
cmake -E copy_directory "$(pwd)/engine" "$BUILD_DIR/engine"

ZIP_SUFFIX=""
$USE_CUDA_BUILD  && ZIP_SUFFIX="${ZIP_SUFFIX}-cuda"
$USE_GENAI_BUILD && ZIP_SUFFIX="${ZIP_SUFFIX}-genai"
ZIP_OUT="$(pwd)/image-generation-windows${ZIP_SUFFIX}.zip"
echo "Packaging..."
cd "$BUILD_DIR"
zip -q -r "$ZIP_OUT" . -x "*.o" "*.a" "CMakeFiles/*" "cmake_install.cmake" "Makefile" "CMakeCache.txt" \
    ".qt/*" ".rcc/*" "window_qml/*" "*_autogen/*" "meta_types/*" "qmltypes/*" "generated/*" "compile_commands.json" "*.cpp" "*.qrc" "*.qmltypes"
cd - > /dev/null

# ── DirectML compile check (--dml-check) ──────────────────────────────────────
# A second build folder, so that the build above stays as it is. No LLM: the
# DirectML package is another ONNX Runtime version than the GenAI library's.
if $DML_CHECK && $USE_CUDA_BUILD; then
    echo "DirectML compile check..."
    fetch_dml_ort
    mkdir -p "$DML_CHECK_DIR"
    # As for the build above: a cache keeps the toolchain file it was made
    # with, and that one changed with Qt.
    rm -f "$DML_CHECK_DIR/CMakeCache.txt"
    cmake -S . -B "$DML_CHECK_DIR" \
        "${QT_CMAKE_FLAGS[@]}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DONNXRUNTIME_ROOT="$DML_ONNX_DIR" \
        -DOpenCV_DIR="$OPENCV_CMAKE_DIR" \
        -Dnlohmann_json_DIR="$JSON_DIR" \
        -DUSE_DML=ON -DUSE_CUDA=OFF -DUSE_GENAI=OFF \
        || { echo "DirectML compile check: the configure failed"; exit 1; }
    echo "$COMPILER_NOW" > "$DML_CHECK_DIR/.compiler"
    cmake --build "$DML_CHECK_DIR" \
        || { echo "DirectML compile check: the build failed"; exit 1; }
    echo "DirectML compile check: passed ($DML_CHECK_DIR, not to deploy)."
elif $DML_CHECK; then
    echo "--dml-check: nothing more to do, this build is the DirectML one."
fi

echo ""
echo "Done."
echo "  Build output : $BUILD_DIR"
echo "  Release zip  : $ZIP_OUT"

if $USE_CUDA_BUILD; then
    echo ""
    echo "NOTE: CUDA build requires CUDA $ONNX_CUDA.x and cuDNN 9.x on the target machine."
    echo "      1. CUDA Toolkit $ONNX_CUDA.x: https://developer.nvidia.com/cuda-downloads"
    echo "      2. cuDNN 9.x for CUDA $ONNX_CUDA: https://developer.nvidia.com/cudnn"
    echo "         Required DLLs (must be in PATH or next to the .exe):"
    echo "           cudnn64_9.dll, cudnn_ops64_9.dll, cudnn_cnn64_9.dll,"
    echo "           cudnn_adv64_9.dll, cudnn_graph64_9.dll"
    echo "      CUDNN_STATUS_NOT_INITIALIZED usually means cuDNN 9 DLLs are missing."
fi

if $USE_GENAI_BUILD; then
    echo ""
    echo "NOTE: GenAI build — place the Phi-3 model next to the .exe:"
    echo "      models/phi3-mini-onnx/  (contents from HuggingFace)"
    if $USE_CUDA_BUILD; then
        echo "      Use the cuda-int4-rtn-block-32 model variant."
    else
        echo "      Use the directml-int4-awq-block-128 model variant for DML,"
        echo "      or cpu-int4-rtn-block-32 if you want CPU-only inference."
    fi
    echo "      Set promptEnhancer.enabled=true in config.json to activate."
fi
