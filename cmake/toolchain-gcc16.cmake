# The compiler of the Linux builds: GCC 16.2.0, built by scripts/build_gcc.sh
# into ~/libs/gcc-16.2.0 (docs/build_system.md, "The compilers"). The presets
# name this file; by hand:
#   cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-gcc16.cmake
# Another place: the GCC16_ROOT environment variable.
if(DEFINED ENV{GCC16_ROOT})
    set(_gcc16_root "$ENV{GCC16_ROOT}")
else()
    set(_gcc16_root "$ENV{HOME}/libs/gcc-16.2.0")
endif()
if(NOT EXISTS "${_gcc16_root}/bin/g++")
    message(FATAL_ERROR
        "GCC 16.2.0 not found in ${_gcc16_root}.\n"
        "Build it with: bash scripts/build_gcc.sh (about 40 minutes), or set GCC16_ROOT.")
endif()
set(CMAKE_C_COMPILER   "${_gcc16_root}/bin/gcc")
set(CMAKE_CXX_COMPILER "${_gcc16_root}/bin/g++")

# A program it builds needs its C++ runtime (and, in the sanitizer builds, its
# sanitizer libraries), which are newer than the system's: found beside the
# compiler, not in /usr/lib. The libraries the program loads that were built
# with an older GCC (ONNX Runtime, OpenCV) then use that same newer runtime,
# which is the direction libstdc++ supports.
set(CMAKE_EXE_LINKER_FLAGS_INIT    "-Wl,-rpath,${_gcc16_root}/lib64")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-Wl,-rpath,${_gcc16_root}/lib64")
