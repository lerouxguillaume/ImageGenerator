#!/usr/bin/env bash
# Build GCC from its source into ~/libs/gcc-<version>/ (or $GCC_PREFIX): the
# compiler of the Linux builds, at the version of the Windows cross-compiler
# (docs/build_system.md, "The compilers"). Nothing of the system is replaced:
# the system's GCC stays the default `g++`, and a build takes this one through
# its preset or -DCMAKE_CXX_COMPILER.
#   bash scripts/build_gcc.sh            # about an hour at 8 jobs
#   JOBS=4 bash scripts/build_gcc.sh     # fewer at a time, less memory
#
# Needs, from the system (one sudo line, 24.04 has them all):
#   sudo apt-get install -y libgmp-dev libmpfr-dev libmpc-dev libisl-dev
#
# The full three-stage build (the compiler compiles itself, twice, and the two
# results are compared): slower than a one-stage build with the system's GCC,
# and the check that the compiler it makes is sound. C and C++ only, 64-bit
# only. Configured as Ubuntu's own GCC where a build's result depends on it
# (PIE by default, the C++11 string ABI, build ids, unique symbols).
# Not as Ubuntu's: its packages add hardening defaults by patches that are not
# in GCC's source (-fstack-protector-strong, _FORTIFY_SOURCE, -fcf-protection,
# -Wl,-z,relro); a build that wants them says so itself.
set -e

GCC_VERSION="16.2.0"
# Of gcc-16.2.0.tar.xz, from https://gcc.gnu.org/pub/gcc/releases/gcc-16.2.0/sha512.sum
GCC_SHA512="c51c30ca7422d0cbecf504b2e0f33c3aca31e0f90a76b65217f465163fa6fa17b3f5de39e145c47e5bab90ac0ce7fff3b03c8d553ae36e01faaea5a50f8648d1"
PREFIX="${GCC_PREFIX:-$HOME/libs/gcc-$GCC_VERSION}"
WORK="${GCC_WORK_DIR:-$HOME/libs/.gcc-build-$GCC_VERSION}"
JOBS="${JOBS:-8}"

if [ -x "$PREFIX/bin/g++" ]; then
    echo "Already there: $("$PREFIX/bin/g++" --version | head -1) in $PREFIX"
    exit 0
fi
for header in gmp.h mpfr.h mpc.h isl/version.h; do
    if ! echo "#include <$header>" | gcc -E -x c - >/dev/null 2>&1; then
        echo "Missing: <$header>. Run: sudo apt-get install -y libgmp-dev libmpfr-dev libmpc-dev libisl-dev"
        exit 1
    fi
done

mkdir -p "$WORK"
cd "$WORK"
TARBALL="gcc-$GCC_VERSION.tar.xz"
if [ ! -f "$TARBALL" ]; then
    echo "Downloading $TARBALL..."
    wget -q "https://ftp.gnu.org/gnu/gcc/gcc-$GCC_VERSION/$TARBALL" -O "$TARBALL.part"
    mv "$TARBALL.part" "$TARBALL"
fi
echo "$GCC_SHA512  $TARBALL" | sha512sum -c - >/dev/null \
    || { echo "$TARBALL: not the file GCC published (SHA-512 differs)"; exit 1; }
if [ ! -d "gcc-$GCC_VERSION" ]; then
    echo "Unpacking..."
    tar -xf "$TARBALL"
fi

mkdir -p build
cd build
if [ ! -f Makefile ]; then
    "../gcc-$GCC_VERSION/configure" \
        --prefix="$PREFIX" \
        --enable-languages=c,c++ \
        --disable-multilib \
        --enable-checking=release \
        --enable-default-pie \
        --enable-linker-build-id \
        --enable-gnu-unique-object \
        --enable-clocale=gnu \
        --with-default-libstdcxx-abi=new \
        --with-system-zlib \
        --disable-nls \
        --with-pkgversion="built by scripts/build_gcc.sh"
fi
echo "Building with $JOBS jobs..."
make -j"$JOBS"
make install-strip

# A program it makes runs with its own C++ runtime, newer than the system's.
cat > "$WORK/check.cpp" <<'EOF'
#include <iostream>
#include <thread>
#include <stop_token>
int main() { std::jthread t([](std::stop_token) { std::cout << __VERSION__ << "\n"; }); }
EOF
"$PREFIX/bin/g++" -std=c++20 "$WORK/check.cpp" -o "$WORK/check" -Wl,-rpath,"$PREFIX/lib64"
echo "A program compiled by it says: $("$WORK/check")"

cd "$HOME"
rm -rf "$WORK"
echo "Done: $("$PREFIX/bin/g++" --version | head -1)"
echo "  in $PREFIX ($(du -sh "$PREFIX" | cut -f1))"
