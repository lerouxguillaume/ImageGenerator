#!/usr/bin/env bash
# clang-tidy with the repo's profile (.clang-tidy) over src/, or over the files
# given. About ten minutes for everything, at 4 jobs; nothing else heavy beside it.
#
#   scripts/lint.sh                              everything under src/
#   scripts/lint.sh src/sd/ort/Upscaler.cpp ...      these files only
#   LINT_BUILD_DIR=build-cuda scripts/lint.sh    another build folder's compile commands
#   LINT_JOBS=2 scripts/lint.sh
#   scripts/lint.sh --python                     ruff (ruff.toml) over scripts/ and tests/scripts/,
#                                                a few seconds; LINT_RUFF=/path/to/ruff, else the one
#                                                on the PATH, else ~/sd_models/.lint_venv/bin/ruff
#
# Exit status 0 when there is no finding, 1 when there are some (listed, then
# counted per check).
set -u
root="$(cd "$(dirname "$0")/.." && pwd)"

if [ "${1:-}" = "--python" ]; then
    ruff="${LINT_RUFF:-$(command -v ruff || echo "$HOME/sd_models/.lint_venv/bin/ruff")}"
    [ -x "$ruff" ] || { echo "lint: ruff not found (pip install ruff, in an environment that is not the import's)" >&2; exit 2; }
    cd "$root" && exec "$ruff" check --output-format concise scripts tests/scripts
fi
build="${LINT_BUILD_DIR:-build}"
jobs="${LINT_JOBS:-4}"
case "$build" in /*) ;; *) build="$root/$build" ;; esac

if [ ! -f "$build/compile_commands.json" ]; then
    echo "lint: no $build/compile_commands.json; configure first (cmake --preset cpu)" >&2
    exit 2
fi
command -v run-clang-tidy >/dev/null || { echo "lint: run-clang-tidy not found (package clang-tidy)" >&2; exit 2; }

if [ "$#" -gt 0 ]; then
    files=()
    for f in "$@"; do files+=("$(realpath "$f")"); done
else
    files=("$root/src/.*\\.cpp\$")
fi

log="$(mktemp)"
trap 'rm -f "$log"' EXIT
run-clang-tidy -p "$build" -j "$jobs" -quiet -header-filter="$root/src/.*" "${files[@]}" >"$log" 2>&1

grep -E "(warning|error):" "$log" | sort -u
count="$(grep -E "(warning|error):" "$log" | sort -u | wc -l)"
if [ "$count" -eq 0 ]; then
    echo "lint: no finding"
    exit 0
fi
echo
echo "lint: $count finding(s), per check:"
grep -E "(warning|error):" "$log" | sort -u | grep -oE "\[[a-zA-Z0-9.,-]+\]$" | sort | uniq -c | sort -rn
exit 1
