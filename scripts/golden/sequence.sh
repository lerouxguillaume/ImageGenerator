#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Several runs in one process, in several fresh processes: the slowdown of runs
# made one after the other in the same app, measured without the window
# (docs/90_debug/golden_harness.md, "Several runs in one process").
#
#   scripts/golden/sequence.sh FILE [--sessions N] [--bin PATH] [--model DIR]
#       [--controlnet-dir DIR] [--detector-dir DIR] [--repeat N] [--out DIR]
#
# FILE: a sequence file (scripts/golden/sequences/), one run per line with the
# flags of --headless-generate. These words in it are replaced first:
#   @MODEL@        --model DIR          (no default: required when FILE uses it)
#   @CONTROLNET@   --controlnet-dir DIR (default ~/sd_models/controlnet)
#   @DETECTORS@    --detector-dir DIR   (default: build-cuda/detectors)
#   @GOLDEN@       this folder (scripts/golden), for its test images
#   @OUT@          the output folder, for an image one line makes and a later one reads
# --sessions N (3): the whole file is run in N processes one after the other;
# one session proves nothing. --repeat N (1): passed to the binary, the file N
# times in each process.
# Writes OUT/session<k>.txt (the binary's output) and OUT/table.tsv, and prints
# the table. OUT: a new folder in /tmp unless given.
#
# One heavy process at a time: nothing else on the card or in RAM beside it.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

FILE="${1:-}"; shift || true
[ -n "$FILE" ] && [ -f "$FILE" ] || { echo "usage: $0 FILE [--sessions N] [--bin PATH] [--model DIR] ..." >&2; exit 2; }
SESSIONS=3
BIN="$REPO/build-cuda/image_generator"
MODEL=""
CONTROLNET="$HOME/sd_models/controlnet"
DETECTORS="$REPO/build-cuda/detectors"
REPEAT=1
OUT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --sessions)       SESSIONS="$2"; shift 2 ;;
        --bin)            BIN="$2"; shift 2 ;;
        --model)          MODEL="$2"; shift 2 ;;
        --controlnet-dir) CONTROLNET="$2"; shift 2 ;;
        --detector-dir)   DETECTORS="$2"; shift 2 ;;
        --repeat)         REPEAT="$2"; shift 2 ;;
        --out)            OUT="$2"; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done
[ -x "$BIN" ] || { echo "ERROR: binary not found/executable: $BIN" >&2; exit 2; }
if grep -q '@MODEL@' "$FILE" && [ -z "$MODEL" ]; then
    echo "ERROR: $FILE uses @MODEL@: give --model DIR" >&2; exit 2
fi
[ -n "$OUT" ] || OUT="$(mktemp -d /tmp/sequence.XXXXXX)"
mkdir -p "$OUT"
# Absolute: the binary runs from its own folder.
OUT="$(cd "$OUT" && pwd)"
[ -z "$MODEL" ] || MODEL="$(cd "$MODEL" && pwd)"

# The file with its words replaced (| as the sed separator: paths have /).
SEQ="$OUT/sequence.txt"
sed -e "s|@MODEL@|$MODEL|g" -e "s|@CONTROLNET@|$CONTROLNET|g" \
    -e "s|@DETECTORS@|$DETECTORS|g" -e "s|@GOLDEN@|$HERE|g" -e "s|@OUT@|$OUT|g" "$FILE" > "$SEQ"

# The binary finds models/vocab.json and merges.txt in its working folder.
cd "$(dirname "$BIN")"
status=0
for k in $(seq 1 "$SESSIONS"); do
    echo "── session $k of $SESSIONS ──"
    if ! "$BIN" --headless-sequence "$SEQ" --repeat "$REPEAT" --out-dir "$OUT/images_s$k" \
            > "$OUT/session$k.txt" 2>&1; then
        status=1
    fi
    grep '^SEQ ' "$OUT/session$k.txt" | sed "s/^SEQ /session=$k /" || true
    grep -E 'failed|bad command line' "$OUT/session$k.txt" || true
done

# One row per run: session, run, then the values.
TABLE="$OUT/table.tsv"
{
    printf 'session\trun\tline\tok\ttotal_s\tload_s\tbase_steps\tbase_s/step\thires_steps\thires_s/step\tdecode_s\tgpu_before\tgpu_peak\tgpu_after\n'
    for k in $(seq 1 "$SESSIONS"); do
        grep '^SEQ ' "$OUT/session$k.txt" | awk -v s="$k" '{
            for (i = 2; i <= NF; i++) { split($i, kv, "="); v[kv[1]] = kv[2] }
            printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", s, v["run"], v["line"], v["ok"],
                   v["total_s"], v["load_s"], v["base_steps"], v["base_s_per_step"], v["hires_steps"],
                   v["hires_s_per_step"], v["decode_s"], v["gpu_before_mb"], v["gpu_peak_mb"], v["gpu_after_mb"]
        }'
    done
} > "$TABLE"
echo
column -t -s $'\t' "$TABLE"
echo
echo "output: $OUT"
exit "$status"
