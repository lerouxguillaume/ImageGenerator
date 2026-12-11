#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Golden-run regression harness for the SD pipeline.
#
# This is the regression net for the Phase 1 pipeline refactor (and the feature
# phases after it). It drives the app's generate command with fixed,
# scripted parameters and hash-compares the PNG outputs of two builds.
#
# ONE-COMMAND USAGE
#   Capture goldens from the CURRENT (pre-refactor) build:
#     scripts/golden/golden_harness.sh capture
#   Verify a new build produces bit-identical output:
#     scripts/golden/golden_harness.sh verify
#   Check whether this machine is bit-deterministic at all (run first!):
#     scripts/golden/golden_harness.sh determinism
#
# The combos below cover txt2img (×2), a multi-image batch (seed-sequence), and
# img2img (the init-latent path being migrated). With --lora FILE a fifth combo
# runs the first prompt with that LoRA. Goldens live in
# scripts/golden/goldens/<model folder name>/, one set per model; only each
# hashes.txt is committed.
#
# A second set, the feature combos (f_*), has its own manifest
# (hashes_features.txt) and its own modes: capture-features, verify-features,
# and verify-all (verify, then verify-features). One combo per feature that the
# first set does not run: the other samplers, a ControlNet, the regions,
# inpainting, outpainting, the three hires modes, the upscaler, Recolour, Detail.
#
# IMPORTANT: goldens must be captured from a build made BEFORE the Step 2
# refactor. Git makes this easy — capture at the harness commit, then verify
# after the refactor commit.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
GOLDENS_ROOT="$HERE/goldens"
COMPARE="$HERE/compare.py"

# ── Defaults (override with flags) ───────────────────────────────────────────
MODE_CMD="${1:-}"; shift || true
BIN="$REPO/build/image_generator"
MODEL=""                 # auto-detected from registry.json if empty
LORA=""                  # optional .safetensors: adds the c5 LoRA combo
CMP_MODE="exact"         # exact | tolerance
TOL=2                    # tolerance mode: max per-channel abs diff
MAX_FRAC=0.001           # tolerance mode: max fraction of pixels over TOL
HIRES_SCALE=1.5          # hires-repro / cancel-restore: scale of the hires pass
HIRES_SCALE_GIVEN=0      # the feature combos take the family's scale unless it is given
# The feature combos: the folders of what they run beside the model. A combo whose
# folder is not there is skipped, and said.
CONTROLNETS_DIR="$HOME/sd_models/controlnet"
UPSCALERS_DIR="$REPO/build-cuda/upscalers"
DETECTORS_DIR="$REPO/build-cuda/detectors"

while [ $# -gt 0 ]; do
    case "$1" in
        --bin)       BIN="$2"; shift 2 ;;
        --model)     MODEL="$2"; shift 2 ;;
        --lora)      LORA="$2"; shift 2 ;;
        --mode)      CMP_MODE="$2"; shift 2 ;;
        --tol)       TOL="$2"; shift 2 ;;
        --max-frac)  MAX_FRAC="$2"; shift 2 ;;
        --hires-scale) HIRES_SCALE="$2"; HIRES_SCALE_GIVEN=1; shift 2 ;;
        --controlnets-dir) CONTROLNETS_DIR="$2"; shift 2 ;;
        --upscalers-dir)   UPSCALERS_DIR="$2"; shift 2 ;;
        --detectors-dir)   DETECTORS_DIR="$2"; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

[ -x "$BIN" ] || { echo "ERROR: binary not found/executable: $BIN" >&2; exit 2; }

# ── detect: the detectors on the committed test image ────────────────────────
# Needs no SD model and no graphics card: it is answered here, before a model is
# looked for. The joints of the pose are compared within a tolerance
# (detect_compare.py) and the depth image too (the same script: most pixels
# within 8 grey levels), never by hash: the detectors run on the CPU and their output
# moves a little between machines.
if [ "$MODE_CMD" = "detect" ]; then
    WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
    status=0
    for image in "$HERE"/detect/*.png; do
        name="$(basename "$image" .png)"
        if ! "$BIN" detect --no-config --in "$image" --out "$WORK/$name.png" --json "$WORK/$name.json" \
                > "$WORK/$name.log" 2>&1; then
            echo "FAIL $name: the run failed"; tail -3 "$WORK/$name.log"; status=1; continue
        fi
        echo "$name: $(python3 "$HERE/detect_compare.py" "$HERE/detect/$name.pose.json" "$WORK/$name.json" | tail -1)"
        python3 "$HERE/detect_compare.py" "$HERE/detect/$name.pose.json" "$WORK/$name.json" > /dev/null || status=1
    done
    for expected in "$HERE"/detect/expected/*.depth.png; do
        name="$(basename "$expected" .depth.png)"
        if ! "$BIN" detect --no-config --task depth --in "$HERE/detect/$name.png" --out "$WORK/$name.depth.png" \
                > "$WORK/$name.depth.log" 2>&1; then
            echo "FAIL $name depth: the run failed"; tail -3 "$WORK/$name.depth.log"; status=1; continue
        fi
        python3 "$HERE/detect_compare.py" --image "$expected" "$WORK/$name.depth.png" > "$WORK/$name.depth.cmp" 2>&1 || status=1
        echo "$name depth: $(tail -1 "$WORK/$name.depth.cmp")"
    done
    [ "$status" = 0 ] && echo "DETECT OK" || echo "DETECT FAILED"
    exit "$status"
fi

# Auto-detect the first imported model from the registry when --model is absent.
if [ -z "$MODEL" ]; then
    REG="$REPO/models/imported/registry.json"
    if command -v python3 >/dev/null 2>&1 && [ -f "$REG" ]; then
        MODEL="$(python3 -c "import json,sys; m=json.load(open(sys.argv[1]))['models']; print(m[0]['onnxPath'] if m else '')" "$REG" || true)"
    fi
fi
[ -n "$MODEL" ] || { echo "ERROR: no --model given and none auto-detected from registry.json" >&2; exit 2; }
MODEL="$(cd "$MODEL" && pwd)"   # absolute — the binary chdir's to its own dir
GOLDENS="$GOLDENS_ROOT/$(basename "$MODEL")"   # one golden set per model
if [ -n "$LORA" ]; then
    [ -f "$LORA" ] || { echo "ERROR: LoRA file not found: $LORA" >&2; exit 2; }
    LORA="$(cd "$(dirname "$LORA")" && pwd)/$(basename "$LORA")"   # absolute, same reason
    echo "lora  : $LORA"
fi
echo "model : $MODEL"
echo "bin   : $BIN"

# ── Combo definitions ────────────────────────────────────────────────────────
# run_combo <name> <extra args...>  → writes $WORK/<name>.png (or _N.png for batches)
run_combo() {
    local name="$1"; shift
    echo "  [$name] $*"
    # --no-generation-data: the goldens are bare PNGs, compared byte for byte.
    # --no-config: the built-in values, so that a golden never depends on the
    # config.json that sits next to the binary.
    if ! "$BIN" generate --no-config --no-generation-data --model-dir "$MODEL" --out "$WORK/$name.png" "$@" \
            >>"$WORK/harness.log" 2>&1; then
        # Most modes delete $WORK on exit: keep the log, or the reason is lost.
        local kept; kept="$(mktemp "${TMPDIR:-/tmp}/golden_harness_failed_XXXXXX.log")"
        cp "$WORK/harness.log" "$kept"
        echo "  [$name] FAILED — log kept at $kept" >&2
        grep -a "ERROR" "$kept" | tail -n 3 | cut -c1-400 >&2 || true
        return 1
    fi
}

run_all() {
    run_combo c1 --prompt "a photorealistic portrait of a red fox in a forest" \
                 --neg "blurry, lowres, deformed" --seed 42 --steps 12 --guidance 7.5
    run_combo c2 --prompt "a serene mountain lake at sunrise, mist" \
                 --neg "" --seed 7 --steps 12 --guidance 8.0
    run_combo c3 --prompt "a still life of fruit on a wooden table" \
                 --neg "" --seed 100 --steps 8 --images 2 --guidance 7.0
    # img2img: init is c1's freshly-generated output, so the whole chain is
    # reproduced from scratch each run (exercises encodeImage + startStep).
    run_combo c4 --prompt "a photorealistic portrait of a red fox, autumn palette" \
                 --neg "blurry, lowres, deformed" --seed 42 --steps 12 --guidance 7.5 \
                 --init "$WORK/c1.png" --strength 0.5
    # LoRA: c1's inputs with the LoRA merged in (only with --lora).
    if [ -n "$LORA" ]; then
        run_combo c5 --prompt "a photorealistic portrait of a red fox in a forest" \
                     --neg "blurry, lowres, deformed" --seed 42 --steps 12 --guidance 7.5 \
                     --lora-file "$LORA" --lora-scale 0.8
    fi
}

# ── The feature combos ───────────────────────────────────────────────────────
# run_tool <name> <command> <args...>: a command that is not generate (upscale,
# recolour, detail). Same log and same kept copy as run_combo.
run_tool() {
    local name="$1"; shift
    echo "  [$name] $*"
    if ! "$BIN" "$@" >>"$WORK/harness.log" 2>&1; then
        local kept; kept="$(mktemp "${TMPDIR:-/tmp}/golden_harness_failed_XXXXXX.log")"
        cp "$WORK/harness.log" "$kept"
        echo "  [$name] FAILED — log kept at $kept" >&2
        grep -a "ERROR\|error:" "$kept" | tail -n 3 | cut -c1-400 >&2 || true
        return 1
    fi
}

# What depends on the model's family: the sizes, the ControlNets by the names
# they have in the ControlNet folder, the hires scale (SDXL at 1.5 does not fit a
# 12 GB card, see docs/golden_harness.md).
MODEL_TYPE="$(grep -o '"type"[^,]*' "$MODEL/model.json" 2>/dev/null | head -n1 | grep -o '[a-z0-9]*"$' | tr -d '"' || true)"
if [ "$MODEL_TYPE" = "sdxl" ]; then
    F_BASE=1024; F_WIDE="--width 1216 --height 832"; F_EXTEND=256; F_HIRES=1.125
    F_CN_CANNY=control_sdxl_canny_mid; F_CN_POSE=control_sdxl_openpose; F_CN_DEPTH=control_sdxl_depth_mid
else
    F_BASE=512; F_WIDE="--width 768 --height 512"; F_EXTEND=128; F_HIRES=1.5
    F_CN_CANNY=control_v11p_sd15_canny; F_CN_POSE=control_v11p_sd15_openpose; F_CN_DEPTH=control_v11f1p_sd15_depth
fi
[ "$HIRES_SCALE_GIVEN" = 0 ] || F_HIRES="$HIRES_SCALE"
F_MASK="$HERE/control/mask_$F_BASE.png"
F_EDGES="$HERE/control/house_edges.png"
F_PHOTO="$HERE/detect/knight_512.png"
F_UPSCALER=realesr_general_x4

have_controlnet() { [ -f "$CONTROLNETS_DIR/$1/controlnet.onnx" ]; }
have_upscaler()   { [ -f "$UPSCALERS_DIR/$F_UPSCALER.onnx" ]; }
have_detectors()  { [ -d "$DETECTORS_DIR/dwpose" ] && [ -d "$DETECTORS_DIR/depth_anything_v2_small" ]; }

# The files the feature combos give, in the order they are run. A combo left out
# (its ControlNet, the upscaler or the detectors are not there) is not expected.
FEATURES=(f_euler.png f_euler_a.png f_rescale.png f_wide.png f_region.png
          f_inpaint.png f_inpaint_noise.png f_outpaint.png
          f_hires_pixel.png f_hires_latent.png f_sheet_sheet.png f_recolour.png)
have_controlnet "$F_CN_CANNY" && FEATURES+=(f_canny.png f_canny_photo.png)
have_upscaler && FEATURES+=(f_hires_upscaler.png f_upscale.png)
if have_detectors; then
    have_controlnet "$F_CN_POSE"  && FEATURES+=(f_pose.png)
    have_controlnet "$F_CN_DEPTH" && FEATURES+=(f_depth.png)
    FEATURES+=(f_detail.png)
fi

run_features() {
    local fox="a photorealistic portrait of a red fox in a forest"
    local house="a stone house by a lake, golden hour, detailed"
    local knight="a knight in armour standing in a field, full body"
    local neg="blurry, lowres, deformed"
    local skipped=()

    # The source of the Edits, the upscale and the recolour: c1's inputs.
    run_combo f_src --prompt "$fox" --neg "$neg" --seed 42 --steps 12 --guidance 7.5

    # Samplers and guidance.
    run_combo f_euler   --prompt "$fox" --neg "$neg" --seed 42 --steps 12 --guidance 7.5 \
                        --sampler euler --schedule normal
    run_combo f_euler_a --prompt "$fox" --neg "$neg" --seed 42 --steps 12 --guidance 7.5 \
                        --sampler euler_a --schedule sgm_uniform
    run_combo f_rescale --prompt "$fox" --neg "$neg" --seed 42 --steps 12 --guidance 9.0 \
                        --cfg-rescale 0.7
    # A size that is not the family's square.
    # shellcheck disable=SC2086
    run_combo f_wide    --prompt "$house" --neg "$neg" --seed 11 --steps 10 --guidance 7.0 $F_WIDE
    # A prompt per region.
    run_combo f_region  --prompt "two animals in a meadow" --neg "$neg" --seed 21 --steps 10 --guidance 7.0 \
                        --region "0,0,0.5,1:a red fox sitting" --region "0.5,0,1,1:a white rabbit sitting" \
                        --region-base 0.2

    # Inpainting (the default fill, then noise with a soft edge) and outpainting.
    run_combo f_inpaint       --prompt "a red fox wearing a blue scarf" --neg "$neg" --seed 42 --steps 12 \
                              --guidance 7.5 --init "$WORK/f_src.png" --mask "$F_MASK" --strength 0.8
    run_combo f_inpaint_noise --prompt "a red fox wearing a blue scarf" --neg "$neg" --seed 42 --steps 12 \
                              --guidance 7.5 --init "$WORK/f_src.png" --mask "$F_MASK" --strength 1.0 \
                              --mask-fill noise --mask-feather 12
    run_combo f_outpaint      --prompt "a red fox in a forest, wide view" --neg "$neg" --seed 42 --steps 12 \
                              --guidance 7.5 --init "$WORK/f_src.png" --strength 0.9 \
                              --extend "left=$F_EXTEND,right=$F_EXTEND"

    # The hires pass: its three ways of enlarging.
    run_combo f_hires_pixel  --prompt "$fox" --neg "$neg" --seed 42 --steps 12 --guidance 7.5 \
                             --hires --hires-scale "$F_HIRES" --hires-strength 0.5 --hires-mode pixel
    run_combo f_hires_latent --prompt "$fox" --neg "$neg" --seed 42 --steps 12 --guidance 7.5 \
                             --hires --hires-scale "$F_HIRES" --hires-strength 0.6 --hires-mode latent
    if have_upscaler; then
        run_combo f_hires_upscaler --prompt "$fox" --neg "$neg" --seed 42 --steps 12 --guidance 7.5 \
                                   --hires --hires-scale "$F_HIRES" --hires-strength 0.4 --hires-mode upscaler \
                                   --hires-upscaler "$F_UPSCALER" --upscalers-dir "$UPSCALERS_DIR"
        run_tool f_upscale upscale --no-config --in "$WORK/f_src.png" --out "$WORK/f_upscale.png" \
                                   --upscaler "$F_UPSCALER" --upscalers-dir "$UPSCALERS_DIR"
    else
        skipped+=("f_hires_upscaler, f_upscale (no $F_UPSCALER in $UPSCALERS_DIR)")
    fi

    # A batch's contact sheet (the batch itself is c3).
    run_combo f_sheet --prompt "a still life of fruit on a wooden table" --neg "" --seed 100 --steps 8 \
                      --images 2 --guidance 7.0 --contact-sheet
    # Recolour: no model runs.
    run_tool f_recolour recolour --in "$WORK/f_src.png" --out "$WORK/f_recolour.png" \
                                 --mask "$F_MASK" --colour 2060c0 --mask-feather 8

    # A ControlNet: on a ready control image, then on a photo whose edges are detected.
    if have_controlnet "$F_CN_CANNY"; then
        run_combo f_canny       --prompt "$house" --neg "$neg" --seed 11 --steps 10 --guidance 7.0 \
                                --controlnet-dir "$CONTROLNETS_DIR/$F_CN_CANNY" --control-image "$F_EDGES"
        run_combo f_canny_photo --prompt "$knight" --neg "$neg" --seed 11 --steps 10 --guidance 7.0 \
                                --controlnet-dir "$CONTROLNETS_DIR/$F_CN_CANNY" --control-image "$F_PHOTO" \
                                --control-canny --control-strength 0.8
    else
        skipped+=("f_canny, f_canny_photo (no $F_CN_CANNY in $CONTROLNETS_DIR)")
    fi

    # The detectors run on the CPU: these three hold on one machine, and may not
    # give the same bytes on another (the detect mode compares within a tolerance).
    if have_detectors; then
        if have_controlnet "$F_CN_POSE"; then
            run_combo f_pose --prompt "$knight" --neg "$neg" --seed 11 --steps 10 --guidance 7.0 \
                             --controlnet-dir "$CONTROLNETS_DIR/$F_CN_POSE" --control-image "$F_PHOTO" \
                             --control-pose --detectors-dir "$DETECTORS_DIR"
        else
            skipped+=("f_pose (no $F_CN_POSE in $CONTROLNETS_DIR)")
        fi
        if have_controlnet "$F_CN_DEPTH"; then
            run_combo f_depth --prompt "$knight" --neg "$neg" --seed 11 --steps 10 --guidance 7.0 \
                              --controlnet-dir "$CONTROLNETS_DIR/$F_CN_DEPTH" --control-image "$F_PHOTO" \
                              --control-depth --detectors-dir "$DETECTORS_DIR"
        else
            skipped+=("f_depth (no $F_CN_DEPTH in $CONTROLNETS_DIR)")
        fi
        # Detail reads the settings from its image's generation data, so its source
        # is the one image here written with it. That data holds names and
        # settings, no date and no path: the two files compare byte for byte.
        echo "  [f_person] the source of f_detail, with its generation data"
        "$BIN" generate --no-config --model-dir "$MODEL" --out "$WORK/f_person.png" \
               --prompt "$knight" --neg "$neg" --seed 5 --steps 12 --guidance 7.5 \
               >>"$WORK/harness.log" 2>&1 || { echo "  [f_person] FAILED" >&2; return 1; }
        run_tool f_detail detail --no-config --in "$WORK/f_person.png" --out "$WORK/f_detail.png" \
                                 --model-dir "$MODEL" --detectors-dir "$DETECTORS_DIR" --steps 10
    else
        skipped+=("f_pose, f_depth, f_detail (no detectors in $DETECTORS_DIR)")
    fi

    local s; for s in ${skipped[@]+"${skipped[@]}"}; do echo "  SKIPPED: $s"; done
}

FEATURES_MANIFEST="$GOLDENS/hashes_features.txt"

verify_features() {
    [ -f "$FEATURES_MANIFEST" ] || { echo "ERROR: no feature goldens; run 'capture-features' first" >&2; return 2; }
    WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
    echo "== verifying the feature combos against $GOLDENS (mode=$CMP_MODE) =="
    run_features
    local fails=0 f
    MANIFEST="$FEATURES_MANIFEST"   # verify_one reads the hash of a name from it
    for f in "${FEATURES[@]}"; do
        [ -f "$WORK/$f" ] || { echo "  $f: NOT PRODUCED" >&2; fails=$((fails+1)); continue; }
        verify_one "$f" "$WORK/$f" || fails=$((fails+1))
    done
    # A golden of the manifest that this run did not make (its folder is missing
    # here) is said, so that a short run is not read as a whole one.
    while read -r _ f; do
        case " ${FEATURES[*]} " in *" $f "*) ;; *) echo "  $f: in the manifest, not run here" ;; esac
    done <"$FEATURES_MANIFEST"
    echo "-----"
    if [ "$fails" -eq 0 ]; then echo "ALL FEATURE GOLDENS MATCH ✅"; else echo "$fails MISMATCH(ES) ❌"; return 1; fi
}

# Files each run_all is expected to produce (c3 is a 2-image batch → _1/_2).
# c5 is expected only when --lora is given; a capture without it writes a manifest
# without c5.
EXPECTED=(c1.png c2.png c3_1.png c3_2.png c4.png)
[ -z "$LORA" ] || EXPECTED+=(c5.png)

MANIFEST="$GOLDENS/hashes.txt"

sha_of() { sha256sum "$1" | cut -d' ' -f1; }

# sha256 recorded for basename $1 in the committed manifest, or "" if absent.
manifest_hash() {
    [ -f "$MANIFEST" ] || { echo ""; return; }
    awk -v f="$1" '$2==f {print $1}' "$MANIFEST" | head -n1
}

compare_one() {
    local golden="$1" cand="$2"
    if [ "$CMP_MODE" = "exact" ]; then
        if cmp -s "$golden" "$cand"; then echo "PASS(exact)"; return 0; else echo "FAIL(exact)"; return 1; fi
    else
        python3 "$COMPARE" "$golden" "$cand" --tolerance "$TOL" --max-frac "$MAX_FRAC"
    fi
}

# Verify one produced file against the committed goldens. Prefers a byte/tolerance
# compare against a golden PNG when present; otherwise falls back to the committed
# sha256 manifest (the cross-machine path — PNGs are gitignored, hashes.txt is not).
verify_one() {
    local name="$1" cand="$2"
    if [ -f "$GOLDENS/$name" ]; then
        printf "  %-14s " "$name"; compare_one "$GOLDENS/$name" "$cand"; return $?
    fi
    local want; want="$(manifest_hash "$name")"
    if [ -n "$want" ]; then
        printf "  %-14s " "$name"
        if [ "$(sha_of "$cand")" = "$want" ]; then echo "PASS(hash)"; return 0
        else echo "FAIL(hash)"; return 1; fi
    fi
    echo "  $name: NO GOLDEN (neither PNG nor hashes.txt entry)" >&2
    return 1
}

case "$MODE_CMD" in
    determinism)
        WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
        echo "== determinism check (same inputs, twice) =="
        run_combo c1  --prompt "a photorealistic portrait of a red fox in a forest" \
                      --neg "blurry, lowres, deformed" --seed 42 --steps 12 --guidance 7.5
        run_combo c1b --prompt "a photorealistic portrait of a red fox in a forest" \
                      --neg "blurry, lowres, deformed" --seed 42 --steps 12 --guidance 7.5
        if cmp -s "$WORK/c1.png" "$WORK/c1b.png"; then
            echo "RESULT: DETERMINISTIC — use 'capture'/'verify' in exact mode (default)."
        else
            echo "RESULT: NON-DETERMINISTIC on this EP — two identical runs differ."
            echo "        Use tolerance mode:  verify --mode tolerance --tol $TOL --max-frac $MAX_FRAC"
            echo "        or rebuild CPU-only (deterministic) for the equivalence check."
        fi
        ;;
    capture)
        mkdir -p "$GOLDENS"; WORK="$GOLDENS"; : >"$WORK/harness.log"
        echo "== capturing goldens into $GOLDENS =="
        run_all
        # Write a sha256 manifest next to the PNGs. Commit hashes.txt (not the
        # PNGs, which are gitignored) so goldens are verifiable cross-machine.
        : >"$MANIFEST"
        echo "captured:"; for f in "${EXPECTED[@]}"; do
            [ -f "$GOLDENS/$f" ] || { echo "  MISSING $f" >&2; exit 1; }
            printf "%s  %s\n" "$(sha_of "$GOLDENS/$f")" "$f" >>"$MANIFEST"
            echo "  $f  $(sha_of "$GOLDENS/$f" | cut -c1-16)"
        done
        echo "manifest: $MANIFEST"
        ;;
    verify)
        [ -f "$MANIFEST" ] || [ -d "$GOLDENS" ] || { echo "ERROR: no goldens; run 'capture' first" >&2; exit 2; }
        WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
        echo "== verifying against $GOLDENS (mode=$CMP_MODE) =="
        run_all
        fails=0
        for f in "${EXPECTED[@]}"; do
            [ -f "$WORK/$f" ] || { echo "  $f: NOT PRODUCED" >&2; fails=$((fails+1)); continue; }
            verify_one "$f" "$WORK/$f" || fails=$((fails+1))
        done
        echo "-----"
        if [ "$fails" -eq 0 ]; then echo "ALL GOLDENS MATCH ✅"; else echo "$fails MISMATCH(ES) ❌"; exit 1; fi
        ;;
    capture-features)
        mkdir -p "$GOLDENS"; WORK="$GOLDENS"; : >"$WORK/harness.log"
        echo "== capturing the feature goldens into $GOLDENS =="
        run_features
        : >"$FEATURES_MANIFEST"
        echo "captured:"; for f in "${FEATURES[@]}"; do
            [ -f "$GOLDENS/$f" ] || { echo "  MISSING $f" >&2; exit 1; }
            printf "%s  %s\n" "$(sha_of "$GOLDENS/$f")" "$f" >>"$FEATURES_MANIFEST"
            echo "  $f  $(sha_of "$GOLDENS/$f" | cut -c1-16)"
        done
        echo "manifest: $FEATURES_MANIFEST"
        ;;
    verify-features)
        verify_features
        ;;
    verify-all)
        # The first set, then the feature combos; both are run even when the first
        # has a mismatch, so that one run says everything that moved.
        status=0
        "$0" verify --bin "$BIN" --model "$MODEL" ${LORA:+--lora "$LORA"} \
             --mode "$CMP_MODE" --tol "$TOL" --max-frac "$MAX_FRAC" || status=1
        verify_features || status=1
        exit "$status"
        ;;
    hires-repro)
        # Reproducibility: same seed + hires ON, twice → identical bytes.
        WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
        echo "== hires reproducibility (same seed + hires x$HIRES_SCALE, twice) =="
        run_combo h1 --prompt "a photorealistic portrait of a red fox in a forest" \
                     --neg "blurry, lowres, deformed" --seed 42 --steps 12 --guidance 7.5 \
                     --hires --hires-scale "$HIRES_SCALE" --hires-strength 0.5
        run_combo h2 --prompt "a photorealistic portrait of a red fox in a forest" \
                     --neg "blurry, lowres, deformed" --seed 42 --steps 12 --guidance 7.5 \
                     --hires --hires-scale "$HIRES_SCALE" --hires-strength 0.5
        if cmp -s "$WORK/h1.png" "$WORK/h2.png"; then
            echo "RESULT: hires is REPRODUCIBLE ✅ ($(sha_of "$WORK/h1.png" | cut -c1-16))"
        else
            echo "RESULT: hires NON-REPRODUCIBLE ❌ — same seed produced different output" >&2; exit 1
        fi
        ;;
    cancel-restore)
        # Cancel mid-hires-pass, then generate native in the SAME process and
        # compare against the c1 golden. Proves ScopedLatentResolution restored
        # ctx dims on the cancel path. --steps 12 → base is 12; cancel at 15
        # lands inside pass 2. --out receives the follow-up native generation.
        [ -f "$MANIFEST" ] || [ -f "$GOLDENS/c1.png" ] || { echo "ERROR: capture c1 golden first" >&2; exit 2; }
        WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
        echo "== cancel-restore (cancel mid-hires → native must match c1 golden) =="
        run_combo restore --prompt "a photorealistic portrait of a red fox in a forest" \
                          --neg "blurry, lowres, deformed" --seed 42 --steps 12 --guidance 7.5 \
                          --hires --hires-scale "$HIRES_SCALE" --hires-strength 0.5 --debug-cancel-after-steps 15
        [ -f "$WORK/restore.png" ] || { echo "  native follow-up not produced" >&2; exit 1; }
        verify_one c1.png "$WORK/restore.png" && echo "cancel-restore OK ✅" \
            || { echo "cancel-restore FAILED ❌ — ctx dims not restored on cancel" >&2; exit 1; }
        ;;
    *)
        echo "usage: $0 {capture|verify|capture-features|verify-features|verify-all|determinism|hires-repro|cancel-restore|detect}" >&2
        echo "       [--model DIR] [--bin PATH] [--lora FILE] [--mode exact|tolerance] [--tol N] [--max-frac F] [--hires-scale S]" >&2
        echo "       [--controlnets-dir DIR] [--upscalers-dir DIR] [--detectors-dir DIR]" >&2
        exit 2 ;;
esac
