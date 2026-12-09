#pragma once
#include <optional>

// Headless generation entry point — the app's golden-run regression harness.
//
// This is NOT a feature: it changes no generation behavior. It only lets the
// binary drive sd::runPipeline() once with fully-scripted, deterministic
// parameters and exit, so a shell harness can capture golden outputs from one
// build and hash-compare them against another. Used to prove the Phase 1
// pipeline refactor is bit-identical.
//
// Supports the hires flags (--hires, --hires-scale, --hires-strength,
// --hires-steps) and --cancel-after-steps N. With --cancel-after-steps it runs
// two in-process generations: one that self-cancels after N cumulative steps
// (pick N inside the hires pass) and a follow-up native generation to --out,
// so the harness can prove ScopedLatentResolution restores ctx dims on cancel.
//
// "--init FILE --strength S" edits an image (img2img); "--mask FILE" with them
// regenerates only the white area of the mask (docs/10_pipeline/inpainting.md).
namespace headless {

// "--headless-upscale --in FILE --out FILE [--upscaler-dir DIR] [--upscaler ID]
// [--scale N]" runs one image through an image upscaler instead
// (docs/10_pipeline/upscaler.md). "--then-upscale ID" after a --headless-generate
// upscales the image just made, in the same process.
//
// The file a mode reads is --in or --input, the one it writes --out or
// --output, in every mode.
//
// "--from-image FILE" with --headless-generate starts from the settings saved
// in that image (docs/10_pipeline/generation_data.md), as Reuse does in the
// window: alone it makes the same image again, and any flag given with it
// wins. "--seed +N" then counts from the image's seed. The command line
// itself is in HeadlessArgs.hpp.
//
// "--headless-sequence FILE [--repeat N] [--out-dir DIR]" makes the runs of
// FILE (one per line, the flags of --headless-generate) one after the other in
// this one process, each on a thread of its own as in the window, and prints a
// "SEQ key=value ..." line per run: time per step of each pass, decode, load,
// GPU memory before / peak / after (docs/90_debug/golden_harness.md).
//
// "--headless-gpu-info" prints what the app detects of the graphics card's
// memory (docs/00_overview/gpu_memory.md); exit code 1 when nothing is detected.
//
// "--headless-python-env light|cuda" brings the Python environment of the
// import to that state (docs/55_import/import_pipeline.md); exit code 1 when
// the setup fails or the state is refused on this computer.
//
// If argv contains "--headless-generate", "--headless-upscale" or
// "--headless-gpu-info", run it and
// return the process exit code (0 on success, 1 on failure). Otherwise return
// std::nullopt so main() continues into the normal GUI app.
std::optional<int> maybeRunHeadless(int argc, char** argv);

} // namespace headless
