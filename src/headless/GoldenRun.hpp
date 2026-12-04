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
// "--headless-gpu-info" prints what the app detects of the graphics card's
// memory (docs/00_overview/gpu_memory.md); exit code 1 when nothing is detected.
//
// If argv contains "--headless-generate", "--headless-upscale" or
// "--headless-gpu-info", run it and
// return the process exit code (0 on success, 1 on failure). Otherwise return
// std::nullopt so main() continues into the normal GUI app.
std::optional<int> maybeRunHeadless(int argc, char** argv);

} // namespace headless
