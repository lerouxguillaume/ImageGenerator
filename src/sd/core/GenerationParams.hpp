#pragma once
// What a generation is asked to do. No ONNX Runtime here: the window and the
// controllers include this, and sd/SdPipeline.hpp to run it.
#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "../../enum/enums.hpp"
#include "LoraEntry.hpp"
#include "../../gallery/ImageMetadata.hpp"   // for GenerationSource
#include "../../upscale/UpscalePlan.hpp"     // for UpscalerInfo
#include "../../controlnet/ControlImageSpec.hpp"   // for ImageSpec
#include "../../outpaint/OutpaintPlan.hpp"         // for Sides
#include "../../region/RegionPlan.hpp"             // for Region

// ── Hires-fix configuration ───────────────────────────────────────────────────
// "Hires fix": after the base pass at native resolution, run a second
// low-strength denoise at a higher resolution, then a single decode of the final
// latent. Supported for SD1.5 and (with the dynamic-spatial export) SDXL. Off by
// default; inert when disabled.
struct HiresConfig {
    bool        enabled  = false;
    float       scale    = 1.5f;   // target pixel dims = native * scale, snapped to /64
    float       strength = 0.5f;   // pass-2 denoise fraction (UI range 0.3–0.7)
    int         steps    = 0;      // 0 = reuse the base numSteps for pass 2
    UpscaleMode mode     = UpscaleMode::Pixel;  // Pixel adds detail; Latent blurs
    // Upscaler mode only: the upscaler to run, and where. On the GPU it has to
    // fit next to the loaded SD model; the caller decides (the window asks when
    // it is not expected to fit) and can send it to the CPU instead.
    upscale::UpscalerInfo upscaler;
    bool                  upscalerOnCpu = false;
    bool operator==(const HiresConfig&) const = default;
};

// ControlNet: the composition follows a control image (edges, depth, a pose).
// `modelDir` empty = off.
struct ControlConfig {
    std::string modelDir;          // an exported ControlNet (controlnet.json + controlnet.onnx)
    std::string modelName;         // its display name, for the generation data only
    std::string imagePath;         // the control image, or the photo it is made from
    // What is done to the image given before the ControlNet reads it
    // (sd::makeControlImage). Nothing by default: it is a control image.
    controlnet::ImageSpec image;
    float       strength = 1.0f;   // how strongly it steers, [0, 2]; 1 = as trained
    // Where the detectors are, for a control image made by one (a pose).
    // jobbuilder::build() gives the "detectors" folder of the app when the
    // settings name none; the pipeline reads this folder and no other.
    std::string detectorDir;

    bool enabled() const { return !modelDir.empty(); }
    bool operator==(const ControlConfig&) const = default;
};

// Debug dumps of a run, for comparing the app's numbers with a reference's
// (docs/golden_harness.md). Not an input of the image. Empty = off.
struct DebugDumps {
    // `generate --debug-save-latent FILE`: the latent each image is decoded
    // from, as a NumPy array, float32, shape (1, 4, h, w), in the scale the
    // sampler works in (before the VAE's scaling factor).
    std::string latentPath;
    // `--debug-save-cond PREFIX`: what the UNet is given for the text, as NumPy
    // arrays: PREFIX.cond.npy and PREFIX.uncond.npy (1, 77, dim), and on SDXL
    // PREFIX.pool.npy and PREFIX.unpool.npy (1, 1280).
    std::string condPath;
    bool operator==(const DebugDumps&) const = default;
};

// Parameters shared by all generation entry points.
struct GenerationParams {
    int     numSteps             = 20;   // denoising steps (more = better quality, slower)
    Sampler       sampler        = Sampler::DpmPp2M;       // the step formula
    NoiseSchedule schedule       = NoiseSchedule::Karras;  // how the noise levels are spread
    // CFG scale: how strongly the prompt steers the output (7–12 typical). The
    // default is what a headless run gets without --guidance; it is the window's
    // own default (AppConfig::defaultGuidanceScale). It was 8 until QA pass 26: a
    // headless run then differed from the same run made in the window.
    float   guidanceScale        = 7.0f;
    float   negativeGuidanceScale = 0.0f; // Negative prompt CFG scale; 0 = same as guidanceScale (standard CFG)
    float   cfgRescale           = 0.0f; // CFG rescale factor (0 = off, 0.7 typical); reduces oversaturation at high guidance
    int     numImages            = 1;    // Number of images to generate sequentially in one pipeline run
    bool    contactSheet         = false; // A run of several images also writes them side by side in one (sheet::batchSheetPath)
    int     width                = 0;    // Output width in pixels; 0 = use model default (512 for SD1.5, 1024 for SDXL)
    int     height               = 0;    // Output height in pixels; 0 = use model default
    int64_t seed                 = -1;   // RNG seed; -1 = generate randomly. For multi-image runs, seed+i is used per image.
    std::vector<LoraEntry> loras;        // LoRA adapters to apply; empty = none
    std::string initImagePath;           // img2img: path to input image; empty = txt2img
    float       strength         = 1.0f; // img2img: denoising strength [0,1]; 1 = full noise (txt2img)
    std::string maskPath;                // inpainting: grey image, white = regenerate; needs initImagePath. Empty = whole image
    // The same mask handed over in memory (the brush of the window): maskW *
    // maskH grey bytes. Used when maskPath is empty.
    std::vector<std::uint8_t> maskGrey;
    int         maskW            = 0;
    int         maskH            = 0;
    MaskFill    maskFill         = MaskFill::Original;  // inpainting: what the painted area starts from
    std::uint32_t maskFillColour = 0x808080;  // MaskFill::Colour: 0xRRGGBB
    int         maskFeather      = -1;   // inpainting: soft edge in pixels at the size of the run; -1 = by the size (inpaint::featherRadius)
    // Outpainting: pixels added on each side of the source, drawn by the run
    // (outpaint::plan). Needs initImagePath; a mask is kept and placed with it.
    outpaint::Sides extend;
    int         cropTop          = 0;    // SDXL time_ids: crop_y offset in pixels (0 = no crop)
    int         cropLeft         = 0;    // SDXL time_ids: crop_x offset in pixels (0 = no crop)
    HiresConfig hires;                   // hires-fix pass-2 config; enabled=false → inert
    ControlConfig control;               // ControlNet; modelDir empty → inert
    // A prompt per region of the image:
    // each region is run with its own text followed by the prompt, one more
    // UNet run per step each. Empty = the prompt for the whole image.
    std::vector<region::Region> regions;
    // The weight of the prompt alone over the whole image, 0 to
    // region::kMaxBase; above 0 it is one more UNet run per step.
    float       regionBase       = 0.0f;
    // What the caller knows about the run (prompt as typed, model id and name).
    // When set, each saved PNG carries its generation data
    // (gallery/ImageMetadata.hpp); when not, the files carry none. Not an input
    // of the image itself.
    std::optional<gallery::GenerationSource> source;
    DebugDumps debug;                    // the command line's --debug-save-...; empty → inert

    // ── Hires step accounting (single source of truth for pipeline + UI) ──────
    // The pipeline uses these to drive the pass-2 denoise; the progress bar uses
    // totalDenoiseSteps() as its denominator so it spans both passes.
    int hiresEffectiveSteps() const { return hires.steps > 0 ? hires.steps : numSteps; }
    // img2img-style truncation: pass 2 starts partway down the schedule.
    int hiresStartStep() const {
        const int eff = hiresEffectiveSteps();
        const int s   = static_cast<int>((1.0f - hires.strength) * static_cast<float>(eff));
        return std::max(0, std::min(s, eff - 1));
    }
    // Steps actually executed in pass 2 (the truncated count, not effectiveSteps).
    int hiresExtraSteps() const {
        return hires.enabled ? (hiresEffectiveSteps() - hiresStartStep()) : 0;
    }
    // img2img (Edit, inpainting): the base pass starts partway down the
    // schedule, the lower the strength the later. 0 for txt2img.
    int baseStartStep() const {
        if (initImagePath.empty()) return 0;
        const int   steps = std::max(numSteps, 1);
        const float s     = std::max(0.0f, std::min(strength, 1.0f));
        return std::max(0, std::min(static_cast<int>((1.0f - s) * static_cast<float>(steps)), steps - 1));
    }
    // Steps actually executed in the base pass.
    int baseSteps() const { return std::max(numSteps, 1) - baseStartStep(); }
    // Cumulative denoise-step count across the base pass and the hires pass.
    int totalDenoiseSteps() const { return baseSteps() + hiresExtraSteps(); }

    // Every field compared: two runs asked the same (the window's job and the
    // command line's, domain tests).
    bool operator==(const GenerationParams&) const = default;
};
