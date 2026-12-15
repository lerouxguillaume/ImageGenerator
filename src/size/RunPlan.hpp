#pragma once
// The size a run has and its hires pass, decided once: the settings panel shows
// what it gives, jobbuilder::build asks for what it allows, and the pipeline
// runs it, each calling here with what it knows (the panel and the job builder
// the selected model's capabilities and the source's size when it is read; the
// pipeline the loaded model's config and the source image itself). Before
// 2026-12-11 each of the three wrote the rules again.
// Plain fields only, so that size/ stays below import/ and sd/.
#include "ImageSize.hpp"
#include "../enum/enums.hpp"
#include "../outpaint/OutpaintPlan.hpp"

#include <optional>

namespace imagesize {

// What a model can run, from its export (model.json, the registry).
struct Capable {
    bool hires      = false;   // UNet and VAE decoder take any size
    bool pixelHires = false;   // the VAE encoder takes any size
    bool vaeEncoder = true;    // there is a VAE encoder (an Edit needs it)
};

// An extension of an Edit source can be run: the canvas is another size than
// the model's own, on both the UNet and the VAE encoder.
inline bool canExtend(const Capable& c) { return c.hires && c.pixelHires; }

// What a run started from the settings panel asks for: nothing (nullopt) in an
// Edit (the source decides) or on a model with one size; else the panel's size
// (0 on a side = the model's own).
std::optional<Size> askedOf(Size panel, bool edit, const Capable& c);

struct SizeInput {
    ModelType family = ModelType::SD15;
    Size      own;                // the model's own size (native(family))
    Capable   capable;
    Size      asked;              // 0 x 0 = none; wins over the source when given
    bool      edit = false;
    Size      source;             // the Edit source's size; {0, 0} = not known yet
    // Sides asked for an extension of the source. The pipeline extends the
    // source before it asks (its source is then the canvas) and gives none.
    outpaint::Sides extend;
};

struct RunSize {
    enum class From { Own, Asked, Source, Extended };
    Size size;             // what the run has
    Size wanted;           // what was asked or the source gave, before the model's limit
    From from = From::Own;
    bool fixedByModel = false;   // `wanted` is not `own` and the model runs only `own`
};

// - an extension of an Edit source whose size is known, on a model that can
//   extend: the canvas (outpaint::plan);
// - a size asked: it, as the family can run it (effective);
// - an Edit whose source's size is known: forSource;
// - else the model's own.
// A model exported at one size (a UNet, or for an Edit a VAE encoder, of fixed
// shape) runs its own whatever was wanted.
RunSize runSize(const SizeInput& in);

// ── The hires pass ───────────────────────────────────────────────────────────

// The family's ceilings (the scale, the pixels of the pass, the slider's end)
// are ModelFamily's.

struct HiresInput {
    bool        enabled = false;
    float       scale   = 1.5f;
    UpscaleMode mode    = UpscaleMode::Pixel;
    ModelType   family  = ModelType::SD15;
    Capable     capable;
    bool        upscalerInstalled = false;   // an upscaler the Upscaler mode can run
    bool        edit    = false;
    bool        inpaint = false;             // a painted mask, or an extension
    Size        base;                        // the size of the first pass (runSize)
};

struct HiresRun {
    enum class Off { No, NotCapable, Edit, Inpaint };
    bool        on  = false;
    Off         off = Off::No;     // why it does not run when it was asked
    // Pixel and Upscaler need a VAE encoder of any size, else Latent; Upscaler
    // needs an upscaler, else Pixel.
    UpscaleMode mode = UpscaleMode::Pixel;
    float       scaleCeiled = 1.0f;   // the asked scale under the family's ceiling (SDXL 1.5)
    float       scale       = 1.0f;   // as run: also under SDXL's pixels on this base
    Size        pass;                 // the second pass's size
    float       sliderMax = 2.0f;                // the end of the panel's scale slider
};

HiresRun hiresRun(const HiresInput& in);

// The pass of Sharpen detail, whose size the app chooses: at most 1.5x, the
// largest that was not measured slow on that card (hiresPassSlow) and that
// keeps the image whole but for a thin edge. Its sides are multiples of 64, so
// it does not always have the image's shape, and what is over is cut
// (coverOf): of a portrait that can be the top of a head. Nothing when every
// pass is too large for the card.
struct SharpenPass {
    float scale = 1.0f;   // gives `size` again through hiresPassSize
    Size  size;
};
inline constexpr float kSharpenScale = 1.5f;
inline constexpr float kSharpenCut   = 0.04f;   // the share of the image that may be cut
std::optional<SharpenPass> sharpenPass(Size base, ModelType family, long long cardMb);

} // namespace imagesize
