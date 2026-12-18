#pragma once
// ModelConfig + its model.json reader. Kept free of ONNX Runtime so the parsing
// rules can be covered by the headless domain tests.
#include "../../failure/Failure.hpp"
#include <string>
#include "../../enum/enums.hpp"
#include "../../family/ModelFamily.hpp"
#include "../../family/ModelFormat.hpp"

namespace sd {

// ── Model configuration ───────────────────────────────────────────────────────
// Loaded once from model.json and used to drive resolution, encoder choice, etc.
// The family's own figures come from its ModelFamily.

struct ModelConfig {
    // What the folder holds (model_format): ONNX graphs when model.json names
    // no format. The ONNX pipeline refuses another (SdPipeline, the load).
    int       format     = model_format::kOnnx;
    ModelType type       = ModelType::SD15;
    int       image_w    = modelfamily::kSd15.nativeSide;
    int       image_h    = modelfamily::kSd15.nativeSide;
    int       T          = 1000;
    float     beta_start = 0.00085f;
    float     beta_end   = 0.012f;
    float     vae_scaling_factor = modelfamily::kSd15.vaeScalingFactor;
    // Read from capabilities block written by the import pipeline.
    // Default true preserves legacy behaviour for models without a capabilities block.
    bool      vaeEncoderAvailable = true;
    bool      loraCompatible      = true;
    // Default false. True implies the export produced BOTH a dynamic-H/W VAE
    // decoder AND a spatially-dynamic UNet — the two things the pass-2 denoise at
    // an enlarged latent needs. Pre-hires exports have a static-shape VAE decoder
    // (and would also reject a larger UNet latent), so the pipeline refuses hires
    // unless this is true. A mis-set flag fails safe: the pass-2 Run throws an
    // Ort::Exception surfaced as an error.
    bool      hiresCapable        = false;
    // Default false. True when the VAE encoder takes any size: an Edit at a
    // size that is not the model's own needs it (as the Pixel hires mode does).
    bool      pixelHiresCapable   = false;
    // True only when model.json records that the import ran a UNet forward pass
    // and it passed ("verification": {"unet": "ok"}). The import skips that check
    // without a GPU ONNX Runtime, and models imported before the block existed do
    // not have it, so false means "not known to work", not "broken". Used only to
    // word the error when the UNet returns NaN on every image.
    bool      unetChecked         = false;
};

// Reads <modelDir>/model.json. Absent file → SD 1.5 defaults (legacy exports).
// A model.json that exists but cannot be used — invalid JSON, a wrong-typed
// field, an unknown "type" — is an Input failure naming the file: guessing
// SD 1.5 for a broken SDXL model only surfaces later as obscure ORT input errors.
failure::Result<ModelConfig> loadModelConfig(const std::string& modelDir);
// The same read without a log line, for a command that reads its flags: a line
// logged there would empty the log of the run before, and the command line may
// still be refused (the load logs the manifest when the run starts).
failure::Result<ModelConfig> readModelConfig(const std::string& modelDir);

} // namespace sd
