#pragma once
#include <onnxruntime_cxx_api.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "../enum/enums.hpp"
#include "SdModelConfig.hpp"

namespace sd {

// A NaN/Inf UNet or VAE output for ONE image. It depends on that image's
// latent (seed), not on pipeline state, so runPipeline() skips the image and
// carries on with the rest of the batch instead of aborting it.
struct NonFiniteOutputError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The UNet variant. Told apart because a UNet that fails on EVERY image points
// at the export, not the seed (see the unetChecked hint in runPipeline()).
struct UnetNonFiniteError : NonFiniteOutputError {
    using NonFiniteOutputError::NonFiniteOutputError;
};

// ── Latent value type ─────────────────────────────────────────────────────────
// A latent tensor that carries its own resolution, used at pipeline-pass
// boundaries so a pass knows the geometry of the latent it receives without
// reading shared GenerationContext state. w/h are LATENT-GRID dimensions
// (image pixels / 8); data is the [1, 4, h, w] latent, so data.size()==4*w*h.
// Inside a pass the size comes from its PassGeometry; Latent is the boundary type.
struct Latent {
    std::vector<float> data;
    int                w = 0;   // latent grid width  (image_w / 8)
    int                h = 0;   // latent grid height (image_h / 8)

    bool empty() const { return data.empty(); }
};

// ── What one run conditions the UNet with ─────────────────────────────────────
// Built once per runPipeline() call, the same for every image and every pass
// of the run. The SDXL-only fields stay empty on SD 1.5.
struct Conditioning {
    std::vector<float>   text_embed,   uncond_embed;
    std::vector<int64_t> embed_shape;                          // [1, seq_len, dim]
    std::vector<float>   text_embeds_pool, uncond_embeds_pool; // SDXL pooled (1,1280)

    float guidance_scale     = 8.0f;
    float neg_guidance_scale = 8.0f; // independent negative-prompt CFG scale
    float cfg_rescale        = 0.0f; // 0 = off; 0.7 typical for rescaling
};

// ── One denoising pass ────────────────────────────────────────────────────────
// The latent grid a pass denoises and, on SDXL, the time_ids that go with that
// size. A value handed to the pass: the base pass and the hires pass each build
// their own, so nothing has to be put back afterwards.
struct PassGeometry {
    int                latentW = 0;   // latent grid width  (image_w / 8)
    int                latentH = 0;   // latent grid height (image_h / 8)
    std::vector<float> time_ids;      // SDXL time conditioning (6); empty on SD 1.5

    int latentSize() const { return 4 * latentW * latentH; }
};

// SDXL time_ids for an image of pxW x pxH pixels:
// {orig_h, orig_w, crop_top, crop_left, target_h, target_w}, with
// original size == target size (the diffusers default).
inline std::vector<float> sdxlTimeIds(int pxW, int pxH, int cropTop = 0, int cropLeft = 0) {
    const float w = static_cast<float>(pxW);
    const float h = static_cast<float>(pxH);
    return { h, w, static_cast<float>(cropTop), static_cast<float>(cropLeft), h, w };
}

// ── The loaded model ──────────────────────────────────────────────────────────
// Owns the ONNX Runtime sessions of one model and what was read from them at
// load. It lives in the model cache (ModelManager) across runs, so it holds
// nothing about a particular run: the prompt's embeddings and the guidance are
// in Conditioning, the size being denoised in PassGeometry. The exceptions are
// `run_opts` (the cancel handle, reset by ModelManager::get()) and `dmlFailed`
// (a GPU failure that stays true for this model).
// SDXL-only fields (te2_*) are left at default for SD 1.5 and simply unused.

struct GenerationContext {
    Ort::Env              env;
    Ort::SessionOptions   session_opts;      // primary EP (GPU for UNet)
    Ort::SessionOptions   vae_session_opts;  // reserved; currently same as cpu for DML
    Ort::SessionOptions   cpu_session_opts;  // CPU-only (text encoders, fallback UNet)
    Ort::Session          text_encoder;
    Ort::Session          text_encoder_2;    // SDXL only: OpenCLIP-G
    Ort::Session          unet;
    Ort::Session          cpu_unet;          // GPU-fallback copy of unet
    Ort::Session          vae_decoder;
    Ort::Session          vae_encoder;       // optional — null when vae_encoder.onnx absent
    Ort::MemoryInfo       memory_info;
    Ort::AllocatorWithDefaultOptions allocator;

    bool dmlFailed            = false;
    bool cpuFallbackAvailable = false;  // true only if cpu_unet was loaded successfully
    bool unetExpectsFp32      = false;  // queried at load time
    // The UNet takes a text of any length (its declared 77 was freed at load,
    // OnnxTextLength.hpp): a long prompt is encoded as several chunks. False:
    // one chunk, the prompt is cut at 75 tokens. Queried at load time.
    bool unetTextLengthFree   = false;
    bool vaeExpectsFp32       = false;  // queried at load time
    bool vaeEncoderAvailable  = false;  // true only if vae_encoder.onnx was loaded
    bool vaeEncoderExpectsFp32 = false;
    float vaeScalingFactor    = 0.18215f;

    ModelType model_type = ModelType::SD15;

    // I/O names — populated by loadModels(), used by the encoder/UNet/VAE passes.
    std::string te_input,  te_output;                    // text encoder 1
    bool        te_has_attn_mask = false;                // legacy export (May-Dec 2026) with an attention_mask input: fed with ones
    std::string te_attn_mask;                            // attention_mask input name
    std::string te2_input, te2_output, te2_pooled;       // text encoder 2 (SDXL)
    bool        te2_has_attn_mask = false;               // same, for text encoder 2
    std::string te2_attn_mask;                           // attention_mask input name for encoder 2
    std::string unet_in0, unet_in1, unet_in2,            // latent, timestep, embed
                unet_in3, unet_in4,                      // SDXL: text_embeds, time_ids
                unet_out0;
    std::string vae_in, vae_out;
    std::string vae_enc_in, vae_enc_out;     // VAE encoder I/O names

    Ort::RunOptions run_opts;                   // shared across UNet steps; can be terminated

    GenerationContext()
        : env(ORT_LOGGING_LEVEL_WARNING, "LocalAI")
        , text_encoder(nullptr)
        , text_encoder_2(nullptr)
        , unet(nullptr)
        , cpu_unet(nullptr)
        , vae_decoder(nullptr)
        , vae_encoder(nullptr)
#if defined(USE_CUDA)
        // Pinned (page-locked) memory avoids an extra copy on the H2D transfer path.
        , memory_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeCPUInput))
#else
        , memory_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
#endif
    {}
};

// ── Loaded model instance ─────────────────────────────────────────────────────
// Bundles everything produced by one loadModels() call: the live ORT sessions
// (via ctx) and the model schema that drove the load.
//
// Immutable after creation: sessions are not hot-swappable.
// Both the no-LoRA and LoRA paths load sessions from the .onnx file path;
// ORT resolves .onnx.data natively.  No byte buffers are held here.

struct ModelInstance {
    GenerationContext ctx;
    ModelConfig       config;
};

} // namespace sd
