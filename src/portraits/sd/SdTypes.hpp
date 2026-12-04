#pragma once
#include <onnxruntime_cxx_api.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../enum/enums.hpp"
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
// Internal denoise loops still use ctx.latent_size; Latent is the boundary type.
struct Latent {
    std::vector<float> data;
    int                w = 0;   // latent grid width  (image_w / 8)
    int                h = 0;   // latent grid height (image_h / 8)

    bool empty() const { return data.empty(); }
};

// ── Runtime inference context ─────────────────────────────────────────────────
// Owns all ONNX Runtime sessions and shared state for one pipeline run.
// SDXL-only fields (te2_*, text_embeds_pool, time_ids) are left at default
// for SD 1.5 and simply unused.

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

    // Computed embeddings — filled by the text-encoding stage of runPipeline().
    std::vector<float>   text_embed,   uncond_embed;
    std::vector<int64_t> embed_shape;                    // [1, seq_len, dim]
    std::vector<float>   text_embeds_pool, uncond_embeds_pool; // SDXL pooled (1,1280)
    std::vector<float>   time_ids;                       // SDXL time conditioning (6)

    std::vector<int64_t> latent_shape;   // [1, 4, H/8, W/8]
    int                  latent_size = 0;

    float           guidance_scale     = 8.0f;
    float           neg_guidance_scale = 8.0f; // independent negative-prompt CFG scale
    float           cfg_rescale        = 0.0f; // 0 = off; 0.7 typical for rescaling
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
