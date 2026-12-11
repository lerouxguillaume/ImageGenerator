#pragma once
#include <onnxruntime_cxx_api.h>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../enum/enums.hpp"
#include "../../family/ModelFamily.hpp"
#include "../core/SdModelConfig.hpp"
#include "../core/ExecutionPlan.hpp"
#include "../core/TextReuse.hpp"
#include "../../region/RegionPlan.hpp"
#include "InputDtypes.hpp"

namespace sd {

// A NaN/Inf UNet or VAE output for ONE image. It depends on that image's
// latent (seed), not on pipeline state, so Pipeline::run() skips the image and
// carries on with the rest of the batch instead of aborting it.
struct NonFiniteOutputError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The UNet variant. Told apart because a UNet that fails on EVERY image points
// at the export, not the seed (see the unetChecked hint in Pipeline::run()).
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

struct ControlSource;   // SdControlNet.hpp

// ── What one run conditions the UNet with ─────────────────────────────────────
// Built once per Pipeline::run() call, the same for every image and every pass
// of the run. The SDXL-only fields stay empty on SD 1.5.
struct Conditioning {
    std::vector<float>   text_embed,   uncond_embed;
    std::vector<int64_t> embed_shape;                          // [1, seq_len, dim]
    std::vector<float>   text_embeds_pool, uncond_embeds_pool; // SDXL pooled (1,1280)

    float guidance_scale     = 8.0f;
    float neg_guidance_scale = 8.0f; // independent negative-prompt CFG scale
    float cfg_rescale        = 0.0f; // 0 = off; 0.7 typical for rescaling

    // The ControlNet's image and strength; null = the run has no ControlNet.
    std::shared_ptr<const ControlSource> control;

    // A prompt per region: the encoded
    // text of each region, where each is, and the weight of the main prompt
    // alone. Empty = one text for the whole image. `text_embed` stays the main
    // prompt's.
    std::vector<RegionText>     regions;
    std::vector<region::Region> region_areas;
    float                       region_base = 0.0f;
};

// ── One denoising pass ────────────────────────────────────────────────────────
// The latent grid a pass denoises and, on SDXL, the time_ids that go with that
// size. A value handed to the pass: the base pass and the hires pass each build
// their own, so nothing has to be put back afterwards.
struct PassGeometry {
    int                latentW = 0;   // latent grid width  (image_w / 8)
    int                latentH = 0;   // latent grid height (image_h / 8)
    std::vector<float> time_ids;      // SDXL time conditioning (6); empty on SD 1.5
    // ControlNet: the control image at this pass's size, [1, 3, latentH*8,
    // latentW*8] RGB in [0, 1] (setControlImage). Empty = no ControlNet.
    std::vector<float> control_image;
    // A prompt per region: the weight of each region's run in each cell of
    // this grid (setRegionWeights, SdUNet.hpp). No map = no regions.
    region::Weights    region_weights;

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
// `run_opts` (the cancel handle, reset by ModelManager::get()) and `gpuUnetFailed`
// (a GPU failure that stays true for this model), and `keptText`: the encoded
// text of the last run, a pure function of the two prompts and of this model,
// kept so that the same prompts are not encoded twice (TextReuse.hpp).
// SDXL-only fields (te2_*) are left at default for SD 1.5 and simply unused.

// A loaded ControlNet (SdControlNet.hpp). It is its own model, kept with the
// loaded model it runs next to: one at a time, released with it.
struct ControlNet {
    Ort::Session session{nullptr};
    std::string  dir;                      // the folder it was loaded from
    InputDtypes  inputs;                   // the float type of each input, read at load
    int          downResiduals = 0;        // its outputs: this many, then the middle block's
    std::vector<std::string> outputNames;
};

// The VAE encoder of a model that has one (vae_encoder.onnx): what an Edit, an
// inpainting run and the pixel and upscaler hires modes encode an image with
// (encodeImage, SdVae.hpp). A model without it has no such object, so nothing
// can run the encoder of a model that has none.
struct VaeEncoder {
    Ort::Session session{nullptr};
    std::string  input, output;   // its I/O names
    InputDtypes  inputs;          // the float type of its input, read at load
};

struct GenerationContext {
    Ort::Env              env;
    // The two sets of options a session is made from: with the build's
    // provider, and the CPU's. Which session takes which is `plan`'s
    // (optionsFor), decided once in loadModels().
    Ort::SessionOptions   session_opts;      // the build's provider (CUDA / DirectML)
    Ort::SessionOptions   cpu_session_opts;  // the CPU
    ExecutionPlan         plan;              // where each session runs (ExecutionPlan.hpp)
    Ort::Session          text_encoder;
    Ort::Session          text_encoder_2;    // SDXL only: OpenCLIP-G
    Ort::Session          unet;
    Ort::Session          cpu_unet;          // the CPU copy of unet (plan.cpuUnetCopy)
    Ort::Session          vae_decoder;
    std::optional<VaeEncoder> vaeEncoder;    // none when the model has no vae_encoder.onnx
    Ort::MemoryInfo       memory_info;
    Ort::AllocatorWithDefaultOptions allocator;

    bool gpuUnetFailed        = false;  // the UNet failed on the card (any provider): the CPU one from then on
    bool cpuFallbackAvailable = false;  // true only if cpu_unet was loaded successfully
    // The float type each input of the UNet and of the VAE decoder takes, read
    // at load: an OrtFeed looks an input up here, no caller chooses a type.
    InputDtypes unetInputs;
    InputDtypes vaeDecoderInputs;
    // The UNet takes a text of any length (its declared 77 was freed at load,
    // OnnxTextLength.hpp): a long prompt is encoded as several chunks. False:
    // one chunk, the prompt is cut at 75 tokens. Queried at load time.
    bool unetTextLengthFree   = false;
    // The UNet takes a ControlNet's corrections: this many for skip connections
    // plus one for the middle block (inputs added at load, OnnxControlInputs.hpp).
    // 12 on SD 1.5, 9 on SDXL. 0: it does not (an export the inputs could not be
    // added to).
    int  unetControlResiduals = 0;
    // The text encoder sessions are null: released once a text was encoded, for
    // their room on the card (SdLoader.hpp, releaseTextEncoders). A later run
    // with another text loads them again before it encodes it.
    bool textEncodersReleased = false;
    // The text encoders run on the card (CUDA sessions), so they take its
    // memory. False on the DirectML and CPU builds and when CUDA is not there.
    bool textEncodersOnGpu    = false;
    // All the CUDA sessions take their memory from one pool registered on
    // `env` (SdLoader.cpp). Its free memory is
    // given back to the driver after the last decode of each image (SdVae.hpp).
    bool sharedCudaPool       = false;
    // The encoded text of the last run with this model (TextReuse.hpp).
    KeptText keptText;
    float vaeScalingFactor    = modelfamily::kSd15.vaeScalingFactor;   // loadModels() sets the model's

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

    Ort::RunOptions run_opts;                   // shared across UNet steps; can be terminated

    // The ControlNet of the last run that used one; null when none is loaded.
    // Declared last: released before the sessions above.
    std::unique_ptr<ControlNet> controlnet;

    GenerationContext()
        : env(ORT_LOGGING_LEVEL_WARNING, "LocalAI")
        , text_encoder(nullptr)
        , text_encoder_2(nullptr)
        , unet(nullptr)
        , cpu_unet(nullptr)
        , vae_decoder(nullptr)
#if defined(USE_CUDA)
        // Pinned (page-locked) memory avoids an extra copy on the H2D transfer path.
        , memory_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeCPUInput))
#else
        , memory_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
#endif
    {}

    bool hasVaeEncoder() const { return vaeEncoder.has_value(); }
    // The encoder, for a caller that has made sure the model has one (the run
    // refuses an Edit on a model without it before anything is loaded).
    VaeEncoder& requireVaeEncoder() {
        if (!vaeEncoder) throw std::logic_error("The VAE encoder of a model that has none was asked for.");
        return *vaeEncoder;
    }

    // The options of a session that runs on `device`.
    Ort::SessionOptions& optionsFor(Device device) {
        return device == Device::Cpu ? cpu_session_opts : session_opts;
    }

    // Moved when a loaded model goes into the cache; a moved-from context has a
    // null env and gives nothing back. Not assigned: an assignment would drop
    // the pool of the context it replaces without the teardown below.
    GenerationContext(GenerationContext&&) noexcept            = default;
    GenerationContext& operator=(GenerationContext&&)          = delete;
    GenerationContext(const GenerationContext&)                = delete;
    GenerationContext& operator=(const GenerationContext&)     = delete;

    // The shared CUDA pool is given back here, after every session that takes
    // from it and before the env goes. Left to the env, every headless run on
    // Windows ended with a SIGSEGV when the model was released (QA pass 18;
    // not on Linux).
    ~GenerationContext() {
        controlnet.reset();
        text_encoder   = Ort::Session(nullptr);
        text_encoder_2 = Ort::Session(nullptr);
        unet           = Ort::Session(nullptr);
        cpu_unet       = Ort::Session(nullptr);
        vae_decoder    = Ort::Session(nullptr);
        vaeEncoder.reset();
        if (sharedCudaPool && static_cast<OrtEnv*>(env) != nullptr) {
            try {
                Ort::MemoryInfo cudaMemory("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault);
                env.UnregisterAllocator(cudaMemory);
            } catch (...) {   // NOLINT(bugprone-empty-catch): nothing to give back
            }
        }
    }
};

// ── Loaded model instance ─────────────────────────────────────────────────────
// Bundles everything produced by one loadModels() call: the live ORT sessions
// (via ctx) and the model schema that drove the load.
//
// Sessions are not hot-swappable, with one exception: the text encoders can be
// released after a text is encoded and loaded again (SdLoader.hpp,
// releaseTextEncoders).
// Both the no-LoRA and LoRA paths load sessions from the .onnx file path;
// ORT resolves .onnx.data natively.  No byte buffers are held here.

struct ModelInstance {
    GenerationContext ctx;
    ModelConfig       config;
};

} // namespace sd
