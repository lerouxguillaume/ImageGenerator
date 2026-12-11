#include "SdUNet.hpp"
#include "SdTiming.hpp"
#include "../../sampling/SdScheduler.hpp"
#include "../../managers/Logger.hpp"
#include "../core/OnnxControlInputs.hpp"
#include "../core/OrtFailure.hpp"
#include "OrtFeed.hpp"
#include "SdControlNet.hpp"
#include <stdexcept>
#include <string>

namespace sd {

std::vector<float> runUNetSingle(const std::vector<float>& x_t,
                                 int t,
                                 const std::vector<float>& embed,
                                 const std::vector<int64_t>& embed_shape,
                                 const std::vector<float>& pooled_embed,
                                 const Conditioning& cond,
                                 const PassGeometry& pass,
                                 GenerationContext& ctx) {
    const int latent_size = pass.latentSize();

    // ControlNet: its corrections for this very call (same latent, timestep and
    // text), one UNet input each. Without one the inputs keep their default, zero.
    std::vector<std::string> controlNames;
    std::vector<Ort::Value>  corrections;
    if (!pass.control_image.empty()) {
        corrections = runControlNet(x_t, t, embed, embed_shape, pooled_embed, cond, pass, ctx);
        for (int i = 0; i + 1 < static_cast<int>(corrections.size()); ++i)
            controlNames.push_back(controlDownInputName(i));
        controlNames.emplace_back(kControlMidInputName);
    }

    // The inputs, built once: the GPU run and the CPU fallback take the same.
    const std::vector<float> timestep = {static_cast<float>(t)};
    OrtFeed feed(ctx.memory_info, ctx.unet.inputs);
    feed.add(ctx.unet.latent, x_t,      {1, 4, pass.latentH, pass.latentW});
    feed.add(ctx.unet.timestep, timestep, {1});
    feed.add(ctx.unet.text, embed,    {1, embed_shape[1], embed_shape[2]});
    if (ctx.model_type == ModelType::SDXL) {
        feed.add(ctx.unet.pooledText, pooled_embed,  {1, static_cast<int64_t>(pooled_embed.size())});   // text_embeds (1, 1280)
        feed.add(ctx.unet.timeIds, pass.time_ids, {1, static_cast<int64_t>(pass.time_ids.size())});  // time_ids    (1, 6)
    }
    for (size_t i = 0; i < corrections.size(); ++i)
        feed.add(controlNames[i], std::move(corrections[i]));

    auto decodeOutput = [&](std::vector<Ort::Value>& output) {
        auto& out_tensor = output.front();
        auto elem_type   = out_tensor.GetTensorTypeAndShapeInfo().GetElementType();
        std::vector<float> result(latent_size);
        if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            const auto* data = out_tensor.GetTensorData<Ort::Float16_t>();
            for (int j = 0; j < latent_size; ++j)
                result[j] = static_cast<float>(data[j]);
        } else {
            const auto* data = out_tensor.GetTensorData<float>();
            std::copy(data, data + latent_size, result.begin());
        }
        return result;
    };

    auto runOnCpu = [&]() {
        auto output = feed.run(ctx.unet.cpuCopy, ctx.stoppable.options(), ctx.unet.output);
        return decodeOutput(output);
    };

    if (ctx.gpuUnetFailed) {
        if (!ctx.cpuFallbackAvailable)
            throw std::runtime_error("GPU UNet failed and no CPU fallback session is loaded");
        return runOnCpu();
    }

    try {
        auto output = feed.run(ctx.unet.session, ctx.stoppable.options(), ctx.unet.output);
        return decodeOutput(output);
    } catch (const Ort::Exception& e) {
        // Only latch the "GPU is unusable" flag when it can actually route
        // somewhere and the failure is a real GPU failure:
        //  - a user cancel surfaces here too (SetTerminate aborts Run() with an
        //    exception) and says nothing about the GPU;
        //  - without a CPU fallback session the latch would only poison every
        //    later generation on this cached model ("GPU UNet failed and no CPU
        //    fallback session is loaded") after one cancel or one transient OOM.
        const std::string what = e.what();
        const bool terminated = sd::classifyOrtFailure(what) == sd::OrtFailure::Terminated;
        if (terminated || !ctx.cpuFallbackAvailable) {
            Logger::info(std::string(terminated ? "GPU unet run terminated: "
                                                : "GPU unet failed (no CPU fallback): ") + what);
            throw;
        }
        ctx.gpuUnetFailed = true;
        Logger::info(std::string("GPU unet failed, switching to CPU for remaining steps: ") + e.what());
        return runOnCpu();
    }
}

void setRegionWeights(PassGeometry& pass, const Conditioning& cond) {
    if (cond.regions.empty()) return;
    pass.region_weights = region::weights(cond.region_areas, pass.latentW, pass.latentH, cond.region_base);
}

// The conditional side of a step. One run with the prompt; with a prompt per
// region, one run per region on the whole latent, each with its own text, and
// the results mixed per latent cell by the pass's weights (they add up to 1 in
// every cell). The main prompt alone is run only where it has a weight.
static std::vector<float> runCond(const std::vector<float>& x_t, int t, const Conditioning& cond,
                                  const PassGeometry& pass, GenerationContext& ctx) {
    if (cond.regions.empty())
        return runUNetSingle(x_t, t, cond.text_embed, cond.embed_shape, cond.text_embeds_pool, cond, pass, ctx);

    const region::Weights& weights = pass.region_weights;
    if (weights.regions.size() != cond.regions.size())
        throw std::logic_error("regions: the pass has no weights for them (setRegionWeights)");
    const std::size_t cells = static_cast<std::size_t>(pass.latentW) * static_cast<std::size_t>(pass.latentH);
    std::vector<float> mixed(static_cast<std::size_t>(pass.latentSize()), 0.0f);
    // The latent is [1, 4, H, W]: the same map for each of the four channels.
    const auto add = [&](const std::vector<float>& eps, const std::vector<float>& map) {
        for (std::size_t c = 0; c < 4; ++c)
            for (std::size_t i = 0; i < cells; ++i)
                mixed[c * cells + i] += map[i] * eps[c * cells + i];
    };
    if (weights.restUsed) {
        auto tMain = Clock::now();
        add(runUNetSingle(x_t, t, cond.text_embed, cond.embed_shape, cond.text_embeds_pool, cond, pass, ctx),
            weights.rest);
        Logger::info("  main prompt: " + fmtMs(tMain));
    }
    for (std::size_t r = 0; r < cond.regions.size(); ++r) {
        auto tRegion = Clock::now();
        add(runUNetSingle(x_t, t, cond.regions[r].embed, cond.embed_shape, cond.regions[r].pool, cond, pass, ctx),
            weights.regions[r]);
        Logger::info("  region " + std::to_string(r + 1) + ": " + fmtMs(tRegion));
    }
    return mixed;
}

std::vector<float> runUNetCFG(const std::vector<float>& x_t,
                              float sigma,
                              const std::vector<float>& alphas_cumprod,
                              const Conditioning& cond,
                              const PassGeometry& pass,
                              GenerationContext& ctx) {
    const int latent_size = pass.latentSize();
    int t = sigmaToTimestep(sigma, alphas_cumprod);
    // Guidance 1 on both sides: the blend below is the conditional result
    // itself (0 x uncond + 1 x cond, and a rescale by 1), so the unconditional
    // run is not made. Half the time per step; the negative prompt is then
    // not used. What the few-step models and LoRAs are run at.
    if (cond.guidance_scale == 1.0f && cond.neg_guidance_scale == 1.0f) {
        Logger::info("  UNet t=" + std::to_string(t) + "  (cond only: guidance 1)");
        auto tOnly = Clock::now();
        auto eps   = runCond(x_t, t, cond, pass, ctx);
        Logger::info("  cond:   " + fmtMs(tOnly));
        return eps;
    }
    Logger::info("  UNet t=" + std::to_string(t) + "  (uncond)");
    auto tUncond = Clock::now();
    auto u_eps   = runUNetSingle(x_t, t, cond.uncond_embed, cond.embed_shape, cond.uncond_embeds_pool, cond, pass, ctx);
    Logger::info("  uncond: " + fmtMs(tUncond) + "  (cond)");
    auto tCond   = Clock::now();
    auto c_eps   = runCond(x_t, t, cond, pass, ctx);
    Logger::info("  cond:   " + fmtMs(tCond));

    // CFG blend — optionally use a separate scale for the negative direction.
    // Standard:  eps = u + scale * (c - u)
    // Split:     eps = u * (1 - neg_scale) + pos_scale * c
    // When neg_scale == guidance_scale the two forms are identical.
    std::vector<float> eps(latent_size);
    for (int j = 0; j < latent_size; ++j)
        eps[j] = u_eps[j] * (1.0f - cond.neg_guidance_scale)
               + cond.guidance_scale * c_eps[j];

    // CFG rescale (Lin et al. 2023): prevents oversaturation at high guidance scales.
    // Rescales the blended eps so its std matches the conditional eps, then blends
    // back with the original by cfg_rescale factor.
    if (cond.cfg_rescale > 0.0f) {
        auto stddev = [](const std::vector<float>& v) {
            float mean = 0.0f;
            for (float x : v) mean += x;
            mean /= static_cast<float>(v.size());
            float var = 0.0f;
            for (float x : v) { float d = x - mean; var += d * d; }
            return std::sqrt(var / static_cast<float>(v.size()));
        };
        const float std_c   = stddev(c_eps);
        const float std_eps = stddev(eps);
        if (std_eps > 0.0f && std_c > 0.0f) {
            const float phi = std_c / std_eps;
            const float r   = cond.cfg_rescale;
            for (int j = 0; j < latent_size; ++j)
                eps[j] = (r * phi + (1.0f - r)) * eps[j];
        }
    }

    float eps_mn = 1e9f, eps_mx = -1e9f;
    for (float v : eps) { eps_mn = std::min(eps_mn, v); eps_mx = std::max(eps_mx, v); }
    Logger::info("  eps range: [" + std::to_string(eps_mn) + ", " + std::to_string(eps_mx) + "]");
    return eps;
}

} // namespace sd