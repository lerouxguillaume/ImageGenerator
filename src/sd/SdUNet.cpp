#include "SdUNet.hpp"
#include "SdUtils.hpp"
#include "SdScheduler.hpp"
#include "../managers/Logger.hpp"
#include <deque>
#include <string>

namespace sd {

namespace {

// The inputs of one UNet call, by name, in the dtype the UNet takes (float32
// values are converted to float16 here when it wants float16). Built once per
// call and run on whichever session takes it: the GPU one, then the CPU copy
// if the GPU fails. An input added here needs nothing else to reach both.
// The data given to add() is not copied when the UNet is float32: it must
// outlive the feed.
class UNetFeed {
public:
    UNetFeed(const Ort::MemoryInfo& memory, bool fp32) : memory_(memory), fp32_(fp32) {}

    void add(const std::string& name, const std::vector<float>& data, const std::vector<int64_t>& shape) {
        names_.push_back(name.c_str());
        if (fp32_) {
            // ONNX Runtime takes a non-const pointer and does not write to an input.
            values_.push_back(Ort::Value::CreateTensor<float>(
                memory_, const_cast<float*>(data.data()), data.size(), shape.data(), shape.size()));
        } else {
            auto& half = fp16_.emplace_back(toFp16(data));
            values_.push_back(Ort::Value::CreateTensor<Ort::Float16_t>(
                memory_, half.data(), half.size(), shape.data(), shape.size()));
        }
    }

    std::vector<Ort::Value> run(Ort::Session& session, const Ort::RunOptions& options,
                                const std::string& outputName) {
        const char* out = outputName.c_str();
        return session.Run(options, names_.data(), values_.data(), values_.size(), &out, 1);
    }

private:
    const Ort::MemoryInfo&                  memory_;
    bool                                    fp32_;
    std::vector<const char*>                names_;   // point into the context's strings
    std::vector<Ort::Value>                 values_;
    std::deque<std::vector<Ort::Float16_t>> fp16_;    // deque: a buffer never moves once a tensor points to it
};

} // namespace

std::vector<float> runUNetSingle(const std::vector<float>& x_t,
                                 int t,
                                 const std::vector<float>& embed,
                                 const std::vector<int64_t>& embed_shape,
                                 const std::vector<float>& pooled_embed,
                                 const PassGeometry& pass,
                                 GenerationContext& ctx) {
    const int latent_size = pass.latentSize();

    // The inputs, built once: the GPU run and the CPU fallback take the same.
    const std::vector<float> timestep = {static_cast<float>(t)};
    UNetFeed feed(ctx.memory_info, ctx.unetExpectsFp32);
    feed.add(ctx.unet_in0, x_t,      {1, 4, pass.latentH, pass.latentW});
    feed.add(ctx.unet_in1, timestep, {1});
    feed.add(ctx.unet_in2, embed,    {1, embed_shape[1], embed_shape[2]});
    if (ctx.model_type == ModelType::SDXL) {
        feed.add(ctx.unet_in3, pooled_embed,  {1, static_cast<int64_t>(pooled_embed.size())});   // text_embeds (1, 1280)
        feed.add(ctx.unet_in4, pass.time_ids, {1, static_cast<int64_t>(pass.time_ids.size())});  // time_ids    (1, 6)
    }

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
        auto output = feed.run(ctx.cpu_unet, ctx.run_opts, ctx.unet_out0);
        return decodeOutput(output);
    };

    if (ctx.dmlFailed) {
        if (!ctx.cpuFallbackAvailable)
            throw std::runtime_error("GPU UNet failed and no CPU fallback session is loaded");
        return runOnCpu();
    }

    try {
        auto output = feed.run(ctx.unet, ctx.run_opts, ctx.unet_out0);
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
        const bool terminated = what.find("terminate") != std::string::npos;
        if (terminated || !ctx.cpuFallbackAvailable) {
            Logger::info(std::string(terminated ? "GPU unet run terminated: "
                                                : "GPU unet failed (no CPU fallback): ") + what);
            throw;
        }
        ctx.dmlFailed = true;
        Logger::info(std::string("GPU unet failed, switching to CPU for remaining steps: ") + e.what());
        return runOnCpu();
    }
}

std::vector<float> runUNetCFG(const std::vector<float>& x_t,
                              float sigma,
                              const std::vector<float>& alphas_cumprod,
                              const Conditioning& cond,
                              const PassGeometry& pass,
                              GenerationContext& ctx) {
    const int latent_size = pass.latentSize();
    int t = sigmaToTimestep(sigma, alphas_cumprod);
    Logger::info("  UNet t=" + std::to_string(t) + "  (uncond)");
    auto tUncond = Clock::now();
    auto u_eps   = runUNetSingle(x_t, t, cond.uncond_embed, cond.embed_shape, cond.uncond_embeds_pool, pass, ctx);
    Logger::info("  uncond: " + fmtMs(tUncond) + "  (cond)");
    auto tCond   = Clock::now();
    auto c_eps   = runUNetSingle(x_t, t, cond.text_embed,   cond.embed_shape, cond.text_embeds_pool,   pass, ctx);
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