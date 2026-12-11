#include "SdDenoise.hpp"
#include "../../sampling/SdSampler.hpp"
#include "SdUNet.hpp"
#include "SdUtils.hpp"
#include "../../inpaint/InpaintMask.hpp"
#include "../../managers/Logger.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace sd {

// ── Denoising loop ───────────────────────────────────────────

Latent denoiseLatent(const DenoiseSchedule&    schedule,
                     const std::vector<float>& alphas_cumprod,
                     const Conditioning&       cond,
                     const PassGeometry&       pass,
                     GenerationContext&        ctx,
                     const RunHooks&           hooks,
                     NoiseRng&                 noise,
                     const Latent&             initLatent,
                     const std::vector<float>* keepMask) {
    const std::vector<float>& sigmas = schedule.sigmas;
    const int num_steps   = schedule.steps;
    const int startStep   = schedule.startStep;
    const int latent_size = pass.latentSize();

    // Inpainting (keepMask: 1 = regenerate, per latent cell) needs the noise of
    // the start again at every step, to put the cells outside the mask back to
    // the source image noised to that step. Same draws, in the same order, as
    // without a mask.
    const bool inpainting = keepMask && !initLatent.empty();
    std::vector<float> startNoise;
    if (inpainting) startNoise.resize(latent_size);

    std::vector<float> x(latent_size);
    if (initLatent.empty() || startStep == 0) {
        // txt2img: pure noise at sigmas[0]
        for (int j = 0; j < latent_size; ++j) {
            const float n = noise.normal();
            if (inpainting) startNoise[j] = n;
            x[j] = n * sigmas[0];
        }
    } else {
        // img2img: init latent + noise at the truncated start sigma
        const float sigma0 = sigmas[startStep];
        for (int j = 0; j < latent_size; ++j) {
            const float n = noise.normal();
            if (inpainting) startNoise[j] = n;
            x[j] = initLatent.data[j] + n * sigma0;
        }
    }

    SamplerState sampler;
    auto tDenoise = Clock::now();

    for (int step = startStep; step < num_steps; ++step) {
        if (hooks.cancelled()) {
            // Steps done in this pass, as the window counts them (the schedule
            // of an Edit or of the hires pass starts partway down).
            Logger::info("Denoising cancelled: " + std::to_string(step - startStep) + " of "
                         + std::to_string(num_steps - startStep) + " steps of this pass done");
            return {};
        }
        float sigma      = sigmas[step];
        float sigma_next = sigmas[step + 1];
        auto  tStep      = Clock::now();

        float c_in = 1.0f / std::sqrt(1.0f + sigma * sigma);
        std::vector<float> x_t(latent_size);
        for (int j = 0; j < latent_size; ++j) x_t[j] = x[j] * c_in;

        std::vector<float> eps;
        try {
            eps = runUNetCFG(x_t, sigma, alphas_cumprod, cond, pass, ctx);
        } catch (const Ort::Exception&) {
            // A cancel that lands during the UNet run ends it by an exception:
            // the count is written here as it is between two steps.
            if (hooks.cancelled())
                Logger::info("Denoising cancelled: " + std::to_string(step - startStep) + " of "
                             + std::to_string(num_steps - startStep) + " steps of this pass done");
            throw;
        }
        if (std::isnan(eps[0]) || std::isinf(eps[0]))
            throw UnetNonFiniteError("NaN/Inf in UNet output at step "
                                     + std::to_string(step + 1)
                                     + " (sigma=" + std::to_string(sigma)
                                     + ") — likely fp16 overflow; try reducing guidance scale");

        std::vector<float> denoised(latent_size);
        for (int j = 0; j < latent_size; ++j)
            denoised[j] = x[j] - sigma * eps[j];

        // Live preview: what the image would be if the run stopped here.
        hooks.showEstimate(denoised, pass.latentW, pass.latentH, ctx.model_type);

        samplerStep(schedule.sampler, x, denoised, sigma, sigma_next, sampler, [&noise] { return noise.normal(); });

        // Outside the mask: the source image at the noise level this step ends
        // at (none after the last step).
        // A cell of the soft edge is held for the first part of the pass only
        // (the mask is graded: inpaint::toLatent).
        if (inpainting) {
            const float remaining = static_cast<float>(num_steps - (step + 1))
                                  / static_cast<float>(std::max(num_steps - startStep, 1));
            inpaint::keepOutside(x, initLatent.data, startNoise, sigma_next, *keepMask,
                                 static_cast<int>(x.size() / keepMask->size()), remaining);
        }

        {
            float x_mn = 1e9f, x_mx = -1e9f, x_sum = 0.0f;
            bool  nan_seen = false;
            for (float v : x) {
                if (std::isnan(v) || std::isinf(v)) { nan_seen = true; break; }
                x_mn = std::min(x_mn, v); x_mx = std::max(x_mx, v); x_sum += v;
            }
            if (nan_seen)
                Logger::info("  [NaN/Inf] step " + std::to_string(step + 1)
                             + "  σ=" + std::to_string(sigma));
            else
                Logger::info("  step " + std::to_string(step + 1) + "/" + std::to_string(num_steps)
                             + "  σ=" + std::to_string(sigma)
                             + "  lat[" + std::to_string(x_mn) + ", " + std::to_string(x_mx)
                             + "] mean=" + std::to_string(x_sum / static_cast<float>(latent_size))
                             + "  " + fmtMs(tStep));
        }
        hooks.stepDone();
    }

    Logger::info("Denoising complete in " + fmtMs(tDenoise));
    // Carry the latent's resolution out with its data.
    return Latent{ std::move(x), pass.latentW, pass.latentH };
}

} // namespace sd
