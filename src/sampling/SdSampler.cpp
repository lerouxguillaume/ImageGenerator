#include "SdSampler.hpp"
#include <algorithm>
#include <cmath>

namespace sd {

const char* samplerId(Sampler s) {
    switch (s) {
        case Sampler::Euler:  return "euler";
        case Sampler::EulerA: return "euler_a";
        case Sampler::Lcm:    return "lcm";
        default:              return "dpmpp_2m";
    }
}

const char* samplerName(Sampler s) {
    switch (s) {
        case Sampler::Euler:  return "Euler";
        case Sampler::EulerA: return "Euler a";
        case Sampler::Lcm:    return "LCM";
        default:              return "DPM++ 2M";
    }
}

const char* scheduleId(NoiseSchedule s) {
    switch (s) {
        case NoiseSchedule::Normal:     return "normal";
        case NoiseSchedule::SgmUniform: return "sgm_uniform";
        default:                        return "karras";
    }
}

const char* scheduleName(NoiseSchedule s) {
    switch (s) {
        case NoiseSchedule::Normal:     return "Normal";
        case NoiseSchedule::SgmUniform: return "SGM uniform";
        default:                        return "Karras";
    }
}

std::optional<Sampler> samplerFromId(std::string_view id) {
    for (Sampler s : kSamplers)
        if (id == samplerId(s)) return s;
    return std::nullopt;
}

std::optional<NoiseSchedule> scheduleFromId(std::string_view id) {
    for (NoiseSchedule s : kSchedules)
        if (id == scheduleId(s)) return s;
    return std::nullopt;
}

std::string samplerLabel(Sampler sampler, NoiseSchedule schedule) {
    std::string label = samplerName(sampler);
    if (schedule == NoiseSchedule::Karras)     label += " Karras";
    if (schedule == NoiseSchedule::SgmUniform) label += " SGM Uniform";
    return label;
}

namespace {

// DPM++ 2M. The arithmetic is kept as it was written in the loop before the
// other samplers came: the golden images depend on it to the last bit.
void stepDpmPp2M(std::vector<float>& x, const std::vector<float>& denoised,
                 float sigma, float sigma_next, SamplerState& state) {
    const std::size_t latent_size = x.size();
    const float ratio       = sigma_next / sigma;
    const float coeff       = 1.0f - ratio;
    const bool  is_last     = (sigma_next == 0.0f);
    // Avoid log(sigma/0) = +Inf on the final step; h is unused there anyway.
    const float h           = is_last ? 0.0f : std::log(sigma / sigma_next);

    if (state.prevDenoised.empty() || is_last) {
        for (std::size_t j = 0; j < latent_size; ++j)
            x[j] = ratio * x[j] + coeff * denoised[j];
    } else {
        const float r = state.hPrev / h;
        for (std::size_t j = 0; j < latent_size; ++j) {
            float D = (1.0f + 1.0f / (2.0f * r)) * denoised[j]
                    - (1.0f / (2.0f * r)) * state.prevDenoised[j];
            x[j] = ratio * x[j] + coeff * D;
        }
    }
    state.prevDenoised = denoised;
    state.hPrev        = h;
}

// Euler: the direction from the clean estimate to x, followed down to `target`.
void stepToward(std::vector<float>& x, const std::vector<float>& denoised, float sigma, float target) {
    const float dt = target - sigma;
    for (size_t j = 0; j < x.size(); ++j)
        x[j] += (x[j] - denoised[j]) / sigma * dt;
}

} // namespace

void samplerStep(Sampler sampler, std::vector<float>& x, const std::vector<float>& denoised,
                 float sigma, float sigmaNext, SamplerState& state,
                 const std::function<float()>& noise) {
    switch (sampler) {
        case Sampler::Euler:
            stepToward(x, denoised, sigma, sigmaNext);
            return;
        case Sampler::EulerA: {
            // The step goes down to a level below the next one, and noise
            // brings it back up to it: sigmaDown^2 + sigmaUp^2 = sigmaNext^2.
            const float s2 = sigma * sigma, n2 = sigmaNext * sigmaNext;
            const float sigmaUp   = std::min(sigmaNext, std::sqrt(std::max(n2 * (s2 - n2) / s2, 0.0f)));
            const float sigmaDown = std::sqrt(std::max(n2 - sigmaUp * sigmaUp, 0.0f));
            stepToward(x, denoised, sigma, sigmaDown);
            if (sigmaNext > 0.0f)
                for (float& v : x) v += noise() * sigmaUp;
            return;
        }
        case Sampler::Lcm:
            // The clean estimate itself, with fresh noise up to the next level.
            for (size_t j = 0; j < x.size(); ++j)
                x[j] = sigmaNext > 0.0f ? denoised[j] + noise() * sigmaNext : denoised[j];
            return;
        default:
            stepDpmPp2M(x, denoised, sigma, sigmaNext, state);
            return;
    }
}

} // namespace sd
