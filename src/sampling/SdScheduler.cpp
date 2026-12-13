#include "SdScheduler.hpp"
#include <algorithm>
#include <cmath>

namespace sd {

std::vector<float> buildAlphasCumprod(int T, float beta_start, float beta_end) {
    float sqrt_start = std::sqrt(beta_start);
    float sqrt_end   = std::sqrt(beta_end);
    std::vector<float> alphas(static_cast<std::size_t>(T));
    float cum = 1.0f;
    for (std::size_t ti = 0; ti < alphas.size(); ++ti) {
        float t_frac = static_cast<float>(ti) / static_cast<float>(T - 1);
        float beta   = std::pow(sqrt_start + t_frac * (sqrt_end - sqrt_start), 2.0f);
        cum     *= (1.0f - beta);
        alphas[ti] = cum;
    }
    return alphas;
}

std::vector<float> buildKarrasSchedule(const std::vector<float>& alphas_cumprod, int num_steps) {
    auto alphaBarToSigma = [](float ab) { return std::sqrt((1.0f - ab) / ab); };

    const float rho = 7.0f;
    const std::size_t T = alphas_cumprod.size();
    float sigma_max     = alphaBarToSigma(alphas_cumprod[T - 1]);
    float sigma_min     = alphaBarToSigma(alphas_cumprod[0]);
    float inv_rho_max   = std::pow(sigma_max, 1.0f / rho);
    float inv_rho_min   = std::pow(sigma_min, 1.0f / rho);

    // num_steps < 1 would index sigmas[-1] in callers; num_steps == 1 would
    // divide 0/0 below (NaN sigma). Treat both as a single step at sigma_max.
    const auto steps = static_cast<std::size_t>(std::max(num_steps, 1));
    std::vector<float> sigmas(steps + 1);
    for (std::size_t s = 0; s < steps; ++s) {
        float ramp  = steps > 1
            ? static_cast<float>(s) / static_cast<float>(steps - 1) : 0.0f;
        sigmas[s]   = std::pow(inv_rho_max + ramp * (inv_rho_min - inv_rho_max), rho);
    }
    sigmas[steps] = 0.0f;
    return sigmas;
}

namespace {

// The noise level of a training timestep that may fall between two of them:
// interpolated on the logarithm.
float sigmaAtTimestep(const std::vector<float>& alphas_cumprod, float t) {
    auto logSigma = [&](int i) {
        const float ab = alphas_cumprod[static_cast<size_t>(i)];
        return 0.5f * std::log((1.0f - ab) / ab);
    };
    const int   T  = static_cast<int>(alphas_cumprod.size());
    const int   lo = std::clamp(static_cast<int>(std::floor(t)), 0, T - 1);
    const int   hi = std::min(lo + 1, T - 1);
    const float w  = std::clamp(t - static_cast<float>(lo), 0.0f, 1.0f);
    return std::exp((1.0f - w) * logSigma(lo) + w * logSigma(hi));
}

} // namespace

std::vector<float> buildNormalSchedule(const std::vector<float>& alphas_cumprod, int num_steps) {
    const int T = static_cast<int>(alphas_cumprod.size());
    num_steps = std::max(num_steps, 1);
    std::vector<float> sigmas(static_cast<size_t>(num_steps) + 1);
    for (int s = 0; s < num_steps; ++s) {
        // From the last timestep down to the first; one step = the last timestep.
        const float ramp = num_steps > 1
            ? static_cast<float>(s) / static_cast<float>(num_steps - 1) : 0.0f;
        sigmas[static_cast<size_t>(s)] = sigmaAtTimestep(alphas_cumprod, static_cast<float>(T - 1) * (1.0f - ramp));
    }
    sigmas[static_cast<size_t>(num_steps)] = 0.0f;
    return sigmas;
}

std::vector<float> buildSgmUniformSchedule(const std::vector<float>& alphas_cumprod, int num_steps) {
    const int T = static_cast<int>(alphas_cumprod.size());
    num_steps = std::max(num_steps, 1);
    std::vector<float> sigmas(static_cast<size_t>(num_steps) + 1);
    // The timesteps of num_steps + 1 even marks from the last to the first,
    // the first timestep itself left out: 4 steps are 999, 749, 500, 250.
    for (int s = 0; s < num_steps; ++s)
        sigmas[static_cast<size_t>(s)] = sigmaAtTimestep(
            alphas_cumprod,
            static_cast<float>(T - 1) * (1.0f - static_cast<float>(s) / static_cast<float>(num_steps)));
    sigmas[static_cast<size_t>(num_steps)] = 0.0f;
    return sigmas;
}

std::vector<float> buildSchedule(NoiseSchedule kind, const std::vector<float>& alphas_cumprod, int num_steps) {
    switch (kind) {
        case NoiseSchedule::Normal:     return buildNormalSchedule(alphas_cumprod, num_steps);
        case NoiseSchedule::SgmUniform: return buildSgmUniformSchedule(alphas_cumprod, num_steps);
        default:                        return buildKarrasSchedule(alphas_cumprod, num_steps);
    }
}

int sigmaToTimestep(float sigma, const std::vector<float>& alphas_cumprod) {
    float ab = 1.0f / (1.0f + sigma * sigma);
    int T = static_cast<int>(alphas_cumprod.size());
    int lo = 0, hi = T - 1;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (alphas_cumprod[static_cast<std::size_t>(mid)] < ab) hi = mid;
        else lo = mid + 1;
    }
    // lo is the first index where alphas_cumprod[lo] < ab (upper bound).
    // Return the nearest neighbour rather than always rounding up.
    if (lo > 0 && lo < T) {
        const auto  at        = static_cast<std::size_t>(lo);
        const float dist_lo   = ab - alphas_cumprod[at];      // always >= 0
        const float dist_prev = alphas_cumprod[at - 1] - ab;  // always >= 0
        if (dist_prev < dist_lo) return lo - 1;
    }
    return std::min(lo, T - 1);
}

} // namespace sd