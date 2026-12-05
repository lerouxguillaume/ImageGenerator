#pragma once
#include <vector>
#include "../enum/enums.hpp"

namespace sd {

// DDPM scaled_linear alpha_bar schedule matching the diffusers SD v1.5 default.
std::vector<float> buildAlphasCumprod(int T, float beta_start, float beta_end);

// Karras sigma schedule. Returns num_steps+1 values; last entry is 0.
std::vector<float> buildKarrasSchedule(const std::vector<float>& alphas_cumprod, int num_steps);

// "Normal" sigma schedule: the noise levels of num_steps training timesteps
// evenly spaced from the last to the first (between two timesteps the level
// is interpolated on its logarithm). Returns num_steps+1 values; last entry is 0.
std::vector<float> buildNormalSchedule(const std::vector<float>& alphas_cumprod, int num_steps);

// "SGM uniform" sigma schedule: evenly spaced timesteps as Normal, but the
// marks are num_steps + 1 and the lowest is left out, so the last step starts
// higher. Returns num_steps+1 values; last entry is 0.
std::vector<float> buildSgmUniformSchedule(const std::vector<float>& alphas_cumprod, int num_steps);

// The schedule of that kind.
std::vector<float> buildSchedule(NoiseSchedule kind, const std::vector<float>& alphas_cumprod, int num_steps);

// Map a sigma to the nearest DDPM integer timestep.
int sigmaToTimestep(float sigma, const std::vector<float>& alphas_cumprod);

} // namespace sd
