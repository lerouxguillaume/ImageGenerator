#pragma once
// The samplers: their names, and the step each one takes. No ONNX Runtime and
// no OpenCV, so domain_tests covers it; the denoising loop (SdDenoise.cpp)
// calls samplerStep() once per step. docs/10_pipeline/scheduler.md
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include "../enum/enums.hpp"

namespace sd {

// Every sampler and every schedule, in the order the window shows them.
inline constexpr Sampler       kSamplers[]  = {Sampler::DpmPp2M, Sampler::Euler, Sampler::EulerA, Sampler::Lcm};
inline constexpr NoiseSchedule kSchedules[] = {NoiseSchedule::Karras, NoiseSchedule::Normal,
                                               NoiseSchedule::SgmUniform};
inline constexpr int kSamplerCount  = 4;
inline constexpr int kScheduleCount = 3;

// What the files keep ("dpmpp_2m", "euler", "euler_a", "lcm"; "karras",
// "normal", "sgm_uniform") and what the window shows ("DPM++ 2M", "Euler",
// "Euler a", "LCM"; "Karras", "Normal", "SGM uniform").
const char* samplerId(Sampler s);
const char* samplerName(Sampler s);
const char* scheduleId(NoiseSchedule s);
const char* scheduleName(NoiseSchedule s);
// nullopt for a text that is none of the ids.
std::optional<Sampler>       samplerFromId(std::string_view id);
std::optional<NoiseSchedule> scheduleFromId(std::string_view id);
// The pair as the other Stable Diffusion tools write it in an image's
// "parameters" text: "DPM++ 2M Karras", "Euler a", "Euler SGM Uniform".
std::string samplerLabel(Sampler sampler, NoiseSchedule schedule);

// What a sampler keeps from one step to the next. A new one for each pass.
struct SamplerState {
    std::vector<float> prevDenoised;   // DPM++ 2M: the estimate of the step before
    float              hPrev = 0.0f;   // and the size of that step, in log sigma
};

// One step: `x` (the noisy latent at level `sigma`) is moved to level
// `sigmaNext` (0 after the last step), given `denoised`, the clean image the
// model estimates from x. `noise` gives N(0,1) values; only Euler a and LCM
// draw from it, one per value of x, and none on the last step.
void samplerStep(Sampler                      sampler,
                 std::vector<float>&          x,
                 const std::vector<float>&    denoised,
                 float                        sigma,
                 float                        sigmaNext,
                 SamplerState&                state,
                 const std::function<float()>& noise);

} // namespace sd
