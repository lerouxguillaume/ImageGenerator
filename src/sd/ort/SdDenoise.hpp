#pragma once
#include "SdRun.hpp"
#include "SdTypes.hpp"
#include "../core/SdNoise.hpp"
#include <vector>

namespace sd {

// One denoising pass (the sampler and the noise levels of `schedule`) at the size of `pass`, from noise or,
// with an `initLatent` and a schedule that starts partway down, from that latent
// noised to the start level (img2img, hires pass 2).
// keepMask (inpainting, with an initLatent): 1 = regenerate, 0 = keep, between the two a cell of the soft edge, per latent cell;
// the other cells are put back to the source at each step.
// Draws its noise from `noise`, the run's source (seedRng() before the call).
// Returns an empty Latent when the run was cancelled between two steps.
// Throws UnetNonFiniteError on a NaN / Inf UNet output; lets Ort::Exception
// through (a cancel during a step, out of GPU memory).
Latent denoiseLatent(const DenoiseSchedule&    schedule,
                     const std::vector<float>& alphas_cumprod,
                     const Conditioning&       cond,
                     const PassGeometry&       pass,
                     GenerationContext&        ctx,
                     const RunHooks&           hooks,
                     NoiseRng&                 noise,
                     const Latent&             initLatent = {},
                     const std::vector<float>* keepMask   = nullptr);

} // namespace sd
