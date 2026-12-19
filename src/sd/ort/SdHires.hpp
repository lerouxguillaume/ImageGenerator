#pragma once
// Hires fix: after the base pass, a second low-strength denoise at a larger
// size. What is decided once per
// run is in HiresPlan; runHiresPass() is the pass itself, once per image.
#include "../core/GenerationParams.hpp"
#include "SdRun.hpp"
#include "SdTypes.hpp"
#include "../core/SdNoise.hpp"
#include <cstdint>
#include <opencv2/core.hpp>
#include <vector>

namespace sd {

struct HiresPlan {
    bool            on      = false;
    float           scale   = 1.0f;   // as run: the SDXL ceiling applied
    int             latentW = 0;      // hires latent grid (pixels / 8), snapped
    int             latentH = 0;
    DenoiseSchedule schedule;         // pass 2: its own steps, started partway down
    HiresConfig     config;           // mode, strength, steps, upscaler as asked
};

// Decides whether the hires pass runs and at what size. It does not when the
// model is not hires-capable or the run is an inpainting run (both logged).
// Throws std::runtime_error for the Upscaler mode without an upscaler.
// `vaeEncoder`: the model has one (the loaded model's ctx.hasVaeEncoder(); the
// engine's models all do). No loaded model is read: the engine's run plans
// with it too.
HiresPlan planHires(const GenerationParams&   params,
                    const ModelConfig&        cfg,
                    bool                      vaeEncoder,
                    bool                      inpaintOn,
                    const std::vector<float>& alphas_cumprod);

// The hires mode as run, and as written in the generation data. Pixel and
// Upscaler both need the VAE encoder; without it the latent route runs.
const char* hiresModeName(UpscaleMode mode, bool vaeEncoderAvailable);

// The seed of the noise of an image's hires pass: its own stream, apart from
// the first pass's and the batch's, so turning hires on never shifts either.
inline int64_t hiresNoiseSeed(int64_t imageSeed) { return imageSeed + 0x9E3779B9; }   // golden ratio bits

// Grows `base` to the hires size (by the plan's mode) and denoises it again.
// Its noise comes from its own stream: `noise`, the run's source, is seeded
// again from imageSeed, so turning hires on never changes the base pass or the
// other images of a batch.
// Returns an empty Latent when the run was cancelled.
Latent runHiresPass(const Latent&             base,
                    const HiresPlan&          plan,
                    int64_t                   imageSeed,
                    const std::vector<float>& alphas_cumprod,
                    const Conditioning&       cond,
                    GenerationContext&        ctx,
                    const RunHooks&           hooks,
                    NoiseRng&                 noise);

// The same pass given to a finished image (Sharpen detail), in place of a base
// latent: `image`, already enlarged or not, is brought to the size of the pass
// and denoised again. The image a run without hires wrote comes out as that
// run with it: the decode and the noise are the same.
Latent runHiresPassOnImage(const cv::Mat&            image,
                           const HiresPlan&          plan,
                           int64_t                   imageSeed,
                           const std::vector<float>& alphas_cumprod,
                           const Conditioning&       cond,
                           GenerationContext&        ctx,
                           const RunHooks&           hooks,
                           NoiseRng&                 noise);

} // namespace sd
