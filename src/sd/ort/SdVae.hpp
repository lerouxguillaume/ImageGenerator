#pragma once
#include "SdTypes.hpp"
#include "../core/SdNoise.hpp"
#include <opencv2/core.hpp>
#include <vector>

namespace sd {

// Decode a denoised latent to an OpenCV BGR Mat. The VAE input shape is taken
// from the Latent's own w/h, so the decoder follows the latent's resolution.
// The exported VAE handles latent unscaling internally via the model's
// configured VAE scaling factor.
// Never uses ctx.stoppable, so it is unaffected by SetTerminate() from the
// cancellation watcher: Ort::RunOptions{nullptr}, or the give-back below.
// giveBack: the decode that ends an image, or the one before a hires pass's
// upscaler. With the shared CUDA pool, the run options of that decode carry
// only "memory.enable_memory_arena_shrinkage": once it is done the pool gives
// its free memory back to the driver, so what a large run cut it into does not
// stay for the next run (backlog.md, the second Medium item), nor under the
// upscaler (on SDXL at 12 GB the base pass left 10.9 GB taken, the upscaler
// spilled and its 25 tiles took 120 s instead of 6; QA pass 41, B1). Still
// never ctx.stoppable: a cancel does not reach the decode.
cv::Mat decodeLatent(const Latent& x, GenerationContext& ctx, bool giveBack = false);

// Encode a BGR image to a latent vector using the model's VAE encoder.
// img is resized to (cfg_w × cfg_h), converted BGR→RGB, normalised to [-1,1],
// and transposed to CHW before inference. The encoder output has shape
// [1, 8, H/8, W/8]: the first 4 channels are the mean; the remaining 4 are
// log-variance. Without `sampleWith` (default) the posterior mean is returned —
// deterministic, preferred for img2img. With it, z = mean + std*eps, eps drawn
// from that noise source.
// Result is scaled by ctx.vaeScalingFactor before return, wrapped in a Latent
// carrying its latent-grid dimensions (cfg_w/8 × cfg_h/8).
// `encoder` is the model's own (ctx.requireVaeEncoder()): a model without a VAE
// encoder has none to give, so the call cannot be made for it.
// beforeHiresPass: the encode that starts a hires second pass. With the shared
// CUDA pool, its run options carry the give-back as decodeLatent's giveBack,
// so what the decode and the encode at the large size cut the pool into does
// not stay under the second pass (backlog.md, Medium items; measured 2026-12-07).
Latent encodeImage(VaeEncoder& encoder,
                    const cv::Mat& img,
                    int cfg_w, int cfg_h,
                    GenerationContext& ctx,
                    NoiseRng* sampleWith = nullptr,
                    bool beforeHiresPass = false);

} // namespace sd
