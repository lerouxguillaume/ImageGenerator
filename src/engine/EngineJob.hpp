#pragma once
// A run of the app as a job of the engine: what the engine cannot make yet,
// said by name before it is asked, the chunks of the prompts as it reads them,
// the noise an image starts from, and the command line the app starts it with.
// No process and no file here: the run itself is sd/engine/EngineRun.
#include "EngineClient.hpp"
#include "EngineMessages.hpp"
#include "../prompt/PromptChunks.hpp"
#include "../sd/core/GenerationParams.hpp"
#include "../size/ImageSize.hpp"
#include "../upscale/UpscalePlan.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace engine {

// Why the engine cannot make this run yet: one sentence that names what was
// asked. Empty when it can. Never left out without a word: a run with a
// ControlNet made without it would be another image under the same settings.
std::string whyNotYet(const GenerationParams& params);

// A chunk as the engine reads it. `secondEncoder` (SDXL): the same tokens for
// the second text encoder, padded with id 0 after the first end-of-text token
// as its reference tokenizer does; CLIP-L pads with end-of-text (CLAUDE.md).
Chunk chunkOf(const prompt_chunks::Chunk& chunk, bool secondEncoder);

// The job of a run, its images apart (their files are the run's). `width`,
// `height`, `steps`: as the run settled them. The two plans have the same
// number of chunks. The LoRAs are the run's, each file by its whole path: the
// engine's working folder is not the app's. An Edit's start step is the ONNX
// path's (GenerationParams::baseStartStep, 0 at full strength); its source is
// a file of the run, as the images are.
Job jobOf(const std::string& modelDir, const GenerationParams& params, int width, int height, int steps,
          const prompt_chunks::Plan& prompt, const prompt_chunks::Plan& negative, bool secondEncoder);

// The second pass of a run as the engine reads it. `latent`: the latent itself
// is enlarged, else the image it decodes to. The enlargement is the ONNX
// path's (resizeToCover in SdHires.cpp): one factor for both sides that covers
// the pass, what is over cut half on each side (imagesize::coverOf), counted
// in what is enlarged, latent cells or pixels. `steps` and `startStep`: the
// pass's own (GenerationParams::hiresEffectiveSteps, hiresStartStep).
JobHires hiresOf(bool latent, imagesize::Size base, imagesize::Size pass, int steps, int startStep);
// The same with an upscaler: it runs over the first pass's image, by the plan
// of an Upscale (tilePlanOf), and its result, `scale` times the first pass,
// is what is brought to the pass: often reduced, as the ONNX path's
// resizeToPass does.
JobHires hiresOf(const upscale::UpscalerInfo& upscaler, bool onCpu, imagesize::Size base, imagesize::Size pass,
                 int steps, int startStep);

// The noise an image of this seed starts from: N(0,1), 4 planes of
// (height / 8) x (width / 8), in the order and with the values the ONNX path
// draws for the same seed (sd::NoiseRng seeded with it, nothing drawn before).
// Then, for a sampler that adds noise at each step (Euler a, LCM), what it
// adds at each step but the last, from the same stream in the order of the
// steps, as the ONNX loop draws it: noiseLatents() latents in all.
// For an Edit `seed` is sd::editNoiseSeed's and `steps` the steps it runs; for
// the second pass, sd::hiresNoiseSeed's, the pass's size and the steps it runs.
std::vector<float> noiseOf(std::int64_t seed, int width, int height, Sampler sampler, int steps);
int                noiseLatents(Sampler sampler, int steps);

// An image of width x height given to `upscaler`, as the engine reads it. The
// plan is the app's (upscale::tileStarts, blendWeights): the tiles of the
// upscaler's own size and overlap, an image smaller than a tile being one tile
// of its size, and the blend at a side two tiles share, counted in the
// result's pixels at the scale the upscaler's description gives. The engine
// refuses an upscaler of another scale.
TilePlan tilePlanOf(const upscale::UpscalerInfo& upscaler, int width, int height, bool onCpu);
// The Upscale of an image of that size, its files apart (the run's).
UpscaleRequest upscaleOf(const upscale::UpscalerInfo& upscaler, int width, int height, bool onCpu);

// How the app starts its engine: the environment's Python, the package from
// the app's folder, the pins files of the app's scripts, and the card when
// the build uses one.
Launch appLaunch(const std::filesystem::path& python, const std::filesystem::path& appDir, bool card);

} // namespace engine
