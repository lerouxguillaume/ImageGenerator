#pragma once
#include "SdRun.hpp"
#include "../core/SharpenRequest.hpp"

namespace sd {

class Pipeline;

// Sharpen detail: the image of `request` enlarged (by its upscaler, or plainly)
// and redrawn in part at the larger size, then written as a PNG with the
// source's generation data and what the pass was (its `hires`, which names the
// source). The image a plain run wrote comes out as that run with a hires pass.
//
// The upscaler runs first, and needs the model for nothing: when the card has
// not the room for it beside a model that is loaded, the model is released and
// loaded again after it (sd::upscaleFile always does).
// `steps`: what hooks.progressStep counts up to, the upscaler's tiles, then the
// steps of the pass.
// False, with nothing written, when stopped. Throws like Pipeline::run(), and
// when the source cannot be read or the result cannot be written.
[[nodiscard]] bool sharpenFile(Pipeline& pipeline, const SharpenRequest& request, const RunHooks& hooks = {},
                               jobs::Reported<int>* steps = nullptr);

} // namespace sd
