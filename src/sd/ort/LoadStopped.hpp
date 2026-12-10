#pragma once
// Thrown by the model load (loadModels, reloadTextEncoders, the LoRA merge)
// when its stop token was triggered: between two sessions, two warm-ups, two
// layers of a LoRA. A session being built is not stopped from outside: the
// wait is at most the longest one (the UNet). What was built is freed on the
// way out; runPipelineImpl catches it and ends the run as stopped.
//
// A std::runtime_error so that a caller that does not know it still ends;
// the loader's own catches of std::exception (the CPU fallback UNet, the
// edited UNet graph) rethrow it first.
#include <stdexcept>

namespace sd {

struct LoadStopped : std::runtime_error {
    LoadStopped() : std::runtime_error("the model load was stopped") {}
};

} // namespace sd
