#pragma once
// One LoRA of a run: the file and its strength. A type of the pipeline (the
// run's settings, the model cache's key, the injector), not of the app's config.
#include <string>

struct LoraEntry {
    std::string path;       // path to .safetensors file (relative to working dir)
    float       scale = 1.0f;

    bool operator==(const LoraEntry& o) const { return path == o.path && scale == o.scale; }
};
