#pragma once
#include <filesystem>
#include <string>
#include <vector>
#include "../enum/enums.hpp"
#include "ControlImageSpec.hpp"

// Which ControlNets are installed. No SFML, no OpenCV and no ONNX Runtime, so
// domain_tests covers it. docs/10_pipeline/controlnet.md
namespace controlnet {

// One ControlNet: a folder made by scripts/export_controlnet.py.
struct Entry {
    std::string id;     // folder name; what the generation data stores
    std::string dir;    // the folder
    std::string name;   // shown to the user
    ModelType   type = ModelType::SD15;   // the family of model it runs with
    Reads       reads = Reads::Unknown;   // the control image it was trained on, from its name
};

// The name shown for a folder name: the common prefix and suffix of the
// published ControlNet files are left out ("control_v11p_sd15_canny" → "canny").
// A name without them is shown as it is.
std::string displayName(const std::string& id);

// The folders directly inside `dir` whose controlnet.json can be used, sorted
// by id. Not recursive. A missing or unreadable directory gives an empty list;
// a folder that is not a ControlNet's is left out, and so are `<id>.staging`
// and `<id>.old` (an import in progress). Never throws.
std::vector<Entry> scan(const std::filesystem::path& dir);

// The entries a model of this family can run with.
std::vector<Entry> forModel(const std::vector<Entry>& all, ModelType type);

} // namespace controlnet
