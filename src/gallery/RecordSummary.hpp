#pragma once
#include "ImageMetadata.hpp"

#include <string>
#include <vector>

// The generation data of an image as rows of text for the Info column of the
// result panel. Headless: the panel only draws what it is given.
namespace gallery {

struct InfoRow {
    std::string label;
    std::string value;
    // true: a long text shown under its label and word-wrapped (the prompts).
    // false: label and value on one line.
    bool        block = false;
};

// `modelInstalled`: whether the record's model id is in the model list now.
// Rows that do not apply (no negative prompt, no LoRA, no hires pass, not made
// from another image) are left out.
std::vector<InfoRow> summarize(const GenerationRecord& record, bool modelInstalled);

} // namespace gallery
