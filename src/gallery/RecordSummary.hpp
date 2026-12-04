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
// from another image, not upscaled) are left out.
std::vector<InfoRow> summarize(const GenerationRecord& record, bool modelInstalled);

// ── "Reuse": the settings of an image put back in the settings panel ─────────

struct ReuseModel {
    std::string id;
    bool        loraCompatible = true;
};

// What Reuse does with the parts of a record that depend on what is installed
// now. The plain values (steps, CFG, size, seed, hires) are taken from the
// record as they are.
struct ReusePlan {
    std::string positive;      // text for the prompt fields: as typed, or the
    std::string negative;      // compiled strings when the record has no typed prompt
    // The typed prompt was written in blocks: the panel takes `record.prompt`
    // itself (SettingsPanel::setPrompt) and shows its blocks.
    bool        inBlocks = false;
    int         modelIndex = -1;   // model to select; `currentModel` when the record's is not installed
    struct Lora { int index; float scale; };
    std::vector<Lora> loras;   // the ones to tick (index in `loraFiles`); all others are unticked
    // One sentence per thing that could not be restored; empty when all was.
    std::vector<std::string> notes;
};

// `models`: the model list, in display order. `currentModel`: the selected
// index (-1 for none). `loraFiles`: the LoRA files offered now (paths or file
// names; matched on the file name).
ReusePlan planReuse(const GenerationRecord& record,
                    const std::vector<ReuseModel>& models, int currentModel,
                    const std::vector<std::string>& loraFiles);

} // namespace gallery
