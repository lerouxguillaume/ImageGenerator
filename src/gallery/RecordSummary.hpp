#pragma once
#include "ImageMetadata.hpp"

#include <optional>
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
                                   // or the record is another tool's (its model is a name only)
    // Another tool's sampler that the app does not have: the panel keeps its own.
    bool        keepSampler = false;
    // A record without a size (another tool's text without "Size"): the panel keeps its own.
    bool        keepSize = false;
    struct Lora { int index; float scale; };
    std::vector<Lora> loras;   // the ones to tick (index in `loraFiles`); all others are unticked
    // ControlNet: true when the record used one and it can be used again (it
    // is installed and its image was found). The card is then turned on with
    // the record's ControlNet, image and settings; otherwise it is turned off.
    bool        controlOn = false;
    // The record's pose or depth detector is not installed: the card takes
    // the first one installed in its place (an empty id).
    bool        controlOtherDetector = false;
    // A prompt per region: the REGIONS card that gives the record's regions,
    // when they are the parts of one of its layouts. The card is turned on
    // with it; without it the card is turned off.
    std::optional<region::Card> regions;
    // One sentence per thing that could not be restored; empty when all was.
    std::vector<std::string> notes;
};

// What the caller knows about the ControlNet of a record.
struct ReuseControl {
    std::vector<std::string> installedIds;   // folder names of the ControlNets installed
    bool                     imageFound = false;   // the record's image file was found
    std::vector<std::string> poseDetectorIds;      // ids of the pose detectors installed
    std::vector<std::string> depthDetectorIds;     // ids of the depth detectors installed
};

// `models`: the model list, in display order. `currentModel`: the selected
// index (-1 for none). `control`: see ReuseControl. `loraFiles`: the LoRA files offered now (paths or file
// names; matched on the file name).
ReusePlan planReuse(const GenerationRecord& record,
                    const std::vector<ReuseModel>& models, int currentModel,
                    const std::vector<std::string>& loraFiles,
                    const ReuseControl& control = {});

} // namespace gallery
