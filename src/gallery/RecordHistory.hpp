#pragma once
#include "ImageMetadata.hpp"
#include "RecordSummary.hpp"

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

// The history of an image: the image it was made from, the one that one was
// made from, and so on back to an image made from the prompt alone. Each PNG
// records the file name of its source (an Edit, an inpainting run, an upscale,
// a detail); this follows those names. Headless: the files are read through a
// function, so domain_tests covers the rules (docs/10_pipeline/generation_data.md).
namespace gallery {

// What is known of a file by its name.
struct HistoryFile {
    bool                            exists = false;
    std::optional<GenerationRecord> record;   // none: no generation data in it
};
using HistoryReader = std::function<HistoryFile(const std::string& fileName)>;

struct HistoryStep {
    std::string file;   // file name
    // How this file was made: "from the prompt, seed 42", "inpainted over
    // noise, strength 0.75, seed 43", "upscaled x2", "2 faces redrawn", or why
    // the history stops here ("not in this folder", "no generation data").
    std::string what;
};

inline constexpr int kHistoryMaxSteps = 32;

// The steps, the image itself first. It stops at an image made from the
// prompt, at a file that is not there or carries no data, at a file already
// seen (two files naming each other) and after kHistoryMaxSteps.
std::vector<HistoryStep> history(const std::string& fileName, const HistoryReader& read);

// The same, the files read from `folder` (the image's own).
std::vector<HistoryStep> history(const std::filesystem::path& file);

// For the Info column: nothing for an image that was not made from another;
// else a "HISTORY" row, then one row per step (the file, and under it how it
// was made).
std::vector<InfoRow> historyRows(const std::vector<HistoryStep>& steps);

} // namespace gallery
