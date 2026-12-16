#pragma once
// The settings of a few images side by side, and what differs between them,
// from the rows of their generation data (gallery::summarize). Headless: the
// window shows it (window::CompareImages).
//
//  - Every row is given, in the order of the data, with a place for each image:
//    the same row is at the same height under all of them.
//  - Two rows of one label are of the same thing when a name says so (a LoRA
//    at two strengths is one row); one that an image does not have is empty
//    there.
//  - What is not the same in all of them is lit: the whole value, or in a long
//    text the words that another image does not have. Their order counts, as
//    it does for a model: a word moved is lit too.
//  - An image without data tells nothing: the others are compared without it.
#include "../gallery/RecordSummary.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace library {

struct Part {
    std::string text;
    bool        lit = false;

    bool operator==(const Part&) const = default;
};

struct ComparedRow {
    std::string label;
    bool        block   = false;   // a long text, under its label
    bool        differs = false;
    // One for each image, in their order; empty for one that does not have it.
    std::vector<std::vector<Part>> sides;
};

using InfoRows = std::vector<gallery::InfoRow>;

// No rows: that file has no generation data.
std::vector<ComparedRow> compare(const std::vector<std::optional<InfoRows>>& images);

// How many are put side by side.
inline constexpr std::size_t kMostCompared = 4;

// Why so many selected images cannot be compared; "" when they can.
std::string whyNoCompare(std::size_t count);

}  // namespace library
