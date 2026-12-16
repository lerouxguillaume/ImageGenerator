#pragma once
// What differs between two images, from the rows of their generation data
// (gallery::summarize). Headless: the window shows it (window::CompareImages).
//
//  - Only the rows that are not the same are given, in the order of the data;
//    the others are named in one line.
//  - Two rows of one label are of the same thing when a name says so (a LoRA
//    at two strengths is one row); one that only one image has is alone.
//  - In a long text, the words of one side only are lit. Their order counts,
//    as it does for a model: a word moved is lit on both.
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

struct Difference {
    std::string label;
    bool        block = false;   // a long text, under its label
    // Empty on the side that does not have it.
    std::vector<Part> left;
    std::vector<Part> right;
};

struct Comparison {
    std::vector<Difference> rows;
    // "The same settings", "Same model, seed and size"; "" when nothing is, or
    // when one of the two has no data.
    std::string same;
};

// No rows: that file has no generation data.
Comparison compare(const std::optional<std::vector<gallery::InfoRow>>& left,
                   const std::optional<std::vector<gallery::InfoRow>>& right);

// Why so many selected images cannot be compared; "" when they can.
std::string whyNoCompare(std::size_t count);

}  // namespace library
