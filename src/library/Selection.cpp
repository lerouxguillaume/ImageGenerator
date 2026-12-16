#include "Selection.hpp"

#include "View.hpp"
#include "../sheet/SheetLayout.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace library {

bool Selection::toggle(const std::string& name, const Images& images) {
    if (rowOf(name, images) < 0) return false;
    if (names_.erase(name) == 0) names_.insert(name);
    last_ = name;
    return true;
}

bool Selection::extendTo(const std::string& name, const std::string& marked, const Images& images) {
    const int to = rowOf(name, images);
    if (to < 0) return false;
    int from = rowOf(names_.empty() ? marked : last_, images);
    if (from < 0) from = to;
    const auto [low, high] = std::minmax(from, to);
    for (int row = low; row <= high; ++row) names_.insert(images[static_cast<std::size_t>(row)].filename);
    last_ = images[static_cast<std::size_t>(from)].filename;
    return true;
}

void Selection::all(const Images& images) {
    for (const gallery::ImageEntry& image : images) names_.insert(image.filename);
}

void Selection::clear() {
    names_.clear();
    last_.clear();
}

bool Selection::follow(const Images& images) {
    if (names_.empty()) return false;
    std::set<std::string> kept;
    for (const gallery::ImageEntry& image : images)
        if (names_.contains(image.filename)) kept.insert(image.filename);
    if (kept.size() == names_.size()) return false;
    names_ = std::move(kept);
    return true;
}

std::vector<std::string> Selection::inOrder(const Images& images) const {
    std::vector<std::string> out;
    for (const gallery::ImageEntry& image : images)
        if (names_.contains(image.filename)) out.push_back(image.filename);
    return out;
}

std::string selectedText(std::size_t count) { return std::to_string(count) + " selected"; }

std::string whyNoSheet(std::size_t count) {
    if (count < 2) return "Select two images or more.";
    if (count > static_cast<std::size_t>(sheet::kMaxImages))
        return "A sheet takes " + std::to_string(sheet::kMaxImages) + " images at most.";
    return {};
}

}  // namespace library
