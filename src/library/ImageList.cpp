#include "ImageList.hpp"

#include <cstddef>
#include <cstdint>

namespace library {

bool due(const Seen& seen, const std::filesystem::path& folder,
         const std::optional<std::filesystem::file_time_type>& changed) {
    if (!seen.read || seen.folder != folder) return true;
    return changed && changed != seen.changed;
}

std::vector<Step> stepsBetween(const std::vector<gallery::ImageEntry>& old,
                               const std::vector<gallery::ImageEntry>& fresh) {
    std::vector<Step> steps;
    std::size_t i = 0;
    std::size_t j = 0;   // also the row: what is before it is as in `fresh`
    while (i < old.size() || j < fresh.size()) {
        const bool both = i < old.size() && j < fresh.size();
        if (both && old[i].path == fresh[j].path && old[i].modified == fresh[j].modified) {
            ++i;
            ++j;
            continue;
        }
        const int  row  = static_cast<int>(j);
        const bool goes = j == fresh.size() || (both && gallery::listedBefore(old[i], fresh[j]));
        Step*      last = steps.empty() ? nullptr : &steps.back();
        if (goes) {
            if (last && !last->came && last->at == row) ++last->count;
            else steps.push_back({false, row, 1});
            ++i;
        } else {
            if (last && last->came && last->at + last->count == row) ++last->count;
            else steps.push_back({true, row, 1});
            ++j;
        }
    }
    return steps;
}

std::string countText(std::size_t count) {
    if (count == 0) return "No images";
    return count == 1 ? "1 image" : std::to_string(count) + " images";
}

std::string agoText(std::chrono::seconds since) {
    const auto said = [](std::int64_t count, const std::string& unit) {
        return std::to_string(count) + " " + unit + (count == 1 ? " ago" : "s ago");
    };
    const std::int64_t minutes = since.count() / 60;   // a clock set back since: just now
    if (minutes < 1) return "just now";
    if (minutes < 60) return said(minutes, "minute");
    constexpr std::int64_t kDay = std::int64_t{24} * 60;
    if (minutes < kDay) return said(minutes / 60, "hour");
    return said(minutes / kDay, "day");
}

}  // namespace library
