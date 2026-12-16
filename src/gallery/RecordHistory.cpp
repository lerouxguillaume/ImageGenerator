#include "RecordHistory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace gallery {

namespace {

std::string number(float v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(v));
    std::string s = buf;
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    return s;
}

enum class Made { FromPrompt, Edit, Sharpen, Upscale, Detail, Recolour };

// The last thing done to make the image of `record`, and the file it was done
// to. A sharpening, an upscale, a detail and a recolour copy the data of their source and
// add their own entry, so one record can hold an Edit and several of them.
// The last one done is the one whose source already carries the others as
// they are here (the same source names: an image upscaled twice keeps one
// upscale entry, the second); when no file can tell: the recolour, then the
// detail, then the upscale, then the sharpening.
struct Parent { Made made = Made::FromPrompt; std::string file; };
Parent parentOf(const GenerationRecord& record, const HistoryReader& read) {
    std::vector<Parent> after;   // what was done after the generation
    if (record.recolour.enabled && !record.recolour.source.empty())
        after.push_back({Made::Recolour, record.recolour.source});
    if (record.detail.enabled && !record.detail.source.empty())
        after.push_back({Made::Detail, record.detail.source});
    if (record.upscale.enabled && !record.upscale.source.empty())
        after.push_back({Made::Upscale, record.upscale.source});
    if (record.hires.enabled && !record.hires.source.empty())
        after.push_back({Made::Sharpen, record.hires.source});
    if (after.empty()) {
        if (record.img2img.enabled && !record.img2img.source.empty()) return {Made::Edit, record.img2img.source};
        return {};
    }
    if (after.size() == 1) return after.front();
    // The source named by the entry of that kind; empty when there is none.
    const auto sourceOf = [](const GenerationRecord& r, Made made) {
        return made == Made::Recolour ? (r.recolour.enabled ? r.recolour.source : std::string())
             : made == Made::Detail   ? (r.detail.enabled ? r.detail.source : std::string())
             : made == Made::Sharpen  ? (r.hires.enabled ? r.hires.source : std::string())
                                      : (r.upscale.enabled ? r.upscale.source : std::string());
    };
    for (const Parent& candidate : after) {
        const HistoryFile source = read(candidate.file);
        if (!source.record) continue;
        const bool last = std::all_of(after.begin(), after.end(), [&](const Parent& other) {
            return other.made == candidate.made || sourceOf(*source.record, other.made) == other.file;
        });
        if (last) return candidate;
    }
    return after.front();
}

std::string describe(const GenerationRecord& r, Made made) {
    switch (made) {
        case Made::Recolour:
            return "an area recoloured in #" + r.recolour.colour;
        case Made::Sharpen:
            return "sharpened to " + std::to_string(r.hires.width) + " \xc3\x97 " + std::to_string(r.hires.height)
                   + ", strength " + number(r.hires.strength);
        case Made::Upscale:
            return "upscaled \xc3\x97" + std::to_string(r.upscale.scale);
        case Made::Detail: {
            std::string what;
            if (r.detail.faces > 0) what = std::to_string(r.detail.faces) + (r.detail.faces == 1 ? " face" : " faces");
            if (r.detail.hands > 0)
                what += (what.empty() ? "" : ", ") + std::to_string(r.detail.hands)
                      + (r.detail.hands == 1 ? " hand" : " hands");
            return (what.empty() ? std::string("faces") : what) + " redrawn, strength " + number(r.detail.strength);
        }
        case Made::Edit: {
            std::string what = r.img2img.extend.any() ? "extended by " + outpaint::describe(r.img2img.extend) + ", " : "";
            what += r.img2img.inpaint ? "inpainted" : "edited";
            if (r.img2img.inpaint) {
                if (r.img2img.fill == "surroundings") what += " over its surroundings";
                else if (r.img2img.fill == "colour")
                    what += " over a plain colour" + (r.img2img.fillColour.empty() ? "" : " (#" + r.img2img.fillColour + ")");
                else if (r.img2img.fill == "noise") what += " over noise";
            }
            what += ", strength " + number(r.img2img.strength);
            if (r.img2img.inpaint && r.img2img.feather >= 0)
                what += ", soft edge " + std::to_string(r.img2img.feather) + " px";
            if (r.img2img.inpaint && !r.img2img.mask.empty()) what += ", mask " + r.img2img.mask;
            return what + ", seed " + std::to_string(r.seed);
        }
        case Made::FromPrompt: break;
    }
    return "from the prompt, seed " + std::to_string(r.seed);
}

} // namespace

std::vector<HistoryStep> history(const std::string& fileName, const HistoryReader& read) {
    std::vector<HistoryStep> steps;
    std::string current = fileName;
    while (static_cast<int>(steps.size()) < kHistoryMaxSteps) {
        if (std::any_of(steps.begin(), steps.end(), [&](const HistoryStep& s) { return s.file == current; })) {
            steps.push_back({current, "already above: the files name each other"});
            break;
        }
        const HistoryFile file = read(current);
        if (!file.exists)  { steps.push_back({current, "not in this folder"}); break; }
        if (!file.record)  { steps.push_back({current, "no generation data"}); break; }
        const Parent parent = parentOf(*file.record, read);
        steps.push_back({current, describe(*file.record, parent.made)});
        if (parent.made == Made::FromPrompt) break;
        current = parent.file;
    }
    return steps;
}

std::vector<HistoryStep> history(const std::filesystem::path& file) {
    const std::filesystem::path folder = file.parent_path();
    return history(file.filename().string(), [&folder](const std::string& name) {
        HistoryFile found;
        std::error_code ec;
        const std::filesystem::path path = folder / name;
        found.exists = std::filesystem::is_regular_file(path, ec);
        if (found.exists) found.record = readRecord(path);
        return found;
    });
}

std::vector<InfoRow> historyRows(const std::vector<HistoryStep>& steps) {
    std::vector<InfoRow> rows;
    if (steps.size() < 2) return rows;
    rows.push_back({"HISTORY", "", false});
    for (const HistoryStep& step : steps) rows.push_back({step.file, step.what, true});
    return rows;
}

} // namespace gallery
