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

enum class Made { FromPrompt, Edit, Upscale, Detail };

// The last thing done to make the image of `record`, and the file it was done
// to. An upscale and a detail copy the data of their source and add their own
// entry, so a record can hold an Edit, an upscale and a detail at once. With
// both an upscale and a detail, the last of the two is the one whose source
// already carries the other; when neither file can tell, the detail.
struct Parent { Made made = Made::FromPrompt; std::string file; };
Parent parentOf(const GenerationRecord& record, const HistoryReader& read) {
    const bool upscaled = record.upscale.enabled && !record.upscale.source.empty();
    const bool detailed = record.detail.enabled && !record.detail.source.empty();
    if (upscaled && detailed) {
        const HistoryFile detailSource = read(record.detail.source);
        if (detailSource.record && detailSource.record->upscale.enabled)
            return {Made::Detail, record.detail.source};
        const HistoryFile upscaleSource = read(record.upscale.source);
        if (upscaleSource.record && upscaleSource.record->detail.enabled)
            return {Made::Upscale, record.upscale.source};
        return {Made::Detail, record.detail.source};
    }
    if (detailed) return {Made::Detail, record.detail.source};
    if (upscaled) return {Made::Upscale, record.upscale.source};
    if (record.img2img.enabled && !record.img2img.source.empty()) return {Made::Edit, record.img2img.source};
    return {};
}

std::string describe(const GenerationRecord& r, Made made) {
    switch (made) {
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
            std::string what = r.img2img.inpaint ? "inpainted" : "edited";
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
