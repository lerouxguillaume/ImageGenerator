#include "UpscalePlan.hpp"
#include "../platform/JsonFileIO.hpp"

#include <algorithm>
#include <fstream>
#include <nlohmann/json.hpp>
#include <system_error>

namespace upscale {

namespace {

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

} // namespace

UpscalerInfo describe(const std::filesystem::path& file) {
    UpscalerInfo info;
    info.id   = file.stem().string();
    info.path = file.string();
    info.name = info.id;

    std::filesystem::path side = file;
    side.replace_extension(".json");
    std::ifstream f(side);
    if (!f.is_open()) return info;

    const auto j = nlohmann::json::parse(f, nullptr, /*allow_exceptions=*/false);
    if (!j.is_object()) return info;

    using JsonFileIO::readField;
    int skipped = 0;
    readField(j, "name",        info.name,        skipped);
    readField(j, "description", info.description, skipped);
    readField(j, "scale",       info.scale,       skipped);
    readField(j, "tile",        info.tile,        skipped);
    readField(j, "overlap",     info.overlap,     skipped);
    readField(j, "vramMb",      info.vramMb,      skipped);
    readField(j, "source",      info.source,      skipped);
    readField(j, "license",     info.license,     skipped);
    if (const auto t = j.find("tags"); t != j.end() && t->is_array())
        for (const auto& tag : *t)
            if (tag.is_string()) info.tags.push_back(tag.get<std::string>());

    // Values the tiling cannot work with go back to the defaults.
    if (info.name.empty())                          info.name    = info.id;
    if (info.vramMb < 0)                            info.vramMb  = 0;
    if (info.scale < 1 || info.scale > 8)           info.scale   = kDefaultScale;
    if (info.tile < 32 || info.tile > 2048)         info.tile    = kDefaultTile;
    if (info.overlap < 0 || info.overlap * 2 >= info.tile)
        info.overlap = std::min(kDefaultOverlap, info.tile / 4);
    return info;
}

std::vector<UpscalerInfo> scan(const std::filesystem::path& dir) {
    std::vector<UpscalerInfo> list;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code fec;
        if (!it->is_regular_file(fec)) continue;
        if (lower(it->path().extension().string()) != kUpscalerExtension) continue;
        list.push_back(describe(it->path()));
    }
    std::sort(list.begin(), list.end(),
              [](const UpscalerInfo& a, const UpscalerInfo& b) { return a.id < b.id; });
    return list;
}

std::string stamp(const std::filesystem::path& dir) {
    std::vector<std::string> lines;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code fec;
        if (!it->is_regular_file(fec)) continue;
        const std::string extension = lower(it->path().extension().string());
        if (extension != kUpscalerExtension && extension != ".json") continue;
        const std::uintmax_t size    = it->file_size(fec);
        const auto           written = it->last_write_time(fec).time_since_epoch().count();
        lines.push_back(it->path().filename().string() + '|' + std::to_string(size) + '|'
                        + std::to_string(written));
    }
    std::sort(lines.begin(), lines.end());
    std::string out;
    for (const std::string& line : lines) out += line + '\n';
    return out;
}

const UpscalerInfo* select(const std::vector<UpscalerInfo>& list, const std::string& id) {
    for (const auto& u : list)
        if (u.id == id) return &u;
    return list.empty() ? nullptr : &list.front();
}

std::vector<int> tileStarts(int length, int tile, int overlap) {
    if (length <= 0) return {};
    if (tile <= 0 || length <= tile) return {0};
    // An overlap of more than half a tile would make three tiles meet.
    const int step = tile - std::clamp(overlap, 0, tile / 2);
    std::vector<int> starts;
    for (int s = 0; s + tile < length; s += step) starts.push_back(s);
    starts.push_back(length - tile);
    return starts;
}

int tileCount(int width, int height, int tile, int overlap) {
    return static_cast<int>(tileStarts(width, tile, overlap).size()
                            * tileStarts(height, tile, overlap).size());
}

std::vector<float> blendWeights(int length, int ramp, bool fadeIn, bool fadeOut) {
    if (length <= 0) return {};
    std::vector<float> w(static_cast<std::size_t>(length), 1.0f);
    const int r = std::clamp(ramp, 0, length / 2);
    for (int i = 0; i < r; ++i) {
        const float v = static_cast<float>(i + 1) / static_cast<float>(r + 1);
        if (fadeIn)  w[static_cast<std::size_t>(i)]              = v;
        if (fadeOut) w[static_cast<std::size_t>(length - 1 - i)] = v;
    }
    return w;
}

} // namespace upscale
