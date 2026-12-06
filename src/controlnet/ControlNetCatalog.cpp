#include "ControlNetCatalog.hpp"
#include "../sd/ControlNetInfo.hpp"
#include "../import/ImportPlan.hpp"
#include <algorithm>
#include <regex>

namespace controlnet {

std::string displayName(const std::string& id) {
    // control_v11p_sd15_canny, control_v11f1p_sd15_depth, control_v11e_sd15_shuffle,
    // control_sd15_canny; an "_fp16" at the end.
    static const std::regex pattern(R"(^control_(?:v\d+[a-z0-9]*_)?(?:sd15|sdxl)_(.+?)(?:_fp16)?$)");
    std::smatch m;
    if (std::regex_match(id, m, pattern) && m[1].length() > 0) return m[1].str();
    return id;
}

std::vector<Entry> scan(const std::filesystem::path& dir) {
    std::vector<Entry> out;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code isDir;
        if (!it->is_directory(isDir)) continue;
        // An import in progress, or what a replaced ControlNet left behind.
        const std::string ext = it->path().extension().string();
        if (ext == import_plan::kStagingSuffix || ext == import_plan::kReplacedSuffix) continue;
        try {
            const sd::ControlNetInfo info = sd::loadControlNetInfo(it->path().string());
            Entry e;
            e.id   = it->path().filename().string();
            e.dir  = it->path().string();
            e.name = displayName(e.id);
            e.type = info.type;
            e.reads = readsFromName(e.id);
            out.push_back(std::move(e));
        } catch (const std::exception&) {   // NOLINT(bugprone-empty-catch)
            // Not a ControlNet's folder, or one that cannot be used.
        }
    }
    std::sort(out.begin(), out.end(), [](const Entry& a, const Entry& b) { return a.id < b.id; });
    return out;
}

std::vector<Entry> forModel(const std::vector<Entry>& all, ModelType type) {
    std::vector<Entry> out;
    for (const Entry& e : all)
        if (e.type == type) out.push_back(e);
    return out;
}

} // namespace controlnet
