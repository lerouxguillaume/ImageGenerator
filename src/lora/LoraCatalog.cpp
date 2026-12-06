#include "LoraCatalog.hpp"

#include "../import/SafetensorsInspector.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <system_error>

namespace lora_catalog {

namespace fs = std::filesystem;

static std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static std::string gigabytes(std::uintmax_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f GB", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    return buf;
}

Catalog scan(const fs::path& dir) {
    Catalog out;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code fileEc;
        if (!it->is_regular_file(fileEc)) continue;
        const fs::path& file = it->path();
        if (lower(file.extension().string()) != ".safetensors") continue;
        const std::string name = file.filename().string();

        const std::uintmax_t size = it->file_size(fileEc);
        if (!fileEc && size > kMaxLoraFileBytes) {
            out.skipped.push_back({name, gigabytes(size) + ", over the "
                                         + gigabytes(kMaxLoraFileBytes) + " a LoRA file can be"});
            continue;
        }

        const SafetensorsInfo info = SafetensorsInspector::inspect(file);
        using Type = SafetensorsInfo::ModelType;
        if (info.valid && info.modelType != Type::LoRA && info.modelType != Type::Unknown) {
            out.skipped.push_back({name, std::string("a ") + info.modelTypeName() + ", not a LoRA"});
            continue;
        }
        Family family = Family::Unknown;
        if (info.valid && info.modelType == Type::LoRA) {
            if (info.architecture == SafetensorsInfo::Architecture::SDXL)      family = Family::Sdxl;
            else if (info.architecture == SafetensorsInfo::Architecture::SD15) family = Family::Sd15;
        }
        out.loras.push_back({file.string(), family});
    }
    std::sort(out.loras.begin(), out.loras.end(),
              [](const Entry& a, const Entry& b) { return a.path < b.path; });
    std::sort(out.skipped.begin(), out.skipped.end(),
              [](const Skipped& a, const Skipped& b) { return a.file < b.file; });
    return out;
}

} // namespace lora_catalog
