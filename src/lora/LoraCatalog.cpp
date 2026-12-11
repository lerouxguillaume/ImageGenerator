#include "LoraCatalog.hpp"

#include "../import/SafetensorsInspector.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <string_view>
#include <system_error>

#include <nlohmann/json.hpp>

namespace lora_catalog {

int findByName(const std::vector<std::string>& files, std::string_view name) {
    const auto fileName = [](std::string_view path) {
        const auto slash = path.find_last_of("/\\");
        return slash == std::string_view::npos ? path : path.substr(slash + 1);
    };
    const std::string_view wanted = fileName(name);
    if (wanted.empty()) return -1;
    for (std::size_t i = 0; i < files.size(); ++i)
        if (fileName(files[i]) == wanted) return static_cast<int>(i);
    return -1;
}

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

std::string safetensorsHeaderText(const fs::path& file) {
    constexpr std::uint64_t kMaxHeader = 100ull * 1024 * 1024;
    std::ifstream f(file, std::ios::binary);
    if (!f) return {};
    unsigned char lengthBytes[8] = {};
    f.read(reinterpret_cast<char*>(lengthBytes), 8);
    if (!f) return {};
    std::uint64_t length = 0;   // little-endian, whatever the machine
    for (int i = 7; i >= 0; --i) length = (length << 8) | lengthBytes[i];
    std::error_code ec;
    const std::uintmax_t size = fs::file_size(file, ec);
    if (ec || length == 0 || length > kMaxHeader || length > size - 8u) return {};
    std::string text(static_cast<std::size_t>(length), '\0');
    f.read(text.data(), static_cast<std::streamsize>(length));
    return f ? text : std::string();
}

std::map<std::string, std::string> safetensorsMetadata(const fs::path& file) {
    std::map<std::string, std::string> out;
    const std::string text = safetensorsHeaderText(file);
    if (text.empty()) return out;
    const auto header = nlohmann::json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (header.is_discarded() || !header.is_object()) return out;
    const auto meta = header.find("__metadata__");
    if (meta == header.end() || !meta->is_object()) return out;
    for (const auto& [key, value] : meta->items())
        if (value.is_string()) out[key] = value.get<std::string>();
    return out;
}

// A word as it can be shown on one line and pasted: no control character, no
// space around it.
static std::string tidyWord(std::string_view raw) {
    std::string word(raw);
    for (char& c : word)
        if (static_cast<unsigned char>(c) < 0x20 || c == 0x7f) c = ' ';
    const auto first = word.find_first_not_of(' ');
    if (first == std::string::npos) return {};
    return word.substr(first, word.find_last_not_of(' ') - first + 1);
}

Words wordsOf(const std::map<std::string, std::string>& metadata) {
    Words out;
    if (const auto own = metadata.find(kTriggerWordKey); own != metadata.end()) {
        std::string word = tidyWord(own->second);
        if (!word.empty()) {
            out.exact = true;
            out.words.push_back({std::move(word), 0});
            return out;
        }
    }
    if (const auto spec = metadata.find(kModelSpecTriggerKey); spec != metadata.end()) {
        std::string_view rest = spec->second;
        while (!rest.empty()) {
            const std::size_t comma = rest.find(',');
            std::string word = tidyWord(rest.substr(0, comma));
            rest = comma == std::string_view::npos ? std::string_view() : rest.substr(comma + 1);
            const bool seen = std::any_of(out.words.begin(), out.words.end(),
                                          [&](const Word& w) { return w.text == word; });
            if (!word.empty() && !seen) out.words.push_back({std::move(word), 0});
        }
        if (!out.words.empty()) {
            out.exact = out.declared = true;
            return out;
        }
    }
    const auto tags = metadata.find("ss_tag_frequency");
    if (tags == metadata.end()) return out;
    const auto folders = nlohmann::json::parse(tags->second, nullptr, /*allow_exceptions=*/false);
    if (folders.is_discarded() || !folders.is_object()) return out;
    std::map<std::string, long long> counts;
    for (const auto& folder : folders) {
        if (!folder.is_object()) continue;
        for (const auto& [tag, count] : folder.items()) {
            if (!count.is_number()) continue;
            const double n = count.get<double>();
            if (!(n >= 1.0)) continue;
            std::string word = tidyWord(tag);
            if (!word.empty()) counts[std::move(word)] += static_cast<long long>(std::min(n, 1e12));
        }
    }
    for (auto& [word, count] : counts) out.words.push_back({word, count});
    std::sort(out.words.begin(), out.words.end(), [](const Word& a, const Word& b) {
        return a.count != b.count ? a.count > b.count : a.text < b.text;
    });
    if (out.words.size() > kMaxTrainingTags) out.words.resize(kMaxTrainingTags);
    return out;
}

// The rules of the list for one file, the header given when it was read.
static std::string refusalOf(const fs::path& file, const SafetensorsInfo* info) {
    std::error_code ec;
    const std::uintmax_t size = fs::file_size(file, ec);
    if (!ec && size > kMaxLoraFileBytes)
        return gigabytes(size) + ", over the " + gigabytes(kMaxLoraFileBytes) + " a LoRA file can be";
    if (!info) return {};
    // A file whose header cannot be read is no LoRA: it was listed, and a run
    // with it failed at the model's load (QA pass 35, a text file).
    if (!info->valid) return kNotSafetensors;
    using Type = SafetensorsInfo::ModelType;
    if (info->valid && info->modelType != Type::LoRA && info->modelType != Type::Unknown)
        return std::string("a ") + info->modelTypeName() + ", not a LoRA";
    return {};
}

std::string refusal(const fs::path& file) {
    std::error_code ec;
    if (!fs::is_regular_file(file, ec)) return kNotFound;
    std::string why = refusalOf(file, nullptr);
    if (!why.empty()) return why;
    const SafetensorsInfo info = SafetensorsInspector::inspect(file);
    return refusalOf(file, &info);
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

        // The size first: the header of a file over the limit is not read.
        if (std::string why = refusalOf(file, nullptr); !why.empty()) {
            out.skipped.push_back({name, std::move(why)});
            continue;
        }
        const SafetensorsInfo info = SafetensorsInspector::inspect(file);
        if (std::string why = refusalOf(file, &info); !why.empty()) {
            out.skipped.push_back({name, std::move(why)});
            continue;
        }
        Family family = Family::Unknown;
        if (info.valid && info.modelType == SafetensorsInfo::ModelType::LoRA) {
            if (info.architecture == SafetensorsInfo::Architecture::SDXL)      family = Family::Sdxl;
            else if (info.architecture == SafetensorsInfo::Architecture::SD15) family = Family::Sd15;
        }
        out.loras.push_back({file.string(), family, wordsOf(safetensorsMetadata(file))});
    }
    std::sort(out.loras.begin(), out.loras.end(),
              [](const Entry& a, const Entry& b) { return a.path < b.path; });
    std::sort(out.skipped.begin(), out.skipped.end(),
              [](const Skipped& a, const Skipped& b) { return a.file < b.file; });
    return out;
}

std::string stamp(const fs::path& dir) {
    std::vector<std::string> lines;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code fileEc;
        if (!it->is_regular_file(fileEc)) continue;
        const fs::path& file = it->path();
        if (lower(file.extension().string()) != ".safetensors") continue;
        const std::uintmax_t size = it->file_size(fileEc);
        const auto written = it->last_write_time(fileEc).time_since_epoch().count();
        lines.push_back(file.filename().string() + '|' + std::to_string(size) + '|' + std::to_string(written));
    }
    std::sort(lines.begin(), lines.end());
    std::string out;
    for (const std::string& line : lines) out += line + '\n';
    return out;
}

std::vector<std::size_t> carriedFrom(const std::vector<std::string>& before,
                                     const std::vector<std::string>& now) {
    std::vector<std::size_t> from(now.size(), kNotCarried);
    for (std::size_t i = 0; i < now.size(); ++i) {
        const auto found = std::find(before.begin(), before.end(), now[i]);
        if (found != before.end()) from[i] = static_cast<std::size_t>(found - before.begin());
    }
    return from;
}

} // namespace lora_catalog
