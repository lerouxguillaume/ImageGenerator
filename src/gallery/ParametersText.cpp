// recordFromParametersText (ImageMetadata.hpp): the "parameters" text other
// Stable Diffusion tools write in a PNG, read into a GenerationRecord.
//
// The format is A1111's (modules/infotext_utils.py, parse_generation_parameters),
// which Forge and the tools that copy it keep: the prompt, then from a line
// that starts with "Negative prompt:" the negative, then a last line of
// "Key: value" pairs. A value with a comma is written in double quotes, JSON
// style ("Lora hashes: \"a: 1f2e, b: 3c4d\""). The keys read are those that
// have a setting in the app; the others (Model hash, VAE, Clip skip, Version,
// the hashes) are left.
#include "ImageMetadata.hpp"

#include "../sampling/SdSampler.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <map>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace gallery {

namespace {

std::string_view trimmed(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))  s.remove_suffix(1);
    return s;
}

bool sameText(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i])))
            return false;
    return true;
}

bool startsWith(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

// Whole numbers and decimals, the whole text or nothing.
template <class T>
std::optional<T> wholeNumber(std::string_view s) {
    T value{};
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), value);
    if (ec != std::errc() || end != s.data() + s.size() || s.empty()) return std::nullopt;
    return value;
}

std::optional<float> decimal(std::string_view s) {
    const std::string copy(s);
    if (copy.empty() || std::isspace(static_cast<unsigned char>(copy.front()))) return std::nullopt;
    char* end = nullptr;
    const float value = std::strtof(copy.c_str(), &end);
    if (end != copy.c_str() + copy.size() || !std::isfinite(value)) return std::nullopt;
    return value;
}

// "512x768": both above 0.
std::optional<std::pair<int, int>> sizeOf(std::string_view s) {
    const auto x = s.find('x');
    if (x == std::string_view::npos) return std::nullopt;
    const auto w = wholeNumber<int>(s.substr(0, x));
    const auto h = wholeNumber<int>(s.substr(x + 1));
    if (!w || !h || *w <= 0 || *h <= 0) return std::nullopt;
    return std::pair{*w, *h};
}

// The pairs of the last line. A key is what comes before ": "; a value runs
// to the next comma, or is a quoted text (its \" and \\ read back). The first
// of a key twice is kept.
std::map<std::string, std::string> pairsOf(std::string_view line) {
    std::map<std::string, std::string> pairs;
    std::size_t i = 0;
    while (i < line.size()) {
        const std::size_t colon = line.find(':', i);
        if (colon == std::string_view::npos) break;
        const std::string key(trimmed(line.substr(i, colon - i)));
        i = colon + 1;
        while (i < line.size() && line[i] == ' ') ++i;
        std::string value;
        if (i < line.size() && line[i] == '"') {
            for (++i; i < line.size() && line[i] != '"'; ++i) {
                if (line[i] == '\\' && i + 1 < line.size()) ++i;
                value += line[i];
            }
            const std::size_t comma = line.find(',', i);
            i = comma == std::string_view::npos ? line.size() : comma + 1;
        } else {
            const std::size_t comma = line.find(',', i);
            const std::size_t end   = comma == std::string_view::npos ? line.size() : comma;
            value = std::string(trimmed(line.substr(i, end - i)));
            i = end == line.size() ? end : end + 1;
        }
        if (!key.empty()) pairs.emplace(key, value);
    }
    return pairs;
}

struct SamplerRead {
    std::optional<Sampler>       sampler;
    std::optional<NoiseSchedule> schedule;
};

// "DPM++ 2M Karras" (the schedule in the name, A1111 before 1.9 and this
// app's own text), or "DPM++ 2M" with "Schedule type: Karras" (A1111 from
// 1.9, Forge). A name of another sampler ("DPM++ 2M SDE Karras") is none of
// the app's, never the nearest one.
SamplerRead samplerOf(std::string_view written, std::string_view scheduleType) {
    SamplerRead read;
    std::string_view base = written;
    std::optional<NoiseSchedule> inName;
    for (const auto& [suffix, schedule] : {std::pair{std::string_view(" Karras"), NoiseSchedule::Karras},
                                           std::pair{std::string_view(" SGM Uniform"), NoiseSchedule::SgmUniform}}) {
        if (base.size() > suffix.size() && sameText(base.substr(base.size() - suffix.size()), suffix)) {
            base.remove_suffix(suffix.size());
            inName = schedule;
            break;
        }
    }
    for (const char* name : {"DPM++ 2M", "Euler", "Euler a", "LCM"}) {
        if (!sameText(base, name)) continue;
        for (Sampler s : sd::kSamplers)
            if (std::string_view(sd::samplerName(s)) == name) read.sampler = s;
    }
    if (!read.sampler) return read;

    if (scheduleType.empty()) {
        // No schedule in the name: the plain one, as this app writes it.
        read.schedule = inName.value_or(NoiseSchedule::Normal);
    } else if (sameText(scheduleType, "Karras")) {
        read.schedule = NoiseSchedule::Karras;
    } else if (sameText(scheduleType, "SGM Uniform")) {
        read.schedule = NoiseSchedule::SgmUniform;
    } else if (sameText(scheduleType, "Normal") || sameText(scheduleType, "Uniform")) {
        read.schedule = NoiseSchedule::Normal;
    } else if (sameText(scheduleType, "Automatic")) {
        // A1111's own choice for the sampler: Karras for DPM++ 2M, the plain
        // one for the others.
        read.schedule = *read.sampler == Sampler::DpmPp2M ? NoiseSchedule::Karras : NoiseSchedule::Normal;
    }
    return read;
}

// "Latent", "Latent (bilinear)" and the other latent ones; the plain
// resamplings; anything else is the name of an upscaler model.
void hiresUpscalerOf(std::string_view name, GenerationRecord::Hires& hires) {
    if (name.empty() || startsWith(name, "Latent")) {
        hires.mode = "latent";   // A1111's default when the key is not there
    } else if (sameText(name, "None") || sameText(name, "Lanczos") || sameText(name, "Nearest")
               || sameText(name, "Bicubic")) {
        hires.mode = "pixel";
    } else {
        hires.mode         = "upscaler";
        hires.upscalerName = std::string(name);
    }
}

// The <lora:name:weight> (and <lyco:...>, a LoCon, which the app applies as a
// LoRA) tags taken out of the prompt. With the tag go the blanks before it, and
// a comma it leaves doubled or at an end, so that "a cat <lora:x:1>" and
// "a cat, <lora:x:1>, sitting" give "a cat" and "a cat, sitting".
std::string withoutLoraTags(std::string text, std::vector<RecordLora>& loras) {
    for (std::size_t from = 0;;) {
        std::size_t start = std::string::npos;
        for (const char* open : {"<lora:", "<lyco:"}) start = std::min(start, text.find(open, from));
        if (start == std::string::npos) break;
        const std::size_t close = text.find('>', start);
        if (close == std::string::npos) break;

        const std::string_view inside = std::string_view(text).substr(start + 6, close - start - 6);
        const std::size_t colon = inside.find(':');
        const std::string name(trimmed(inside.substr(0, colon)));
        float weight = 1.0f;
        if (colon != std::string_view::npos) {
            const std::string_view rest = inside.substr(colon + 1);
            if (const auto w = decimal(trimmed(rest.substr(0, rest.find(':'))))) weight = *w;
        }
        if (!name.empty()) loras.push_back({name + ".safetensors", weight});

        std::size_t left = start;
        while (left > 0 && std::isspace(static_cast<unsigned char>(text[left - 1]))) --left;
        std::size_t right = close + 1;
        std::size_t after = right;
        while (after < text.size() && std::isspace(static_cast<unsigned char>(text[after]))) ++after;
        const bool commaBefore = left > 0 && text[left - 1] == ',';
        const bool commaAfter  = after < text.size() && text[after] == ',';
        if (commaAfter && commaBefore) {
            right = after + 1;   // the blanks after the second comma stay, after the first
        } else if (commaAfter && left == 0) {
            right = after + 1;
            while (right < text.size() && text[right] == ' ') ++right;
        } else if (commaBefore && after == text.size()) {
            --left;
            right = after;
        } else if (left == 0) {
            right = after;
        }
        // Two words the tag stood between keep a space.
        const bool joinWords = left > 0 && right < text.size() && !commaBefore && !commaAfter
                            && !std::isspace(static_cast<unsigned char>(text[right]));
        text.replace(left, right - left, joinWords ? " " : "");
        from = left;
    }
    return text;
}

} // namespace

std::optional<GenerationRecord> recordFromParametersText(const std::string& text) {
    std::vector<std::string_view> lines;
    for (std::size_t start = 0; start <= text.size();) {
        std::size_t end = text.find('\n', start);
        if (end == std::string::npos) end = text.size();
        std::string_view line = std::string_view(text).substr(start, end - start);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        lines.push_back(line);
        start = end + 1;
    }
    while (!lines.empty() && trimmed(lines.back()).empty()) lines.pop_back();
    if (lines.empty()) return std::nullopt;

    const auto pairs = pairsOf(lines.back());
    const auto value = [&](const char* key) -> std::string_view {
        const auto it = pairs.find(key);
        return it == pairs.end() ? std::string_view() : std::string_view(it->second);
    };
    const auto steps = wholeNumber<int>(value("Steps"));
    if (!steps || *steps < 1) return std::nullopt;
    lines.pop_back();

    GenerationRecord r;
    r.otherTool.enabled = true;
    r.steps = *steps;

    // A prompt of several lines keeps them; the negative runs from its line
    // to the last line.
    std::string positive, negative;
    bool inNegative = false, firstPositive = true;
    for (const std::string_view line : lines) {
        if (!inNegative && startsWith(line, "Negative prompt:")) {
            inNegative = true;
            negative = std::string(line.substr(16));
        } else if (inNegative) {
            negative += '\n';
            negative += line;
        } else {
            if (!firstPositive) positive += '\n';
            positive += line;
            firstPositive = false;
        }
    }
    r.compiledPrompt   = std::string(trimmed(withoutLoraTags(positive, r.loras)));
    r.compiledNegative = std::string(trimmed(negative));

    if (!value("Sampler").empty()) {
        const SamplerRead read = samplerOf(value("Sampler"), value("Schedule type"));
        if (read.sampler && read.schedule) {
            r.sampler  = sd::samplerId(*read.sampler);
            r.schedule = sd::scheduleId(*read.schedule);
        } else {
            r.otherTool.sampler = std::string(value("Sampler"));
            if (!value("Schedule type").empty())
                r.otherTool.sampler += ", schedule " + std::string(value("Schedule type"));
        }
    }
    // A1111 writes it on every image; its default when a text has none.
    r.cfg = decimal(value("CFG scale")).value_or(7.0f);
    if (const auto seed = wholeNumber<std::int64_t>(value("Seed"))) r.seed = *seed;
    if (const auto size = sizeOf(value("Size"))) std::tie(r.width, r.height) = *size;
    r.modelName = std::string(value("Model"));
    if (const auto rescale = decimal(value("CFG Rescale"))) r.cfgRescale = *rescale;

    const auto hiresScale  = decimal(value("Hires upscale"));
    const auto hiresResize = sizeOf(value("Hires resize"));
    const auto denoising   = decimal(value("Denoising strength"));
    if ((hiresScale && *hiresScale > 0.0f) || hiresResize) {
        r.hires.enabled = true;
        if (hiresResize) {
            std::tie(r.hires.width, r.hires.height) = *hiresResize;
            r.hires.scale = r.width > 0 ? static_cast<float>(r.hires.width) / static_cast<float>(r.width) : 1.0f;
        } else {
            r.hires.scale  = *hiresScale;
            r.hires.width  = static_cast<int>(std::lround(static_cast<double>(r.width)  * *hiresScale));
            r.hires.height = static_cast<int>(std::lround(static_cast<double>(r.height) * *hiresScale));
        }
        r.hires.strength = denoising.value_or(0.7f);   // A1111's default for the pass
        if (const auto hs = wholeNumber<int>(value("Hires steps")); hs && *hs > 0) r.hires.steps = *hs;
        hiresUpscalerOf(value("Hires upscaler"), r.hires);
    } else if (denoising && *denoising > 0.0f) {
        // Made from an image (img2img), which the text does not name. Forge writes
        // 0 on an image made from its prompt alone.
        r.img2img.enabled  = true;
        r.img2img.strength = *denoising;
    }
    return r;
}

} // namespace gallery
