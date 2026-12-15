#include "../sampling/SdSampler.hpp"
#include "ImageMetadata.hpp"

#include "../controlnet/ControlJson.hpp"
#include "../prompt/PromptJson.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <type_traits>

namespace gallery {

namespace {

using Bytes = std::vector<unsigned char>;

constexpr std::array<unsigned char, 8> kPngSignature{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
// Signature (8) + header chunk: length (4) + "IHDR" (4) + 13 data bytes + CRC (4).
constexpr std::size_t kAfterHeader = 8 + 4 + 4 + 13 + 4;
// A text chunk larger than this is not ours; it is skipped, never loaded.
constexpr std::uint32_t kMaxTextChunk = 4u * 1024u * 1024u;

std::uint32_t readBe32(const unsigned char* p) {
    return (std::uint32_t{p[0]} << 24) | (std::uint32_t{p[1]} << 16)
         | (std::uint32_t{p[2]} << 8)  |  std::uint32_t{p[3]};
}

void appendBe32(Bytes& out, std::uint32_t v) {
    out.push_back(static_cast<unsigned char>(v >> 24));
    out.push_back(static_cast<unsigned char>(v >> 16));
    out.push_back(static_cast<unsigned char>(v >> 8));
    out.push_back(static_cast<unsigned char>(v));
}

bool startsWithHeader(const unsigned char* p, std::size_t size) {
    return size >= kAfterHeader
        && std::memcmp(p, kPngSignature.data(), kPngSignature.size()) == 0
        && readBe32(p + 8) == 13
        && std::memcmp(p + 12, "IHDR", 4) == 0;
}

bool validKeyword(const std::string& k) {
    if (k.empty() || k.size() > 79) return false;
    for (const char c : k)
        if (c < 32 || c > 126) return false;
    return true;
}

bool isAscii(const std::string& s) {
    for (const char c : s)
        if (static_cast<unsigned char>(c) > 126 || c == '\0') return false;
    return true;
}

// Text of a tEXt / iTXt chunk body when its keyword is `keyword`.
std::optional<std::string> textOfChunk(const char type[4], const unsigned char* data,
                                       std::size_t size, const std::string& keyword) {
    const std::size_t k = keyword.size();
    if (size < k + 1 || std::memcmp(data, keyword.data(), k) != 0 || data[k] != 0)
        return std::nullopt;
    std::size_t pos = k + 1;
    if (std::memcmp(type, "tEXt", 4) == 0)
        return std::string(reinterpret_cast<const char*>(data + pos), size - pos);

    // iTXt: compression flag, compression method, language tag, translated keyword.
    if (size < pos + 2 || data[pos] != 0) return std::nullopt;   // compressed: not ours
    pos += 2;
    for (int field = 0; field < 2; ++field) {
        const void* nul = std::memchr(data + pos, 0, size - pos);
        if (!nul) return std::nullopt;
        pos = static_cast<std::size_t>(static_cast<const unsigned char*>(nul) - data) + 1;
    }
    return std::string(reinterpret_cast<const char*>(data + pos), size - pos);
}

bool isTextType(const char type[4]) {
    return std::memcmp(type, "tEXt", 4) == 0 || std::memcmp(type, "iTXt", 4) == 0;
}

bool endsTheSearch(const char type[4]) {
    return std::memcmp(type, "IDAT", 4) == 0 || std::memcmp(type, "IEND", 4) == 0;
}

bool crcMatches(const char type[4], const unsigned char* data, std::size_t size,
                std::uint32_t expected) {
    Bytes buf(4 + size);
    std::memcpy(buf.data(), type, 4);
    if (size) std::memcpy(buf.data() + 4, data, size);
    return crc32(buf.data(), buf.size()) == expected;
}

// Four decimals are more than any slider gives, and keep 0.8 from being
// written as 0.800000011920929.
double tidy(float v) { return std::round(static_cast<double>(v) * 10000.0) / 10000.0; }

std::string shortNumber(float v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.6g", tidy(v));
    return buf;
}

std::string stem(const std::string& fileName) {
    const auto dot = fileName.find_last_of('.');
    return dot == std::string::npos || dot == 0 ? fileName : fileName.substr(0, dot);
}

template <class T>
void readField(const nlohmann::json& j, const char* key, T& out) {
    const auto it = j.find(key);
    if (it == j.end()) return;
    if constexpr (std::is_same_v<T, std::string>) {
        if (it->is_string()) out = it->template get<std::string>();
    } else if constexpr (std::is_same_v<T, bool>) {
        if (it->is_boolean()) out = it->template get<bool>();
    } else if constexpr (std::is_floating_point_v<T>) {
        if (it->is_number()) out = it->template get<T>();
    } else {
        if (it->is_number_integer()) out = it->template get<T>();
    }
}

} // namespace

std::uint32_t crc32(const unsigned char* data, std::size_t size) {
    static const std::array<std::uint32_t, 256> table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t n = 0; n < 256; ++n) {
            std::uint32_t c = n;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[n] = c;
        }
        return t;
    }();
    std::uint32_t c = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < size; ++i) c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

std::string recordToJson(const GenerationRecord& r) {
    nlohmann::json j;
    j["version"]    = r.version;
    // Same shape as PromptJson.hpp writes, with the weights tidied.
    const auto token = [](const Token& t) {
        return nlohmann::json{{"value", t.value}, {"weight", tidy(t.weight)}};
    };
    nlohmann::json prompt = {{"positive", nlohmann::json::array()},
                             {"negative", nlohmann::json::array()}};
    if (r.prompt.subject) prompt["subject"] = token(*r.prompt.subject);
    for (const auto& t : r.prompt.positive) prompt["positive"].push_back(token(t));
    for (const auto& t : r.prompt.negative) prompt["negative"].push_back(token(t));
    // A prompt written in blocks keeps its cut (PromptBlocks.hpp); a classic
    // prompt has no such key.
    if (!r.prompt.blocks.empty()) {
        prompt["blocks"] = nlohmann::json::array();
        for (const auto& b : r.prompt.blocks)
            prompt["blocks"].push_back({{"name", b.name}, {"count", b.count}});
    }
    j["prompt"]     = std::move(prompt);
    j["model"]      = {{"id", r.modelId}, {"name", r.modelName}, {"type", r.modelType}};
    j["compiled"]   = {{"positive", r.compiledPrompt}, {"negative", r.compiledNegative}};
    j["seed"]       = r.seed;
    j["steps"]      = r.steps;
    j["sampler"]    = r.sampler;
    j["schedule"]   = r.schedule;
    j["cfg"]        = tidy(r.cfg);
    j["negativeCfg"] = tidy(r.negativeCfg);
    j["cfgRescale"] = tidy(r.cfgRescale);
    j["width"]      = r.width;
    j["height"]     = r.height;

    j["loras"] = nlohmann::json::array();
    for (const auto& l : r.loras)
        j["loras"].push_back({{"file", l.file}, {"scale", tidy(l.scale)}});

    if (r.hires.enabled)
        j["hires"] = {{"mode", r.hires.mode},         {"scale", tidy(r.hires.scale)},
                      {"strength", tidy(r.hires.strength)}, {"steps", r.hires.steps},
                      {"width", r.hires.width},       {"height", r.hires.height}};
    if (r.hires.enabled && r.hires.mode == "upscaler") {
        j["hires"]["upscaler"]     = r.hires.upscaler;
        j["hires"]["upscalerName"] = r.hires.upscalerName;
    }
    if (r.hires.enabled && !r.hires.source.empty()) j["hires"]["source"] = r.hires.source;
    if (r.img2img.enabled)
        j["img2img"] = {{"source", r.img2img.source}, {"strength", tidy(r.img2img.strength)}};
    if (r.img2img.enabled && r.img2img.inpaint) j["img2img"]["inpaint"] = true;
    if (r.img2img.enabled && r.img2img.inpaint && !r.img2img.fill.empty())
        j["img2img"]["fill"] = r.img2img.fill;
    if (r.img2img.enabled && r.img2img.inpaint && r.img2img.fill == "colour" && !r.img2img.fillColour.empty())
        j["img2img"]["fillColour"] = r.img2img.fillColour;
    if (r.img2img.enabled && r.img2img.inpaint && !r.img2img.mask.empty())
        j["img2img"]["mask"] = r.img2img.mask;
    if (r.img2img.enabled && r.img2img.inpaint && r.img2img.feather >= 0)
        j["img2img"]["feather"] = r.img2img.feather;
    if (r.img2img.enabled && r.img2img.extend.any())
        j["img2img"]["extend"] = {{"left", r.img2img.extend.left},   {"top", r.img2img.extend.top},
                                  {"right", r.img2img.extend.right}, {"bottom", r.img2img.extend.bottom}};
    if (!r.regions.empty()) {
        j["regions"] = nlohmann::json::array();
        for (const region::Region& g : r.regions)
            j["regions"].push_back({{"left", tidy(g.x0)},  {"top", tidy(g.y0)},
                                    {"right", tidy(g.x1)}, {"bottom", tidy(g.y1)}, {"text", g.text}});
        if (r.regionBase > 0.0f) j["regionBase"] = tidy(r.regionBase);
    }
    if (r.control.enabled) {
        j["controlnet"] = {{"model", r.control.model},   {"name", r.control.modelName},
                           {"source", r.control.source}, {"strength", tidy(r.control.strength)}};
        controlnet::writeRecordFields(j["controlnet"], r.control.image);
    }
    if (r.upscale.enabled)
        j["upscale"] = {{"model", r.upscale.model},   {"name", r.upscale.modelName},
                        {"scale", r.upscale.scale},   {"source", r.upscale.source},
                        {"width", r.upscale.width},   {"height", r.upscale.height}};
    if (r.detail.enabled)
        j["detail"] = {{"source", r.detail.source},  {"detector", r.detail.detector},
                       {"strength", tidy(r.detail.strength)},
                       {"faces", r.detail.faces},    {"hands", r.detail.hands}};
    if (r.recolour.enabled)
        j["recolour"] = {{"source", r.recolour.source}, {"colour", r.recolour.colour}};

    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::optional<GenerationRecord> recordFromJson(const std::string& json) {
    const nlohmann::json j = nlohmann::json::parse(json, nullptr, /*allow_exceptions=*/false);
    if (!j.is_object()) return std::nullopt;
    const auto version = j.find("version");
    if (version == j.end() || !version->is_number_integer()) return std::nullopt;

    GenerationRecord r;
    r.version = version->get<int>();
    if (const auto p = j.find("prompt"); p != j.end()) promptFromJsonLenient(*p, r.prompt);
    if (const auto m = j.find("model"); m != j.end() && m->is_object()) {
        readField(*m, "id", r.modelId);
        readField(*m, "name", r.modelName);
        readField(*m, "type", r.modelType);
    }
    if (const auto c = j.find("compiled"); c != j.end() && c->is_object()) {
        readField(*c, "positive", r.compiledPrompt);
        readField(*c, "negative", r.compiledNegative);
    }
    readField(j, "seed", r.seed);
    readField(j, "steps", r.steps);
    readField(j, "sampler", r.sampler);
    readField(j, "schedule", r.schedule);
    readField(j, "cfg", r.cfg);
    readField(j, "negativeCfg", r.negativeCfg);
    readField(j, "cfgRescale", r.cfgRescale);
    readField(j, "width", r.width);
    readField(j, "height", r.height);

    if (const auto ls = j.find("loras"); ls != j.end() && ls->is_array()) {
        for (const auto& e : *ls) {
            if (!e.is_object()) continue;
            RecordLora l;
            readField(e, "file", l.file);
            readField(e, "scale", l.scale);
            if (!l.file.empty()) r.loras.push_back(std::move(l));
        }
    }
    if (const auto h = j.find("hires"); h != j.end() && h->is_object()) {
        r.hires.enabled = true;
        readField(*h, "mode", r.hires.mode);
        readField(*h, "scale", r.hires.scale);
        readField(*h, "strength", r.hires.strength);
        readField(*h, "steps", r.hires.steps);
        readField(*h, "width", r.hires.width);
        readField(*h, "height", r.hires.height);
        readField(*h, "upscaler", r.hires.upscaler);
        readField(*h, "upscalerName", r.hires.upscalerName);
        readField(*h, "source", r.hires.source);
    }
    if (const auto i = j.find("img2img"); i != j.end() && i->is_object()) {
        r.img2img.enabled = true;
        readField(*i, "source", r.img2img.source);
        readField(*i, "strength", r.img2img.strength);
        readField(*i, "inpaint", r.img2img.inpaint);
        readField(*i, "fill", r.img2img.fill);
        readField(*i, "feather", r.img2img.feather);
        readField(*i, "fillColour", r.img2img.fillColour);
        readField(*i, "mask", r.img2img.mask);
        if (const auto e = i->find("extend"); e != i->end() && e->is_object()) {
            outpaint::Sides& s = r.img2img.extend;
            readField(*e, "left", s.left);
            readField(*e, "top", s.top);
            readField(*e, "right", s.right);
            readField(*e, "bottom", s.bottom);
            // Another build's or a hand-made file's values: what can be asked.
            for (int* v : {&s.left, &s.top, &s.right, &s.bottom}) *v = std::clamp(*v, 0, outpaint::kMaxExtend);
        }
    }
    if (const auto gs = j.find("regions"); gs != j.end() && gs->is_array()) {
        for (const auto& e : *gs) {
            if (!e.is_object()) continue;
            region::Region g;
            readField(e, "left", g.x0);
            readField(e, "top", g.y0);
            readField(e, "right", g.x1);
            readField(e, "bottom", g.y1);
            readField(e, "text", g.text);
            r.regions.push_back(std::move(g));
        }
        readField(j, "regionBase", r.regionBase);
        // Another build's or a hand-made file's values: only what can be run.
        if (!region::check(r.regions, r.regionBase)) {
            r.regions.clear();
            r.regionBase = 0.0f;
        }
    }
    if (const auto c = j.find("controlnet"); c != j.end() && c->is_object()) {
        r.control.enabled = true;
        readField(*c, "model", r.control.model);
        readField(*c, "name", r.control.modelName);
        readField(*c, "source", r.control.source);
        readField(*c, "strength", r.control.strength);
        r.control.image = controlnet::readRecordFields(*c);
    }
    if (const auto u = j.find("upscale"); u != j.end() && u->is_object()) {
        r.upscale.enabled = true;
        readField(*u, "model", r.upscale.model);
        readField(*u, "name", r.upscale.modelName);
        readField(*u, "scale", r.upscale.scale);
        readField(*u, "source", r.upscale.source);
        readField(*u, "width", r.upscale.width);
        readField(*u, "height", r.upscale.height);
    }
    if (const auto c = j.find("recolour"); c != j.end() && c->is_object()) {
        r.recolour.enabled = true;
        readField(*c, "source", r.recolour.source);
        readField(*c, "colour", r.recolour.colour);
    }
    if (const auto d = j.find("detail"); d != j.end() && d->is_object()) {
        r.detail.enabled = true;
        readField(*d, "source", r.detail.source);
        readField(*d, "detector", r.detail.detector);
        readField(*d, "strength", r.detail.strength);
        readField(*d, "faces", r.detail.faces);
        readField(*d, "hands", r.detail.hands);
    }
    return r;
}

std::string recordToParametersText(const GenerationRecord& r) {
    std::string text = r.compiledPrompt;
    for (const auto& l : r.loras)
        text += (text.empty() ? "" : " ") + ("<lora:" + stem(l.file) + ":" + shortNumber(l.scale) + ">");
    text += "\nNegative prompt: " + r.compiledNegative;

    text += "\nSteps: " + std::to_string(r.steps)
          + ", Sampler: " + sd::samplerLabel(sd::samplerFromId(r.sampler).value_or(Sampler::DpmPp2M),
                                             sd::scheduleFromId(r.schedule).value_or(NoiseSchedule::Karras))
          + ", CFG scale: " + shortNumber(r.cfg)
          + ", Seed: " + std::to_string(r.seed)
          + ", Size: " + std::to_string(r.width) + "x" + std::to_string(r.height);
    if (!r.modelName.empty()) {
        // The line is comma-separated: a comma in the name would end the value.
        std::string name = r.modelName;
        for (char& c : name) if (c == ',') c = ' ';
        text += ", Model: " + name;
    }
    if (r.cfgRescale > 0.0f) text += ", CFG Rescale: " + shortNumber(r.cfgRescale);
    // One "Denoising strength" in this format: the hires pass has it when there
    // is one, else img2img.
    if (r.hires.enabled) {
        text += ", Denoising strength: " + shortNumber(r.hires.strength)
              + ", Hires upscale: " + shortNumber(r.hires.scale)
              + ", Hires steps: " + std::to_string(r.hires.steps > 0 ? r.hires.steps : r.steps)
              + ", Hires upscaler: ";
        if (r.hires.mode == "upscaler") {
            std::string name = !r.hires.upscalerName.empty() ? r.hires.upscalerName : r.hires.upscaler;
            for (char& ch : name) if (ch == ',') ch = ' ';
            text += name.empty() ? "Upscaler" : name;
        } else {
            text += r.hires.mode == "latent" ? "Latent (bilinear)" : "Bicubic";
        }
    } else if (r.img2img.enabled) {
        text += ", Denoising strength: " + shortNumber(r.img2img.strength);
    }
    // No other tool makes the regions again: only that there were some.
    if (!r.regions.empty()) text += ", Regions: " + std::to_string(r.regions.size());
    if (r.control.enabled) {
        std::string name = !r.control.modelName.empty() ? r.control.modelName : r.control.model;
        for (char& ch : name) if (ch == ',') ch = ' ';
        text += ", ControlNet: " + name + ", ControlNet strength: " + shortNumber(r.control.strength);
    }
    // The names the common tools give to an upscale done after the generation.
    if (r.upscale.enabled) {
        std::string name = !r.upscale.modelName.empty() ? r.upscale.modelName : r.upscale.model;
        for (char& ch : name) if (ch == ',') ch = ' ';
        text += ", Postprocess upscale by: " + std::to_string(r.upscale.scale)
              + ", Postprocess upscaler: " + name;
    }
    return text;
}

bool insertPngText(Bytes& png, const std::string& keyword, const std::string& text) {
    if (!startsWithHeader(png.data(), png.size()) || !validKeyword(keyword)) return false;

    const bool ascii = isAscii(text);
    const char* const type = ascii ? "tEXt" : "iTXt";
    Bytes body(type, type + 4);
    body.insert(body.end(), keyword.begin(), keyword.end());
    body.push_back(0);
    // iTXt: not compressed, method 0, empty language tag, empty translated keyword.
    if (!ascii) body.insert(body.end(), {0, 0, 0, 0});
    body.insert(body.end(), text.begin(), text.end());

    Bytes chunk;
    chunk.reserve(body.size() + 8);
    appendBe32(chunk, static_cast<std::uint32_t>(body.size() - 4));
    chunk.insert(chunk.end(), body.begin(), body.end());
    appendBe32(chunk, crc32(body.data(), body.size()));

    png.insert(png.begin() + static_cast<std::ptrdiff_t>(kAfterHeader), chunk.begin(), chunk.end());
    return true;
}

std::optional<std::string> readPngText(const Bytes& png, const std::string& keyword) {
    if (!startsWithHeader(png.data(), png.size())) return std::nullopt;
    std::size_t pos = kAfterHeader;
    while (png.size() - pos >= 12) {
        const std::uint32_t len = readBe32(png.data() + pos);
        const char* type = reinterpret_cast<const char*>(png.data() + pos + 4);
        if (endsTheSearch(type)) break;
        if (len > png.size() - pos - 12) break;   // truncated
        const unsigned char* data = png.data() + pos + 8;
        if (isTextType(type)) {
            if (auto text = textOfChunk(type, data, len, keyword)) {
                if (!crcMatches(type, data, len, readBe32(data + len))) return std::nullopt;
                return text;
            }
        }
        pos += 12 + static_cast<std::size_t>(len);
    }
    return std::nullopt;
}

std::optional<std::string> readPngText(const std::filesystem::path& file,
                                       const std::string& keyword) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return std::nullopt;

    unsigned char header[kAfterHeader];
    if (!in.read(reinterpret_cast<char*>(header), sizeof header)
        || !startsWithHeader(header, sizeof header))
        return std::nullopt;

    // Chunk by chunk, so that only the few text chunks before the image data
    // are read, never the picture.
    for (;;) {
        unsigned char head[8];
        if (!in.read(reinterpret_cast<char*>(head), sizeof head)) break;
        const std::uint32_t len = readBe32(head);
        const char* type = reinterpret_cast<const char*>(head + 4);
        if (endsTheSearch(type)) break;
        if (!isTextType(type) || len > kMaxTextChunk) {
            if (!in.seekg(static_cast<std::streamoff>(len) + 4, std::ios::cur)) break;
            continue;
        }
        Bytes data(static_cast<std::size_t>(len) + 4);   // body + CRC
        if (!in.read(reinterpret_cast<char*>(data.data()),
                     static_cast<std::streamsize>(data.size())))
            break;
        if (auto text = textOfChunk(type, data.data(), len, keyword)) {
            if (!crcMatches(type, data.data(), len, readBe32(data.data() + len)))
                return std::nullopt;
            return text;
        }
    }
    return std::nullopt;
}

bool embedRecord(Bytes& png, const GenerationRecord& record) {
    // Each insertion goes right after the header, so the last one comes first
    // in the file: the app's record, then "parameters".
    return insertPngText(png, kParametersKeyword, recordToParametersText(record))
        && insertPngText(png, kRecordKeyword, recordToJson(record));
}

std::optional<GenerationRecord> readRecord(const std::filesystem::path& file) {
    const auto text = readPngText(file, kRecordKeyword);
    return text ? recordFromJson(*text) : std::nullopt;
}

std::optional<GenerationRecord> readAnyRecord(const std::filesystem::path& file) {
    if (auto own = readRecord(file)) return own;
    const auto text = readPngText(file, kParametersKeyword);
    return text ? recordFromParametersText(*text) : std::nullopt;
}

} // namespace gallery
