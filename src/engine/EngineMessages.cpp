#include "EngineMessages.hpp"

#include <nlohmann/json.hpp>

#include <cstring>
#include <limits>

namespace engine {

using json = nlohmann::json;

namespace {

// ASCII only: a path with an accent crosses any pipe, whatever the system's
// code page. Strict: a text that is not UTF-8 throws.
std::string lineOf(const json& message) {
    try {
        return message.dump(-1, ' ', true);
    } catch (const json::exception& e) {
        throw failure::Error(failure::other("A request to the image engine could not be written: "
                                            "one of its texts is not UTF-8.", e.what()));
    }
}

json chunksOf(const std::vector<Chunk>& chunks) {
    json list = json::array();
    for (const Chunk& chunk : chunks) {
        json one = {{"ids", chunk.ids}, {"weights", chunk.weights}};
        if (!chunk.ids2.empty()) one["ids_2"] = chunk.ids2;
        list.push_back(std::move(one));
    }
    return list;
}

// ── Reading ──────────────────────────────────────────────────────────────────

// A field that must be there, of the right type. Throws std::runtime_error
// with a text for the log.
const json& field(const json& from, const char* name) {
    const auto found = from.find(name);
    if (found == from.end()) throw std::runtime_error(std::string("no \"") + name + "\"");
    return *found;
}

std::string text(const json& from, const char* name) {
    const json& value = field(from, name);
    if (!value.is_string()) throw std::runtime_error(std::string("\"") + name + "\" is not a text");
    return value.get<std::string>();
}

std::int64_t whole(const json& from, const char* name) {
    const json& value = field(from, name);
    if (!value.is_number_integer()) throw std::runtime_error(std::string("\"") + name + "\" is not a whole number");
    return value.get<std::int64_t>();
}

int count(const json& from, const char* name) {
    const std::int64_t value = whole(from, name);
    if (value < 0 || value > std::numeric_limits<int>::max())
        throw std::runtime_error(std::string("\"") + name + "\" is out of range");
    return static_cast<int>(value);
}

// The same for a field a message has only for some requests: 0 without it.
int countOr0(const json& from, const char* name) { return from.contains(name) ? count(from, name) : 0; }

bool flag(const json& from, const char* name) {
    const json& value = field(from, name);
    if (!value.is_boolean()) throw std::runtime_error(std::string("\"") + name + "\" is not true or false");
    return value.get<bool>();
}

// A value in half precision (IEEE 754 binary16) as a float.
float halfToFloat(std::uint16_t h) {
    const std::uint32_t sign     = (h & 0x8000u) << 16;
    std::uint32_t       exponent = (h >> 10) & 0x1Fu;
    std::uint32_t       mantissa = h & 0x3FFu;
    std::uint32_t       bits;
    if (exponent == 0x1Fu) {
        bits = sign | 0x7F800000u | (mantissa << 13);   // infinity, not a number
    } else if (exponent != 0) {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    } else if (mantissa == 0) {
        bits = sign;
    } else {
        // Below the smallest normal half: brought to a normal float.
        exponent = 113;
        while (!(mantissa & 0x400u)) {
            mantissa <<= 1;
            --exponent;
        }
        bits = sign | (exponent << 23) | ((mantissa & 0x3FFu) << 13);
    }
    float value;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

// The values of a step's latent: base64 of little-endian halves.
std::vector<float> halves(const std::string& base64) {
    const auto six = [](char ch) -> int {
        if (ch >= 'A' && ch <= 'Z') return ch - 'A';
        if (ch >= 'a' && ch <= 'z') return ch - 'a' + 26;
        if (ch >= '0' && ch <= '9') return ch - '0' + 52;
        if (ch == '+') return 62;
        if (ch == '/') return 63;
        return -1;
    };
    std::vector<std::uint8_t> bytes;
    bytes.reserve(base64.size() / 4 * 3);
    std::uint32_t held = 0;
    int           bits = 0;
    for (const char ch : base64) {
        if (ch == '=') break;
        const int value = six(ch);
        if (value < 0) throw std::runtime_error("\"latent\" is not base64");
        held = (held << 6) | static_cast<std::uint32_t>(value);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            bytes.push_back(static_cast<std::uint8_t>((held >> bits) & 0xFFu));
        }
    }
    if (bytes.size() % 2) throw std::runtime_error("\"latent\" is not whole values");
    std::vector<float> values(bytes.size() / 2);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = halfToFloat(static_cast<std::uint16_t>(bytes[2 * i] | (bytes[2 * i + 1] << 8)));
    return values;
}

Message read(const json& data) {
    if (!data.is_object()) throw std::runtime_error("not an object");
    const std::string type = text(data, "type");
    if (type == "beat") return Beat{};
    if (type == "ready") {
        Ready ready;
        ready.protocol = count(data, "protocol");
        const json& versions = field(data, "versions");
        if (!versions.is_object()) throw std::runtime_error("\"versions\" is not an object");
        for (const auto& [name, value] : versions.items())
            if (value.is_string()) ready.versions[name] = value.get<std::string>();
        const json& device = field(data, "device");
        if (!device.is_object()) throw std::runtime_error("\"device\" is not an object");
        ready.deviceKind     = text(device, "kind");
        ready.deviceName     = text(device, "name");
        ready.deviceRuntime  = text(device, "runtime");
        ready.deviceMemoryMb = count(device, "memory_mb");
        return ready;
    }
    if (type == "fatal") return Fatal{text(data, "kind"), text(data, "message")};
    if (type == "failed") {
        Failed failed;
        if (!field(data, "id").is_null()) failed.id = whole(data, "id");
        failed.kind    = text(data, "kind");
        failed.message = text(data, "message");
        return failed;
    }
    const std::int64_t id = whole(data, "id");
    if (type == "stage") return Stage{id, text(data, "stage")};
    if (type == "step") {
        Step step{id, count(data, "image"), count(data, "step"), count(data, "steps")};
        if (data.contains("latent")) {
            step.latentWidth  = count(data, "latent_width");
            step.latentHeight = count(data, "latent_height");
            step.latent       = halves(text(data, "latent"));
            if (step.latent.size() != static_cast<std::size_t>(step.latentWidth) * step.latentHeight * 4)
                throw std::runtime_error("\"latent\" is not 4 planes of its size");
        }
        return step;
    }
    if (type == "tile") return Tile{id, count(data, "tile"), count(data, "tiles")};
    if (type == "image")
        return ImageWritten{id, count(data, "image"), text(data, "path"), count(data, "width"), count(data, "height")};
    if (type == "skipped") return Skipped{id, count(data, "image"), text(data, "part"), text(data, "message")};
    if (type == "done") {
        Done done;
        done.id         = id;
        done.stopped    = flag(data, "stopped");
        done.images     = countOr0(data, "images");
        done.skipped    = countOr0(data, "skipped");
        done.reservedMb = countOr0(data, "reserved_mb");
        done.freeMb     = countOr0(data, "free_mb");
        done.totalMb    = countOr0(data, "total_mb");
        return done;
    }
    throw std::runtime_error("a message this app does not know: \"" + type + "\"");
}

} // namespace

std::string loadLine(std::int64_t id, const std::string& modelDir) {
    return lineOf({{"type", "load"}, {"id", id}, {"model_dir", modelDir}});
}

std::string releaseLine(std::int64_t id) { return lineOf({{"type", "release"}, {"id", id}}); }

std::string cancelLine(std::int64_t id) { return lineOf({{"type", "cancel"}, {"id", id}}); }

namespace {
json planOf(const TilePlan& p) {
    return {{"model", p.model},         {"scale", p.scale}, {"tile_width", p.tileWidth},
            {"tile_height", p.tileHeight}, {"xs", p.xs},     {"ys", p.ys},
            {"ramp", p.ramp},           {"on_cpu", p.onCpu}};
}
} // namespace

std::string jobLine(std::int64_t id, const Job& job) {
    json images = json::array();
    for (const JobImage& image : job.images) {
        images.push_back({{"seed", image.seed}, {"noise", image.noise}, {"output", image.output}});
        if (job.hires) images.back()["hires_noise"] = image.hiresNoise;
    }
    json loras = json::array();
    for (const JobLora& lora : job.loras) loras.push_back({{"path", lora.path}, {"strength", lora.strength}});
    json line = {{"type", "job"},
                   {"id", id},
                   {"model_dir", job.modelDir},
                   {"width", job.width},
                   {"height", job.height},
                   {"steps", job.steps},
                   {"sampler", job.sampler},
                   {"schedule", job.schedule},
                   {"guidance", job.guidance},
                   {"negative_guidance", job.negativeGuidance},
                   {"cfg_rescale", job.cfgRescale},
                   {"crop_top", job.cropTop},
                   {"crop_left", job.cropLeft},
                   {"prompt", chunksOf(job.prompt)},
                   {"negative", chunksOf(job.negative)},
                   {"loras", std::move(loras)},
                   {"images", std::move(images)},
                   {"start_step", job.startStep},
                   {"preview", job.preview}};
    if (!job.source.empty()) line["source"] = job.source;
    if (job.hires) {
        const JobHires& h = *job.hires;
        line["hires"] = {{"mode", h.mode},          {"width", h.width},
                         {"height", h.height},      {"resize_width", h.resizeWidth},
                         {"resize_height", h.resizeHeight}, {"left", h.left},
                         {"top", h.top},            {"steps", h.steps},
                         {"start_step", h.startStep}};
        if (h.upscaler) line["hires"]["upscaler"] = planOf(*h.upscaler);
    }
    return lineOf(line);
}

std::string upscaleLine(std::int64_t id, const UpscaleRequest& r) {
    // The plan's fields are the request's own, beside its files.
    json line = planOf(r.plan);
    line["type"]   = "upscale";
    line["id"]     = id;
    line["input"]  = r.input;
    line["width"]  = r.width;
    line["height"] = r.height;
    line["output"] = r.output;
    return lineOf(line);
}

failure::Result<Message> parse(std::string_view line) {
    const json data = json::parse(line, nullptr, false);
    if (data.is_discarded()) return failure::other("The image engine sent a line that is not a message.", "not JSON");
    try {
        return read(data);
    } catch (const std::exception& e) {
        return failure::other("The image engine sent a message this app cannot read.", e.what());
    }
}

std::optional<std::int64_t> idOf(const Message& message) {
    return std::visit(
        [](const auto& m) -> std::optional<std::int64_t> {
            using T = std::decay_t<decltype(m)>;
            if constexpr (std::is_same_v<T, Ready> || std::is_same_v<T, Fatal> || std::is_same_v<T, Beat>)
                return std::nullopt;
            else if constexpr (std::is_same_v<T, Failed>)
                return m.id;
            else
                return m.id;
        },
        message);
}

failure::Failure failureOf(const Failed& failed) {
    if (failed.kind == kFailureOutOfMemory) return {failure::Kind::CardFull, failed.message, {}};
    if (failed.kind == kFailureModelLoad || failed.kind == kFailureBadInput) return failure::input(failed.message);
    return failure::other(failed.message, "engine: " + failed.kind);
}

} // namespace engine
