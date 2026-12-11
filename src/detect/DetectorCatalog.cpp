#include "DetectorCatalog.hpp"
#include "PoseLayout.hpp"

#include <algorithm>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace detect {

namespace {

using nlohmann::json;
namespace fs = std::filesystem;

constexpr const char* kDescriptionFile = "detector.json";
constexpr int kMaxInputSide = 4096;

// Reading one object of the description, every problem reported with the same
// beginning: "<folder>: <where>: ...".
class Reader {
public:
    Reader(const json& object, std::string where) : object_(object), where_(std::move(where)) {}

    [[noreturn]] void fail(const std::string& what) const { throw std::runtime_error(where_ + ": " + what); }

    const json& need(const char* key) const {
        const auto it = object_.find(key);
        if (it == object_.end()) fail(std::string("\"") + key + "\" is missing");
        return *it;
    }
    std::string text(const char* key) const {
        const json& v = need(key);
        if (!v.is_string() || v.get<std::string>().empty()) fail(std::string("\"") + key + "\" is not a text");
        return v.get<std::string>();
    }
    std::string textOr(const char* key, const std::string& fallback) const {
        const auto it = object_.find(key);
        return it != object_.end() && it->is_string() ? it->get<std::string>() : fallback;
    }
    // Optional numbers: absent keeps the default, present has to be right.
    float numberOr(const char* key, float fallback, float min, float max) const {
        const auto it = object_.find(key);
        if (it == object_.end()) return fallback;
        if (!it->is_number()) fail(std::string("\"") + key + "\" is not a number");
        const float v = it->get<float>();
        if (!(v >= min && v <= max)) fail(std::string("\"") + key + "\" is out of range");
        return v;
    }
    int wholeOr(const char* key, int fallback, int min, int max) const {
        const auto it = object_.find(key);
        if (it == object_.end()) return fallback;
        if (!it->is_number_integer()) fail(std::string("\"") + key + "\" is not a whole number");
        const int v = it->get<int>();
        if (v < min || v > max) fail(std::string("\"") + key + "\" is out of range");
        return v;
    }
    std::array<float, 3> triple(const char* key, bool positive) const {
        const json& v = need(key);
        if (!v.is_array() || v.size() != 3) fail(std::string("\"") + key + "\" is not three numbers");
        std::array<float, 3> out{};
        for (std::size_t i = 0; i < 3; ++i) {
            if (!v[i].is_number()) fail(std::string("\"") + key + "\" is not three numbers");
            out[i] = v[i].get<float>();
            if (positive && !(out[i] > 0.0f)) fail(std::string("\"") + key + "\" has a value that is not positive");
        }
        return out;
    }

private:
    const json& object_;
    std::string where_;
};

StageInfo readStage(const json& description, const char* key, const char* expectedFormat,
                    const fs::path& dir, const std::string& folder) {
    const auto it = description.find(key);
    if (it == description.end() || !it->is_object())
        throw std::runtime_error(folder + ": \"" + key + "\" is missing");
    const Reader r(*it, folder + ": " + key);

    StageInfo stage;
    stage.format = r.text("format");
    if (stage.format != expectedFormat)
        r.fail("format \"" + stage.format + "\" is not one this version reads (expected \""
               + expectedFormat + "\")");

    const std::string file = r.text("onnx");
    if (fs::path(file).filename() != fs::path(file))
        r.fail("\"onnx\" has to be a file name inside the folder");
    stage.onnxFile = (dir / file).string();
    std::error_code ec;
    if (!fs::is_regular_file(stage.onnxFile, ec))
        r.fail("the model file " + file + " is not there (scripts/fetch_detectors.sh downloads the default ones)");

    if (stage.format != kFormatDepthMap) {
        const json& size = r.need("size");
        if (!size.is_array() || size.size() != 2 || !size[0].is_number_integer() || !size[1].is_number_integer())
            r.fail("\"size\" is not [width, height]");
        stage.inputW = size[0].get<int>();
        stage.inputH = size[1].get<int>();
        if (stage.inputW < 32 || stage.inputH < 32 || stage.inputW > kMaxInputSide || stage.inputH > kMaxInputSide)
            r.fail("\"size\" is out of range");
    }
    const std::string channels = r.text("channels");
    if (channels != "rgb" && channels != "bgr") r.fail("\"channels\" is neither \"rgb\" nor \"bgr\"");
    stage.rgb   = channels == "rgb";
    stage.mean  = r.triple("mean", false);
    stage.scale = r.triple("scale", true);

    if (stage.format == kFormatYolox) {
        if (stage.inputW % 32 != 0 || stage.inputH % 32 != 0) r.fail("\"size\" is not a multiple of 32");
        stage.pad        = r.wholeOr("pad", stage.pad, 0, 255);
        stage.classIndex = r.wholeOr("class", stage.classIndex, 0, 10000);
        stage.scoreMin   = r.numberOr("scoreMin", stage.scoreMin, 0.0f, 1.0f);
        stage.nms        = r.numberOr("nms", stage.nms, 0.0f, 1.0f);
    } else if (stage.format == kFormatDepthMap) {
        // No default: a wrong size gives a depth map that is only worse, with no error.
        r.need("side");
        r.need("multiple");
        stage.side     = r.wholeOr("side", 0, 32, kMaxInputSide);
        stage.multiple = r.wholeOr("multiple", 1, 1, 64);
        stage.maxSide  = r.wholeOr("maxSide", stage.side * 2, stage.side, kMaxInputSide);
        if (stage.side % stage.multiple != 0) r.fail("\"side\" is not a multiple of \"multiple\"");
    } else {
        stage.split      = r.numberOr("split", stage.split, 0.1f, 64.0f);
        stage.boxPadding = r.numberOr("boxPadding", stage.boxPadding, 1.0f, 4.0f);
        stage.layout     = r.text("layout");
        if (!knownLayout(stage.layout))
            r.fail("layout \"" + stage.layout + "\" is not one this version reads");
    }
    return stage;
}

} // namespace

namespace {

// describe(), its refusals thrown: the reader of the description says a value
// it cannot take where it meets it (Reader::fail).
DetectorInfo describeOrThrow(const fs::path& dir) {
    // A folder given with a separator at its end has no last part.
    const std::string folder = dir.has_filename() ? dir.filename().string()
                                                  : dir.parent_path().filename().string();
    json description;
    {
        std::ifstream file(dir / kDescriptionFile);
        if (!file) throw std::runtime_error(folder + ": no " + kDescriptionFile);
        description = json::parse(file, nullptr, /*allow_exceptions=*/false);
    }
    if (!description.is_object()) throw std::runtime_error(folder + ": " + kDescriptionFile + " is not a JSON object");
    const Reader r(description, folder);
    if (r.textOr("kind", "") != "detector") r.fail("\"kind\" is not \"detector\"");

    DetectorInfo info;
    info.id  = folder;
    info.dir = dir.string();
    const std::string task = r.text("task");
    info.name        = r.textOr("name", info.id);
    info.description = r.textOr("description", "");
    info.source      = r.textOr("source", "");
    info.license     = r.textOr("license", "");
    if (task == taskName(Task::Pose)) {
        info.task   = Task::Pose;
        info.models = PoseModels{readStage(description, "person", kFormatYolox, dir, folder),
                                 readStage(description, "keypoints", kFormatSimcc, dir, folder)};
    } else if (task == taskName(Task::Depth)) {
        info.task   = Task::Depth;
        info.models = DepthModel{readStage(description, "depth", kFormatDepthMap, dir, folder)};
    } else {
        r.fail("task \"" + task + "\" is not one this version knows");
    }
    return info;
}

} // namespace

failure::Result<DetectorInfo> describe(const fs::path& dir) {
    try {
        return describeOrThrow(dir);
    } catch (const std::exception& e) {
        // The reader's own refusals, and the JSON library's for a value of
        // another type: both are the description's fault.
        return failure::input(e.what());
    }
}

const char* taskName(Task task) {
    switch (task) {
        case Task::Pose:  return "pose";
        case Task::Depth: return "depth";
    }
    return "";
}

const PoseModels& poseModels(const DetectorInfo& detector) {
    if (const auto* models = std::get_if<PoseModels>(&detector.models)) return *models;
    throw std::runtime_error("Detector " + detector.id + " does not find poses");
}

const DepthModel& depthModel(const DetectorInfo& detector) {
    if (const auto* model = std::get_if<DepthModel>(&detector.models)) return *model;
    throw std::runtime_error("Detector " + detector.id + " does not estimate depth");
}

Catalog scan(const fs::path& dir) {
    Catalog catalog;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code entryEc;
        if (!it->is_directory(entryEc)) continue;
        if (!fs::is_regular_file(it->path() / kDescriptionFile, entryEc)) continue;
        if (auto described = describe(it->path()))
            catalog.detectors.push_back(std::move(described).value());
        else
            catalog.rejected.push_back({it->path().filename().string(), described.failure().userText});
    }
    std::sort(catalog.detectors.begin(), catalog.detectors.end(),
              [](const DetectorInfo& a, const DetectorInfo& b) { return a.id < b.id; });
    std::sort(catalog.rejected.begin(), catalog.rejected.end(),
              [](const Rejected& a, const Rejected& b) { return a.id < b.id; });
    return catalog;
}

const DetectorInfo* select(const std::vector<DetectorInfo>& detectors, Task task, const std::string& id) {
    const DetectorInfo* first = nullptr;
    for (const DetectorInfo& d : detectors) {
        if (d.task != task) continue;
        if (d.id == id) return &d;
        if (first == nullptr) first = &d;
    }
    return first;
}

} // namespace detect
