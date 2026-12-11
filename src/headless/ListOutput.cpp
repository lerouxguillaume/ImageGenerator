#include "ListOutput.hpp"

#include "../family/ModelFamily.hpp"
#include "../prompt/PromptCompiler.hpp"
#include "../region/RegionPlan.hpp"
#include "../sampling/SdSampler.hpp"

#include <algorithm>
#include <filesystem>

namespace headless::listing {

namespace {

const char* familyId(lora_catalog::Family family) {
    switch (family) {
        case lora_catalog::Family::Sd15: return modelfamily::of(ModelType::SD15).id;
        case lora_catalog::Family::Sdxl: return modelfamily::of(ModelType::SDXL).id;
        case lora_catalog::Family::Unknown: break;
    }
    return "unknown";
}

const char* readsId(controlnet::Reads reads) {
    switch (reads) {
        case controlnet::Reads::Edges: return "edges";
        case controlnet::Reads::Pose:  return "pose";
        case controlnet::Reads::Depth: return "depth";
        case controlnet::Reads::Unknown: break;
    }
    return "unknown";
}

std::string valueText(const Json& value) {
    if (value.is_boolean()) return value.get<bool>() ? "yes" : "no";
    if (value.is_string()) return value.get<std::string>();
    if (value.is_array()) {
        std::string out;
        for (const Json& one : value) out += (out.empty() ? "" : ", ") + valueText(one);
        return out;
    }
    return value.dump();
}

} // namespace

std::string listNames() {
    std::string out;
    for (const std::string_view name : kLists) out += (out.empty() ? "" : ", ") + std::string(name);
    return out;
}

Json models(const std::vector<ImportedModel>& registered, const std::vector<MissingModel>& missing) {
    Json items = Json::array();
    for (const ImportedModel& m : registered) {
        Json item;
        item["id"]     = m.id;
        item["name"]   = m.name.empty() ? m.id : m.name;
        item["family"] = m.arch;
        item["runs"]   = modelfamily::fromId(m.arch).has_value();
        // What the model's files allow: an input image (img2img, inpainting,
        // Detail), LoRAs, another size than its own, a hires pass in pixels.
        item["inputImage"] = m.capabilities.vaeEncoderAvailable;
        item["loras"]      = m.capabilities.loraCompatible;
        item["anySize"]    = m.capabilities.hiresCapable;
        item["pixelHires"] = m.capabilities.pixelHiresCapable;
        item["folder"]     = m.onnxPath.string();
        items.push_back(std::move(item));
    }
    Json document{{"items", std::move(items)}};
    Json left = Json::array();
    for (const MissingModel& m : missing)
        left.push_back(Json{{"name", m.name.empty() ? m.id : m.name},
                            {"reason", "its folder is missing: " + m.path.string()}});
    if (!left.empty()) document["notListed"] = std::move(left);
    return document;
}

Json loras(const lora_catalog::Catalog& catalog) {
    Json items = Json::array();
    for (const lora_catalog::Entry& e : catalog.loras) {
        const std::filesystem::path file(e.path);
        Json item;
        item["name"]   = file.stem().string();
        item["family"] = familyId(e.family);
        // The words it is called with: exact (written at the training), or
        // the most used tags of its training images, a hint.
        Json words = Json::array();
        for (const lora_catalog::Word& w : e.words.words) words.push_back(w.text);
        item["words"]      = std::move(words);
        item["wordsExact"] = e.words.exact;
        item["file"]       = e.path;
        items.push_back(std::move(item));
    }
    Json document{{"items", std::move(items)}};
    Json left = Json::array();
    for (const lora_catalog::Skipped& s : catalog.skipped) left.push_back(Json{{"name", s.file}, {"reason", s.reason}});
    if (!left.empty()) document["notListed"] = std::move(left);
    return document;
}

Json controlNets(const std::vector<controlnet::Entry>& entries) {
    Json items = Json::array();
    for (const controlnet::Entry& e : entries) {
        Json item;
        item["id"]     = e.id;
        item["name"]   = e.name;
        item["family"] = modelfamily::of(e.type).id;
        item["reads"]  = readsId(e.reads);
        item["folder"] = e.dir;
        items.push_back(std::move(item));
    }
    return Json{{"items", std::move(items)}};
}

Json upscalers(const std::vector<upscale::UpscalerInfo>& list, const std::string& chosenId) {
    const upscale::UpscalerInfo* inUse = upscale::select(list, chosenId);
    Json items = Json::array();
    for (const upscale::UpscalerInfo& u : list) {
        Json item;
        item["id"]          = u.id;
        item["name"]        = u.name;
        item["scale"]       = u.scale;
        item["inUse"]       = &u == inUse;
        item["tags"]        = u.tags;
        item["description"] = u.description;
        item["file"]        = u.path;
        items.push_back(std::move(item));
    }
    return Json{{"items", std::move(items)}};
}

Json detectors(const detect::Catalog& catalog) {
    Json items = Json::array();
    for (const detect::DetectorInfo& d : catalog.detectors) {
        Json item;
        item["id"]          = d.id;
        item["name"]        = d.name;
        item["task"]        = detect::taskName(d.task);
        item["description"] = d.description;
        item["folder"]      = d.dir;
        items.push_back(std::move(item));
    }
    Json document{{"items", std::move(items)}};
    Json left = Json::array();
    for (const detect::Rejected& r : catalog.rejected) left.push_back(Json{{"name", r.id}, {"reason", r.reason}});
    if (!left.empty()) document["notListed"] = std::move(left);
    return document;
}

Json presets(const std::vector<Preset>& list) {
    Json items = Json::array();
    for (const Preset& p : list) {
        Json item;
        item["name"]     = p.name;
        item["id"]       = p.id;
        item["model"]    = p.modelId;
        item["steps"]    = p.steps;
        item["guidance"] = p.cfg;
        item["sampler"]  = sd::samplerId(p.sampler);
        item["schedule"] = sd::scheduleId(p.schedule);
        if (p.width > 0 && p.height > 0) item["size"] = std::to_string(p.width) + "x" + std::to_string(p.height);
        if (p.control.enabled) item["controlnet"] = p.control.settings.id;
        if (p.regions.enabled) item["regions"] = region::layoutId(p.regions.card.layout);
        item["prompt"]   = PromptCompiler::compile(p.dsl, ModelType::SDXL);
        item["negative"] = PromptCompiler::compileNegative(p.dsl);
        items.push_back(std::move(item));
    }
    return Json{{"items", std::move(items)}};
}

std::string lines(const Json& document, const std::vector<std::string_view>& jsonOnly) {
    std::string out;
    const auto items = document.find("items");
    if (items != document.end()) {
        for (const Json& item : *items) {
            std::string line;
            bool        first = true;
            int         shown = 0;
            for (const auto& [key, value] : item.items()) {
                if (std::find(jsonOnly.begin(), jsonOnly.end(), std::string_view(key)) != jsonOnly.end()) continue;
                const std::string text = valueText(value);
                if (first) {
                    line  = "  " + text;
                    first = false;
                    continue;
                }
                if (text.empty()) continue;
                line += (shown++ == 0 ? "  " : "; ") + key + ": " + text;
            }
            out += line + "\n";
        }
    }
    if (const auto left = document.find("notListed"); left != document.end())
        for (const Json& one : *left)
            out += "  not listed: " + one.value("name", std::string()) + " (" + one.value("reason", std::string()) + ")\n";
    return out;
}

} // namespace headless::listing
