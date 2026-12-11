#include "../sampling/SdSampler.hpp"
#include "PresetManager.hpp"
#include "../platform/JsonFileIO.hpp"
#include "../controlnet/ControlJson.hpp"
#include "../managers/Logger.hpp"
#include "../prompt/PromptCompiler.hpp"
#include "../prompt/PromptJson.hpp"
#include "../prompt/PromptParser.hpp"
#include <chrono>
#include <fstream>
#include <nlohmann/json.hpp>

// ── ID / timestamp helpers ────────────────────────────────────────────────────

// "preset_<milliseconds>", moved forward until no preset in `existing` has it:
// two presets made in the same millisecond (a create followed by a duplicate)
// used to get the same id.
static std::string generateId(const std::vector<Preset>& existing) {
    const auto now = std::chrono::system_clock::now();
    uint64_t ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            now.time_since_epoch()).count());
    const auto taken = [&](const std::string& id) {
        for (const auto& p : existing)
            if (p.id == id) return true;
        return false;
    };
    std::string id = "preset_" + std::to_string(ms);
    while (taken(id)) id = "preset_" + std::to_string(++ms);
    return id;
}

static uint64_t nowSeconds() {
    const auto now = std::chrono::system_clock::now();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            now.time_since_epoch()).count());
}

// ── JSON serialisation ────────────────────────────────────────────────────────

static nlohmann::json presetToJson(const Preset& p) {
    nlohmann::json j;
    j["id"]        = p.id;
    j["name"]      = p.name;
    j["dsl"]       = p.dsl;
    j["steps"]     = p.steps;
    j["cfg"]       = p.cfg;
    j["sampler"]   = sd::samplerId(p.sampler);
    j["schedule"]  = sd::scheduleId(p.schedule);
    j["modelId"]   = p.modelId;
    j["width"]     = p.width;
    j["height"]    = p.height;
    j["createdAt"] = p.createdAt;
    if (p.control.enabled) j["controlnet"] = controlnet::cardToJson(p.control.settings);
    // The REGIONS card: its layout, and the text of each part as a prompt of
    // its own (the same shape as "dsl", positive side only).
    if (p.regions.enabled) {
        nlohmann::json texts = nlohmann::json::array();
        for (const std::string& text : p.regions.card.texts) texts.push_back(PromptParser::parse(text));
        j["regions"] = {{"layout", region::layoutId(p.regions.card.layout)}, {"texts", std::move(texts)}};
    }
    return j;
}

// Per-field lenient: a wrong-typed value keeps that field's default and bumps
// `skipped`; it never discards the preset.
static Preset presetFromJson(const nlohmann::json& j, int& skipped) {
    using JsonFileIO::readField;
    Preset p;
    readField(j, "id",        p.id,        skipped);
    readField(j, "name",      p.name,      skipped);
    readField(j, "steps",     p.steps,     skipped);
    readField(j, "cfg",       p.cfg,       skipped);
    // Absent in a preset saved before the choice existed: the defaults, which
    // are what it was made with. An id that is not known keeps the default too.
    std::string sampler, schedule;
    readField(j, "sampler",   sampler,     skipped);
    readField(j, "schedule",  schedule,    skipped);
    p.sampler  = sd::samplerFromId(sampler).value_or(p.sampler);
    p.schedule = sd::scheduleFromId(schedule).value_or(p.schedule);
    readField(j, "modelId",   p.modelId,   skipped);
    readField(j, "width",     p.width,     skipped);
    readField(j, "height",    p.height,    skipped);
    readField(j, "createdAt", p.createdAt, skipped);
    if (const auto c = j.find("controlnet"); c != j.end()) {
        if (!c->is_object()) ++skipped;
        else {
            p.control.enabled = true;
            controlnet::cardFromJson(*c, p.control.settings, skipped);
        }
    }
    if (const auto d = j.find("dsl"); d != j.end())
        skipped += promptFromJsonLenient(*d, p.dsl);
    // A layout that is not known, or texts that are not a list: no regions.
    if (const auto g = j.find("regions"); g != j.end()) {
        std::string layoutName;
        if (g->is_object()) readField(*g, "layout", layoutName, skipped);
        const auto layout = region::layoutFromId(layoutName);
        const auto texts  = g->is_object() ? g->find("texts") : g->end();
        if (!layout || texts == g->end() || !texts->is_array()) {
            ++skipped;
        } else {
            p.regions.enabled     = true;
            p.regions.card.layout = *layout;
            std::size_t i = 0;
            for (const auto& t : *texts) {
                if (i >= p.regions.card.texts.size()) break;
                Prompt text;
                skipped += promptFromJsonLenient(t, text);
                p.regions.card.texts[i++] = PromptCompiler::compile(text, ModelType::SDXL);
            }
        }
    }
    return p;
}

// ── PresetManager ─────────────────────────────────────────────────────────────

PresetManager::PresetManager(std::string filePath)
    : filePath_(std::move(filePath))
{
    load();
}

std::optional<std::vector<Preset>> PresetManager::read(const std::string& filePath) {
    std::ifstream f(filePath);
    if (!f.is_open()) return std::nullopt;
    const auto j = nlohmann::json::parse(f, nullptr, /*allow_exceptions=*/false);
    if (!j.is_array()) return std::nullopt;
    std::vector<Preset> presets;
    int skipped = 0;
    for (const auto& item : j)
        if (item.is_object()) presets.push_back(presetFromJson(item, skipped));
    return presets;
}

void PresetManager::load() {
    int  skipped  = 0;      // wrong-typed values / non-object entries dropped
    bool unusable = false;  // not JSON at all / not an array
    {
        std::ifstream f(filePath_);
        if (!f.is_open()) {
            Logger::info("presets.json not found — starting with empty preset list");
            return;
        }
        const auto j = nlohmann::json::parse(f, nullptr, /*allow_exceptions=*/false);
        if (!j.is_array()) {
            unusable = true;
        } else {
            for (const auto& item : j) {
                if (!item.is_object()) { ++skipped; continue; }
                presets_.push_back(presetFromJson(item, skipped));
            }
        }
    }   // file closed before it is copied (Windows)

    if (unusable || skipped > 0) {
        // The next save() rewrites the file from presets_, so keep the original.
        const std::string kept = JsonFileIO::preserveCorrupt(filePath_);
        Logger::error(std::string("presets.json: ")
                      + (unusable ? "not a valid JSON array — starting with empty preset list"
                                  : std::to_string(skipped) + " invalid value(s) ignored")
                      + (kept.empty() ? "" : "; original kept as " + kept));
    }
    Logger::info("Loaded " + std::to_string(presets_.size()) + " preset(s) from " + filePath_);
}

failure::Result<void> PresetManager::write() const {
    try {
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& p : presets_)
            arr.push_back(presetToJson(p));
        JsonFileIO::atomicWrite(filePath_, arr, 4);
        return {};
    } catch (const std::exception& e) {
        // The write's own text (a library's) is the detail, for the log.
        return failure::input("presets.json could not be written in the app's folder (the log has the reason). "
                              "The preset stays in the list until the app is closed.",
                              e.what());
    }
}

void PresetManager::save() {
    if (const auto written = write()) {
        saveFailure_.reset();
        Logger::info("Presets saved to " + filePath_);
    } else {
        saveFailure_ = written.failure();
        Logger::error("Preset save error: " + written.failure().detail);
    }
}

std::optional<failure::Failure> PresetManager::takeSaveFailure() {
    std::optional<failure::Failure> taken = std::move(saveFailure_);
    saveFailure_.reset();
    return taken;
}

Preset PresetManager::createFromGeneration(const GenerationSettings& gen, const std::string& name) {
    Preset p;
    p.id        = generateId(presets_);
    p.name      = name;
    p.dsl       = gen.dsl;
    p.steps     = gen.steps;
    p.cfg       = gen.cfg;
    p.sampler   = gen.sampler;
    p.schedule  = gen.schedule;
    p.modelId   = gen.modelId;
    p.width     = gen.width;
    p.height    = gen.height;
    p.control   = gen.control;
    p.regions   = gen.regions;
    p.createdAt = nowSeconds();
    presets_.push_back(p);
    ++revision_;
    save();
    return p;
}

void PresetManager::updateFromGeneration(const std::string& presetId, const GenerationSettings& gen) {
    for (auto& p : presets_) {
        if (p.id == presetId) {
            p.dsl     = gen.dsl;
            p.steps   = gen.steps;
            p.cfg     = gen.cfg;
            p.sampler  = gen.sampler;
            p.schedule = gen.schedule;
            p.modelId = gen.modelId;
            p.width   = gen.width;
            p.height  = gen.height;
            p.control = gen.control;
            p.regions = gen.regions;
            // id, name, createdAt intentionally preserved
            ++revision_;
            save();
            return;
        }
    }
    Logger::info("updateFromGeneration: preset '" + presetId + "' not found — no-op");
}

Preset PresetManager::duplicatePreset(const std::string& presetId, const std::string& newName) {
    for (const auto& p : presets_) {
        if (p.id == presetId) {
            Preset copy   = p;
            copy.id        = generateId(presets_);
            copy.name      = newName;
            copy.createdAt = nowSeconds();
            presets_.push_back(copy);
            ++revision_;
            save();
            return copy;
        }
    }
    Logger::info("duplicatePreset: preset '" + presetId + "' not found");
    return {};
}

std::optional<Preset> PresetManager::getPreset(const std::string& id) const {
    for (const auto& p : presets_)
        if (p.id == id) return p;
    return std::nullopt;
}

const std::vector<Preset>& PresetManager::getAllPresets() const {
    return presets_;
}
