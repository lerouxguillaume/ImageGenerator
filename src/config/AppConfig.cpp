#include "AppConfig.hpp"
#include "JsonFileIO.hpp"
#include "../controlnet/ControlJson.hpp"
#include "../managers/Logger.hpp"
#include <fstream>
#include <nlohmann/json.hpp>

AppConfig AppConfig::load(const std::string& configPath) {
    using JsonFileIO::readField;
    AppConfig cfg;
    int skipped = 0;      // wrong-typed values dropped (their fields keep the default)
    bool unusable = false; // not JSON at all / not an object
    {
        std::ifstream f(configPath);
        if (!f.is_open()) {
            Logger::info("config.json not found — using defaults");
            return cfg;
        }
        const auto j = nlohmann::json::parse(f, nullptr, /*allow_exceptions=*/false);
        if (!j.is_object()) {
            unusable = true;
        } else {
            readField(j, "outputDir",            cfg.outputDir,            skipped);
            readField(j, "loraBaseDir",          cfg.loraBaseDir,          skipped);
            readField(j, "upscalerDir",          cfg.upscalerDir,          skipped);
            readField(j, "upscalerId",           cfg.upscalerId,           skipped);
            readField(j, "controlnetDir",        cfg.controlnetDir,        skipped);
            readField(j, "detectorDir",          cfg.detectorDir,          skipped);
            readField(j, "lastModelId",          cfg.lastModelId,          skipped);
            readField(j, "promptBlocks",         cfg.promptBlocks,         skipped);
            readField(j, "defaultNumSteps",      cfg.defaultNumSteps,      skipped);
            readField(j, "defaultGuidanceScale", cfg.defaultGuidanceScale, skipped);

            if (const auto mc = j.find("modelConfigs"); mc != j.end()) {
                if (!mc->is_object()) ++skipped;
                else for (const auto& [key, val] : mc->items()) {
                    if (!val.is_object()) { ++skipped; continue; }
                    ModelDefaults md;
                    readField(val, "positivePrompt", md.positivePrompt, skipped);
                    readField(val, "negativePrompt", md.negativePrompt, skipped);
                    readField(val, "numSteps",       md.numSteps,       skipped);
                    readField(val, "guidanceScale",  md.guidanceScale,  skipped);
                    readField(val, "llmHint",        md.llmHint,        skipped);
                    if (const auto qb = val.find("qualityBoosters"); qb != val.end()) {
                        if (!qb->is_array()) ++skipped;
                        else for (const auto& b : *qb) {
                            if (b.is_string()) md.qualityBoosters.push_back(b.get<std::string>());
                            else ++skipped;
                        }
                    }
                    // A "loras" list here (written until 2026-12-06) is ignored: it
                    // was read and saved but nothing ever used it.
                    cfg.modelConfigs[key] = md;
                }
            }
            if (const auto cc = j.find("controlCard"); cc != j.end()) {
                if (!cc->is_object()) ++skipped;
                else {
                    readField(*cc, "on", cfg.controlCard.on, skipped);
                    controlnet::cardFromJson(*cc, cfg.controlCard.settings, skipped);
                }
            }
            if (const auto pe = j.find("promptEnhancer"); pe != j.end()) {
                if (!pe->is_object()) ++skipped;
                else {
                    readField(*pe, "enabled",  cfg.promptEnhancer.enabled,  skipped);
                    readField(*pe, "modelDir", cfg.promptEnhancer.modelDir, skipped);
                }
            }
        }
    }   // file closed before it is copied (Windows)

    if (unusable || skipped > 0) {
        // The next save() rewrites the file from this in-memory state, so keep
        // the user's original around.
        const bool kept = JsonFileIO::preserveCorrupt(configPath);
        Logger::error(std::string("config.json: ")
                      + (unusable ? "not a valid JSON object — using defaults"
                                  : std::to_string(skipped) + " wrong-typed value(s) ignored (defaults used for those)")
                      + (kept ? "; original kept as " + configPath + ".corrupt" : ""));
    }
    if (!unusable)
        Logger::info("Config loaded: outputDir=" + cfg.outputDir);
    return cfg;
}

void AppConfig::save(const std::string& configPath) const {
    try {
        nlohmann::json j;
        // Not read today (the reader takes each value as it finds it). It is
        // written so that, the day a field changes meaning, the files of before
        // can be told from the files of after.
        j["version"]               = kConfigVersion;
        j["outputDir"]             = outputDir;
        j["loraBaseDir"]           = loraBaseDir;
        j["upscalerDir"]           = upscalerDir;
        j["upscalerId"]            = upscalerId;
        j["controlnetDir"]         = controlnetDir;
        j["detectorDir"]           = detectorDir;
        if (!(controlCard == ControlCard{})) {
            j["controlCard"]       = controlnet::cardToJson(controlCard.settings);
            j["controlCard"]["on"] = controlCard.on;
        }
        if (!lastModelId.empty()) j["lastModelId"] = lastModelId;
        if (promptBlocks) j["promptBlocks"] = true;
        j["defaultNumSteps"]       = defaultNumSteps;
        j["defaultGuidanceScale"]  = defaultGuidanceScale;
        nlohmann::json mcj = nlohmann::json::object();
        for (const auto& [key, md] : modelConfigs) {
            nlohmann::json entry = nlohmann::json::object();
            if (!md.positivePrompt.empty()) entry["positivePrompt"] = md.positivePrompt;
            if (!md.negativePrompt.empty()) entry["negativePrompt"] = md.negativePrompt;
            if (md.numSteps > 0)            entry["numSteps"]       = md.numSteps;
            if (md.guidanceScale > 0.f)     entry["guidanceScale"]  = md.guidanceScale;
            if (!md.llmHint.empty())        entry["llmHint"]        = md.llmHint;
            if (!md.qualityBoosters.empty()) {
                nlohmann::json bArr = nlohmann::json::array();
                for (const auto& b : md.qualityBoosters) bArr.push_back(b);
                entry["qualityBoosters"] = bArr;
            }
            mcj[key] = entry;
        }
        j["modelConfigs"] = mcj;
        j["promptEnhancer"]["enabled"]  = promptEnhancer.enabled;
        j["promptEnhancer"]["modelDir"] = promptEnhancer.modelDir;
        JsonFileIO::atomicWrite(configPath, j, 4);
        Logger::info("Config saved to " + configPath);
    } catch (const std::exception& e) {
        Logger::info(std::string("Config save error: ") + e.what());
    }
}
