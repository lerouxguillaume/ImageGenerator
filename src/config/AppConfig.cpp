#include "AppConfig.hpp"
#include "../platform/JsonFileIO.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../controlnet/ControlJson.hpp"
#include "../managers/Logger.hpp"
#include <fstream>
#include <nlohmann/json.hpp>

namespace {

// The values of the file at `path` put on `cfg`. False when it cannot be
// opened or is not a JSON object (cfg is then untouched). A wrong-typed value
// costs only itself: its field keeps what it had, and `skipped` counts it.
bool readConfigFile(const std::string& path, AppConfig& cfg, int& skipped) {
    using JsonFileIO::readField;
    std::ifstream f(path);
    if (!f.is_open()) return false;
    const auto j = nlohmann::json::parse(f, nullptr, /*allow_exceptions=*/false);
    if (!j.is_object()) return false;

    readField(j, "outputDir",            cfg.outputDir,            skipped);
    readField(j, "loraBaseDir",          cfg.loraBaseDir,          skipped);
    readField(j, "upscalerDir",          cfg.upscalerDir,          skipped);
    readField(j, "upscalerId",           cfg.upscalerId,           skipped);
    readField(j, "controlnetDir",        cfg.controlnetDir,        skipped);
    readField(j, "detectorDir",          cfg.detectorDir,          skipped);
    readField(j, "lastModelId",          cfg.lastModelId,          skipped);
    readField(j, "importDir",            cfg.importDir,            skipped);
    readField(j, "promptBlocks",         cfg.promptBlocks,         skipped);
    readField(j, "trainSheetAfter",      cfg.trainSheetAfter,      skipped);
    if (const auto td = j.find("trainDatasets"); td != j.end()) {
        if (!td->is_array()) ++skipped;
        else for (const auto& folder : *td) {
            if (folder.is_string()) cfg.trainDatasets.push_back(folder.get<std::string>());
            else ++skipped;
        }
    }
    readField(j, "defaultNumSteps",      cfg.defaultNumSteps,      skipped);
    readField(j, "defaultGuidanceScale", cfg.defaultGuidanceScale, skipped);

    if (const auto tc = j.find("trainCheckpoints"); tc != j.end()) {
        if (!tc->is_object()) ++skipped;
        else for (const auto& [id, file] : tc->items()) {
            if (file.is_string()) cfg.trainCheckpoints[id] = file.get<std::string>();
            else ++skipped;
        }
    }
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
            cfg.controlCard.idSd15 = cfg.controlCard.idSdxl = cfg.controlCard.settings.id;
            readField(*cc, "idSd15", cfg.controlCard.idSd15, skipped);
            readField(*cc, "idSdxl", cfg.controlCard.idSdxl, skipped);
        }
    }
    if (const auto pe = j.find("promptEnhancer"); pe != j.end()) {
        if (!pe->is_object()) ++skipped;
        else {
            readField(*pe, "enabled",  cfg.promptEnhancer.enabled,  skipped);
            readField(*pe, "modelDir", cfg.promptEnhancer.modelDir, skipped);
        }
    }
    return true;
}

} // namespace

std::optional<AppConfig> AppConfig::read(const std::string& configPath, int* skipped) {
    AppConfig cfg;
    int       dropped = 0;
    if (!readConfigFile(configPath, cfg, dropped)) return std::nullopt;
    if (skipped) *skipped = dropped;
    return cfg;
}

AppConfig AppConfig::load(const std::string& configPath) {
    AppConfig cfg;
    {
        std::ifstream f(configPath);
        if (!f.is_open()) {
            Logger::info("config.json not found — using defaults");
            return cfg;
        }
    }
    int skipped = 0;      // wrong-typed values dropped (their fields keep the default)
    // Not JSON at all / not an object. The file is closed again before it is
    // copied (Windows).
    const bool unusable = !readConfigFile(configPath, cfg, skipped);

    // A file that cannot be read at all: the values of the save before it,
    // which atomicWrite keeps as `.bak` (QA pass 19: the last model, the LoRA
    // folder and the LLM were lost while the backup held them). They are
    // written back to config.json below; the `.bak` is held by preserveCorrupt.
    bool fromBackup = false;
    if (unusable) {
        AppConfig backup;
        int       backupSkipped = 0;
        if (readConfigFile(configPath + ".bak", backup, backupSkipped)) {
            cfg        = std::move(backup);
            fromBackup = true;
        }
    }

    if (unusable || skipped > 0) {
        // The next save() rewrites the file from this in-memory state, so keep
        // the user's original around.
        const std::string kept = JsonFileIO::preserveCorrupt(configPath);
        Logger::error(std::string("config.json: ")
                      + (fromBackup ? "not a valid JSON object — values taken from " + configPath + ".bak"
                         : unusable ? "not a valid JSON object — using defaults"
                                    : std::to_string(skipped) + " wrong-typed value(s) ignored (defaults used for those)")
                      + (kept.empty() ? "" : "; original kept as " + kept));
        // Written back now, not at "the next save": without a change of setting
        // there is none, the file stayed broken after closing and this error
        // came at every start (QA pass 20, E1). The broken file is in `.corrupt`
        // and never becomes the `.bak` (atomicWrite).
        if (fromBackup) cfg.save(configPath);
    }
    // The folder with the system's separators, as every other line prints it:
    // the settings keep it as typed ("C:/..." stayed in this line, QA pass 36).
    if (!unusable || fromBackup)
        Logger::info("Config loaded: outputDir=" + platform::systemPath(cfg.outputDir));
    return cfg;
}

bool AppConfig::save(const std::string& configPath, std::string* error) const {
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
            j["controlCard"]["idSd15"] = controlCard.idSd15;
            j["controlCard"]["idSdxl"] = controlCard.idSdxl;
        }
        if (!lastModelId.empty()) j["lastModelId"] = lastModelId;
        if (!importDir.empty()) j["importDir"] = importDir;
        if (promptBlocks) j["promptBlocks"] = true;
        if (!trainDatasets.empty()) j["trainDatasets"] = trainDatasets;
        if (!trainCheckpoints.empty()) j["trainCheckpoints"] = trainCheckpoints;
        if (!trainSheetAfter) j["trainSheetAfter"] = false;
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
        return true;
    } catch (const std::exception& e) {
        Logger::error(std::string("Config save error: ") + e.what());
        if (error) *error = e.what();
        return false;
    }
}
