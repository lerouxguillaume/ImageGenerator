#include "SdModelConfig.hpp"
#include "../../family/ModelFamily.hpp"
#include "../../managers/Logger.hpp"
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace sd {

static void validateManifest(const std::string& modelDir, const nlohmann::json& j) {
    if (!j.contains("components")) return;
    Logger::info("Validating model manifest...");
    for (const auto& [compName, comp] : j["components"].items()) {
        for (const char* key : {"onnx", "weights"}) {
            if (!comp.contains(key)) continue;
            const std::string file = comp[key].get<std::string>();
            const std::string full = modelDir + "/" + file;
            Logger::info((std::filesystem::exists(full) ? "  [OK]      " : "  [MISSING] ")
                         + file);
        }
    }
}

// `say`: the model's load logs what it read; a command reading its flags does not.
static failure::Result<ModelConfig> configOf(const std::string& modelDir, bool say) {
    ModelConfig cfg;
    const std::string jsonPath = modelDir + "/model.json";
    if (!std::filesystem::exists(jsonPath)) {
        if (say) Logger::info("No model.json found — assuming SD 1.5");
        return cfg;
    }
    // What the file says wrong is thrown to the catch below, which names the
    // file: the JSON library's refusals come the same way.
    try {
        std::ifstream f(jsonPath);
        if (!f) throw std::runtime_error("cannot open file");
        const auto j = nlohmann::json::parse(f);
        if (!j.is_object()) throw std::runtime_error("top level is not a JSON object");
        if (say) validateManifest(modelDir, j);
        // No "type": SD 1.5, as the exports of before the field.
        const std::string type = j.value("type", modelfamily::kSd15.id);
        const auto known = modelfamily::fromId(type);
        if (!known) throw std::runtime_error("unsupported model type \"" + type + "\"");
        const ModelFamily& family = modelfamily::of(*known);
        if (const auto format = j.find("format"); format != j.end()) {
            if (!format->is_number_integer()) throw std::runtime_error("\"format\" is not a number");
            cfg.format = format->get<int>();
        }
        cfg.type    = family.type;
        cfg.image_w = family.nativeSide;
        cfg.image_h = family.nativeSide;
        cfg.vae_scaling_factor = family.vaeScalingFactor;
        cfg.vae_scaling_factor = j.value("vae_scaling_factor", cfg.vae_scaling_factor);
        if (j.contains("capabilities")) {
            const auto& caps = j.at("capabilities");
            cfg.vaeEncoderAvailable = caps.value("vae_encoder_available", cfg.vaeEncoderAvailable);
            cfg.loraCompatible      = caps.value("lora_compatible",        cfg.loraCompatible);
            cfg.hiresCapable        = caps.value("hires_capable",          cfg.hiresCapable);
            cfg.pixelHiresCapable   = caps.value("pixel_hires_capable",    cfg.pixelHiresCapable);
        }
        // Informational block: a malformed one reads as "not checked" rather than
        // making an otherwise usable model fail to load.
        if (const auto v = j.find("verification"); v != j.end() && v->is_object()) {
            const auto u = v->find("unet");
            cfg.unetChecked = u != v->end() && u->is_string()
                              && u->get<std::string>() == "ok";
        }
        if (say) Logger::info("model.json: type=" + type
                     + "  resolution=" + std::to_string(cfg.image_w)
                     + "x" + std::to_string(cfg.image_h)
                     + "  vae_scaling_factor=" + std::to_string(cfg.vae_scaling_factor)
                     + "  vae_encoder=" + (cfg.vaeEncoderAvailable ? "yes" : "no")
                     + "  lora=" + (cfg.loraCompatible ? "yes" : "no")
                     + "  hires=" + (cfg.hiresCapable ? "yes" : "no")
                     + "  unet_checked=" + (cfg.unetChecked ? "yes" : "no"));
    } catch (const std::exception& e) {
        // Do not guess: a corrupt SDXL model.json read as SD 1.5 fails much later
        // with unrelated-looking ORT input errors.
        return failure::input("Invalid model.json (" + jsonPath + "): " + e.what()
                              + ". Re-import the model or restore the file.");
    }
    return cfg;
}

failure::Result<ModelConfig> loadModelConfig(const std::string& modelDir) { return configOf(modelDir, true); }
failure::Result<ModelConfig> readModelConfig(const std::string& modelDir) { return configOf(modelDir, false); }

} // namespace sd
