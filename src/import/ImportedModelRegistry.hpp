#pragma once
#include <filesystem>
#include <string>
#include <vector>

struct ModelCapabilities {
    bool vaeEncoderAvailable = true;  // false → img2img / reference not supported
    bool loraCompatible      = true;  // false → LoRA injection not supported
    bool hiresCapable        = false; // true → UNet + VAE decoder have dynamic H/W (hires pass)
    bool pixelHiresCapable   = false; // true → VAE encoder has dynamic H/W (pixel-mode hires re-encode)
};

struct ImportedModel {
    std::string           id;
    std::string           name;
    std::string           arch;         // "sd15" | "sdxl"
    std::filesystem::path onnxPath;     // absolute path to the ONNX directory
    std::string           importedAt;   // ISO 8601 UTC
    ModelCapabilities     capabilities; // populated from model.json at load time
};

class ImportedModelRegistry {
public:
    explicit ImportedModelRegistry(std::filesystem::path registryPath);

    void add(const ImportedModel& model);
    bool exists(const std::string& id) const;
    const std::vector<ImportedModel>& list() const { return models_; }

private:
    void load();
    void save() const;

    std::filesystem::path    registryPath_;
    std::vector<ImportedModel> models_;
    // Raw JSON of registry entries that could not be resolved at load time
    // (directory currently missing — e.g. an unmounted share — or malformed).
    // They are hidden from list() but written back by save(), so one add()
    // never silently erases the rest of the user's registry.
    std::vector<std::string>   unresolved_;
};
