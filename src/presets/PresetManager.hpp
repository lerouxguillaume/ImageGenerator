#pragma once
#include <optional>
#include <string>
#include <vector>
#include "Preset.hpp"

class SettingsPanel;

class PresetManager {
public:
    // Loads presets from filePath on construction. Absent or unparsable file →
    // empty list; a wrong-typed value costs only that field of that preset.
    // Whenever anything was dropped the original is copied to <filePath>.corrupt
    // first, because the next save() rewrites the file.
    explicit PresetManager(std::string filePath = "presets.json");

    // Create a new preset from a Generation snapshot, append and persist it.
    Preset createFromGeneration(const GenerationSettings& gen, const std::string& name);

    // Overwrite all fields of an existing preset with gen's data; persist.
    // No-op (with a log warning) if presetId is not found.
    void updateFromGeneration(const std::string& presetId, const GenerationSettings& gen);

    // Deep-copy a preset under a new name with a fresh id and createdAt.
    // Logs a warning and returns a default-constructed Preset if presetId is not found.
    Preset duplicatePreset(const std::string& presetId, const std::string& newName);

    std::optional<Preset>      getPreset(const std::string& id) const;
    const std::vector<Preset>& getAllPresets() const;
    // Changes each time the list or one of its presets changes: a caller that
    // keeps a copy of the list takes it again only then.
    unsigned revision() const { return revision_; }

private:
    void load();
    void save() const;

    std::string         filePath_;
    std::vector<Preset> presets_;
    unsigned            revision_ = 0;
};

// Replaces ALL relevant SettingsPanel fields with preset values (no merge).
// Finds preset.modelId in panel.models (by ModelEntry::id) and sets selectedModelIdx accordingly.
// Logs a warning if modelId is not found; selectedModelIdx is left unchanged.
void applyPresetToSettings(const Preset& preset, SettingsPanel& panel);
