#pragma once
#include <optional>
#include <string>
#include <vector>
#include "Preset.hpp"

class PresetManager {
public:
    // Loads presets from filePath on construction. Absent or unparsable file →
    // empty list; a wrong-typed value costs only that field of that preset.
    // Whenever anything was dropped the original is copied to <filePath>.corrupt
    // first, because the next save() rewrites the file.
    explicit PresetManager(std::string filePath = "presets.json");

    // The presets of the file at filePath, and nothing written, renamed or
    // logged: for a command-line run, which leaves the app's files as they
    // are. None when the file cannot be opened or is not a JSON array; a
    // wrong-typed value costs only that field, an entry that is not an object
    // is left out.
    static std::optional<std::vector<Preset>> read(const std::string& filePath);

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
