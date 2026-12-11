#include "SettingsStore.hpp"
#include "../managers/Logger.hpp"
#include "../platform/JsonFileIO.hpp"

#include <system_error>

namespace settings {

Store::Store(std::string file)
    : file_(std::move(file))
    , config_(AppConfig::load(file_))
    , stamp_(stampNow())
{}

std::optional<Store::Stamp> Store::stampNow() const {
    std::error_code ec;
    const auto time = std::filesystem::last_write_time(file_, ec);
    if (ec) return std::nullopt;
    const auto size = std::filesystem::file_size(file_, ec);
    if (ec) return std::nullopt;
    return Stamp{time, size};
}

void Store::takeFileIfEdited() {
    const std::optional<Stamp> now = stampNow();
    if (now == stamp_) return;
    stamp_ = now;
    if (!now) {
        // Removed while the app runs: written again from memory.
        Logger::info("config.json is gone: it is written again from the settings in use");
        unsaved_ = true;
        return;
    }
    int skipped = 0;
    std::optional<AppConfig> read = AppConfig::read(file_, &skipped);
    if (read && skipped == 0) {
        Logger::info("config.json was changed outside the app: read again");
        config_  = std::move(*read);
        unsaved_ = false;
        return;
    }
    // As at a start: what cannot be read is kept aside, because the write
    // that follows replaces the file.
    const std::string kept = JsonFileIO::preserveCorrupt(file_);
    Logger::error(std::string("config.json was changed outside the app: ")
                  + (read ? std::to_string(skipped) + " wrong-typed value(s) ignored (defaults used for those)"
                          : "not a valid JSON object, the settings in use are kept")
                  + (kept.empty() ? "" : "; that file kept as " + kept));
    if (read) config_ = std::move(*read);
    unsaved_ = true;
}

bool Store::change(const std::function<void(AppConfig&)>& edit) {
    const AppConfig before = config_;
    takeFileIfEdited();
    const AppConfig onDisk = config_;
    edit(config_);
    if (!(config_ == onDisk)) unsaved_ = true;

    if (unsaved_) {
        std::string error;
        if (config_.save(file_, &error)) {
            unsaved_ = false;
            saveError_.clear();
            stamp_ = stampNow();
        } else {
            saveError_ = error.empty() ? "the file could not be written" : error;
        }
    }
    const bool changed = !(config_ == before);
    if (changed) ++revision_;
    return changed;
}

FolderChange Store::setFolders(const Folders& folders) {
    const AppConfig before = config_;
    change([&folders](AppConfig& c) {
        c.outputDir               = folders.outputDir;
        c.loraBaseDir             = folders.loraDir;
        c.upscalerDir             = folders.upscalerDir;
        c.promptEnhancer.modelDir = folders.llmDir;
        c.promptEnhancer.enabled  = !folders.llmDir.empty();
    });
    FolderChange changed;
    changed.output   = config_.outputDir != before.outputDir;
    changed.lora     = config_.loraBaseDir != before.loraBaseDir;
    changed.upscaler = config_.upscalerDir != before.upscalerDir;
    changed.llm      = config_.promptEnhancer.modelDir != before.promptEnhancer.modelDir;
    return changed;
}

} // namespace settings
