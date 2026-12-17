#pragma once
// The window's settings (config.json): the one object that holds them and the
// one place that writes them. A screen reads them through get() and changes
// them through change(); AppConfig::save is called from
// nowhere else. A command never writes them (headless/CommandSettings.hpp).
//
// What the store guarantees:
//  - one write per change, and none when the change changes nothing;
//  - revision() moves each time the settings in memory become different, so
//    a reader can tell that it must look again;
//  - a write that fails is kept as saveError() until one succeeds: the
//    settings in memory are the new ones all the same, and the next change
//    writes them again;
//  - a file edited outside the app while it runs (by hand: the per-model
//    defaults have no control in the window; or by a second window) is read
//    again before a change is applied, so the write does not undo the edit.
//    A file that can no longer be read then is kept as `.corrupt` and
//    rewritten from memory, as at a start.
//
// For the window's thread only: get() gives a reference into the store, and
// change() may replace every value behind it.
#include "AppConfig.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>

namespace settings {

class Store {
public:
    // Reads `file` as a start does (AppConfig::load: defaults without one, the
    // backup of a broken one).
    explicit Store(std::string file);

    const AppConfig& get() const { return config_; }
    std::uint64_t    revision() const { return revision_; }

    // "" when the last write succeeded or none was needed yet; else why the
    // settings in memory are not in the file.
    const std::string& saveError() const { return saveError_; }

    // Applies `edit` to the settings and writes them when they are not what
    // the file holds. True when the settings in memory changed (by the edit,
    // or by a file edited outside the app that was read again first).
    bool change(const std::function<void(AppConfig&)>& edit);

private:
    // The file's date and size: enough to tell that it is not the one read or
    // written last. None without a file.
    using Stamp = std::pair<std::filesystem::file_time_type, std::uintmax_t>;
    std::optional<Stamp> stampNow() const;
    void                 takeFileIfEdited();

    std::string          file_;
    AppConfig            config_;
    std::optional<Stamp> stamp_;          // of the file as read or written last
    bool                 unsaved_ = false; // memory is not what the file holds
    std::uint64_t        revision_ = 0;
    std::string          saveError_;
};

} // namespace settings
