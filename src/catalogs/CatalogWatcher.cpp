#include "CatalogWatcher.hpp"

#include <system_error>

namespace catalogs {

namespace {

// The date of a file or a folder, as a stamp; none when it cannot be read.
std::optional<std::string> dateOf(const std::filesystem::path& path) {
    std::error_code ec;
    const auto written = std::filesystem::last_write_time(path, ec);
    if (ec) return std::nullopt;
    return std::to_string(written.time_since_epoch().count());
}

} // namespace

bool Watcher::due(Seen& seen, const std::filesystem::path& where,
                  const std::optional<std::string>& stamp) const {
    const bool moved   = seen.where != where;
    const bool changed = stamp && *stamp != seen.stamp;
    if (!(readAll_ || !seen.read || moved || changed)) return false;
    seen.read  = true;
    seen.where = where;
    // A place that cannot be read: its stamp is forgotten, so the list is
    // read again when it can be.
    seen.stamp = stamp.value_or(std::string());
    return true;
}

Changed Watcher::look(const Folders& folders, Clock::time_point now) {
    Changed changed;
    if (!readAll_ && lastLook_ && now - *lastLook_ < kLookEvery) return changed;
    lastLook_      = now;
    changed.looked = true;

    changed.models = due(models_, folders.modelList, dateOf(folders.modelList));
    if (due(lorasSeen_, folders.loras, lora_catalog::stamp(folders.loras))) {
        loras_        = lora_catalog::scan(folders.loras);
        changed.loras = true;
    }
    if (due(upscalersSeen_, folders.upscalers, upscale::stamp(folders.upscalers))) {
        upscalers_        = upscale::scan(folders.upscalers);
        changed.upscalers = true;
    }
    if (due(controlNetsSeen_, folders.controlNets, dateOf(folders.controlNets))) {
        controlNets_        = controlnet::scan(folders.controlNets);
        changed.controlNets = true;
    }
    if (due(detectorsSeen_, folders.detectors, dateOf(folders.detectors))) {
        detectors_        = detect::scan(folders.detectors);
        changed.detectors = true;
    }
    readAll_ = false;
    return changed;
}

} // namespace catalogs
