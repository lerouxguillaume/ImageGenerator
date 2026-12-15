#include "DiskWatch.hpp"

#include "Session.hpp"
#include "../import/ModelStore.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"

#include <chrono>
#include <string>

namespace window {

DiskWatch::DiskWatch(Session& session, QObject* parent) : QObject(parent), session_(session) {
    timer_.setInterval(catalogs::Watcher::kLookEvery);
    connect(&timer_, &QTimer::timeout, this, [this] {
        const catalogs::Changed changed = look();
        if (changed.models) emit modelsChanged();
        if (changed.loras) emit lorasChanged();
    });
}

void DiskWatch::start() {
    const auto              begin   = std::chrono::steady_clock::now();
    const catalogs::Changed changed = look();
    const auto              took    = std::chrono::steady_clock::now() - begin;
    Logger::info("Window: the folders' lists read in "
                 + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(took).count()) + " ms");
    if (changed.loras) emit lorasChanged();
    timer_.start();
}

catalogs::Changed DiskWatch::look() {
    const AppConfig&        config  = session_.settings.get();
    const catalogs::Changed changed = watcher_.look(
        {model_store::registryPath(), platform::appPath(config.loraBaseDir), platform::appPath(config.upscalerDir),
         platform::appPath(config.controlnetDir), platform::appPath(config.detectorDir)},
        std::chrono::steady_clock::now());
    if (changed.loras) {
        Logger::info("Window: " + std::to_string(loras().loras.size()) + " LoRAs in " + config.loraBaseDir);
        for (const lora_catalog::Skipped& skipped : loras().skipped)
            Logger::info("Window: not in the LoRA list: " + skipped.file + ", " + skipped.reason);
    }
    return changed;
}

}  // namespace window
