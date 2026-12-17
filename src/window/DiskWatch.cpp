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
        tell(changed);
    });
}

void DiskWatch::start() {
    const auto              begin   = std::chrono::steady_clock::now();
    const catalogs::Changed changed = look();
    const auto              took    = std::chrono::steady_clock::now() - begin;
    Logger::info("Window: the folders' lists read in "
                 + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(took).count()) + " ms");
    tell(changed);
    timer_.start();
}

void DiskWatch::lookNow() {
    // Every list read again, as the Save of the window of before did: the
    // tick of a second ago would otherwise put this look off.
    watcher_.readAgain();
    const catalogs::Changed changed = look();
    if (changed.models) emit modelsChanged();
    tell(changed);
}

void DiskWatch::tell(const catalogs::Changed& changed) {
    if (changed.loras) emit lorasChanged();
    if (changed.upscalers) emit upscalersChanged();
    if (changed.controlNets) emit controlNetsChanged();
    if (changed.detectors) emit detectorsChanged();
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
    if (changed.upscalers)
        Logger::info("Window: " + std::to_string(upscalers().size()) + " upscalers in " + config.upscalerDir);
    if (changed.controlNets)
        Logger::info("Window: " + std::to_string(controlNets().size()) + " ControlNets in " + config.controlnetDir);
    if (changed.detectors)
        Logger::info("Window: " + std::to_string(detectors().size()) + " detectors in " + config.detectorDir);
    return changed;
}

}  // namespace window
