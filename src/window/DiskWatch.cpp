#include "DiskWatch.hpp"

#include "Session.hpp"
#include "../import/ModelStore.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"

#include <QMetaObject>

#include <chrono>
#include <string>
#include <utility>

namespace window {

namespace {

std::string msSince(std::chrono::steady_clock::time_point begin) {
    return std::to_string(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - begin).count());
}

}  // namespace

DiskWatch::DiskWatch(Session& session, QObject* parent) : QObject(parent), session_(session) {
    reader_.setMaxThreadCount(1);
    timer_.setInterval(catalogs::Watcher::kLookEvery);
    connect(&timer_, &QTimer::timeout, this, [this] { lookAway(false); });
}

void DiskWatch::start() {
    const auto begin = std::chrono::steady_clock::now();
    Read       read  = lookAt(watcher_, folders(), false);
    Logger::info("Window: the folders' lists read in " + msSince(begin) + " ms");
    // The model list is the Session's, read before: not said to have changed.
    read.changed.models = false;
    take(std::move(read));
    timer_.start();
}

void DiskWatch::lookNow() {
    // Every list read again, as the Save of the window of before did: the
    // tick of a second ago would otherwise put this look off.
    if (looking_) allNext_ = true;
    else lookAway(true);
}

catalogs::Folders DiskWatch::folders() const {
    const AppConfig& config = session_.settings.get();
    return {model_store::registryPath(), platform::appPath(config.loraBaseDir), platform::appPath(config.upscalerDir),
            platform::appPath(config.controlnetDir), platform::appPath(config.detectorDir)};
}

DiskWatch::Read DiskWatch::lookAt(catalogs::Watcher& watcher, const catalogs::Folders& folders, bool all) {
    if (all) watcher.readAgain();
    Read read;
    read.changed = watcher.look(folders, std::chrono::steady_clock::now());
    if (read.changed.loras) {
        read.loras = watcher.loras();
        Logger::info("Window: " + std::to_string(read.loras.loras.size()) + " LoRAs in " + folders.loras.string());
        for (const lora_catalog::Skipped& skipped : read.loras.skipped)
            Logger::info("Window: not in the LoRA list: " + skipped.file + ", " + skipped.reason);
    }
    if (read.changed.upscalers) {
        read.upscalers = watcher.upscalers();
        Logger::info("Window: " + std::to_string(read.upscalers.size()) + " upscalers in " + folders.upscalers.string());
    }
    if (read.changed.controlNets) {
        read.controlNets = watcher.controlNets();
        Logger::info("Window: " + std::to_string(read.controlNets.size()) + " ControlNets in "
                     + folders.controlNets.string());
    }
    if (read.changed.detectors) {
        read.detectors = watcher.detectors().detectors;
        Logger::info("Window: " + std::to_string(read.detectors.size()) + " detectors in " + folders.detectors.string());
    }
    return read;
}

void DiskWatch::lookAway(bool all) {
    if (looking_) return;
    looking_ = true;
    allNext_ = false;
    reader_.start([this, folders = folders(), all] {
        const auto begin = std::chrono::steady_clock::now();
        Read       read  = lookAt(watcher_, folders, all);
        // Only a read is worth a line: the look of each second is not.
        if (read.changed.any()) Logger::info("Window: the folders' lists read again in " + msSince(begin) + " ms");
        QMetaObject::invokeMethod(
            this,
            [this, read = std::move(read)]() mutable {
                looking_ = false;
                take(std::move(read));
                if (allNext_) lookAway(true);
            },
            Qt::QueuedConnection);
    });
}

void DiskWatch::take(Read read) {
    const catalogs::Changed changed = read.changed;
    if (changed.loras) loras_ = std::move(read.loras);
    if (changed.upscalers) upscalers_ = std::move(read.upscalers);
    if (changed.controlNets) controlNets_ = std::move(read.controlNets);
    if (changed.detectors) detectors_ = std::move(read.detectors);
    if (changed.models) emit modelsChanged();
    if (changed.loras) emit lorasChanged();
    if (changed.upscalers) emit upscalersChanged();
    if (changed.controlNets) emit controlNetsChanged();
    if (changed.detectors) emit detectorsChanged();
}

}  // namespace window
