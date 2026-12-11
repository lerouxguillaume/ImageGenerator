#pragma once
// The card already in use, as a command sees it (gpu::busyCard): a command has
// nobody to ask, so it does not start, and --allow-busy-card is the yes.
#include "HeadlessArgs.hpp"
#include "../gpu/GpuMemoryMonitor.hpp"
#include "../managers/Logger.hpp"
#include "../sd/ort/SdLoader.hpp"

#include <algorithm>
#include <iostream>
#include <string>

namespace headless {

// The exit code of a command that did not start because of it.
inline constexpr int kBusyCardExitCode = 3;

// To call before the first load, when the process holds nothing on the card.
// True: the command must end with kBusyCardExitCode (the reason is printed).
// With --allow-busy-card it prints a warning and returns false.
inline bool busyCardRefused(int argc, char** argv, const std::string& command) {
    if (!sd::buildUsesCard()) return false;
    const auto busy = gpu::busyCard(gpu::readGpuMemory(), !Logger::isPrimaryInstance());
    if (!busy) return false;
    Logger::info(busy->logLine);
    std::string text = busy->text;
    std::replace(text.begin(), text.end(), '\n', ' ');
    if (hasFlag(argc, argv, "--allow-busy-card")) {
        Logger::info(command + ": started all the same (--allow-busy-card)");
        std::cerr << "warning: " << busy->title << ". " << text << "\n";
        return false;
    }
    Logger::error(command + " not started: the graphics card is in use (--allow-busy-card runs it anyway)");
    std::cerr << command << " not started: " << busy->title << ". " << text
              << " --allow-busy-card runs it anyway.\n";
    return true;
}

} // namespace headless
