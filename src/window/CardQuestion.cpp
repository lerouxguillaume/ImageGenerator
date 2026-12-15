#include "CardQuestion.hpp"

#include "../gpu/GpuMemoryMonitor.hpp"
#include "../managers/Logger.hpp"
#include "../sd/ort/SdLoader.hpp"
#include "../sd/ort/SdPipeline.hpp"

#include <optional>

namespace window {

CardQuestion::CardQuestion(sd::Pipeline& pipeline, bool pretend, QObject* parent)
    : QObject(parent), pipeline_(pipeline), pretend_(pretend) {}

bool CardQuestion::ask() {
    if ((!pretend_ && !sd::buildUsesCard()) || !pipeline_.noModelLoaded()) return false;
    gpu::GpuMemory card;
    if (pretend_) card = {.detected = true, .name = "a card in use (--debug-busy-card)", .totalMb = 12282, .usedMb = 6500};
    else card = gpu::readGpuMemory();
    const std::optional<gpu::BusyCard> busy = gpu::busyCard(card, !Logger::isPrimaryInstance());
    if (!busy) return false;
    Logger::info(busy->logLine + " - asking");
    title_ = QString::fromStdString(busy->title);
    text_  = QString::fromStdString(busy->text).replace(QLatin1Char('\n'), QLatin1Char(' '));
    emit changed();
    return true;
}

void CardQuestion::close() {
    if (!open()) return;
    title_.clear();
    text_.clear();
    emit changed();
}

}  // namespace window
