#include "GpuMemory.hpp"

#include <algorithm>
#include <cstdio>

namespace gpu {

namespace {

// MiB → "12.0" (the unit shown is GB, as the driver's own tools do).
std::string gb(std::int64_t mb) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f", static_cast<double>(std::max<std::int64_t>(mb, 0)) / 1024.0);
    return buf;
}

} // namespace

float usedFraction(const GpuMemory& m) {
    if (!m.detected || m.totalMb <= 0) return 0.0f;
    return std::clamp(static_cast<float>(m.usedMb) / static_cast<float>(m.totalMb), 0.0f, 1.0f);
}

Level levelOf(const GpuMemory& m) {
    if (!m.detected || m.totalMb <= 0) return Level::Unknown;
    const float f = usedFraction(m);
    return f >= kFullFrom ? Level::Full : f >= kTightFrom ? Level::Tight : Level::Normal;
}

std::string meterTip(const GpuMemory& m) {
    if (!m.detected || m.totalMb <= 0) return "Graphics memory: not detected";
    return "Graphics memory: " + gb(m.usedMb) + " of " + gb(m.totalMb) + " GB";
}

std::string describe(const GpuMemory& m) {
    if (!m.detected || m.totalMb <= 0) return "not detected";
    return (m.name.empty() ? std::string("GPU") : m.name) + ", " + gb(m.usedMb) + " of "
         + gb(m.totalMb) + " GB used (" + gb(m.freeMb()) + " GB free)";
}

std::string cardLine(const GpuMemory& m) {
    if (!m.detected || m.totalMb <= 0) return "No NVIDIA card detected";
    return (m.name.empty() ? std::string("NVIDIA card") : m.name) + ", " + gb(m.totalMb) + " GB";
}

Fit fits(const GpuMemory& m, std::int64_t neededMb, std::int64_t marginMb) {
    if (!m.detected || m.totalMb <= 0) return Fit::Unknown;
    return m.freeMb() >= std::max<std::int64_t>(neededMb, 0) + std::max<std::int64_t>(marginMb, 0)
               ? Fit::Yes : Fit::No;
}

Fit fitsBeside(const GpuMemory& m, std::int64_t otherUsedMb, std::int64_t modelMb,
               std::int64_t neededMb, std::int64_t marginMb) {
    if (!m.detected || m.totalMb <= 0) return Fit::Unknown;
    const auto pos = [](std::int64_t v) { return std::max<std::int64_t>(v, 0); };
    return m.totalMb - pos(otherUsedMb) - pos(modelMb) - pos(neededMb) >= pos(marginMb)
               ? Fit::Yes : Fit::No;
}

std::optional<BusyCard> busyCard(const GpuMemory& card, bool otherInstance) {
    if (!card.detected || card.totalMb <= 0 || card.usedMb < kBusyCardFromMb) return std::nullopt;
    BusyCard b;
    b.title   = "The graphics card is already in use";
    b.text    = gb(card.usedMb) + " of " + gb(card.totalMb) + " GB are taken by other programs."
              + (otherInstance ? " Another Image Generator is running." : "")
              + "\nThis run may be slow or fail.";
    b.logLine = "Graphics card in use before the run: " + describe(card)
              + (otherInstance ? ", another instance of the app is running" : "");
    return b;
}

} // namespace gpu
