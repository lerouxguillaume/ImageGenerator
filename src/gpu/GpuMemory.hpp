#pragma once
#include <cstdint>
#include <optional>
#include <string>

// What the app knows about the memory of the graphics card, and the rules built
// on it: the tip and level of the meter in the top bar, and whether something
// that needs N MiB can be expected to fit. Headless (no SFML, no driver call),
// covered by domain_tests. The reading itself is GpuMemoryMonitor.
namespace gpu {

// One reading. Sizes in MiB. The figures are those of the whole card, all
// programs together: the driver does not say what each program holds.
struct GpuMemory {
    bool         detected = false;   // false: no NVIDIA card, or its library could not be read
    std::string  name;               // "NVIDIA GeForce RTX 4070 SUPER"
    std::int64_t totalMb = 0;
    std::int64_t usedMb  = 0;

    std::int64_t freeMb() const { return totalMb > usedMb ? totalMb - usedMb : 0; }
    friend bool  operator==(const GpuMemory&, const GpuMemory&) = default;
};

// Share of the card in use, 0 to 1. 0 when nothing is detected.
float usedFraction(const GpuMemory& m);

// How full the card is: the colour of the meter.
enum class Level { Unknown, Normal, Tight, Full };
inline constexpr float kTightFrom = 0.75f;
inline constexpr float kFullFrom  = 0.90f;
Level levelOf(const GpuMemory& m);

// The meter's tip, which has the figures the bar does not write:
// "Graphics memory: 3.2 of 12.0 GB", or "Graphics memory: not detected".
std::string meterTip(const GpuMemory& m);

// For the log and the settings window:
// "NVIDIA GeForce RTX 4070 SUPER, 3.2 of 12.0 GB used (8.8 GB free)", or
// "not detected".
std::string describe(const GpuMemory& m);

// For the Settings page, which says what the card is and not how full it is
// now (the meter of the top bar does): "NVIDIA GeForce RTX 4070 SUPER, 12.0 GB",
// or "No NVIDIA card detected".
std::string cardLine(const GpuMemory& m);

// Can something that needs `neededMb` more be expected to fit now? `marginMb`
// is kept free on top (the driver and the desktop move by a few hundred MiB).
// Unknown when nothing is detected: the caller then has nothing to go by.
enum class Fit { Yes, No, Unknown };
inline constexpr std::int64_t kDefaultMarginMb = 512;
Fit fits(const GpuMemory& m, std::int64_t neededMb, std::int64_t marginMb = kDefaultMarginMb);

// The same question before a run that will first load, or already holds, an SD
// model: will `neededMb` fit NEXT TO that model? The reading of the moment
// cannot answer (the model is loaded, or grows, during the run), so this works
// from the card's total: total - otherUsedMb - modelMb - neededMb >= marginMb.
// `otherUsedMb`: what the card holds apart from this app's model (other
// programs, the desktop). `modelMb`: what the SD model takes at its peak
// (ModelFamily::modelMb).
Fit fitsBeside(const GpuMemory& m, std::int64_t otherUsedMb, std::int64_t modelMb,
               std::int64_t neededMb, std::int64_t marginMb = kDefaultMarginMb);

// Before a run that puts a model on the card: other programs already hold much
// of it. Nothing keeps two programs off one card (a command beside the window,
// a second window, a game), and the run then crawls or fails with no hint of
// why; so the one who starts it decides. The window asks (Run anyway / Cancel),
// a command refuses unless it has --allow-busy-card.
// `card` is a reading taken while this process holds nothing on the card: its
// `usedMb` is then the other programs'. A process that already holds its model
// does not ask (the reading cannot tell its own share from the rest): the
// newcomer does.
// The limit: a desktop with a browser holds 0.5 to 1.5 GB, a loaded image
// model 5 GB or more.
inline constexpr std::int64_t kBusyCardFromMb = 3072;
struct BusyCard {
    std::string title;
    std::string text;      // two sentences, "\n" between them
    std::string logLine;
};
// Nothing when the card is not detected or holds less than the limit.
// `otherInstance`: this process is not the first of the app (Logger::isPrimaryInstance).
std::optional<BusyCard> busyCard(const GpuMemory& card, bool otherInstance);

} // namespace gpu
