#pragma once
// The lists the window shows that come from folders (the LoRAs, the upscalers,
// the ControlNets, the detectors) and the watch that keeps them in step with
// the disk. The model list is models::Selection's: here only the watch of its
// file.
//
// look() is called again and again (window::DiskWatch). It goes to the disk at most once per second
// (from a shared folder each look is a round trip) and reads a list again
// only for a reason of its own:
//   - it was never read;
//   - its folder is another one (the Settings window, config.json by hand);
//   - what is in its folder changed: the LoRAs by lora_catalog::stamp, the
//     upscalers by upscale::stamp, the ControlNets and the detectors by their
//     folder's date (an import moves a finished folder in), the models by the
//     date of the list's file;
//   - readAgain() was called (Save of the Settings window, a LoRA that may be
//     seconds old).
// It says which lists were read again; what the window does with that (the
// ticks carried over, the menus, the logs) is the window's.
//
// A folder or a file that cannot be read is not a change: the list read last
// stays (the models' list is put right at a start, not here).
#include "../controlnet/ControlNetCatalog.hpp"
#include "../detect/DetectorCatalog.hpp"
#include "../lora/LoraCatalog.hpp"
#include "../upscale/UpscalePlan.hpp"

#include <chrono>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace catalogs {

struct Folders {
    std::filesystem::path modelList;     // the file of the imported models' list
    std::filesystem::path loras;
    std::filesystem::path upscalers;
    std::filesystem::path controlNets;
    std::filesystem::path detectors;
};

struct Changed {
    bool looked      = false;   // the disk was looked at in this call
    bool models      = false;   // the list's file changed: to be read again by its owner
    bool loras       = false;
    bool upscalers   = false;
    bool controlNets = false;
    bool detectors   = false;
    bool any() const { return models || loras || upscalers || controlNets || detectors; }
};

class Watcher {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr std::chrono::seconds kLookEvery{1};

    Changed look(const Folders& folders, Clock::time_point now);
    // The next look() goes to the disk and reads every list again.
    void readAgain() { readAll_ = true; }

    const lora_catalog::Catalog&              loras() const { return loras_; }
    const std::vector<upscale::UpscalerInfo>& upscalers() const { return upscalers_; }
    const std::vector<controlnet::Entry>&     controlNets() const { return controlNets_; }
    const detect::Catalog&                    detectors() const { return detectors_; }

private:
    // What was seen of one list at the last look: where, and its stamp.
    struct Seen {
        bool                  read = false;
        std::filesystem::path where;
        std::string           stamp;
    };
    // True when the list at `where` is to be read again; `stamp` is none when
    // the place cannot be read.
    bool due(Seen& seen, const std::filesystem::path& where, const std::optional<std::string>& stamp) const;

    std::optional<Clock::time_point> lastLook_;
    bool                             readAll_ = false;
    Seen                             models_, lorasSeen_, upscalersSeen_, controlNetsSeen_, detectorsSeen_;

    lora_catalog::Catalog              loras_;
    std::vector<upscale::UpscalerInfo> upscalers_;
    std::vector<controlnet::Entry>     controlNets_;
    detect::Catalog                    detectors_;
};

} // namespace catalogs
