#pragma once
// A Detail's request from the generation data of the image: the faces are
// redrawn with the model, the prompt, the settings and the LoRAs the image was
// made with. One statement for the window (its Detail button: whether it is
// offered and why not, then the job) and the `detail` command, whose flags are
// applied after it and win. Headless: nothing is read from disk here.
#include "../detect/DetectorCatalog.hpp"
#include "../gallery/ImageMetadata.hpp"
#include "../sd/core/DetailRequest.hpp"

#include <optional>
#include <string>
#include <vector>

namespace detail {

// What the image's names are looked for in.
struct Installed {
    struct Model {
        std::string id;                      // the stable id a record stores
        std::string dir;
        bool        vaeEncoder     = true;
        bool        loraCompatible = true;
    };
    std::vector<Model>                models;
    std::vector<std::string>          loras;       // the files of the LoRA folder
    std::vector<detect::DetectorInfo> detectors;   // every task; the first pose detector is used
};

struct FromRecord {
    // The source, the output, the image's prompts and settings; the model's
    // folder, the LoRAs' files and the detector, each when it was found.
    sd::DetailRequest request;

    bool ours = false;                        // the image has generation data of the app
    std::optional<Installed::Model> model;    // the image's model, when it is installed
    bool detector = false;                    // a pose detector is installed
    // The image's LoRAs that are not among the files, by the name recorded.
    // Without one of them the faces would be redrawn in another style than
    // the rest of the image.
    std::vector<std::string> missingLoras;
    // The model takes no LoRA: the image's are left out (and not looked for).
    bool lorasLeftOut = false;

    // Why Detail is not offered for this image, as the window says it beside
    // the button; "" when it is.
    std::string unavailable() const;
    // Why a Detail that is offered cannot start: a LoRA of the image is not
    // there. "" when they all are.
    std::string missingLora() const;
    bool ok() const { return unavailable().empty() && missingLoras.empty(); }
};

// `record`: the image's generation data; null when it has none. An image made
// by another tool is not the app's: its model is a name only.
FromRecord requestFromRecord(const gallery::GenerationRecord* record, const Installed& installed,
                             std::string sourcePath = {}, std::string outputPath = {});

} // namespace detail
