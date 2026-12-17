#include "OpenInCreate.hpp"

#include "DiskWatch.hpp"
#include "Guide.hpp"
#include "ImageTools.hpp"
#include "LoraChoice.hpp"
#include "ModelChoice.hpp"
#include "PromptDraft.hpp"
#include "RegionBoxes.hpp"
#include "RunSettings.hpp"
#include "Session.hpp"
#include "ShownImage.hpp"
#include "../create/FromImage.hpp"
#include "../gallery/OutputGallery.hpp"
#include "../gallery/RecordSummary.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../prompt/PromptForRun.hpp"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <system_error>
#include <vector>

namespace window {
namespace {

// The record has the file name of the guide's picture alone: it is looked for
// beside the image, in the output folder, then as the picture the guide has
// now. "": not found.
std::string guidePicture(const std::string& name, const std::string& image, const CreateParts& create) {
    if (name.empty()) return {};
    const std::filesystem::path now(create.guide.card().image());
    const std::filesystem::path places[] = {
        std::filesystem::path(image).parent_path() / name,
        std::filesystem::path(gallery::absoluteOutputDir(create.session.settings.get().outputDir,
                                                         platform::executableDir())) / name,
        now.filename() == name ? now : std::filesystem::path()};
    std::error_code ec;
    for (const std::filesystem::path& place : places)
        if (std::filesystem::is_regular_file(place, ec)) return place.string();
    return {};
}

}  // namespace

bool openInCreate(const std::string& file, const CreateParts& create) {
    const std::optional<gallery::GenerationRecord> record = gallery::readAnyRecord(std::filesystem::path(file));
    if (!record) {
        create.raise(notice::Kind::Error, "Not opened in Create", "This file has no generation data.");
        return false;
    }
    Session& session = create.session;

    std::vector<gallery::ReuseModel> models;
    for (const models::Entry& m : session.models.list()) models.push_back({m.id, m.capabilities.loraCompatible});
    gallery::ReuseControl control;
    for (const controlnet::Entry& net : create.disk.controlNets()) control.installedIds.push_back(net.id);
    for (const detect::DetectorInfo& d : create.disk.detectors()) {
        if (d.task == detect::Task::Pose) control.poseDetectorIds.push_back(d.id);
        if (d.task == detect::Task::Depth) control.depthDetectorIds.push_back(d.id);
    }
    const std::string picture = record->control.enabled ? guidePicture(record->control.source, file, create)
                                                        : std::string();
    control.imageFound = !picture.empty();
    const gallery::ReusePlan plan =
        gallery::planReuse(*record, models, session.models.index(), create.loras.files(), control);

    // What Create had that a run would still take.
    create.tools.stop();
    create.guide.remove();

    // The model first: the others go by its family.
    if (plan.modelIndex >= 0 && plan.modelIndex != session.models.index())
        create.model.select(QString::fromStdString(models[static_cast<std::size_t>(plan.modelIndex)].id));
    if (plan.inBlocks) create.draft.load(record->prompt);
    else create.draft.loadText(plan.positive, plan.negative);
    std::vector<lora_catalog::Picks::Pick> picks;
    picks.reserve(plan.loras.size());
    for (const auto& lora : plan.loras) picks.push_back({static_cast<std::size_t>(lora.index), lora.scale});
    create.loras.put(picks);
    create.regions.put(plan.regions);
    if (plan.controlOn) create.guide.put(record->control, picture, plan.controlOtherDetector);

    std::vector<std::string> notes = plan.notes;
    if (const models::Entry* model = session.models.current()) {
        const ModelDefaults* defaults = session.settings.get().modelDefaults(model->id);
        const std::string    prompt =
            prompt::compileForRun(create.draft.prompt(), defaults ? defaults->qualityBoosters : std::vector<std::string>{},
                                  session.tokenizer(), model->type);
        const create::Opened opened =
            create::openedOf(*record, plan, *model, prompt, create.disk.upscalers(), create.cardMb());
        create.run.open(opened);
        notes.insert(notes.end(), opened.notes.begin(), opened.notes.end());
    }

    create.shown.change([&file](create::ImageStrip& strip) { strip.showOther(file); });
    create.tools.lookAtImage();

    std::string said;
    for (const std::string& note : notes) said += (said.empty() ? "" : "\n") + note;
    Logger::info("Opened in Create: " + file);
    for (const std::string& note : notes) Logger::info("Opened in Create: " + note);
    if (!said.empty()) create.raise(notice::Kind::Done, "Opened in Create, but not all of it", said);
    return true;
}

}  // namespace window
