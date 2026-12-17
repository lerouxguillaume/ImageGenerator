#include "GenerationService.hpp"

#include "RunJob.hpp"
#include "../managers/Logger.hpp"
#include "../sd/ort/SdPipeline.hpp"
#include "../sd/ort/Sharpen.hpp"
#include "../sd/ort/Upscaler.hpp"
#include "../sheet/ContactSheet.hpp"

namespace {

constexpr jobs::JobNames kGeneration{"Generation", "Unknown error during generation. See log for details."};
constexpr jobs::JobNames kUpscale{"Upscale", "Unknown error during the upscale. See log for details."};
constexpr jobs::JobNames kDetail{"Detail", "Unknown error during the detail. See log for details."};
constexpr jobs::JobNames kSharpen{"Sharpen", "Unknown error while sharpening. See log for details."};
constexpr jobs::JobNames kSheet{"Contact sheet", "Unknown error while making the contact sheet. See log for details."};
constexpr jobs::JobNames kEpochSheet{"Sheet of the training's files", "Unknown error while making the sheet. See log for details."};
constexpr jobs::JobNames kRecolour{"Recolour", "Unknown error during the recolour. See log for details."};

} // namespace

JobOutcome GenerationService::run(const GenerationJob& job,
                                  GenerationProgress progress,
                                  std::stop_token stopToken) const {
    return jobs::runJob(kGeneration, progress, [&] {
        // The job is run as it was built: what a model cannot take (LoRAs, an
        // Edit source) was left out by jobbuilder::build(), which says so.
        // The pipeline returns normally when stopped (the images written
        // before the stop stay).
        const std::stop_token stop = stopToken;
        failure::Notes notes;
        const bool whole = pipeline_.run(
            {.prompt = job.prompt, .negativePrompt = job.negativePrompt, .outputPath = job.outputPath,
             .params = job.params, .modelDir = job.modelDir},
            {.progressStep = progress.step, .currentImage = progress.currentImage, .stage = progress.stage,
             .stopToken = std::move(stopToken), .preview = progress.preview, .notes = &notes});
        // A run stopped part-way says nothing of the images it wrote: the
        // banner is not shown for a stop. A Cancel that came after the last
        // image was made stopped nothing: the run is done, and its image is
        // shown (QA pass 37: it was written and the window kept the old one).
        return stop.stop_requested() && !whole ? JobOutcome::stopped() : JobOutcome::done(notes.take());
    });
}

JobOutcome GenerationService::runUpscale(const UpscaleJob& job,
                                         GenerationProgress progress,
                                         std::stop_token stopToken) const {
    return jobs::runJob(kUpscale, progress, [&] {
        if (progress.stepTotal) progress.stepTotal->store(0);
        if (progress.step)      progress.step->store(0);
        if (progress.stage)     progress.stage->store(GenerationStage::Upscaling);

        const sd::UpscaleProgress tiles{progress.step, progress.stepTotal};
        failure::Notes notes;
        if (!sd::upscaleFile(pipeline_, job.sourcePath, job.outputPath, job.upscaler, job.scale,
                             tiles, std::move(stopToken), &notes))
            return JobOutcome::stopped();   // nothing written
        return JobOutcome::done(notes.take());
    });
}

JobOutcome GenerationService::runDetail(const DetailJob& job,
                                        GenerationProgress progress,
                                        std::stop_token stopToken) const {
    return jobs::runJob(kDetail, progress, [&] {
        const sd::DetailRequest& request = job.request;
        if (progress.stepTotal)    progress.stepTotal->store(0);
        if (progress.step)         progress.step->store(0);
        if (progress.imageTotal)   progress.imageTotal->store(0);
        if (progress.currentImage) progress.currentImage->store(0);

        failure::Notes notes;
        const sd::RunHooks hooks{.progressStep = progress.step,
                                 .stage        = progress.stage,
                                 .stopToken    = std::move(stopToken),
                                 .preview      = progress.preview,
                                 .notes        = &notes};
        const sd::DetailOutcome outcome = sd::detailFile(
            pipeline_, request, hooks, {progress.currentImage, progress.imageTotal, progress.stepTotal});

        if (outcome.stopped) return JobOutcome::stopped();   // nothing written
        if (outcome.written()) return JobOutcome::done(notes.take());
        const int found = outcome.faces + outcome.hands;
        return JobOutcome::nothing("Nothing to fix",
            found == 0 ? "No face was found in this image."
                       : "The faces of this image are large enough already: redrawing them would add nothing.");
    });
}

JobOutcome GenerationService::runSharpen(const SharpenJob& job,
                                         GenerationProgress progress,
                                         std::stop_token stopToken) const {
    return jobs::runJob(kSharpen, progress, [&] {
        if (progress.stepTotal) progress.stepTotal->store(0);
        if (progress.step)      progress.step->store(0);

        failure::Notes notes;
        // The image in the making is the first and only one.
        const sd::RunHooks hooks{.progressStep = progress.step,
                                 .currentImage = nullptr,
                                 .stage        = progress.stage,
                                 .stopToken    = std::move(stopToken),
                                 .preview      = progress.preview,
                                 .notes        = &notes};
        if (!sd::sharpenFile(pipeline_, job.request, hooks, progress.stepTotal))
            return JobOutcome::stopped();   // nothing written
        return JobOutcome::done(notes.take());
    });
}

JobOutcome GenerationService::runSheet(const SheetJob& job, GenerationProgress progress) const {
    return jobs::runJob(kSheet, progress, [&] {
        if (progress.stage) progress.stage->store(GenerationStage::ComposingSheet);
        sheet::writeSheet(job.sourcePaths, job.outputPath);
        Logger::info("Contact sheet: " + job.outputPath + " (" + std::to_string(job.sourcePaths.size()) + " images)");
        return JobOutcome::done();
    });
}

JobOutcome GenerationService::runEpochSheet(const train::EpochSheetJob& job,
                                            GenerationProgress progress,
                                            std::stop_token stopToken) const {
    return jobs::runJob(kEpochSheet, progress, [&] {
        // Each image is a generation of its own; which one it is is said
        // here, not by the pipeline (it counts the images of one run).
        const auto makeImage = [&](std::size_t index, const train::SheetItem&, std::stop_token stop) -> std::string {
            if (index >= job.images.size()) return "no job for this image";
            if (progress.currentImage) progress.currentImage->store(static_cast<int>(index) + 1);
            GenerationProgress one = progress;
            one.currentImage = nullptr;
            one.imageTotal   = nullptr;
            const JobOutcome outcome = run(job.images[index], one, std::move(stop));
            return outcome.kind == JobOutcome::Kind::Failed ? outcome.message : std::string();
        };
        const train::SheetEnd end = train::makeEpochSheet(
            job.request, makeImage,
            [](const std::vector<std::string>& images, const std::string& file) { sheet::writeSheet(images, file); },
            stopToken);
        Logger::info("Sheet of " + job.name + ": "
                     + (end.state == train::SheetEnd::State::Done      ? std::string("done, ") + job.outputPath
                        : end.state == train::SheetEnd::State::Stopped ? std::string("stopped")
                                                                       : "failed: " + end.status)
                     + (end.keptEarlier ? " (the sheet made before left in place)" : ""));
        if (end.state == train::SheetEnd::State::Stopped) return JobOutcome::stopped();
        if (end.state == train::SheetEnd::State::Failed)
            return JobOutcome::failed(end.status + (end.keptEarlier ? " The sheet made before is kept." : ""));
        return JobOutcome::done();
    });
}

JobOutcome GenerationService::runRecolour(const recolour::Request& job, GenerationProgress progress) const {
    return jobs::runJob(kRecolour, progress, [&] {
        if (progress.stage) progress.stage->store(GenerationStage::Recolouring);
        failure::Notes notes;
        recolour::recolourFile(job, &notes);
        return JobOutcome::done(notes.take());
    });
}
