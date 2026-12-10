#include "GenerationService.hpp"

#include "RunJob.hpp"
#include "../managers/Logger.hpp"
#include "../sd/ort/SdPipeline.hpp"
#include "../sd/ort/Upscaler.hpp"
#include "../sheet/ContactSheet.hpp"

namespace {

constexpr jobs::JobNames kGeneration{"Generation", "Unknown error during generation. See log for details."};
constexpr jobs::JobNames kUpscale{"Upscale", "Unknown error during the upscale. See log for details."};
constexpr jobs::JobNames kDetail{"Detail", "Unknown error during the detail. See log for details."};
constexpr jobs::JobNames kSheet{"Contact sheet", "Unknown error while making the contact sheet. See log for details."};
constexpr jobs::JobNames kRecolour{"Recolour", "Unknown error during the recolour. See log for details."};

} // namespace

JobOutcome GenerationService::run(const GenerationJob& job,
                                  GenerationProgress progress,
                                  std::stop_token stopToken) const {
    return jobs::runJob(kGeneration, progress, [&] {
        GenerationParams effectiveParams = job.params;
        if (!job.loraCompatible && !effectiveParams.loras.empty()) {
            Logger::info("LoRA entries cleared: model does not support LoRA injection");
            effectiveParams.loras.clear();
        }
        // The pipeline returns normally when stopped (the images written
        // before the stop stay).
        const std::stop_token stop = stopToken;
        sd::runPipeline(
            job.prompt,
            job.negativePrompt,
            job.outputPath,
            effectiveParams,
            job.modelDir,
            progress.step,
            progress.currentImage,
            std::move(stopToken),
            progress.stage,
            progress.preview);
        return stop.stop_requested() ? JobOutcome::stopped() : JobOutcome::done();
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
        if (!sd::upscaleFile(job.sourcePath, job.outputPath, job.upscaler, job.scale,
                             tiles, std::move(stopToken)))
            return JobOutcome::stopped();   // nothing written
        return JobOutcome::done();
    });
}

JobOutcome GenerationService::runDetail(const DetailJob& job,
                                        GenerationProgress progress,
                                        std::stop_token stopToken) const {
    return jobs::runJob(kDetail, progress, [&] {
        sd::DetailRequest request = job.request;
        if (!job.loraCompatible && !request.params.loras.empty()) {
            Logger::info("LoRA entries cleared: model does not support LoRA injection");
            request.params.loras.clear();
        }
        if (progress.stepTotal)    progress.stepTotal->store(0);
        if (progress.step)         progress.step->store(0);
        if (progress.imageTotal)   progress.imageTotal->store(0);
        if (progress.currentImage) progress.currentImage->store(0);

        const sd::RunHooks hooks{progress.step, nullptr, progress.stage, std::move(stopToken), progress.preview};
        const sd::DetailOutcome outcome = sd::detailFile(
            request, hooks, {progress.currentImage, progress.imageTotal, progress.stepTotal});

        if (outcome.stopped) return JobOutcome::stopped();   // nothing written
        if (outcome.written()) return JobOutcome::done();
        const int found = outcome.faces + outcome.hands;
        return JobOutcome::nothing("Nothing to detail",
            found == 0 ? "No face was found in this image."
                       : "The faces of this image are large enough already: redrawing them would add nothing.");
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

JobOutcome GenerationService::runRecolour(const recolour::Request& job, GenerationProgress progress) const {
    return jobs::runJob(kRecolour, progress, [&] {
        if (progress.stage) progress.stage->store(GenerationStage::Recolouring);
        recolour::recolourFile(job);
        return JobOutcome::done();
    });
}
