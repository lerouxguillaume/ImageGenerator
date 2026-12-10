#include "GenerationService.hpp"

#include "../gallery/OutputGallery.hpp"
#include "../managers/Logger.hpp"
#include "../sd/ort/SdPipeline.hpp"
#include "../sd/ort/Upscaler.hpp"
#include "../sheet/ContactSheet.hpp"

void GenerationService::run(const GenerationJob& job,
                            GenerationProgress progress,
                            const GenerationCallbacks& callbacks,
                            std::stop_token stopToken) const {
    try {
        GenerationParams effectiveParams = job.params;
        if (!job.loraCompatible && !effectiveParams.loras.empty()) {
            Logger::info("LoRA entries cleared: model does not support LoRA injection");
            effectiveParams.loras.clear();
        }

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

        GenerationResult result;
        for (int i = 1; i <= effectiveParams.numImages; ++i)
            result.rawPaths.push_back(
                gallery::batchImagePath(job.outputPath, i, effectiveParams.numImages));

        if (progress.stage) progress.stage->store(GenerationStage::Done);
        if (callbacks.onResult) callbacks.onResult(std::move(result));
    } catch (const std::exception& e) {
        Logger::error("Generation failed: " + std::string(e.what()));
        if (callbacks.onError) callbacks.onError(e.what());
    } catch (...) {
        Logger::error("Generation failed: unknown error");
        if (callbacks.onError) callbacks.onError("Unknown error during generation. See log for details.");
    }
    // Done, failed or cancelled: the last frame is not the next run's.
    if (progress.preview) progress.preview->clear();
}

void GenerationService::runUpscale(const UpscaleJob& job,
                                   GenerationProgress progress,
                                   const GenerationCallbacks& callbacks,
                                   std::stop_token stopToken) const {
    try {
        if (progress.stepTotal) progress.stepTotal->store(0);
        if (progress.step)      progress.step->store(0);
        if (progress.stage)     progress.stage->store(GenerationStage::Upscaling);

        const sd::UpscaleProgress tiles{progress.step, progress.stepTotal};
        if (!sd::upscaleFile(job.sourcePath, job.outputPath, job.upscaler, job.scale,
                             tiles, std::move(stopToken)))
            return;   // stopped: nothing written

        if (progress.stage) progress.stage->store(GenerationStage::Done);
        if (callbacks.onResult) callbacks.onResult(GenerationResult{{job.outputPath}});
    } catch (const std::exception& e) {
        Logger::error("Upscale failed: " + std::string(e.what()));
        if (callbacks.onError) callbacks.onError(e.what());
    } catch (...) {
        Logger::error("Upscale failed: unknown error");
        if (callbacks.onError) callbacks.onError("Unknown error during the upscale. See log for details.");
    }
}

void GenerationService::runDetail(const DetailJob& job,
                                  GenerationProgress progress,
                                  const GenerationCallbacks& callbacks,
                                  std::stop_token stopToken) const {
    try {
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

        if (outcome.stopped) {
            // nothing written, nothing to say
        } else if (outcome.written()) {
            if (progress.stage) progress.stage->store(GenerationStage::Done);
            if (callbacks.onResult) callbacks.onResult(GenerationResult{{request.outputPath}});
        } else if (callbacks.onNothing) {
            const int found = outcome.faces + outcome.hands;
            callbacks.onNothing("Nothing to detail",
                found == 0 ? "No face was found in this image."
                           : "The faces of this image are large enough already: redrawing them would add nothing.");
        }
    } catch (const std::exception& e) {
        Logger::error("Detail failed: " + std::string(e.what()));
        if (callbacks.onError) callbacks.onError(e.what());
    } catch (...) {
        Logger::error("Detail failed: unknown error");
        if (callbacks.onError) callbacks.onError("Unknown error during the detail. See log for details.");
    }
    if (progress.preview) progress.preview->clear();
}

void GenerationService::runSheet(const SheetJob& job,
                                 GenerationProgress progress,
                                 const GenerationCallbacks& callbacks) const {
    try {
        if (progress.stage) progress.stage->store(GenerationStage::ComposingSheet);
        sheet::writeSheet(job.sourcePaths, job.outputPath);
        Logger::info("Contact sheet: " + job.outputPath + " (" + std::to_string(job.sourcePaths.size()) + " images)");
        if (progress.stage) progress.stage->store(GenerationStage::Done);
        if (callbacks.onResult) callbacks.onResult(GenerationResult{{job.outputPath}});
    } catch (const std::exception& e) {
        Logger::error("Contact sheet failed: " + std::string(e.what()));
        if (callbacks.onError) callbacks.onError(e.what());
    } catch (...) {
        Logger::error("Contact sheet failed: unknown error");
        if (callbacks.onError) callbacks.onError("Unknown error while making the contact sheet. See log for details.");
    }
}

void GenerationService::runRecolour(const recolour::Request& job,
                                    GenerationProgress progress,
                                    const GenerationCallbacks& callbacks) const {
    try {
        if (progress.stage) progress.stage->store(GenerationStage::Recolouring);
        recolour::recolourFile(job);
        if (progress.stage) progress.stage->store(GenerationStage::Done);
        if (callbacks.onResult) callbacks.onResult(GenerationResult{{job.outputPath}});
    } catch (const std::exception& e) {
        Logger::error("Recolour failed: " + std::string(e.what()));
        if (callbacks.onError) callbacks.onError(e.what());
    } catch (...) {
        Logger::error("Recolour failed: unknown error");
        if (callbacks.onError) callbacks.onError("Unknown error during the recolour. See log for details.");
    }
}
